//! Graph-based clustering on a bipartite k-nearest-neighbour graph, on the device: the scalable
//! modularity clustering of the Kilosort4 paper (Pachitariu et al. 2024, Methods, *Scaling up the
//! graph-based clustering*), written from its description.
//!
//! 1. **Graph.** Left nodes are all `n` points; right nodes are a subset (every `subset_stride`-th
//!    point, at most `max_subset`, so the neighbourhood scale does not shrink as recordings grow).
//!    Each left node links to its `neighbours` nearest right nodes (exact squared distances,
//!    `‖x‖² + ‖y‖² − 2·X·Yᵀ` through [`fn@crate::linalg::matmul`], in row chunks; a point is not its
//!    own neighbour). Every edge joins a left and a right node, so given the right labels every left
//!    node can be assigned independently, and vice versa: the steps are fully parallel.
//! 2. **Initialization.** `init_clusters` seeds by greedy k-means++ (each seed the best of
//!    `2 + ln k` candidates drawn by squared distance), every point labelled by its nearest seed.
//! 3. **Iteration.** Right nodes, then left nodes, each take the cluster among their neighbours'
//!    that maximizes the paper's bipartite modularity gain `n_tc − γ · k_t · K_c / 2m` (`n_tc`
//!    neighbours of `t` in `c`, `k_t` its degree, `K_c` the degree sum of the other side in `c`,
//!    `m` edges); until no left node moves, at most `max_iterations` rounds.
//! 4. **Result.** Left labels compacted to `0..n_clusters` (kept on the device) and the edge counts
//!    between clusters, from which merge trees are built.
//!
//! Choices of ours where the paper is silent: a node only joins a cluster among its neighbours'
//! (as Louvain-type methods do), ties go to the smallest label, iteration stops at convergence.
//!
//! Data movement: the points are on the device already; k-means++ uploads its uniforms once and
//! downloads its seeds once; per round one `u32` (moved nodes) comes back; at the end the cluster
//! sizes and the `[c, c]` edge counts. Labels stay on the device.

use crate::compute::LaunchGeometry;
use crate::array::buffer;
use crate::linalg::{MatrixView, matmul};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::cluster::kernels::bipartite::{
    NO_LABEL, closest_update_chosen_kernel, cluster_edges_kernel, count_values_kernel, degree_sums_kernel,
    draw_candidates_kernel, left_assign_kernel, pick_and_update_closest_kernel, relabel_kernel, right_assign_kernel,
    right_counts_kernel, select_neighbours_kernel, sq_norms_kernel, trial_potentials_kernel, zero_u32_kernel,
};
use crate::cluster::kernels::points::block_sums_kernel;
use crate::cluster::kmeans::Rng;
use crate::cluster::points::DevicePoints;

mod knn;
mod seeds;
#[cfg(test)]
mod tests;

pub use knn::*;
pub use seeds::*;

/// Inner products computed per chunk of rows (`rows · m` values): bounds the scratch buffer.
const MAX_CHUNK_DOTS: usize = 1 << 25;
/// Rows of a chunk are a multiple of this (keeps every chunk's start aligned for binding).
const CHUNK_ROWS_ALIGN: usize = 64;
/// Points per block of the k-means++ draws (and, before 2026-11-12, of the trial potentials). Each unit
/// walks its block serially, so small blocks keep the chains short: seeding 200 seeds of 1 416
/// points × 102 features took 3.4 s with 1024, 241 ms with 64, 76 ms with 16 (RTX 2070; then
/// launch overhead dominates). Measured by `time_seeding_blocks`.
const TRIAL_BLOCK: usize = 16;
/// Points per cube of the trial potentials (one unit per point; a power of two, the runtime's
/// limit permitting).
const POTENTIAL_UNITS: usize = 256;

/// Settings of [`execute_bipartite_clustering`] (defaults: the Kilosort4 paper's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BipartiteOptions {
    /// Right neighbours of every left node.
    pub neighbours: usize,
    /// Every `subset_stride`-th point is a right node.
    pub subset_stride: usize,
    /// At most this many right nodes (evenly thinned).
    pub max_subset: usize,
    /// k-means++ seeds the iteration starts from.
    pub init_clusters: usize,
    pub max_iterations: usize,
    /// Modularity resolution γ.
    pub resolution: f64,
    /// Seed of the k-means++ draws.
    pub seed: u64,
}

impl Default for BipartiteOptions {
    fn default() -> Self {
        Self {
            neighbours: 10,
            subset_stride: 20,
            max_subset: 25_000,
            init_clusters: 200,
            max_iterations: 200,
            resolution: 1.0,
            seed: 0,
        }
    }
}

/// Result of [`execute_bipartite_clustering`].
pub struct BipartiteClustering {
    pub n_clusters: usize,
    /// `[n]` cluster of every point (`u32`, `0..n_clusters`), on the device.
    pub labels: Handle,
    /// Points in each cluster.
    pub sizes: Vec<usize>,
    /// `[n_clusters, n_clusters]`: edges from left nodes of cluster `i` to right nodes of `j`.
    pub edges: Vec<u32>,
    /// Assignment rounds run.
    pub iterations: usize,
}

/// Right nodes: every `stride`-th point, evenly thinned to at most `max`.
pub fn subset_indices(n: usize, stride: usize, max: usize) -> Vec<u32> {
    let all: Vec<u32> = (0..n).step_by(stride.max(1)).map(|i| i as u32).collect();
    if all.len() <= max.max(1) {
        return all;
    }
    let keep = max.max(1);
    (0..keep).map(|j| all[j * all.len() / keep]).collect()
}

/// Clusters `points` (see the module docs).
pub fn execute_bipartite_clustering(
    client: &Client,
    points: &DevicePoints,
    opts: &BipartiteOptions,
) -> BipartiteClustering {
    let n = points.n;
    let subset = subset_indices(n, opts.subset_stride, opts.max_subset);
    let m = subset.len();
    let k = opts.neighbours.min(m.saturating_sub(1));
    if n < 2 || k == 0 {
        let nc = 1.min(n);
        return BipartiteClustering {
            n_clusters: nc,
            labels: buffer::zeros::<u32>(client, n.max(1)),
            sizes: vec![n; nc],
            edges: vec![0; nc],
            iterations: 0,
        };
    }
    let mut rng = Rng(opts.seed);

    // 1. Graph, and the degree of every right node
    let right_points = points.gather(client, &subset);
    let nb = execute_nearest_neighbours(client, points, &right_points, &subset, k);
    let edges_n = n * k;
    let right_degree = count_values(client, &nb, edges_n, m);

    // 2. Initial labels: nearest k-means++ seed (no point is excluded from its nearest seed)
    let seeds = kmeans_plus_plus_seeds(client, points, opts.init_clusters.min(n).max(1), &mut rng);
    let c = seeds.len();
    let left = execute_nearest_neighbours(client, points, &points.gather(client, &seeds), &vec![NO_LABEL; c], 1);
    let right = buffer::upload(client, &vec![NO_LABEL; m]);

    // 3. Alternating right / left assignment (batched sync every 4 rounds, zeroing scratch in place)
    const LOUVAIN_SYNC_BATCH: usize = 4;
    let penalty = opts.resolution / (2.0 * edges_n as f64);
    let per_edge = LaunchGeometry::elementwise(client, edges_n);
    let per_right = LaunchGeometry::elementwise(client, m);
    let per_left = LaunchGeometry::elementwise(client, n);
    let per_c = LaunchGeometry::elementwise(client, c);
    let per_batch = LaunchGeometry::elementwise(client, LOUVAIN_SYNC_BATCH);
    let counts = buffer::zeros::<u32>(client, m * c);
    let k_left = buffer::empty::<u32>(client, c);
    let k_right = buffer::empty::<u32>(client, c);
    let changed = buffer::empty::<u32>(client, LOUVAIN_SYNC_BATCH);
    let mut iterations = 0;
    while iterations < opts.max_iterations {
        let rounds = LOUVAIN_SYNC_BATCH.min(opts.max_iterations - iterations);
        // SAFETY: `changed` holds `LOUVAIN_SYNC_BATCH` elements
        unsafe {
            zero_u32_kernel::launch(
                client,
                per_batch.cube_count.clone(),
                per_batch.cube_dim.clone(),
                BufferArg::from_raw_parts(changed.clone(), LOUVAIN_SYNC_BATCH),
                rounds as u32,
            );
        }
        for round in 0..rounds {
            // SAFETY: `nb` holds `n · k`, `left` `n`, `right` and `right_degree` `m`, `counts` `m · c`
            // (already zeroed by the previous `right_assign_kernel`), `k_left` / `k_right` `c` values
            unsafe {
                zero_u32_kernel::launch(
                    client,
                    per_c.cube_count.clone(),
                    per_c.cube_dim.clone(),
                    BufferArg::from_raw_parts(k_left.clone(), c),
                    c as u32,
                );
                count_values_kernel::launch(
                    client,
                    per_left.cube_count.clone(),
                    per_left.cube_dim.clone(),
                    BufferArg::from_raw_parts(left.clone(), n),
                    BufferArg::from_raw_parts(k_left.clone(), c),
                    n as u32,
                    c as u32,
                );
                right_counts_kernel::launch(
                    client,
                    per_edge.cube_count.clone(),
                    per_edge.cube_dim.clone(),
                    BufferArg::from_raw_parts(nb.clone(), edges_n),
                    BufferArg::from_raw_parts(left.clone(), n),
                    BufferArg::from_raw_parts(counts.clone(), m * c),
                    edges_n as u32,
                    k as u32,
                    c as u32,
                );
                // Left nodes all have degree k: their degree sum per cluster is k · their count
                right_assign_kernel::launch::<f32>(
                    client,
                    per_right.cube_count.clone(),
                    per_right.cube_dim.clone(),
                    BufferArg::from_raw_parts(counts.clone(), m * c),
                    BufferArg::from_raw_parts(right_degree.clone(), m),
                    BufferArg::from_raw_parts(k_left.clone(), c),
                    BufferArg::from_raw_parts(right.clone(), m),
                    m as u32,
                    c as u32,
                    (penalty * k as f64) as f32,
                );
                zero_u32_kernel::launch(
                    client,
                    per_c.cube_count.clone(),
                    per_c.cube_dim.clone(),
                    BufferArg::from_raw_parts(k_right.clone(), c),
                    c as u32,
                );
                degree_sums_kernel::launch(
                    client,
                    per_right.cube_count.clone(),
                    per_right.cube_dim.clone(),
                    BufferArg::from_raw_parts(right.clone(), m),
                    BufferArg::from_raw_parts(right_degree.clone(), m),
                    BufferArg::from_raw_parts(k_right.clone(), c),
                    m as u32,
                    c as u32,
                );
                left_assign_kernel::launch::<f32>(
                    client,
                    per_left.cube_count.clone(),
                    per_left.cube_dim.clone(),
                    BufferArg::from_raw_parts(nb.clone(), edges_n),
                    BufferArg::from_raw_parts(right.clone(), m),
                    BufferArg::from_raw_parts(k_right.clone(), c),
                    BufferArg::from_raw_parts(left.clone(), n),
                    BufferArg::from_raw_parts(changed.clone(), LOUVAIN_SYNC_BATCH),
                    n as u32,
                    c as u32,
                    penalty as f32,
                    round as u32,
                    k as u32,
                );
            }
        }
        let moved = buffer::download_prefix::<u32>(client, changed.clone(), rounds);
        if let Some(done_r) = moved.iter().position(|&cnt| cnt == 0) {
            iterations += done_r + 1;
            break;
        }
        iterations += rounds;
    }

    // 4. Compact labels (clusters keeping left nodes, in label order) and count edges between them
    let sizes = buffer::download_prefix::<u32>(client, count_values(client, &left, n, c), c);
    let mut map = vec![NO_LABEL; c];
    let mut n_clusters = 0u32;
    for (label, &size) in sizes.iter().enumerate() {
        if size > 0 {
            map[label] = n_clusters;
            n_clusters += 1;
        }
    }
    let nc = n_clusters as usize;
    let map = buffer::upload(client, &map);
    let edges = buffer::zeros::<u32>(client, nc * nc);
    // SAFETY: `left` holds `n`, `right` `m`, `map` `c`, `nb` `n · k`, `edges` `nc · nc` values
    unsafe {
        relabel_kernel::launch(
            client,
            per_left.cube_count,
            per_left.cube_dim,
            BufferArg::from_raw_parts(left.clone(), n),
            BufferArg::from_raw_parts(map.clone(), c),
            n as u32,
            c as u32,
        );
        relabel_kernel::launch(
            client,
            per_right.cube_count,
            per_right.cube_dim,
            BufferArg::from_raw_parts(right.clone(), m),
            BufferArg::from_raw_parts(map, c),
            m as u32,
            c as u32,
        );
        cluster_edges_kernel::launch(
            client,
            per_edge.cube_count,
            per_edge.cube_dim,
            BufferArg::from_raw_parts(nb, edges_n),
            BufferArg::from_raw_parts(left.clone(), n),
            BufferArg::from_raw_parts(right, m),
            BufferArg::from_raw_parts(edges.clone(), nc * nc),
            edges_n as u32,
            k as u32,
            nc as u32,
        );
    }
    let edges = buffer::download_prefix::<u32>(client, edges, nc * nc);
    let sizes = sizes.iter().filter(|&&s| s > 0).map(|&s| s as usize).collect();
    BipartiteClustering { n_clusters: nc, labels: left, sizes, edges, iterations }
}
