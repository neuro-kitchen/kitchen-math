//! HDBSCAN density clustering (Campello, Moulavi & Sander 2013; McInnes, Healy & Astels 2017) with
//! the defaults of `sklearn.cluster.HDBSCAN`: Euclidean metric, `min_samples = min_cluster_size`,
//! excess-of-mass cluster selection, no single root cluster. Label `-1` = noise.
//!
//! 1. **Nearest neighbours** of every point, on the device: the `min_samples + 1` nearest (the
//!    point itself counts as the first) with their indices; the core distance is the
//!    `min_samples`-th. Every pass over all pairs shares the points in tiles through shared memory
//!    and is split into launches whose length is measured and kept near [`TARGET_LAUNCH_SECONDS`]
//!    (no launch runs long enough for a display driver to stop it; progress moves after each).
//! 2. **Minimum spanning tree** of the mutual-reachability distance `max(core_a, core_b, ‖a − b‖)`
//!    by Borůvka: every round, each component's cheapest edge (ties by the lower, then the higher
//!    point index, so the tree is the unique minimum one), merged on the host. A full round
//!    compares every point with every other (`O(n²·d)`); two exact shortcuts skip most of it:
//!    - *Neighbour edges.* A point's mutual-reachability weight to anything is at least its own
//!      core distance. When one of its listed neighbours lies in another component and has a core
//!      distance no larger than its own, that edge reaches the bound: it is the point's cheapest,
//!      and (the list holding every point within the core distance) the lowest index among equal
//!      ones. Such points need no scan.
//!    - *Component bound.* Any neighbour edge in another component is a real edge, so the lightest
//!      one bounds the component's cheapest edge from above; a point whose core distance exceeds
//!      that bound cannot improve it, and is not scanned either.
//!
//!    Only the remaining points are scanned against all others. The result is the same tree as a
//!    full scan (`tests::pruning_is_exact`).
//! 3. On the host: single-linkage hierarchy from the sorted edges, condensed at
//!    `min_cluster_size` (`λ = 1 / distance`), cluster stabilities `Σ (λ_point − λ_birth)`, and
//!    excess-of-mass selection.
//!
//! Distances are compared squared throughout.

use std::time::Instant;

use crate::compute::LaunchGeometry;
use crate::compute::bench::sync;
use crate::array::buffer;
use cubecl::prelude::*;

use crate::cluster::kernels::hdbscan::{cheapest_edge_tile_kernel, knn_candidate_kernel, knn_tile_kernel};
use crate::cluster::points::DevicePoints;

mod labels;
mod tree;
#[cfg(test)]
mod tests;

pub use labels::*;
pub use tree::*;

/// `(point, point, feature)` terms of the first launch of a pass; later launches are sized from
/// the measured speed ([`TARGET_LAUNCH_SECONDS`]).
pub const PAIR_TERMS_PER_LAUNCH: u64 = 1 << 30;

/// Wall time each launch of a pass aims for: long enough that the host wait after it is a small
/// share, short enough for a display driver's watchdog (2 s on Windows) and for visible progress.
pub const TARGET_LAUNCH_SECONDS: f64 = 0.25;

/// Shared memory per unit of the tiled kernels: a point's `d` features, plus its core distance
/// and component (`f32`, `u32`) for the Borůvka step.
fn shared_bytes_per_unit(d: usize) -> usize {
    (d + 2) * size_of::<f32>()
}

/// Most Borůvka rounds over `n` points: each round at least halves the number of components.
fn max_rounds(n: usize) -> usize {
    (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize
}

/// Progress total of [`execute_hdbscan_with_progress`] over `n` points: `n` units per pass (the
/// neighbour pass and at most `max_rounds` Borůvka rounds). A launch over `c` of the `n` targets
/// for `r` of the `n` points advances `c · r / n`; a round's skipped work is credited when it ends.
pub fn cluster_hdbscan_progress_total(n: usize) -> u64 {
    (1 + max_rounds(n) as u64) * n as u64
}

/// Splits a pass over the `n` target points into launches of a multiple of `units` points,
/// resized after every launch towards [`TARGET_LAUNCH_SECONDS`].
struct Launches {
    n: usize,
    units: usize,
    chunk: usize,
}

impl Launches {
    fn new(n: usize, rows: usize, d: usize, units: usize) -> Self {
        let first = (PAIR_TERMS_PER_LAUNCH / (rows.max(1) as u64 * d.max(1) as u64)).max(1) as usize;
        Self { n, units, chunk: Self::round(first, units, n) }
    }

    fn round(points: usize, units: usize, n: usize) -> usize {
        points.div_ceil(units).max(1).saturating_mul(units).min(n.div_ceil(units) * units)
    }

    /// Runs `launch(j0, j1)` over `0..n` in chunks, waiting for each, calling `step(j1 − j0)`.
    fn run(&mut self, client: &Client, mut launch: impl FnMut(usize, usize), mut step: impl FnMut(usize)) {
        let mut j0 = 0;
        while j0 < self.n {
            let j1 = (j0 + self.chunk).min(self.n);
            let start = Instant::now();
            launch(j0, j1);
            // Each launch finishes before the next: progress is real, and no queue of long launches
            sync(client);
            let seconds = start.elapsed().as_secs_f64();
            if seconds > 0.0 {
                let scaled = (self.chunk as f64 * TARGET_LAUNCH_SECONDS / seconds) as usize;
                self.chunk = Self::round(scaled, self.units, self.n);
            }
            step(j1 - j0);
            j0 = j1;
        }
    }
}

/// Default of [`HdbscanOptions::min_cluster_size`] (the `hdbscan` package's).
pub const DEFAULT_MIN_CLUSTER_SIZE: usize = 5;

/// Settings of HDBSCAN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HdbscanOptions {
    /// Smallest group of points that counts as a cluster (at least 2).
    pub min_cluster_size: usize,
    /// The `hdbscan` package's `allow_single_cluster` (SpikeInterface's splits set it):
    /// excess-of-mass selection may also keep the root, i.e. all points as one cluster.
    pub allow_single_cluster: bool,
}

impl Default for HdbscanOptions {
    fn default() -> Self {
        Self { min_cluster_size: DEFAULT_MIN_CLUSTER_SIZE, allow_single_cluster: false }
    }
}

impl HdbscanOptions {
    pub fn new(min_cluster_size: usize) -> Self {
        Self { min_cluster_size, ..Self::default() }
    }
}

/// HDBSCAN labels of host points `x` (`[n, d]` row-major, uploaded once): cluster index per
/// point (`0..`), `-1` for noise.
pub fn cluster_hdbscan(client: &Client, x: &[f32], n: usize, d: usize, options: &HdbscanOptions) -> Vec<i32> {
    execute_hdbscan(client, &DevicePoints::upload(client, x, n, d), options)
}

/// [`cluster_hdbscan`] of points already on the device.
pub fn execute_hdbscan(client: &Client, points: &DevicePoints, options: &HdbscanOptions) -> Vec<i32> {
    execute_hdbscan_with_progress(client, points, options, &mut |_, _| {})
}

/// [`execute_hdbscan`], calling `progress(done, total)` as the work advances (`total` from
/// [`cluster_hdbscan_progress_total`]; the last call is `(total, total)`).
pub fn execute_hdbscan_with_progress(
    client: &Client,
    points: &DevicePoints,
    options: &HdbscanOptions,
    progress: &mut dyn FnMut(u64, u64),
) -> Vec<i32> {
    spanning_tree_labels(client, points, options.min_cluster_size, options.allow_single_cluster, true, progress)
}
