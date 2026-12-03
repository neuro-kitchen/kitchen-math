//! Mini-batch k-means (sklearn `MiniBatchKMeans`): each step assigns a random batch and moves
//! every centre it touched toward the batch's points by the running-mean rule, all on the device.
//! Approximate: a labelled choice for data too large for full Lloyd passes, never a silent
//! replacement for [`super::kmeans`].

use crate::array::buffer;
use crate::cluster::assign::original;
use crate::cluster::kernels::lloyd::minibatch_update_kernel;
use crate::cluster::kmeans::{KMeansResult, Rng, kmeans_plus_plus, launch_cluster_sums};
use crate::cluster::points::{DevicePoints, device_sum};
use crate::compute::LaunchGeometry;
use crate::error::{MathError, MathResult};
use cubecl::prelude::*;

/// Points per split of the batch sums.
const SPLIT: usize = 4096;

/// Options of [`execute_minibatch_kmeans`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MiniBatchOptions {
    /// Points per step (sklearn: 1024).
    pub batch_size: usize,
    /// Steps.
    pub steps: usize,
    /// Points k-means++ seeds from (sklearn: `3 · batch_size`).
    pub init_size: usize,
    pub seed: u64,
}

impl Default for MiniBatchOptions {
    fn default() -> Self {
        Self { batch_size: 1024, steps: 100, init_size: 3 * 1024, seed: 0 }
    }
}

/// Mini-batch k-means of device points into `k` clusters.
pub fn execute_minibatch_kmeans(
    client: &Client,
    points: &DevicePoints,
    k: usize,
    options: &MiniBatchOptions,
) -> MathResult<KMeansResult> {
    let (n, d) = (points.n, points.d);
    if k == 0 || k > n {
        return Err(MathError::InvalidConfig(format!("mini-batch k-means needs 1 ≤ k ≤ n, got k = {k}, n = {n}")));
    }
    let mut rng = Rng::new(options.seed);
    // Seeds from a random subset (with replacement, as sklearn's init sample)
    let init_size = options.init_size.clamp(k, n);
    let index: Vec<u32> = (0..init_size).map(|_| (rng.next_u64() % n as u64) as u32).collect();
    let subset = points.gather(client, &index);
    let unreached = buffer::upload(client, &vec![f32::MAX; init_size]);
    let centres = buffer::upload(client, &kmeans_plus_plus(client, &subset, k, &unreached, &mut rng));
    let totals = buffer::upload(client, &vec![0.0f32; k]);
    let batch = options.batch_size.clamp(1, n);
    let splits = batch.div_ceil(SPLIT).max(1);
    let (sums, counts) = (buffer::empty::<f32>(client, splits * k * d), buffer::empty::<u32>(client, splits * k));
    let (label, dist) = (buffer::empty::<u32>(client, batch), buffer::empty::<f32>(client, batch));
    for _ in 0..options.steps {
        let index: Vec<u32> = (0..batch).map(|_| (rng.next_u64() % n as u64) as u32).collect();
        let part = points.gather(client, &index);
        original::nearest(client, &part, &centres, k, &label, &dist);
        launch_cluster_sums(client, &part, &label, k, SPLIT, &sums, &counts);
        let geom = LaunchGeometry::elementwise(client, k);
        // SAFETY: `sums` holds `splits · k · d`, `counts` `splits · k`, `centres` `k · d`,
        // `totals` `k` values
        unsafe {
            minibatch_update_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(sums.clone(), splits * k * d),
                BufferArg::from_raw_parts(counts.clone(), splits * k),
                BufferArg::from_raw_parts(centres.clone(), k * d),
                BufferArg::from_raw_parts(totals.clone(), k),
                k as u32,
                d as u32,
                splits as u32,
            );
        }
    }
    // Labels and inertia of every point
    let (label, dist) = (buffer::empty::<u32>(client, n), buffer::empty::<f32>(client, n));
    original::nearest(client, points, &centres, k, &label, &dist);
    let inertia = device_sum(client, &dist, n);
    Ok(KMeansResult {
        centers: buffer::download_prefix::<f32>(client, centres, k * d),
        labels: buffer::download_prefix::<u32>(client, label, n).into_iter().map(|l| l as usize).collect(),
        inertia,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::{KMeansOptions, cluster_kmeans};

    fn minibatch_is_close_to_lloyd(client: &Client) {
        let (n, d, k) = (30_000usize, 2usize, 3usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                let b = (i % 3) as f32 * 40.0;
                [b + (i % 37) as f32 * 0.05, -b + (i % 41) as f32 * 0.05]
            })
            .collect();
        let full = cluster_kmeans(client, &x, n, d, k, &KMeansOptions::default());
        let points = DevicePoints::upload(client, &x, n, d);
        let mini = execute_minibatch_kmeans(client, &points, k, &MiniBatchOptions::default()).unwrap();
        assert!(mini.inertia <= 1.05 * full.inertia, "{}: {} vs {}", client.name(), mini.inertia, full.inertia);
        assert!(execute_minibatch_kmeans(client, &points, 0, &MiniBatchOptions::default()).is_err());
    }
    runtime_test!(test_minibatch_kmeans, minibatch_is_close_to_lloyd);
}
