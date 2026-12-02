//! Assignment and the per-split sums in one launch ([`assign_sums_kernel`]): each cube assigns
//! one split of the points, keeps their labels in shared memory and sums them, so the labels are
//! not written and read back between two launches. Same labels and sums as [`super::original`]
//! followed by `cluster_sums_kernel` (the same order of additions).

use crate::cluster::kernels::lloyd::assign_sums_kernel;
use crate::cluster::points::DevicePoints;
use crate::compute::LaunchGeometry;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Points per split: the shared labels of one cube (16 KiB).
pub(crate) const SPLIT: usize = 4096;

/// Whether the fused kernel applies: the original (direct) assignment's sizes, where the matmul
/// path does not pay. Auto uses it only once measured faster (`bench_cluster::lloyd`).
pub(crate) fn fits(d: usize, k: usize) -> bool {
    d * k <= 64 * 1024
}

/// Splits of `n` points.
pub(crate) fn splits(n: usize) -> usize {
    n.div_ceil(SPLIT).max(1)
}

/// Labels and squared distances of every point (`label`, `dist`: `n`), and the split sums
/// (`sums`: `splits · k · d`, `counts`: `splits · k`) to the `k` `centres` (`[k, d]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn assign_and_sum(
    client: &Client,
    points: &DevicePoints,
    centres: &Handle,
    k: usize,
    label: &Handle,
    dist: &Handle,
    sums: &Handle,
    counts: &Handle,
) {
    let (n, d) = (points.n, points.d);
    let splits = splits(n);
    let geom = LaunchGeometry::per_row(client, splits, SPLIT);
    // SAFETY: `points` holds `d · n`, `centres` `k · d`, `label` and `dist` `n`, `sums`
    // `splits · k · d`, `counts` `splits · k` values; every split is at most `SPLIT` points
    unsafe {
        assign_sums_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(centres.clone(), k * d),
            BufferArg::from_raw_parts(label.clone(), n),
            BufferArg::from_raw_parts(dist.clone(), n),
            BufferArg::from_raw_parts(sums.clone(), splits * k * d),
            BufferArg::from_raw_parts(counts.clone(), splits * k),
            n as u32,
            d as u32,
            k as u32,
            SPLIT as u32,
            splits as u32,
            SPLIT as u32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::buffer;
    use crate::cluster::assign::original;
    use crate::cluster::kmeans::execute_cluster_sums_split;

    fn fused_matches_two_launches(client: &Client) {
        let (n, d, k) = (10_000usize, 5usize, 7usize);
        let x: Vec<f32> = (0..n * d).map(|i| ((i * 7919 % 1013) as f32) / 101.0).collect();
        let points = DevicePoints::upload(client, &x, n, d);
        let centres = buffer::upload(client, &x[..k * d]);
        let s = splits(n);
        let (label, dist) = (buffer::empty::<u32>(client, n), buffer::empty::<f32>(client, n));
        let (sums, counts) = (buffer::empty::<f32>(client, s * k * d), buffer::empty::<u32>(client, s * k));
        assign_and_sum(client, &points, &centres, k, &label, &dist, &sums, &counts);
        let (label2, dist2) = (buffer::empty::<u32>(client, n), buffer::empty::<f32>(client, n));
        original::nearest(client, &points, &centres, k, &label2, &dist2);
        assert_eq!(buffer::download::<u32>(client, label.clone()), buffer::download::<u32>(client, label2.clone()));
        assert_eq!(buffer::download_prefix::<f32>(client, dist, n), buffer::download_prefix::<f32>(client, dist2, n));
        let (sums2, counts2) = execute_cluster_sums_split(client, &points, &label2, k, SPLIT);
        assert_eq!(buffer::download_prefix::<f32>(client, sums, s * k * d), sums2, "{}", client.name());
        assert_eq!(buffer::download_prefix::<u32>(client, counts, s * k), counts2, "{}", client.name());
    }
    runtime_test!(test_fused_assignment_matches, fused_matches_two_launches);
}
