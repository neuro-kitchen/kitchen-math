//! The Lloyd loop with the centres on the device: assignment, split sums, the centre update and
//! the shift all run there; the host reads two numbers (the shift and the number of empty
//! clusters) every [`CHECK_EVERY`] iterations instead of the `k · d` sums every iteration.
//!
//! Differences from the host loop ([`crate::cluster::kmeans`]): convergence is seen up to
//! `CHECK_EVERY − 1` iterations late (extra Lloyd steps never raise the inertia); split sums are
//! added in `f32` on the device (the host adds them in `f64`); an empty cluster hands the run to
//! the host loop from the current centres at the next check. A labelled choice: `Auto` stays on
//! the host loop until this is measured faster on cuda and wgpu with the same inertia
//! (`bench_cluster::lloyd`).

use crate::array::buffer;
use crate::cluster::assign::{Assign, fused, norm_identity, original};
use crate::cluster::kernels::lloyd::{centre_update_kernel, lloyd_status_kernel};
use crate::cluster::kmeans::{Assignment, launch_cluster_sums, lloyd};
use crate::cluster::points::{DevicePoints, device_sum};
use crate::compute::LaunchGeometry;
use cubecl::prelude::*;

/// Iterations between two reads of the loop's status.
pub const CHECK_EVERY: usize = 4;

crate::way! {
    /// How k-means runs its Lloyd iterations ([`crate::cluster::KMeansOptions::lloyd`]). `Auto` is
    /// [`LloydLoop::Host`] until [`LloydLoop::Resident`] is measured faster on cuda and wgpu.
    pub enum LloydLoop {
        /// The host updates the centres from the sums it reads back each iteration (the reference).
        Host = "host",
        /// The centres stay on the device (`lloyd_resident.rs`).
        Resident = "resident",
    }
}

impl LloydLoop {
    pub(crate) fn resident(self) -> bool {
        matches!(self, Self::Resident)
    }
}

/// One Lloyd run from `centers` with the centres on the device: the final centres, their inertia
/// and the assignment (on the device).
pub(crate) fn lloyd_resident(
    client: &Client,
    points: &DevicePoints,
    k: usize,
    centers: Vec<f32>,
    max_iter: usize,
    tol_abs: f64,
    way: Assign,
) -> (Vec<f32>, f64, Assignment) {
    let (n, d) = (points.n, points.d);
    let splits = fused::splits(n);
    let assignment = Assignment { label: buffer::empty::<u32>(client, n), dist: buffer::empty::<f32>(client, n) };
    let (sums, counts) = (buffer::empty::<f32>(client, splits * k * d), buffer::empty::<u32>(client, splits * k));
    let (mut cur, mut next) = (buffer::upload(client, &centers), buffer::empty::<f32>(client, k * d));
    let shift = buffer::empty::<f32>(client, k);
    let empty = buffer::upload(client, &vec![0u32; k]);
    let status = buffer::empty::<f32>(client, 2);
    let norm_identity = way.norm_identity(norm_identity::prefers_kmeans(d, k));
    let max_iter = max_iter.max(1);
    let mut iter = 0;
    while iter < max_iter {
        if norm_identity {
            norm_identity::nearest(client, points, &cur, k, 0..n, &assignment.label, &assignment.dist);
            launch_cluster_sums(client, points, &assignment.label, k, fused::SPLIT, &sums, &counts);
        } else if fused::fits(d, k) {
            fused::assign_and_sum(client, points, &cur, k, &assignment.label, &assignment.dist, &sums, &counts);
        } else {
            original::nearest(client, points, &cur, k, &assignment.label, &assignment.dist);
            launch_cluster_sums(client, points, &assignment.label, k, fused::SPLIT, &sums, &counts);
        }
        let geom = LaunchGeometry::elementwise(client, k);
        // SAFETY: `sums` holds `splits · k · d`, `counts` `splits · k`, the centres `k · d`,
        // `shift` and `empty` `k` values
        unsafe {
            centre_update_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(sums.clone(), splits * k * d),
                BufferArg::from_raw_parts(counts.clone(), splits * k),
                BufferArg::from_raw_parts(cur.clone(), k * d),
                BufferArg::from_raw_parts(next.clone(), k * d),
                BufferArg::from_raw_parts(shift.clone(), k),
                BufferArg::from_raw_parts(empty.clone(), k),
                k as u32,
                d as u32,
                splits as u32,
            );
        }
        std::mem::swap(&mut cur, &mut next);
        iter += 1;
        if iter % CHECK_EVERY == 0 || iter == max_iter {
            let one = LaunchGeometry::elementwise(client, 1);
            // SAFETY: `shift` and `empty` hold `k`, `status` two values
            unsafe {
                lloyd_status_kernel::launch::<f32>(
                    client,
                    one.cube_count,
                    one.cube_dim,
                    BufferArg::from_raw_parts(shift.clone(), k),
                    BufferArg::from_raw_parts(empty.clone(), k),
                    BufferArg::from_raw_parts(status.clone(), 2),
                    k as u32,
                );
            }
            let s = buffer::download_prefix::<f32>(client, status.clone(), 2);
            if s[1] > 0.0 {
                // An empty cluster: the host loop re-seeds it at the farthest points
                let centres = buffer::download_prefix::<f32>(client, cur, k * d);
                return lloyd(client, points, k, centres, max_iter - iter, tol_abs, way);
            }
            if s[0] as f64 <= tol_abs {
                break;
            }
        }
    }
    // Final assignment to the final centres
    if norm_identity {
        norm_identity::nearest(client, points, &cur, k, 0..n, &assignment.label, &assignment.dist);
    } else {
        original::nearest(client, points, &cur, k, &assignment.label, &assignment.dist);
    }
    let inertia = device_sum(client, &assignment.dist, n);
    (buffer::download_prefix::<f32>(client, cur, k * d), inertia, assignment)
}

#[cfg(test)]
mod tests {
    use crate::cluster::{KMeansOptions, LloydLoop, cluster_kmeans};
    use cubecl::prelude::*;

    fn resident_loop_matches_the_host_loop(client: &Client) {
        // Four separated blobs: both loops find them with the same inertia (to f32 sums)
        let (n, d, k) = (20_000usize, 3usize, 4usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                let b = (i % 4) as f32 * 50.0;
                [b + (i % 31) as f32 * 0.03, -b + (i % 29) as f32 * 0.03, (i % 23) as f32 * 0.03]
            })
            .collect();
        let host = cluster_kmeans(client, &x, n, d, k, &KMeansOptions { lloyd: LloydLoop::Host, ..Default::default() });
        let resident =
            cluster_kmeans(client, &x, n, d, k, &KMeansOptions { lloyd: LloydLoop::Resident, ..Default::default() });
        assert!(
            (resident.inertia - host.inertia).abs() <= 1e-4 * host.inertia.max(1.0),
            "{}: {} vs {}",
            client.name(),
            resident.inertia,
            host.inertia
        );
        assert_eq!(resident.labels, host.labels, "{}", client.name());
    }
    runtime_test!(test_resident_lloyd, resident_loop_matches_the_host_loop);
}
