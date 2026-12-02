//! k-means++ seeding on the device: the weighted draw ([`weighted_draw_kernel`]) and the trial
//! potentials reduced there, so each trial reads back one index and one number instead of the
//! block sums and a block of weights. The draws are the host rule's in `f32` (the host adds in
//! `f64`), so near-ties may pick another point: a labelled choice, not the reference stream.

use crate::array::buffer;
use crate::cluster::kernels::lloyd::weighted_draw_kernel;
use crate::cluster::kernels::points::{block_sums_kernel, closest_update_kernel};
use crate::cluster::kmeans::Rng;
use crate::cluster::points::{DevicePoints, SUM_BLOCK};
use crate::compute::LaunchGeometry;
use cubecl::prelude::*;
use cubecl::server::Handle;

crate::way! {
    /// Where k-means++ draws its seeds ([`crate::cluster::KMeansOptions::seeding`],
    /// [`crate::cluster::EMeansOptions::seeding`]). `Auto` is [`Seeding::Host`] until the device
    /// draw is measured faster on cuda and wgpu with the same inertia (`bench_cluster::seeding`).
    pub enum Seeding {
        /// The host draws from the device's block sums (the reference stream).
        Host = "host",
        /// The draw and the potentials on the device (this module).
        Device = "device",
    }
}

impl Seeding {
    /// Whether to seed on the device.
    pub(crate) fn on_device(self) -> bool {
        matches!(self, Self::Device)
    }
}

/// Block sums of `values` (`n`) reduced to one value on the device: `out[0]`.
fn sum_on_device(client: &Client, values: &Handle, n: usize, blocks_out: &Handle, out: &Handle) {
    let blocks = n.div_ceil(SUM_BLOCK).max(1);
    let geom = LaunchGeometry::elementwise(client, blocks);
    // SAFETY: `values` holds `n`, `blocks_out` `blocks`, `out` one value
    unsafe {
        block_sums_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(values.clone(), n.max(1)),
            BufferArg::from_raw_parts(blocks_out.clone(), blocks),
            n as u32,
            SUM_BLOCK as u32,
            blocks as u32,
        );
        let one = LaunchGeometry::elementwise(client, 1);
        block_sums_kernel::launch::<f32>(
            client,
            one.cube_count,
            one.cube_dim,
            BufferArg::from_raw_parts(blocks_out.clone(), blocks),
            BufferArg::from_raw_parts(out.clone(), 1),
            blocks as u32,
            blocks as u32,
            1,
        );
    }
}

/// Greedy k-means++ as [`crate::cluster::kmeans`]'s, drawing on the device. `unreached` holds `n`
/// values of `f32::MAX`.
pub(crate) fn kmeans_plus_plus_device(
    client: &Client,
    points: &DevicePoints,
    k: usize,
    unreached: &Handle,
    rng: &mut Rng,
) -> Vec<f32> {
    let n = points.n;
    let trials = 2 + (k as f64).ln() as usize;
    let blocks = n.div_ceil(SUM_BLOCK).max(1);
    let (block_buf, total) = (buffer::empty::<f32>(client, blocks), buffer::empty::<f32>(client, 1));
    let index = buffer::empty::<u32>(client, 1);
    let (trial_blocks, potential) = (buffer::empty::<f32>(client, blocks), buffer::empty::<f32>(client, 1));
    let first = (rng.next_u64() as usize) % n;
    let mut centers = points.point(client, first);
    let mut closest = updated_from(client, points, unreached, first);
    for _ in 1..k {
        sum_on_device(client, &closest, n, &block_buf, &total);
        let mut best: Option<(usize, f64, Handle)> = None;
        for _ in 0..trials {
            // One uniform per draw, as the host when some weight is positive (when none is, as with
            // identical points, the host draws an index instead; here point 0)
            let (u, fallback) = (rng.uniform() as f32, 0u32);
            let geom = LaunchGeometry::elementwise(client, 1);
            // SAFETY: `closest` holds `n`, `block_buf` `blocks`, `index` one value
            unsafe {
                weighted_draw_kernel::launch::<f32>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    BufferArg::from_raw_parts(closest.clone(), n),
                    BufferArg::from_raw_parts(block_buf.clone(), blocks),
                    BufferArg::from_raw_parts(index.clone(), 1),
                    u,
                    fallback,
                    n as u32,
                    SUM_BLOCK as u32,
                    blocks as u32,
                );
            }
            let c = buffer::download_prefix::<u32>(client, index.clone(), 1)[0] as usize;
            let updated = updated_from(client, points, &closest, c);
            sum_on_device(client, &updated, n, &trial_blocks, &potential);
            let pot = buffer::download_prefix::<f32>(client, potential.clone(), 1)[0] as f64;
            if best.as_ref().is_none_or(|b| pot < b.1) {
                best = Some((c, pot, updated));
            }
        }
        let (c, _, updated) = best.expect("at least one trial");
        centers.extend(points.point(client, c));
        closest = updated;
    }
    centers
}

/// `min(closest, ‖x − x_c‖²)` into a new buffer.
fn updated_from(client: &Client, points: &DevicePoints, closest: &Handle, c: usize) -> Handle {
    let (n, d) = (points.n, points.d);
    let updated = buffer::empty::<f32>(client, n);
    let geom = LaunchGeometry::elementwise(client, n);
    // SAFETY: `points` holds `d · n`, `closest` and `updated` `n` values, `c < n`
    unsafe {
        closest_update_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(closest.clone(), n),
            BufferArg::from_raw_parts(updated.clone(), n),
            c as u32,
            n as u32,
            d as u32,
        );
    }
    updated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::kmeans::kmeans_plus_plus;

    fn device_seeds_are_as_good(client: &Client) {
        // Three far blobs: both draws put one seed in each
        let (n, d, k) = (3000usize, 2usize, 3usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                let b = (i % 3) as f32 * 100.0;
                [b + (i % 17) as f32 * 0.01, b - (i % 13) as f32 * 0.01]
            })
            .collect();
        let points = DevicePoints::upload(client, &x, n, d);
        let unreached = buffer::upload(client, &vec![f32::MAX; n]);
        let host = kmeans_plus_plus(client, &points, k, &unreached, &mut Rng(3));
        let device = kmeans_plus_plus_device(client, &points, k, &unreached, &mut Rng(3));
        let blob = |c: &[f32]| (c[0] / 100.0).round() as i32;
        let mut a: Vec<i32> = host.chunks(d).map(blob).collect();
        let mut b: Vec<i32> = device.chunks(d).map(blob).collect();
        a.sort();
        b.sort();
        assert_eq!(a, vec![0, 1, 2]);
        assert_eq!(b, a, "{}", client.name());
    }
    runtime_test!(test_device_seeding, device_seeds_are_as_good);
}
