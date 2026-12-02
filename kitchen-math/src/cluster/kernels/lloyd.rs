//! Kernels of the device-resident Lloyd loop ([`crate::cluster::lloyd_resident`]), the fused
//! assignment with split sums ([`crate::cluster::assign::fused`]) and the k-means++ draw on the
//! device ([`crate::cluster::seeding`]).

use crate::compute::{element_position, row_position};
use cubecl::prelude::*;

/// New centres from the split sums: `next[c] = Σ_s sums[s, c] / Σ_s counts[s, c]`, or `old[c]`
/// when the cluster is empty (then `empty[c]` is set to 1; it is never cleared here). `shift[c] =
/// ‖next[c] − old[c]‖²`. One unit per centre.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn centre_update_kernel<F: Float>(
    sums: &[F],
    counts: &[u32],
    old: &[F],
    next: &mut [F],
    shift: &mut [F],
    empty: &mut [u32],
    k: u32,
    d: u32,
    splits: u32,
) {
    let c = element_position() as u32;
    if c < k {
        let mut count = 0u32;
        let mut s = 0u32;
        while s < splits {
            count += counts[(s * k + c) as usize];
            s += 1u32;
        }
        let mut moved = F::new(0.0f32);
        let mut f = 0u32;
        while f < d {
            let before = old[(c * d + f) as usize];
            let mut after = before;
            if count > 0u32 {
                let mut total = F::new(0.0f32);
                let mut s = 0u32;
                while s < splits {
                    total += sums[((s * k + c) * d + f) as usize];
                    s += 1u32;
                }
                after = total / F::cast_from(count);
            }
            next[(c * d + f) as usize] = after;
            let delta = after - before;
            moved += delta * delta;
            f += 1u32;
        }
        shift[c as usize] = moved;
        if count == 0u32 {
            empty[c as usize] = 1u32;
        }
    }
}

/// `status[0] = Σ shift`, `status[1] =` the number of centres flagged empty. One unit.
#[cube(launch)]
pub fn lloyd_status_kernel<F: Float>(shift: &[F], empty: &[u32], status: &mut [F], k: u32) {
    if element_position() == 0 {
        let mut total = F::new(0.0f32);
        let mut flagged = 0u32;
        let mut c = 0u32;
        while c < k {
            total += shift[c as usize];
            flagged += empty[c as usize];
            c += 1u32;
        }
        status[0] = total;
        status[1] = F::cast_from(flagged);
    }
}

/// Nearest centre of each point of split `row_position()` (`label`, `dist`, as
/// `nearest_centre_kernel`), then that split's sums and counts from the labels kept in shared
/// memory (as `cluster_sums_kernel`): one launch instead of two. `split_len ≤ SPLIT_MAX`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn assign_sums_kernel<F: Float>(
    x: &[F],
    centres: &[F],
    label: &mut [u32],
    dist: &mut [F],
    sums: &mut [F],
    counts: &mut [u32],
    n: u32,
    d: u32,
    k: u32,
    split_len: u32,
    splits: u32,
    #[comptime] split_max: u32,
) {
    let s = row_position();
    let mut own = Shared::<[u32]>::new_slice(comptime!(split_max as usize));
    let start = s * split_len;
    let end = u32::min(start + split_len, n);
    if s < splits {
        // Assignment: units stride over the split's points
        let mut i = start + UNIT_POS_X;
        while i < end {
            let mut best = F::max_value();
            let mut best_c = 0u32;
            let mut c = 0u32;
            while c < k {
                let mut acc = F::new(0.0f32);
                let mut f = 0u32;
                while f < d {
                    let diff = x[(f * n + i) as usize] - centres[(c * d + f) as usize];
                    acc += diff * diff;
                    f += 1u32;
                }
                if acc < best {
                    best = acc;
                    best_c = c;
                }
                c += 1u32;
            }
            label[i as usize] = best_c;
            dist[i as usize] = best;
            own[(i - start) as usize] = best_c;
            i += CUBE_DIM_X;
        }
    }
    sync_cube();
    if s < splits {
        // Sums: units stride over (centre, feature) entries; the f = 0 entry also counts
        let mut e = UNIT_POS_X;
        while e < k * d {
            let c = e / d;
            let f = e - c * d;
            let mut acc = F::new(0.0f32);
            let mut count = 0u32;
            let mut i = start;
            while i < end {
                if own[(i - start) as usize] == c {
                    acc += x[(f * n + i) as usize];
                    count += 1u32;
                }
                i += 1u32;
            }
            sums[((s * k + c) * d + f) as usize] = acc;
            if f == 0u32 {
                counts[(s * k + c) as usize] = count;
            }
            e += CUBE_DIM_X;
        }
    }
}

/// The k-means++ draw on the device (the host's `draw` rule): with `total = Σ block_sums`, the
/// first index where the running sum of `weights` passes `u · total`, block sums first, then one
/// block; on round-off the last positive weight; when nothing is positive, `fallback`. Writes
/// `out[0]`. One unit (a few thousand additions, cheaper than a read back).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn weighted_draw_kernel<F: Float + CubeElement + LaunchArg>(
    weights: &[F],
    block_sums: &[F],
    out: &mut [u32],
    u: F,
    fallback: u32,
    n: u32,
    block: u32,
    blocks: u32,
) {
    if element_position() == 0 {
        let mut total = F::new(0.0f32);
        let mut b = 0u32;
        while b < blocks {
            total += block_sums[b as usize];
            b += 1u32;
        }
        let mut found = fallback;
        if total > F::new(0.0f32) {
            let mut r = u * total;
            let mut done = false;
            let mut last_block = 0u32;
            let mut b = 0u32;
            while b < blocks && !done {
                let s = block_sums[b as usize];
                if s > F::new(0.0f32) {
                    last_block = b;
                }
                if r - s >= F::new(0.0f32) {
                    r -= s;
                } else {
                    let end = u32::min((b + 1u32) * block, n);
                    let mut i = b * block;
                    while i < end && !done {
                        r -= weights[i as usize];
                        if r < F::new(0.0f32) {
                            found = i;
                            done = true;
                        }
                        i += 1u32;
                    }
                }
                b += 1u32;
            }
            if !done {
                // Round-off: the last positive weight of the last positive block
                let end = u32::min((last_block + 1u32) * block, n);
                let mut i = last_block * block;
                found = i;
                while i < end {
                    if weights[i as usize] > F::new(0.0f32) {
                        found = i;
                    }
                    i += 1u32;
                }
            }
        }
        out[0] = found;
    }
}

/// Mini-batch k-means' centre step (sklearn `MiniBatchKMeans`): with the batch's split sums and
/// counts, `total[c] += count`, and `centre[c] += (sum − count · centre[c]) / total[c]` (a running
/// mean over every point the centre has taken). One unit per centre.
#[cube(launch)]
pub fn minibatch_update_kernel<F: Float>(
    sums: &[F],
    counts: &[u32],
    centres: &mut [F],
    totals: &mut [F],
    k: u32,
    d: u32,
    splits: u32,
) {
    let c = element_position() as u32;
    if c < k {
        let mut count = 0u32;
        let mut s = 0u32;
        while s < splits {
            count += counts[(s * k + c) as usize];
            s += 1u32;
        }
        if count > 0u32 {
            let total = totals[c as usize] + F::cast_from(count);
            totals[c as usize] = total;
            let mut f = 0u32;
            while f < d {
                let mut sum = F::new(0.0f32);
                let mut s = 0u32;
                while s < splits {
                    sum += sums[((s * k + c) * d + f) as usize];
                    s += 1u32;
                }
                let at = (c * d + f) as usize;
                centres[at] += (sum - F::cast_from(count) * centres[at]) / total;
                f += 1u32;
            }
        }
    }
}
