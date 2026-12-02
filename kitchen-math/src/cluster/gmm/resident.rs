//! EM with the parameters on the device: the M-step's means, weights, covariances, precisions and
//! log-norms are computed there (`gmm_resident` kernels), so an iteration reads nothing back; the
//! host reads the two latest mean log-likelihoods every [`CHECK_EVERY`] iterations.
//!
//! Differences from the host loop: convergence is seen up to `CHECK_EVERY − 1` iterations late
//! (EM never lowers the likelihood); the Cholesky factor and inverse are `f32` (the host's are
//! `f64`); the E-step is the original one. A labelled choice: `Auto` stays on the host loop until
//! this is measured faster on cuda and wgpu with the same likelihood (`bench_cluster::gmm`).

use super::*;
use crate::cluster::kernels::gmm_resident::{gmm_means_kernel, gmm_precision_kernel};

/// Iterations between two reads of the log-likelihood.
pub const CHECK_EVERY: usize = 4;

/// Features above which the host loop runs (the matrices live in each unit's local memory).
pub const RESIDENT_MAX_D: usize = 16;

crate::way! {
    /// How GMM runs its EM iterations ([`GmmClusterer::em_loop`]). `Auto` is [`GmmLoop::Host`]
    /// until [`GmmLoop::Resident`] is measured faster on cuda and wgpu.
    pub enum GmmLoop {
        /// The host computes the M-step from sums it reads back each iteration (the reference).
        Host = "host",
        /// The parameters stay on the device (`gmm/resident.rs`), for `d ≤ 16`.
        Resident = "resident",
    }
}

impl GmmLoop {
    pub(super) fn resident(self, d: usize) -> bool {
        matches!(self, Self::Resident) && d <= RESIDENT_MAX_D
    }
}

/// The parameters at the end of the loop, on the host: `(means, covariances, weights, mean_ll)`.
pub(super) struct Fitted {
    pub means: Vec<f32>,
    pub covariances: Vec<f32>,
    pub weights: Vec<f32>,
    pub mean_ll: f64,
}

/// The loop from the host's starting parameters. `mask` holds `mask_len` values.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    client: &Client,
    bufs: &EStepBuffers,
    mask: &Handle,
    mask_len: usize,
    start: (&[f32], &[f32], &[f32]),
    kind: GmmCovarianceKind,
    masked: bool,
    max_iters: usize,
    tol: f64,
    reg: f32,
) -> Fitted {
    let EStepBuffers { n, d, k, .. } = *bufs;
    let ln_2pi_d = (d as f64) * (2.0 * std::f64::consts::PI).ln();
    let (means0, covariances0, weights0) = start;
    let (precisions0, log_norms0) = precisions_and_log_norms(kind, covariances0, weights0, d, k, reg, ln_2pi_d);
    let means = buffer::upload(client, means0);
    let weights = buffer::upload(client, weights0);
    let covariances = buffer::upload(client, covariances0);
    let precisions = buffer::upload(client, &precisions0);
    let log_norms = buffer::upload(client, &log_norms0);
    let (sums, mask_sums, resp_sums) =
        (buffer::empty::<f32>(client, k * d), buffer::empty::<f32>(client, k * d), buffer::empty::<f32>(client, k));
    let scatter = buffer::empty::<f32>(client, k * d * d);
    // The mean log-likelihood of the last two iterations, alternately; `std` is not used
    let ll = [buffer::empty::<f32>(client, 1), buffer::empty::<f32>(client, 1)];
    let ll_std = buffer::empty::<f32>(client, 1);
    let mut mean_ll = f64::NEG_INFINITY;
    let max_iters = max_iters.max(1);
    for iter in 0..max_iters {
        e_step::run_device(client, bufs, &means, &precisions, &log_norms);
        reduce::row_mean_std::<f32>(client, &bufs.log_lik, &ll[iter % 2], &ll_std, 1, n);
        if iter > 0 && (iter % CHECK_EVERY == 0 || iter + 1 == max_iters) {
            let now = buffer::download_prefix::<f32>(client, ll[iter % 2].clone(), 1)[0] as f64;
            let before = buffer::download_prefix::<f32>(client, ll[(iter + 1) % 2].clone(), 1)[0] as f64;
            mean_ll = now;
            if (now - before).abs() < tol {
                break;
            }
        }
        m_step(
            client,
            bufs,
            mask,
            mask_len,
            masked,
            kind,
            reg,
            ln_2pi_d,
            &MStep {
                sums: &sums,
                mask_sums: &mask_sums,
                resp_sums: &resp_sums,
                scatter: &scatter,
                means: &means,
                weights: &weights,
                covariances: &covariances,
                precisions: &precisions,
                log_norms: &log_norms,
            },
        );
    }
    Fitted {
        means: buffer::download_prefix::<f32>(client, means, k * d),
        covariances: buffer::download_prefix::<f32>(client, covariances, k * d * d),
        weights: buffer::download_prefix::<f32>(client, weights, k),
        mean_ll,
    }
}

/// The device buffers one M-step reads and writes.
struct MStep<'a> {
    sums: &'a Handle,
    mask_sums: &'a Handle,
    resp_sums: &'a Handle,
    scatter: &'a Handle,
    means: &'a Handle,
    weights: &'a Handle,
    covariances: &'a Handle,
    precisions: &'a Handle,
    log_norms: &'a Handle,
}

#[allow(clippy::too_many_arguments)]
fn m_step(
    client: &Client,
    bufs: &EStepBuffers,
    mask: &Handle,
    mask_len: usize,
    masked: bool,
    kind: GmmCovarianceKind,
    reg: f32,
    ln_2pi_d: f64,
    m: &MStep,
) {
    let EStepBuffers { n, d, k, .. } = *bufs;
    let per_feature = LaunchGeometry::elementwise(client, k * d);
    let per_component = LaunchGeometry::elementwise(client, k);
    let per_entry = LaunchGeometry::elementwise(client, k * d * d);
    // SAFETY: every array is passed with the length it was created with
    unsafe {
        gmm_mean_sums_kernel::launch::<f32>(
            client,
            per_feature.cube_count,
            per_feature.cube_dim,
            BufferArg::from_raw_parts(bufs.features.clone(), n * d),
            BufferArg::from_raw_parts(bufs.resp.clone(), n * k),
            BufferArg::from_raw_parts(mask.clone(), mask_len),
            BufferArg::from_raw_parts(m.sums.clone(), k * d),
            BufferArg::from_raw_parts(m.mask_sums.clone(), k * d),
            BufferArg::from_raw_parts(m.resp_sums.clone(), k),
            n as u32,
            d as u32,
            k as u32,
            u32::from(masked),
        );
        gmm_means_kernel::launch::<f32>(
            client,
            per_component.cube_count.clone(),
            per_component.cube_dim,
            BufferArg::from_raw_parts(m.sums.clone(), k * d),
            BufferArg::from_raw_parts(m.resp_sums.clone(), k),
            BufferArg::from_raw_parts(m.weights.clone(), k),
            BufferArg::from_raw_parts(m.means.clone(), k * d),
            n as u32,
            d as u32,
            k as u32,
            MIN_WEIGHT,
            MIN_COMPONENT_MASS,
        );
        gmm_scatter_kernel::launch::<f32>(
            client,
            per_entry.cube_count,
            per_entry.cube_dim,
            BufferArg::from_raw_parts(bufs.features.clone(), n * d),
            BufferArg::from_raw_parts(bufs.resp.clone(), n * k),
            BufferArg::from_raw_parts(m.means.clone(), k * d),
            BufferArg::from_raw_parts(m.scatter.clone(), k * d * d),
            n as u32,
            d as u32,
            k as u32,
            u32::from(kind == GmmCovarianceKind::Diagonal),
        );
        gmm_precision_kernel::launch::<f32>(
            client,
            per_component.cube_count,
            per_component.cube_dim,
            BufferArg::from_raw_parts(m.scatter.clone(), k * d * d),
            BufferArg::from_raw_parts(m.resp_sums.clone(), k),
            BufferArg::from_raw_parts(m.mask_sums.clone(), k * d),
            BufferArg::from_raw_parts(m.weights.clone(), k),
            BufferArg::from_raw_parts(m.covariances.clone(), k * d * d),
            BufferArg::from_raw_parts(m.precisions.clone(), k * d * d),
            BufferArg::from_raw_parts(m.log_norms.clone(), k),
            k as u32,
            reg,
            MIN_COMPONENT_MASS,
            MIN_WEIGHT_LOG,
            ln_2pi_d as f32,
            u32::from(masked),
            u32::from(kind == GmmCovarianceKind::Diagonal),
            CHOLESKY_JITTER_ATTEMPTS as u32,
            d as u32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resident_em_matches_the_host_em(client: &Client) {
        // Two separated 3-D blobs
        let (n, d) = (4000usize, 3usize);
        let x: Vec<f32> = (0..n)
            .flat_map(|i| {
                let b = if i % 2 == 0 { -5.0 } else { 5.0 };
                [b + ((i * 37 % 101) as f32 - 50.0) * 0.02, ((i * 53 % 97) as f32 - 48.0) * 0.02, b * 0.5]
            })
            .collect();
        for kind in [GmmCovarianceKind::Full, GmmCovarianceKind::Diagonal] {
            let host = GmmClusterer { em_loop: GmmLoop::Host, ..GmmClusterer::new(2, 2, kind) }
                .fit_k(client, &x, n, d, 2, None);
            let resident = GmmClusterer { em_loop: GmmLoop::Resident, ..GmmClusterer::new(2, 2, kind) }
                .fit_k(client, &x, n, d, 2, None);
            assert_eq!(resident.labels, host.labels, "{} {kind:?}", client.name());
            let rel = (resident.log_likelihood - host.log_likelihood).abs() / host.log_likelihood.abs().max(1.0);
            assert!(rel < 1e-3, "{} {kind:?}: {} vs {}", client.name(), resident.log_likelihood, host.log_likelihood);
        }
    }
    runtime_test!(test_resident_em, resident_em_matches_the_host_em);
}
