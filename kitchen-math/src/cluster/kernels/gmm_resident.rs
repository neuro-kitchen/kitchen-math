//! Kernels of the device-resident GMM M-step ([`crate::cluster::gmm`]'s `resident.rs`): weights
//! and means from the E-step sums, and each component's covariance, precision and log-norm with
//! the host's rules (ridge, masked shrinkage, Cholesky with growing jitter, diagonal fallback).

use crate::compute::element_position;
use cubecl::prelude::*;

/// `weights[c] = clamp(Σᵢ rᵢc / n, min_weight, 1)`, `means[c, f] = sums[c, f] / max(Σᵢ rᵢc,
/// min_mass)`. One unit per component.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn gmm_means_kernel<F: Float + CubeElement + LaunchArg>(
    sums: &[F],
    resp_sum: &[F],
    weights: &mut [F],
    means: &mut [F],
    n: u32,
    d: u32,
    k: u32,
    min_weight: F,
    min_mass: F,
) {
    let c = element_position() as u32;
    if c < k {
        let nk = resp_sum[c as usize];
        weights[c as usize] = F::clamp(nk / F::cast_from(n), min_weight, F::new(1.0f32));
        let safe = F::max(nk, min_mass);
        let mut f = 0u32;
        while f < d {
            means[(c * d + f) as usize] = sums[(c * d + f) as usize] / safe;
            f += 1u32;
        }
    }
}

/// From the scatter (`[k, d, d]`, about the new means) of component `c`: the covariance
/// `scatter / max(nk, min_mass)` with the ridge `reg` on its diagonal (masked: the unobserved share
/// of each feature shrunk toward unit variance), written to `cov`; its precision by Cholesky
/// (`jitter` 0, then `reg`, `10 reg`, … for `attempts` tries; else the diagonal alone, each
/// variance at least `reg`) and `log_norm = ln max(w, min_weight_log) − ½ (ln_2pi_d + ln |Σ|)`.
/// `diagonal`: the inverse of the diagonal. One unit per component; `d` is comptime (the
/// matrices live in the unit's local memory).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn gmm_precision_kernel<F: Float + CubeElement + LaunchArg>(
    scatter: &[F],
    resp_sum: &[F],
    mask_sum: &[F],
    weights: &[F],
    cov: &mut [F],
    precisions: &mut [F],
    log_norms: &mut [F],
    k: u32,
    reg: F,
    min_mass: F,
    min_weight_log: F,
    ln_2pi_d: F,
    masked: u32,
    diagonal: u32,
    attempts: u32,
    #[comptime] d: u32,
) {
    let c = element_position() as u32;
    if c < k {
        let base = c * d * d;
        let nk = F::max(resp_sum[c as usize], min_mass);
        let mut a = Array::<F>::new(comptime!((d * d) as usize));
        let mut l = Array::<F>::new(comptime!((d * d) as usize));
        for e in 0..d * d {
            a[e as usize] = scatter[(base + e) as usize] / nk;
        }
        for f in 0..d {
            let at = (f * d + f) as usize;
            if masked != 0u32 {
                let obs = F::clamp(mask_sum[(c * d + f) as usize] / nk, F::new(0.0f32), F::new(1.0f32));
                a[at] = obs * a[at] + (F::new(1.0f32) - obs) + reg;
            } else {
                a[at] += reg;
            }
        }
        for e in 0..d * d {
            cov[(base + e) as usize] = a[e as usize];
            precisions[(base + e) as usize] = F::new(0.0f32);
        }
        let mut log_det = F::new(0.0f32);
        let mut ok = false;
        if diagonal == 0u32 {
            let mut jitter = F::new(0.0f32);
            let mut step = reg;
            let mut attempt = 0u32;
            while attempt <= attempts && !ok {
                // L Lᵀ = a + jitter I, in place in `l`
                let mut good = true;
                for j in 0..d {
                    let mut s = a[(j * d + j) as usize] + jitter;
                    for p in 0..j {
                        let v = l[(j * d + p) as usize];
                        s -= v * v;
                    }
                    if !(s > F::new(0.0f32)) {
                        good = false;
                        s = F::new(1.0f32);
                    }
                    let ljj = F::sqrt(s);
                    l[(j * d + j) as usize] = ljj;
                    for i in j + 1..d {
                        let mut t = a[(i * d + j) as usize];
                        for p in 0..j {
                            t -= l[(i * d + p) as usize] * l[(j * d + p) as usize];
                        }
                        l[(i * d + j) as usize] = t / ljj;
                    }
                }
                if good {
                    ok = true;
                } else {
                    jitter = step;
                    step *= F::new(10.0f32);
                    attempt += 1u32;
                }
            }
            if ok {
                // L⁻¹ (lower) into `a`, column by column; P = L⁻ᵀ L⁻¹
                for j in 0..d {
                    log_det += F::new(2.0f32) * F::ln(l[(j * d + j) as usize]);
                    for i in 0..d {
                        let mut t = F::new(0.0f32);
                        if i == j {
                            t = F::new(1.0f32);
                        }
                        for p in j..i {
                            t -= l[(i * d + p) as usize] * a[(p * d + j) as usize];
                        }
                        let mut v = F::new(0.0f32);
                        if i >= j {
                            v = t / l[(i * d + i) as usize];
                        }
                        a[(i * d + j) as usize] = v;
                    }
                }
                for r in 0..d {
                    for col in 0..d {
                        let mut s = F::new(0.0f32);
                        let from = u32::max(r, col);
                        for p in from..d {
                            s += a[(p * d + r) as usize] * a[(p * d + col) as usize];
                        }
                        precisions[(base + r * d + col) as usize] = s;
                    }
                }
            }
        }
        if !ok {
            log_det = F::new(0.0f32);
            for f in 0..d {
                let v = F::max(cov[(base + f * d + f) as usize], reg);
                precisions[(base + f * d + f) as usize] = F::new(1.0f32) / v;
                log_det += F::ln(v);
            }
        }
        log_norms[c as usize] =
            F::ln(F::max(weights[c as usize], min_weight_log)) - F::new(0.5f32) * (ln_2pi_d + log_det);
    }
}
