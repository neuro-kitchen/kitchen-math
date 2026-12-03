//! Host versions of the clustering operations: the references device results are checked against,
//! and the path [`Place::Host`] takes for problems too small for the device to pay. Density peaks
//! and KDE merging run on the host only.

pub use crate::cluster::density_peaks::cluster_density_peaks;
pub use crate::cluster::kde_merge::cluster_kde_merge;
use crate::cluster::kmeans::{KMeansOptions, KMeansResult, Rng};

crate::way! {
    /// Where k-means runs ([`KMeansOptions::place`]). `Auto` is the device, and the host below
    /// [`HOST_BELOW`] values (`n · k · d`) once that size is measured (`bench_cluster::small`); until
    /// then [`HOST_BELOW`] is 0.
    pub enum Place {
        /// On the device.
        Device = "device",
        /// On the host ([`kmeans_host`]).
        Host = "host",
    }
}

/// `n · k · d` below which `Auto` runs k-means on the host (0: not measured yet).
pub const HOST_BELOW: usize = 0;

impl Place {
    /// Whether to run on the host for this size.
    // The threshold is 0 until measured, so the comparison is always false for now
    #[allow(clippy::absurd_extreme_comparisons)]
    pub(crate) fn host(self, n: usize, k: usize, d: usize) -> bool {
        match self {
            Self::Auto => n * k * d < HOST_BELOW && crate::way::auto_allowed(),
            Self::Device => false,
            Self::Host => true,
        }
    }
}

fn sq_dist(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum()
}

/// Index drawn with probability proportional to `weights` (the last positive one on round-off).
pub fn draw_host(weights: &[f64], rng: &mut Rng) -> usize {
    let total: f64 = weights.iter().sum();
    if !(total > 0.0) {
        return (rng.next_u64() as usize) % weights.len();
    }
    let mut r = rng.uniform() * total;
    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r < 0.0 {
            return i;
        }
    }
    weights.iter().rposition(|&w| w > 0.0).unwrap_or(0)
}

/// Greedy k-means++ (sklearn): each new centre is the best of `2 + ln k` candidates drawn by
/// squared distance.
pub fn kmeans_plus_plus_host(x: &[f32], n: usize, d: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let trials = 2 + (k as f64).ln() as usize;
    let mut centers = Vec::with_capacity(k * d);
    let first = (rng.next_u64() as usize) % n;
    centers.extend_from_slice(&x[first * d..(first + 1) * d]);
    let mut closest: Vec<f64> = (0..n).map(|i| sq_dist(&x[i * d..(i + 1) * d], &centers[..d])).collect();
    for _ in 1..k {
        let mut best: Option<(usize, f64, Vec<f64>)> = None;
        for _ in 0..trials {
            let c = draw_host(&closest, rng);
            let cand = &x[c * d..(c + 1) * d];
            let updated: Vec<f64> = (0..n).map(|i| closest[i].min(sq_dist(&x[i * d..(i + 1) * d], cand))).collect();
            let pot: f64 = updated.iter().sum();
            if best.as_ref().is_none_or(|b| pot < b.1) {
                best = Some((c, pot, updated));
            }
        }
        let (c, _, updated) = best.expect("at least one trial");
        centers.extend_from_slice(&x[c * d..(c + 1) * d]);
        closest = updated;
    }
    centers
}

/// One Lloyd run from `centers`; returns the final centres, labels, inertia.
pub fn lloyd_host(
    x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    mut centers: Vec<f32>,
    max_iter: usize,
    tol_abs: f64,
) -> KMeansResult {
    let mut labels = vec![0usize; n];
    let mut dist = vec![0.0f64; n];
    for _ in 0..max_iter.max(1) {
        for i in 0..n {
            let xi = &x[i * d..(i + 1) * d];
            let (best, bd) = (0..k)
                .map(|c| (c, sq_dist(xi, &centers[c * d..(c + 1) * d])))
                .fold((0, f64::INFINITY), |b, c| if c.1 < b.1 { c } else { b });
            labels[i] = best;
            dist[i] = bd;
        }
        let mut sums = vec![0.0f64; k * d];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            counts[labels[i]] += 1;
            for f in 0..d {
                sums[labels[i] * d + f] += x[i * d + f] as f64;
            }
        }
        let mut new_centers = centers.clone();
        // Empty clusters move to the points farthest from their centre
        let mut far: Vec<usize> = (0..n).collect();
        far.sort_by(|&a, &b| dist[b].total_cmp(&dist[a]));
        let mut far_iter = far.into_iter();
        for c in 0..k {
            if counts[c] > 0 {
                for f in 0..d {
                    new_centers[c * d + f] = (sums[c * d + f] / counts[c] as f64) as f32;
                }
            } else if let Some(p) = far_iter.next() {
                new_centers[c * d..(c + 1) * d].copy_from_slice(&x[p * d..(p + 1) * d]);
            }
        }
        let shift: f64 = (0..k).map(|c| sq_dist(&centers[c * d..(c + 1) * d], &new_centers[c * d..(c + 1) * d])).sum();
        centers = new_centers;
        if shift <= tol_abs {
            break;
        }
    }
    // Final assignment to the final centres
    let mut inertia = 0.0;
    for i in 0..n {
        let xi = &x[i * d..(i + 1) * d];
        let (best, bd) = (0..k)
            .map(|c| (c, sq_dist(xi, &centers[c * d..(c + 1) * d])))
            .fold((0, f64::INFINITY), |b, c| if c.1 < b.1 { c } else { b });
        labels[i] = best;
        inertia += bd;
    }
    KMeansResult { centers, labels, inertia }
}

/// k-means of `x` (`[n, d]`) into `k` clusters (`k ≤ n`). See the module docs.
pub fn kmeans_host(x: &[f32], n: usize, d: usize, k: usize, options: &KMeansOptions) -> KMeansResult {
    assert_eq!(x.len(), n * d, "kmeans: data size mismatch");
    assert!(k >= 1 && k <= n, "kmeans: need 1 ≤ k ≤ n");
    // sklearn: tol scaled by the mean variance of the features
    let mean_var = {
        let mut v = 0.0f64;
        for f in 0..d {
            let mean = (0..n).map(|i| x[i * d + f] as f64).sum::<f64>() / n as f64;
            v += (0..n).map(|i| (x[i * d + f] as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        }
        v / d.max(1) as f64
    };
    let tol_abs = options.tol * mean_var;
    let mut rng = Rng(options.seed);
    (0..options.n_init.max(1))
        .map(|_| {
            let init = kmeans_plus_plus_host(x, n, d, k, &mut rng);
            lloyd_host(x, n, d, k, init, options.max_iter, tol_abs)
        })
        .min_by(|a, b| a.inertia.total_cmp(&b.inertia))
        .expect("n_init ≥ 1")
}
