//! Kernel bandwidths. Silverman's is R's `bw.nrd0` (what `density()` and ggplot use); Scott's
//! is SciPy's `gaussian_kde` default (`sd · n^(−1/5)`).

use super::{mean_sd, quantile_sorted};

/// Silverman's rule of thumb (1986, eq. 3.31): `0.9 · min(sd, IQR / 1.34) · n^(−1/5)` of
/// ascending `sorted`, with R's fallbacks when the values do not spread.
pub fn silverman(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n < 2 {
        return 1.0;
    }
    let (_, sd) = mean_sd(sorted);
    let iqr = quantile_sorted(sorted, 0.75) - quantile_sorted(sorted, 0.25);
    let spread = match (sd > 0.0, iqr > 0.0) {
        (true, true) => sd.min(iqr / 1.34),
        (true, false) => sd,
        (false, true) => iqr / 1.34,
        (false, false) if sorted[0] != 0.0 => sorted[0].abs(),
        (false, false) => 1.0,
    };
    0.9 * spread * (n as f64).powf(-0.2)
}

/// Scott's rule: `sd · n^(−1/5)` (a small width when the values do not spread).
pub fn scott(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n < 2 {
        return 1.0;
    }
    let (_, sd) = mean_sd(sorted);
    if sd > 0.0 { sd * (n as f64).powf(-0.2) } else { 1.0 }
}
