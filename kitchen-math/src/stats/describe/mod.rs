//! Descriptive statistics of plain `f64` values, without a GPU: moments, quantiles and box
//! numbers, histograms, the empirical distribution, kernel densities and their bandwidths. What
//! tables and plots summarise with (garnish's describe and figures, kitchen-plot's charts), and
//! the references device results are checked against. Tested against R and NumPy / SciPy.

pub mod bandwidth;
pub mod density;
pub mod ecdf;
pub mod histogram;
pub mod quantiles;

#[cfg(test)]
mod tests;

pub use histogram::{bin_counts, histogram};
pub use quantiles::{BoxStats, box_stats, quantile_sorted};

/// The arithmetic mean (not a number when `values` is empty).
pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The sample variance (n − 1 in the denominator), by two passes (stable for large offsets).
pub fn variance(values: &[f64]) -> f64 {
    let m = mean(values);
    values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (values.len() as f64 - 1.0)
}

/// Mean and sample standard deviation (both NaN when empty; the deviation NaN for one value).
pub fn mean_sd(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    (mean(values), variance(values).sqrt())
}

/// The finite values of `values`, ascending (what the quantile, density and ECDF functions take).
pub fn sorted_finite(values: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    v
}
