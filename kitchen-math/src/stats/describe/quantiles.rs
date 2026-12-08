//! Quantiles and the five numbers a box plot draws.

/// The `p` quantile (0–1) of ascending values, type 7 (R's and NumPy's default): linear
/// between the two nearest ranks; NaN when empty.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * p.clamp(0.0, 1.0);
    let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// A box plot's numbers: quartiles, Tukey's whiskers (the furthest values within 1.5 IQR of
/// the box) and the values past them.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxStats {
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub low: f64,
    pub high: f64,
    pub outliers: Vec<f64>,
}

/// The box of ascending `sorted` (`None` when empty).
pub fn box_stats(sorted: &[f64]) -> Option<BoxStats> {
    if sorted.is_empty() {
        return None;
    }
    let (q1, median, q3) = (quantile_sorted(sorted, 0.25), quantile_sorted(sorted, 0.5), quantile_sorted(sorted, 0.75));
    let reach = 1.5 * (q3 - q1);
    let (lo_fence, hi_fence) = (q1 - reach, q3 + reach);
    let low = sorted.iter().copied().find(|&v| v >= lo_fence).unwrap_or(q1);
    let high = sorted.iter().rev().copied().find(|&v| v <= hi_fence).unwrap_or(q3);
    let outliers = sorted.iter().copied().filter(|&v| v < low || v > high).collect();
    Some(BoxStats { q1, median, q3, low, high, outliers })
}
