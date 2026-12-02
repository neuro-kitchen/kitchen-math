//! Statistics of plain `f64` values on the host, without a GPU: what tables and plots summarise
//! with (garnish's describe, kitchen-table's column summaries), and the references device results
//! are checked against.

/// The arithmetic mean (not a number when `values` is empty).
pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The sample variance (n − 1 in the denominator), by two passes (stable for large offsets).
pub fn variance(values: &[f64]) -> f64 {
    let m = mean(values);
    values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (values.len() as f64 - 1.0)
}

/// The `p` quantile (0–1) of values already sorted, type 7 (NumPy's default): linear between
/// order statistics. Not a number when `sorted` is empty.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let h = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// The minimum, the maximum and the counts in `bins` equal bins of the finite values (`None` when
/// there are none). Missing values are `None`.
pub fn histogram(values: &[Option<f64>], bins: usize) -> Option<(f64, f64, Vec<usize>)> {
    let finite = || values.iter().flatten().copied().filter(|x| x.is_finite());
    let min = finite().reduce(f64::min)?;
    let max = finite().reduce(f64::max)?;
    let bins = bins.max(1);
    let mut counts = vec![0; bins];
    let span = if max > min { max - min } else { 1. };
    for x in finite() {
        counts[((((x - min) / span) * bins as f64) as usize).min(bins - 1)] += 1;
    }
    Some((min, max, counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_statistics_match_numpy() {
        let x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert_eq!(mean(&x), 5.0);
        assert!((variance(&x) - 32.0 / 7.0).abs() < 1e-12);
        // numpy.quantile([2,4,4,4,5,5,7,9], [0, .25, .5, .9, 1])
        for (p, want) in [(0.0, 2.0), (0.25, 4.0), (0.5, 4.5), (0.9, 7.6), (1.0, 9.0)] {
            assert!((quantile_sorted(&x, p) - want).abs() < 1e-12, "p {p}");
        }
        assert!(quantile_sorted(&[], 0.5).is_nan());
        let (min, max, counts) = histogram(&[Some(0.0), None, Some(1.0), Some(f64::NAN), Some(0.5)], 2).unwrap();
        assert_eq!((min, max, counts), (0.0, 1.0, vec![1, 2]));
        assert!(histogram(&[None], 3).is_none());
    }
}
