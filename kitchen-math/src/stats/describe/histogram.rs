//! Counts in equal bins.

/// The counts of the finite `values` in `bins` equal bins from `lo` to `hi` (both ends in: `hi`
/// falls in the last bin); values outside are not counted.
pub fn bin_counts(values: &[f64], lo: f64, hi: f64, bins: usize) -> Vec<usize> {
    let bins = bins.max(1);
    let span = if hi > lo { hi - lo } else { 1.0 };
    let mut counts = vec![0; bins];
    for &v in values.iter().filter(|v| v.is_finite() && **v >= lo && **v <= hi) {
        counts[((((v - lo) / span) * bins as f64) as usize).min(bins - 1)] += 1;
    }
    counts
}

/// The minimum, the maximum and the counts in `bins` equal bins of the finite values (`None` when
/// there are none). Missing values are `None`.
pub fn histogram(values: &[Option<f64>], bins: usize) -> Option<(f64, f64, Vec<usize>)> {
    let finite: Vec<f64> = values.iter().flatten().copied().filter(|x| x.is_finite()).collect();
    let min = finite.iter().copied().reduce(f64::min)?;
    let max = finite.iter().copied().reduce(f64::max)?;
    Some((min, max, bin_counts(&finite, min, max, bins)))
}
