//! The empirical cumulative distribution: the proportion of values at or below each value.

/// The ECDF of ascending `sorted` as a step line: `(x, F(x))` corners, from 0 before the first
/// value to 1 after the last; ties make one step.
pub fn steps(sorted: &[f64]) -> Vec<(f64, f64)> {
    let n = sorted.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2 * n + 1);
    out.push((sorted[0], 0.0));
    let mut i = 0;
    while i < n {
        let v = sorted[i];
        let j = sorted.partition_point(|&x| x <= v);
        let (before, after) = (i as f64 / n as f64, j as f64 / n as f64);
        if out.last().is_some_and(|p| p.0 != v) {
            out.push((v, before));
        }
        out.push((v, after));
        i = j;
    }
    out
}

/// F(x): the proportion of ascending `sorted` at or below `x`.
pub fn at(sorted: &[f64], x: f64) -> f64 {
    if sorted.is_empty() { f64::NAN } else { sorted.partition_point(|&v| v <= x) as f64 / sorted.len() as f64 }
}
