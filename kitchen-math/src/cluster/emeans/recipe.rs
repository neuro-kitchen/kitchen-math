//! The batch size, step and epoch plan of a run (the throughput, quality and step laws).

use super::*;

/// `value` rounded to the nearest power of two (at least 1).
pub(super) fn round_power_of_two(value: f64) -> usize {
    if value <= 1.0 {
        return 1;
    }
    let low = 2f64.powi(value.log2().floor() as i32);
    let high = 2.0 * low;
    (if value / low < high / value { low } else { high }) as usize
}

/// Rows of each epoch: whole passes, a fractional prefix (rounded half to even), then a whole
/// last pass whose assignments close the run (only the prefix when below one pass).
pub(super) fn epoch_rows(n: usize, epochs: f64) -> Vec<usize> {
    let whole = epochs.floor() as usize;
    let remainder = ((epochs - whole as f64) * n as f64).round_ties_even() as usize;
    if whole == 0 {
        return vec![remainder.max(1).min(n)];
    }
    let mut rows = vec![n; whole - 1];
    if remainder > 0 {
        rows.push(remainder);
    }
    rows.push(n);
    rows
}

/// The recipe of a run on `n` points of `d` features into `k` clusters.
pub fn emeans_recipe(n: usize, d: usize, k: usize, options: &EMeansOptions) -> EMeansRecipe {
    let t = options.epochs.max(f64::MIN_POSITIVE);
    let law = match options.batch_law {
        BatchLaw::Auto if d <= QUALITY_MAX_D => BatchLaw::Quality,
        BatchLaw::Auto => BatchLaw::Throughput,
        other => other,
    };
    let batch_size = match options.batch_size {
        Some(b) => b.clamp(1, n),
        None => {
            let (c, bk, bn, bt) = if law == BatchLaw::Throughput { THROUGHPUT_LAW } else { QUALITY_LAW };
            let raw = c * (k as f64).powf(bk) * (n as f64).powf(bn) * t.powf(bt);
            let b = round_power_of_two(raw);
            // The two fitted recipes cap differently
            let b = if law == BatchLaw::Throughput { b.min(round_power_of_two(n as f64 / 2.0)) } else { b.min(n / 2) };
            b.clamp(1, n)
        }
    };
    let alpha0 = options.alpha0.unwrap_or_else(|| {
        let (c, ak, ab, an, at) = STEP_LAW;
        (c * (k as f64).powf(ak) * (batch_size as f64).powf(ab) * (n as f64).powf(an) * t.powf(at)).clamp(1e-4, 1.0)
    });
    let total_batches = epoch_rows(n, options.epochs).iter().map(|r| r.div_ceil(batch_size)).sum();
    EMeansRecipe { batch_size, alpha0, total_batches }
}

/// The step of batch `t` of `total`: the cosine from `α₀` down to `0.1 α₀`.
pub(super) fn scheduled_alpha(alpha0: f64, t: usize, total: usize) -> f64 {
    let fraction = t.min(total) as f64 / total.max(1) as f64;
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * fraction).cos());
    alpha0 * (ALPHA_FLOOR + (1.0 - ALPHA_FLOOR) * cosine)
}
