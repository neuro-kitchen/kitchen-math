//! Statistics of data larger than the device's memory budget, in row batches: per-column moments
//! (each batch reduced on the device, the batches merged on the host by Chan's rule, in `f64`) and
//! histograms over fixed edges (counts added). The same results as one pass over all rows, to
//! rounding.

use crate::array::Matrix;
use crate::context::Math;
use crate::core::{buffer, reduce};
use crate::error::{MathError, MathResult};
use crate::stats::RunningMoments;

/// Rows per batch of `cols` `f32` columns that fit [`Math::batch_rows`].
pub fn batch_rows(math: &Math, cols: usize) -> usize {
    math.batch_rows(cols.max(1) * size_of::<f32>() * 3)
}

/// Per-column count, mean and `M₂` of row-major batches of `cols` columns (each batch a whole
/// number of rows).
pub fn column_moments<I>(math: &Math, batches: I, cols: usize) -> MathResult<RunningMoments>
where
    I: IntoIterator,
    I::Item: AsRef<[f32]>,
{
    let client = math.client();
    let mut moments = RunningMoments::new(cols);
    for batch in batches {
        let batch = batch.as_ref();
        if cols == 0 || batch.len() % cols != 0 {
            return Err(MathError::ShapeMismatch {
                expected: vec![batch.len() / cols.max(1), cols],
                actual: vec![batch.len()],
            });
        }
        let rows = batch.len() / cols;
        if rows == 0 {
            continue;
        }
        // Columns become rows of the transpose; the row reduction gives each one's mean and
        // population standard deviation
        let columns = Matrix::<f32>::upload(client, batch, rows, cols)?.transposed(client);
        let (mean, std) = (buffer::empty::<f32>(client, cols), buffer::empty::<f32>(client, cols));
        reduce::row_mean_std::<f32>(client, columns.handle(), &mean, &std, cols, rows);
        let mean: Vec<f64> = buffer::download_prefix::<f32>(client, mean, cols).into_iter().map(f64::from).collect();
        let m2: Vec<f64> = buffer::download_prefix::<f32>(client, std, cols)
            .into_iter()
            .map(|s| (s as f64).powi(2) * rows as f64)
            .collect();
        moments.merge(rows as u64, &mean, &m2);
    }
    Ok(moments)
}

/// Counts of batches of values in `bins` equal bins over `[lo, hi]` (values outside are left
/// out, as [`crate::stats::histogram`]).
pub fn histogram_batches<I>(batches: I, lo: f64, hi: f64, bins: usize) -> Vec<u64>
where
    I: IntoIterator,
    I::Item: AsRef<[f32]>,
{
    let mut counts = vec![0u64; bins];
    for batch in batches {
        let part = crate::stats::histogram(batch.as_ref().iter().map(|&v| v as f64), lo, hi, bins);
        for (c, p) in counts.iter_mut().zip(part) {
            *c += p;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::*;

    fn batches_give_the_whole(client: &Client) {
        let math = Math::new(client.clone());
        let (rows, cols) = (1000usize, 3usize);
        let x: Vec<f32> =
            (0..rows * cols).map(|i| ((i * 7919 % 1009) as f32) / 10.0 + (i % cols) as f32 * 100.0).collect();
        let whole = column_moments(&math, [x.as_slice()], cols).unwrap();
        let parts = column_moments(&math, x.chunks(cols * 137), cols).unwrap();
        assert_eq!(parts.count(), rows as u64);
        for c in 0..cols {
            assert!((parts.mean()[c] - whole.mean()[c]).abs() < 1e-3, "{}", client.name());
            let (a, b) = (parts.variance(0)[c], whole.variance(0)[c]);
            assert!((a - b).abs() <= 1e-4 * b, "{}: {a} vs {b}", client.name());
        }
        assert!(column_moments(&math, [&x[..4]], cols).is_err());
        let h = histogram_batches(x.chunks(100), 0.0, 400.0, 8);
        assert_eq!(h, crate::stats::histogram(x.iter().map(|&v| v as f64), 0.0, 400.0, 8));
    }
    runtime_test!(test_batched_statistics, batches_give_the_whole);
}
