//! The statistics API on device matrices: checked shapes, results.

use crate::array::{DeviceFloat, Matrix};
use crate::context::Math;
use crate::core::reduce;
use crate::error::MathResult;

/// Mean and population standard deviation of each row of `x`: two `[rows, 1]` matrices.
pub fn row_moments<F: DeviceFloat>(math: &Math, x: &Matrix<F>) -> MathResult<(Matrix<F>, Matrix<F>)> {
    let client = math.client();
    let (mean, std) = (Matrix::empty(client, x.rows(), 1), Matrix::empty(client, x.rows(), 1));
    if !x.is_empty() {
        reduce::row_mean_std::<F>(client, x.handle(), mean.handle(), std.handle(), x.rows(), x.cols());
    }
    Ok((mean, std))
}

/// Mean and population standard deviation of each column of `x` (`[1, cols]` each), through the
/// transpose.
pub fn column_moments_of<F: DeviceFloat>(math: &Math, x: &Matrix<F>) -> MathResult<(Matrix<F>, Matrix<F>)> {
    let (mean, std) = row_moments(math, &x.transposed(math.client()))?;
    let cols = x.cols();
    Ok((Matrix::from_handle(mean.into_handle(), 1, cols)?, Matrix::from_handle(std.into_handle(), 1, cols)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::*;

    fn moments_by_row_and_column(client: &Client) {
        let math = Math::new(client.clone());
        let x = Matrix::<f32>::upload(client, &[1.0, 3.0, 5.0, 7.0], 2, 2).unwrap();
        let (mean, std) = row_moments(&math, &x).unwrap();
        assert_eq!(mean.download(client), vec![2.0, 6.0]);
        assert_eq!(std.download(client), vec![1.0, 1.0]);
        let (mean, _) = column_moments_of(&math, &x).unwrap();
        assert_eq!(mean.shape(), [1, 2]);
        assert_eq!(mean.download(client), vec![3.0, 5.0]);
    }
    runtime_test!(test_stats_api, moments_by_row_and_column);
}
