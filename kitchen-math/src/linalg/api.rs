//! The linear-algebra API: a [`Math`] context, typed [`Matrix`] inputs with their shapes checked,
//! results instead of panics. The older handle-and-size functions stay for one version.

use crate::array::{DeviceFloat, Matrix};
use crate::context::Math;
use crate::error::{MathError, MathResult};

use super::host::EigenPlace;
use super::{EigenOptions, FastIcaModel, IcaContrast, PcaModel, PpcaModel, SymmetricEigen};

/// `a · b` into a new matrix.
pub fn product<F: DeviceFloat>(math: &Math, a: &Matrix<F>, b: &Matrix<F>) -> MathResult<Matrix<F>> {
    let out = Matrix::empty(math.client(), a.rows(), b.cols());
    product_into(math, a, b, &out)?;
    Ok(out)
}

/// `a · b` into `out` (`[a.rows, b.cols]`).
pub fn product_into<F: DeviceFloat>(math: &Math, a: &Matrix<F>, b: &Matrix<F>, out: &Matrix<F>) -> MathResult<()> {
    if a.cols() != b.rows() {
        return Err(MathError::ShapeMismatch { expected: vec![a.cols(), b.cols()], actual: b.shape().to_vec() });
    }
    out.expect_shape(a.rows(), b.cols())?;
    super::matmul::<F>(math.client(), &a.view(), &b.view(), out.handle(), out.len());
    Ok(())
}

/// Covariance `[rows, rows]` of the rows of `x` (`[rows, samples]`, each row a variable) and the
/// row means (`[rows, 1]`).
pub fn covariance_of<F: DeviceFloat>(math: &Math, x: &Matrix<F>) -> MathResult<(Matrix<F>, Matrix<F>)> {
    if x.cols() < 2 {
        return Err(MathError::InvalidConfig(format!("covariance needs 2 or more samples, got {}", x.cols())));
    }
    let client = math.client();
    let (cov, mean) = (Matrix::empty(client, x.rows(), x.rows()), Matrix::empty(client, x.rows(), 1));
    super::covariance::<F>(client, x.handle(), cov.handle(), mean.handle(), x.rows(), x.cols());
    Ok((cov, mean))
}

/// Eigenvalues and eigenvectors of the symmetric matrix `a`, where `place` resolves to.
pub fn eigen<F: DeviceFloat>(
    math: &Math,
    a: &Matrix<F>,
    options: EigenOptions,
    place: EigenPlace,
) -> MathResult<SymmetricEigen> {
    if a.rows() != a.cols() {
        return Err(MathError::ShapeMismatch { expected: vec![a.rows(), a.rows()], actual: a.shape().to_vec() });
    }
    if place.host(a.rows()) {
        let values: Vec<f64> = a.download(math.client()).into_iter().map(crate::array::to_f64).collect();
        return Ok(super::host::symmetric_eigen_cpu(&values, a.rows()));
    }
    Ok(super::symmetric_eigen::<F>(math.client(), a.handle(), a.rows(), options))
}

fn check_data(len: usize, channels: usize, samples: usize, components: usize) -> MathResult<()> {
    if len != channels * samples {
        return Err(MathError::ShapeMismatch { expected: vec![channels, samples], actual: vec![len] });
    }
    if components == 0 || components > channels {
        return Err(MathError::InvalidConfig(format!("{components} components of {channels} channels")));
    }
    Ok(())
}

/// PCA of host data `[channels, samples]` keeping `components`.
pub fn pca<F: DeviceFloat>(
    math: &Math,
    data: &[f32],
    channels: usize,
    samples: usize,
    components: usize,
) -> MathResult<PcaModel> {
    check_data(data.len(), channels, samples, components)?;
    Ok(PcaModel::fit::<F>(math.client(), data, channels, samples, components))
}

/// Probabilistic PCA of host data `[channels, samples]` keeping `components`.
pub fn ppca<F: DeviceFloat>(
    math: &Math,
    data: &[f32],
    channels: usize,
    samples: usize,
    components: usize,
) -> MathResult<PpcaModel> {
    check_data(data.len(), channels, samples, components)?;
    Ok(PpcaModel::fit::<F>(math.client(), data, channels, samples, components))
}

/// FastICA of host data `[channels, samples]`.
#[allow(clippy::too_many_arguments)]
pub fn ica<F: DeviceFloat>(
    math: &Math,
    data: &[f32],
    channels: usize,
    samples: usize,
    components: usize,
    contrast: IcaContrast,
    max_iters: usize,
    tol: f32,
) -> MathResult<FastIcaModel> {
    check_data(data.len(), channels, samples, components)?;
    Ok(FastIcaModel::fit::<F>(math.client(), data, channels, samples, components, contrast, max_iters, tol))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::*;

    fn shapes_are_checked(client: &Client) {
        let math = Math::new(client.clone());
        let a = Matrix::<f32>::upload(client, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        let b = Matrix::<f32>::upload(client, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
        assert_eq!(product(&math, &a, &b).unwrap().download(client), vec![4.0, 5.0, 10.0, 11.0]);
        assert!(product(&math, &a, &a).is_err());
        assert!(eigen(&math, &a, EigenOptions::default(), EigenPlace::Auto).is_err());
        let (cov, mean) = covariance_of(&math, &a).unwrap();
        assert_eq!(mean.download(client), vec![2.0, 5.0]);
        let c = cov.download(client);
        // Rows 1 2 3 and 4 5 6 vary together: every entry is the one variance
        assert!(c[0] > 0.5 && c.iter().all(|v| (v - c[0]).abs() < 1e-5), "{c:?}");
        assert!(pca::<f32>(&math, &[0.0; 5], 2, 3, 1).is_err());
        assert!(pca::<f32>(&math, &[0.0; 6], 2, 3, 3).is_err());
    }
    runtime_test!(test_linalg_api, shapes_are_checked);
}
