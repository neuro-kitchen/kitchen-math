//! Host versions of the linear algebra (`f64`): the references device results are checked
//! against, and [`EigenPlace::Host`] for matrices too small for the device to pay.

pub use super::factor::cholesky::{cholesky, cholesky_solve, spd_inverse_logdet};
pub use super::factor::svd::truncated_svd;
pub use super::factor::tridiagonal::symmetric_eigen_cpu;

crate::way! {
    /// Where [`super::eigen`] decomposes. `Auto` is the device, and the host below
    /// [`EIGEN_HOST_BELOW`] rows once measured (`bench_linalg::eigen`); until then it is 0.
    pub enum EigenPlace {
        /// Jacobi sweeps on the device.
        Device = "device",
        /// Tridiagonal reduction and QL on the host, in `f64`.
        Host = "host",
    }
}

/// Rows below which `Auto` decomposes on the host (0: not measured yet).
pub const EIGEN_HOST_BELOW: usize = 0;

impl EigenPlace {
    // The threshold is 0 until measured, so the comparison is always false for now
    #[allow(clippy::absurd_extreme_comparisons)]
    pub(crate) fn host(self, n: usize) -> bool {
        match self {
            Self::Auto => n < EIGEN_HOST_BELOW && crate::way::auto_allowed(),
            Self::Device => false,
            Self::Host => true,
        }
    }
}
