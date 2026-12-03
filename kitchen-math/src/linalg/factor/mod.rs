//! Factorizations: Cholesky ([`cholesky`](fn@cholesky)), symmetric eigendecomposition on the
//! device ([`symmetric_eigen`]) and on the CPU by tridiagonal reduction ([`symmetric_eigen_cpu`]),
//! and the truncated SVD built on it ([`truncated_svd`]).

pub mod cholesky;
pub mod eigen;
pub mod kernels;
pub mod svd;
pub mod tridiagonal;

pub use cholesky::{cholesky, cholesky_solve, spd_inverse_logdet};
pub use eigen::{EigenOptions, SymmetricEigen, symmetric_eigen, symmetric_eigen_batched, symmetric_eigen_host};
pub use svd::truncated_svd;
pub use tridiagonal::symmetric_eigen_cpu;
