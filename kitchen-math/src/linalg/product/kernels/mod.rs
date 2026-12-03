//! Kernels of [`crate::linalg::product`].

pub mod covariance;
pub mod matmul;
pub mod sparse;
pub mod view;

pub use covariance::{split_rows_kernel, sum_slices_kernel};
pub use matmul::direct_matmul_kernel;
pub use sparse::sparse_rows_multiply_kernel;
pub use view::gather_view_kernel;
