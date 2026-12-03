//! Kernels of [`crate::linalg::components`].

pub mod center;
pub mod subspace;

pub use crate::core::kernels::gather_rows_kernel;
pub use center::center_rows_kernel;
pub use subspace::{add_assign_kernel, centre_columns_kernel};
