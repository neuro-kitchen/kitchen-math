//! Matrix products: dense ([`matmul`](fn@matmul)) and sparse-row ([`sparse`]) products, and the
//! centred Gram product of rows ([`covariance`](fn@covariance)).

pub mod covariance;
pub mod kernels;
pub mod matmul;
pub mod sparse;

pub use covariance::{SecondMomentAccumulator, covariance, covariance_of_host};
pub use matmul::{MatrixView, matmul};
pub use sparse::{
    DeviceSpatialMatrix, SPARSE_MAX_ROW_FILL, SparseRows, execute_sparse_rows_multiply, execute_sparse_rows_project,
    execute_spatial_matrix_multiply,
};
