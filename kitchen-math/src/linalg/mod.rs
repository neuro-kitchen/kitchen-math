//! Linear algebra on the device.
//!
//! - [`product`]: dense and sparse matrix products, covariance.
//! - [`factor`]: Cholesky, symmetric eigendecomposition, truncated SVD.
//! - [`components`]: PCA, PPCA, ICA, streamed top components, whitening, projections.
//! - [`similarity`]: distances and similarity between rows.
//!
//! Everything is re-exported here: `linalg::matmul`, `linalg::PcaModel`, …

mod api;
pub mod components;
pub mod factor;
pub mod host;
pub mod product;
pub mod similarity;

pub use api::{covariance_of, eigen, ica, pca, ppca, product, product_into};
pub use components::{
    DEFAULT_WHITENING_EPSILON, DeviceProjection, DeviceRows, FastIcaModel, HostRows, IcaContrast, IndexedRows,
    MIN_WHITENING_EPSILON, PcaModel, PpcaModel, RowSource, SpatialWhitening, TopComponents, TopComponentsOptions,
};
pub use factor::{
    EigenOptions, SymmetricEigen, cholesky, cholesky_solve, spd_inverse_logdet, symmetric_eigen,
    symmetric_eigen_batched, symmetric_eigen_cpu, symmetric_eigen_host, truncated_svd,
};
pub use host::EigenPlace;
pub use product::{
    DeviceSpatialMatrix, MatrixView, SPARSE_MAX_ROW_FILL, SecondMomentAccumulator, SparseRows, covariance,
    covariance_of_host, execute_sparse_rows_multiply, execute_sparse_rows_project, execute_spatial_matrix_multiply,
    matmul,
};
pub use similarity::{l1_distance, l1_similarity, pairs_above, similarity_matrix};
