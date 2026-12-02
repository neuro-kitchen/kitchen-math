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
pub use components::*;
pub use factor::*;
pub use host::EigenPlace;
pub use product::*;
pub use similarity::{l1_distance, l1_similarity, pairs_above, similarity_matrix};
