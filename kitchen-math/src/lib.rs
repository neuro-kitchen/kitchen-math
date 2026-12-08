//! The general math of the neuro-kitchen projects, written once in CubeCL on kitchen-compute.
//!
//! - [`stats`]: moments, histograms, percentiles, noise estimators; [`stats::describe`] needs no GPU.
//! - [`linalg`]: matrix products, covariance, eigen, Cholesky, PCA, PPCA, ICA, SVD, sparse
//!   operators, whitening, similarity.
//! - [`cluster`]: k-means, E-Means, GMM, HDBSCAN, density peaks, KDE merging, bipartite graphs.
//! - [`fft`]: real FFTs over rows.
//! - [`array`], [`core`], [`compute`]: device buffers, building blocks and launch geometry.
//!
//! The API: a [`Math`] context and typed [`Matrix`] inputs; plain functions return results
//! (`cluster::kmeans`, `linalg::covariance_of`), `_into` variants fill a caller's output, options
//! are structs with `Default`, and operations with variants take a selector ([`way`]) whose
//! `Auto` follows measurements. The older `execute_*` / `cluster_*` functions stay for one version.
//!
//! Everything but [`error`] and [`stats::describe`] needs the `device` feature (or a backend:
//! `wgpu`, `cuda`, `hip`, `cpu`).

// `!(x > 0.0)` is deliberate: it is also true for NaN. Numerical loops index several arrays by the
// same counter, as the formulas are written.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

#[cfg(all(test, feature = "device"))]
#[macro_use]
mod test_support;

pub mod error;
pub mod stats;
#[cfg(feature = "device")]
pub mod way;

#[cfg(feature = "device")]
pub mod array;
#[cfg(feature = "device")]
pub mod cluster;
#[cfg(feature = "device")]
pub mod compute;
#[cfg(feature = "device")]
mod context;
#[cfg(feature = "device")]
pub mod core;
#[cfg(feature = "device")]
pub mod fft;
#[cfg(feature = "device")]
pub mod linalg;

pub use error::{MathError, MathResult};
#[doc(hidden)]
pub use serde as __serde;
// The selector macro names serde as `kitchen_math::__serde`, here too
extern crate self as kitchen_math;
#[cfg(feature = "device")]
pub use array::Matrix;
#[cfg(feature = "device")]
pub use context::{Math, Progress};
