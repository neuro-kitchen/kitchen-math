//! Component models fitted to rows: [`PcaModel`], [`TopComponents`] (the leading components of
//! many rows, streamed in batches), [`PpcaModel`] (probabilistic PCA), [`FastIcaModel`]
//! (independent components), [`SpatialWhitening`] (ZCA whitening), and [`DeviceProjection`]
//! (applying a fitted projection to device buffers).

pub mod ica;
pub mod kernels;
pub mod pca;
pub mod ppca;
pub mod projection;
pub mod top;
pub mod whitening;

pub use ica::{FastIcaModel, IcaContrast};
pub use pca::PcaModel;
pub use ppca::PpcaModel;
pub use projection::DeviceProjection;
pub use top::{DeviceRows, HostRows, IndexedRows, RowSource, TopComponents, TopComponentsOptions};
pub use whitening::{DEFAULT_WHITENING_EPSILON, MIN_WHITENING_EPSILON, SpatialWhitening};
