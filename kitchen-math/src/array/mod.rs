//! Device arrays: typed buffers ([`buffer`]), the element type kernels are generic over
//! ([`DeviceFloat`]), reusable scratch space ([`Scratch`]) and layout transposes ([`layout`]).
//!
//! [`Matrix`] carries its shape with its buffer; the public operations take it. Underneath, a buffer
//! is a row-major `[rows, columns]` handle (dsp-kitchen's `[channels, samples]`).
//! The N-D array with an axis to work along, which lucem's operations need, comes next
//! (see `docs/axes.md`).

pub mod buffer;
mod float;
pub mod layout;
mod matrix;
mod scratch;

pub use float::{DeviceFloat, cast, cast_all, cast_f32, to_f64};
pub use matrix::Matrix;
pub use scratch::Scratch;
