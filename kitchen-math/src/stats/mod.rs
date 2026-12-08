//! Statistics. [`describe`] works on plain `f64` slices without a GPU; with the `device` feature:
//! per-row mean, standard deviation, MAD and noise on the device, percentiles and histograms,
//! running moments and the binomial tail.

pub mod describe;

/// The old name of [`describe`], kept for one version (0.0.1's `stats::host`).
#[doc(hidden)]
pub use describe as host;

#[cfg(feature = "device")]
mod api;
#[cfg(feature = "device")]
pub mod batch;
#[cfg(feature = "device")]
pub mod binomial;
#[cfg(feature = "device")]
pub mod histogram;
#[cfg(feature = "device")]
pub mod moments;
#[cfg(feature = "device")]
pub mod noise;

#[cfg(feature = "device")]
pub use api::{column_moments_of, row_moments};
#[cfg(feature = "device")]
pub use binomial::{binom_sf, binom_sf_interp};
#[cfg(feature = "device")]
pub use histogram::{bin_centers, histogram, percentile};
#[cfg(feature = "device")]
pub use moments::RunningMoments;
#[cfg(feature = "device")]
pub use noise::{
    estimate_noise_rms, estimate_noise_std, estimate_noise_trimmed, execute_channel_mad, execute_channel_mean_std,
    execute_channel_noise_std, interquartile_range, peak_to_peak, standard_error,
};
