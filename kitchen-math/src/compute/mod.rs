//! Launch geometry, device limits and pointwise op codes for this crate's kernels, plus
//! kitchen-compute's device layer re-exported. kitchen-math sets no environment prefix: the
//! program's (`DSPK_`, `LUCEM_`, …) or kitchen-compute's default (`KITCHEN_`) applies.

pub mod launch;
pub mod limits;
pub mod pointwise;

pub use kitchen_compute::{ComputeError, ComputeTarget, with_target};
pub use kitchen_compute::{
    ComputeTask, browser_gpu_lost, exit_now, open_device, release_device_memory, shutdown_devices,
};
pub use kitchen_compute::{NEGATIVE_INFINITY_BITS, POSITIVE_INFINITY_BITS, negative_infinity, positive_infinity};
pub use kitchen_compute::{PinnedChoices, pin_tuned_choices, tuned_choices_pinned};
pub use kitchen_compute::{bench, budget, pinning, tune};
pub use launch::{
    LaunchGeometry, RowShare, channel_position, element_position, row_position, row_share, sample_position,
};
pub use limits::{MAX_DEVICE_ELEMENTS, device_elements};
pub use pointwise::{
    POINTWISE_ABS, POINTWISE_AFFINE, POINTWISE_CLAMP, POINTWISE_LOG10, POINTWISE_SQRT, POINTWISE_SQUARE,
    apply_pointwise,
};
