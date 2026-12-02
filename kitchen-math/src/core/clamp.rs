use crate::compute::LaunchGeometry;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::kernels::clamp_samples_kernel;
use crate::core::DeviceFloat;

/// `output = clamp(input, min, max)` over `len` values (any shape: element-wise).
pub fn execute_clamp<F: DeviceFloat>(client: &Client, input: &Handle, output: &Handle, len: usize, min: F, max: F) {
    let geom = LaunchGeometry::elementwise(client, len);
    unsafe {
        clamp_samples_kernel::launch::<F>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(input.clone(), len),
            BufferArg::from_raw_parts(output.clone(), len),
            min,
            max,
        );
    }
}
