//! Filling a buffer with one value on the device.

use crate::compute::element_position;
use cubecl::prelude::*;

use crate::core::DeviceFloat;

/// `out[i] = value` for `i < len`. One unit per element.
#[cube(launch)]
pub fn fill_kernel<F: DeviceFloat>(out: &mut [F], value: F, len: u32) {
    let i = element_position() as u32;
    if i < len {
        out[i as usize] = value;
    }
}
