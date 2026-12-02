//! Device building blocks the operations share: edge handling for stencils ([`EdgeMode`],
//! [`fn@read_extended`]), per-row reductions ([`reduce`]), element-wise functions, scaling and
//! clamping. The array types are re-exported from [`crate::array`].

pub mod clamp;
pub mod edge;
pub mod elementwise;
pub mod kernels;
pub mod reduce;
pub mod scaling;

pub use crate::array::{DeviceFloat, Scratch, buffer, cast, cast_all, cast_f32, layout, to_f64};
pub use clamp::execute_clamp;
pub use edge::EdgeMode;
pub use elementwise::{Elementwise, LOG10_FLOOR, execute_elementwise};
pub use kernels::{read_extended, read_extended_strided};
pub use scaling::execute_scaling;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::buffer;
    use cubecl::prelude::*;

    fn scaling(client: &Client) {
        let input = buffer::upload(client, &[1.0f32, 2.0, 3.0, 4.0]);
        let output = buffer::empty::<f32>(client, 4);
        execute_scaling::<f32>(client, &input, &output, 4, 2.5, 10.0);
        assert_eq!(buffer::download::<f32>(client, output), vec![12.5, 15.0, 17.5, 20.0]);
    }
    runtime_test!(test_scaling_kernel, scaling);

    fn clamp(client: &Client) {
        let input = buffer::upload(client, &[-10.0f32, 5.0, 20.0, 0.0]);
        let output = buffer::empty::<f32>(client, 4);
        execute_clamp::<f32>(client, &input, &output, 4, -2.0, 10.0);
        assert_eq!(buffer::download::<f32>(client, output), vec![-2.0, 5.0, 10.0, 0.0]);
    }
    runtime_test!(test_clamp_kernel, clamp);

    fn elementwise(client: &Client) {
        let x = [-4.0f32, -0.5, 0.0, 0.25, 9.0, 1e-20];
        let input = buffer::upload(client, &x);
        for f in [Elementwise::Abs, Elementwise::Square, Elementwise::Sqrt, Elementwise::Log10] {
            let output = buffer::empty::<f32>(client, x.len());
            execute_elementwise::<f32>(client, &input, &output, x.len(), f);
            let got = buffer::download::<f32>(client, output);
            for (g, v) in got.iter().zip(x) {
                let want = f.apply(v as f64);
                assert!((*g as f64 - want).abs() <= 1e-5 * want.abs().max(1.0), "{f:?}({v}) = {g}, expected {want}");
            }
        }
    }
    runtime_test!(test_elementwise_kernel, elementwise);
}
