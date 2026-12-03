//! Unit-test helpers.

/// Defines a `#[test]` that runs `$body(&client)` on every CubeCL runtime of
/// [`ComputeTarget::for_tests`](crate::compute::ComputeTarget::for_tests) (compiled in, limited by
/// `KITCHEN_TEST_BACKENDS`)
/// (through [`crate::compute::ComputeTask`]), so tests never name a runtime.
macro_rules! runtime_test {
    ($name:ident, $body:ident) => {
        #[test]
        fn $name() {
            struct Task;
            impl crate::compute::ComputeTask for Task {
                type Output = ();
                fn run(self, client: cubecl::prelude::Client) {
                    $body(&client)
                }
            }
            let targets = crate::compute::ComputeTarget::for_tests();
            assert!(
                !targets.is_empty(),
                "no CubeCL runtime to test (compiled in and allowed by KITCHEN_TEST_BACKENDS)"
            );
            for target in targets {
                target.run(Task).expect("compiled-in runtime");
            }
        }
    };
}

/// Asserts that device results `got` match host references `want` element by element:
/// `|g − w| ≤ atol + rtol · |w|`, naming the first element that does not (and `what`).
#[allow(dead_code)]
pub(crate) fn assert_close<G: Copy + Into<f64>, W: Copy + Into<f64>>(
    got: &[G],
    want: &[W],
    rtol: f64,
    atol: f64,
    what: &str,
) {
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        assert!(
            (g - w).abs() <= atol + rtol * w.abs() || (g.is_nan() && w.is_nan()),
            "{what}: element {i} is {g}, expected {w} (rtol {rtol}, atol {atol})"
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn close_values_pass() {
        super::assert_close(&[1.0f32, 2.0], &[1.0f64, 2.000001], 1e-5, 0.0, "pair");
    }

    #[test]
    #[should_panic(expected = "element 1")]
    fn far_values_fail() {
        super::assert_close(&[1.0f32, 2.5], &[1.0f64, 2.0], 1e-5, 0.0, "pair");
    }
}
