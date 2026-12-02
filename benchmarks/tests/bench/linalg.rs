//! Linear-algebra variants: eigendecomposition on the device or the host by size.

use kitchen_math::linalg::{EigenOptions, EigenPlace, eigen};
use kitchen_math::{Math, Matrix};

use crate::harness::{Row, backends, time_ms, write};

/// `bench_linalg::eigen`: device Jacobi against host tridiagonal QL, by rows.
#[test]
#[ignore = "benchmark: run with --ignored on a quiet machine"]
fn eigen_place() {
    for (target, client) in backends() {
        let math = Math::new(client.clone());
        let mut rows = Vec::new();
        for n in [4usize, 8, 16, 32, 64, 128, 256] {
            // A symmetric matrix with a spread spectrum
            let a: Vec<f32> = (0..n * n)
                .map(|i| {
                    (i / n) as f32 * 0.01 + (i % n) as f32 * 0.01 + if i / n == i % n { (i / n) as f32 } else { 0.0 }
                })
                .collect();
            let m = Matrix::<f32>::upload(&client, &a, n, n).unwrap();
            for (place, name) in [(EigenPlace::Device, "device"), (EigenPlace::Host, "host")] {
                let mut top = 0.0;
                let ms = time_ms(&client, 5, || {
                    top = eigen(&math, &m, EigenOptions::default(), place)
                        .unwrap()
                        .values
                        .iter()
                        .cloned()
                        .fold(f64::MIN, f64::max);
                });
                rows.push(Row { variant: name.into(), size: format!("n{n}"), ms, quality: top });
            }
        }
        write("eigen", target, &rows);
    }
}
