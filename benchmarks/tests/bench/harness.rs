//! Timing and result files.

use std::time::Duration;

use kitchen_compute::ComputeTarget;
use kitchen_math::compute::bench::time_device;
use kitchen_compute::cubecl::prelude::Client;
use serde::Serialize;

/// One measured variant at one size.
#[derive(Serialize)]
pub struct Row {
    pub variant: String,
    pub size: String,
    pub ms: f64,
    /// What the variant is judged by besides time (inertia, likelihood, error).
    pub quality: f64,
}

/// Every backend to measure, with its client.
pub fn backends() -> Vec<(ComputeTarget, Client)> {
    ComputeTarget::for_tests().into_iter().filter_map(|t| t.client().ok().map(|c| (t, c))).collect()
}

/// Median time of `runs` runs of `f` (after one warm-up), in milliseconds.
pub fn time_ms(client: &Client, runs: usize, f: impl FnMut()) -> f64 {
    let d: Duration = time_device(client, runs, f);
    d.as_secs_f64() * 1e3
}

/// Writes `rows` to `results/<bench>-<backend>.json` and prints them.
pub fn write(bench: &str, target: ComputeTarget, rows: &[Row]) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("results");
    std::fs::create_dir_all(&dir).expect("results folder");
    let path = dir.join(format!("{bench}-{}.json", target.name()));
    std::fs::write(&path, serde_json::to_string_pretty(rows).expect("rows as JSON")).expect("writing results");
    println!("\n{bench} on {}", target.name());
    for r in rows {
        println!("{:<28} {:<22} {:>10.3} ms   quality {:.6e}", r.variant, r.size, r.ms, r.quality);
    }
}

/// `n` points of `d` features in `k` separated blobs, row-major (deterministic).
pub fn blobs(n: usize, d: usize, k: usize) -> Vec<f32> {
    (0..n)
        .flat_map(|i| {
            let c = i % k;
            (0..d).map(move |f| {
                let centre = ((c * 7 + f * 3) % 11) as f32 * 10.0;
                centre + (((i * 7919 + f * 104_729) % 1013) as f32 / 1013.0 - 0.5)
            })
        })
        .collect()
}
