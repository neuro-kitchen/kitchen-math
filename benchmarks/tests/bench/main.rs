//! Benchmarks: every variant of a selector on each backend of `KITCHEN_TEST_BACKENDS`, timed
//! (median of runs, device work finished) with its quality, written to
//! `benchmarks/results/<bench>-<backend>.json`. Run on a quiet machine, one at a time:
//! `cargo test --release -p kitchen-math-benchmarks --features cuda,wgpu -- --ignored --test-threads=1 <name>`.
#![cfg(any(feature = "wgpu", feature = "cuda", feature = "cpu"))]

mod cluster;
mod harness;
mod linalg;
