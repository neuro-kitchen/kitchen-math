<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
    <img alt="neuro-kitchen" width="360" src="https://raw.githubusercontent.com/neuro-kitchen/dsp-kitchen/main/assets/logo/neuro-kitchen-lockup-on-light.svg">
  </picture>
</p>

# kitchen-math

[![crates.io](https://img.shields.io/crates/v/kitchen-math.svg)](https://crates.io/crates/kitchen-math)
[![docs.rs](https://img.shields.io/docsrs/kitchen-math)](https://docs.rs/kitchen-math)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#licence)
[![CI](https://github.com/neuro-kitchen/kitchen-math/actions/workflows/ci.yml/badge.svg)](https://github.com/neuro-kitchen/kitchen-math/actions/workflows/ci.yml)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/BSNxQrhVJ8)

Statistics, linear algebra, clustering and FFT written once in [CubeCL](https://github.com/tracel-ai/cubecl)
and run on any GPU (CUDA, wgpu, HIP) or the CPU, each checked against a host reference. The math
that every neuro-kitchen project uses the same way.

> [!WARNING]
> **Early development (0.0.x).** APIs change between releases.

## What you can do

| | |
|---|---|
| Describe values without a GPU: mean, variance, quantiles (R type 7), box numbers, histograms, ECDF, kernel densities and bandwidths, tested against R and NumPy / SciPy | [`stats::describe`](https://docs.rs/kitchen-math/latest/kitchen_math/stats/describe/) |
| Moments, histograms, percentiles and noise estimators on the device | [`stats`](https://docs.rs/kitchen-math/latest/kitchen_math/stats/) |
| Matrix products, covariance, eigen, Cholesky, SVD, PCA, PPCA, ICA, whitening, sparse operators, similarity | [`linalg`](https://docs.rs/kitchen-math/latest/kitchen_math/linalg/) |
| k-means, E-Means, GMM, HDBSCAN, density peaks, KDE merging, bipartite (Louvain) graphs | [`cluster`](https://docs.rs/kitchen-math/latest/kitchen_math/cluster/) |
| Real FFTs over rows | [`fft`](https://docs.rs/kitchen-math/latest/kitchen_math/fft/) |
| Pick among an operation's implementations: `Auto` follows measurements | [`way`](https://docs.rs/kitchen-math/latest/kitchen_math/way/) |

The API: a [`Math`](https://docs.rs/kitchen-math/latest/kitchen_math/struct.Math.html) context and
typed [`Matrix`](https://docs.rs/kitchen-math/latest/kitchen_math/struct.Matrix.html) inputs; plain
functions return results (`cluster::kmeans`, `linalg::covariance_of`), `_into` variants fill a
caller's output, and options are structs with `Default`.

Domain code stays in the projects: filters, resampling and spike detection in dsp-kitchen, image
filters and morphology in lucem, plots in lienzo, tests in garnish.

## Get it

```toml
[dependencies]
kitchen-math = "0.0.3"                                           # stats::describe only, no CubeCL
# kitchen-math = { version = "0.0.3", features = ["wgpu", "cpu"] }  # the device operations
```

| Feature | Runtime |
|---|---|
| (none) | `stats::describe` and the errors, without CubeCL |
| `wgpu` | WebGPU: Vulkan, Metal, DirectX 12 |
| `cuda` | NVIDIA CUDA |
| `hip` | AMD ROCm / HIP (compiles; untested, no AMD GPU available) |
| `cpu` | CubeCL's CPU runtime (MLIR / LLVM) |
| `device` | The device operations without choosing a runtime |

Built on it: [dsp-kitchen](https://github.com/neuro-kitchen/dsp-kitchen) (PCA, ICA, clustering
for spike sorting), [lucem](https://github.com/neuro-kitchen/lucem),
[lienzo](https://github.com/neuro-kitchen/lienzo) (quantiles and densities of figures),
[garnish](https://github.com/neuro-kitchen/garnish) and [kitchen](https://github.com/neuro-kitchen/kitchen).
It runs on [kitchen-compute](https://github.com/neuro-kitchen/kitchen-compute) 0.0.2.

## Quick start

No GPU, from `kitchen-math/src/stats/describe/tests.rs`:

```rust
use kitchen_math::stats::describe::{box_stats, mean_sd, quantile_sorted, sorted_finite};

fn main() {
    let x = sorted_finite(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    let (mean, sd) = mean_sd(&x);                 // 5.0, 2.138
    let median = quantile_sorted(&x, 0.5);        // 4.5, as numpy.quantile
    let b = box_stats(&[1.0, 2.0, 3.0, 4.0, 100.0]).unwrap();
    assert_eq!(b.outliers, vec![100.0]);
    println!("{mean} {sd:.3} {median}");
}
```

On the device (feature `wgpu`, `cuda` or `cpu`), from the clustering tests
(`kitchen-math/src/cluster/api.rs`):

```rust
use kitchen_math::Math;
use kitchen_math::cluster::{DevicePoints, KMeansOptions, kmeans};
use kitchen_math::compute::ComputeTarget;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = ComputeTarget::from_env()?.client()?;   // KITCHEN_BACKEND, or the first compiled in
    let math = Math::new(client);
    let points = DevicePoints::from_host(&math, &[0.0, 0.0, 10.0, 10.0, 0.1, 0.0], 3, 2)?;
    let r = kmeans(&math, &points, 2, &KMeansOptions::default())?;
    assert_eq!(r.labels[0], r.labels[2]);
    Ok(())
}
```

## Links

| | |
|---|---|
| API | [docs.rs/kitchen-math](https://docs.rs/kitchen-math) |
| Design notes | [docs/axes.md](docs/axes.md): N-D arrays and axes (next) |
| Benchmarks | [benchmarks/](benchmarks/) |
| Changelog | [CHANGELOG.md](CHANGELOG.md) |
| Discord | <https://discord.gg/BSNxQrhVJ8> |
| Security | [SECURITY.md](SECURITY.md) |

## Licence

MIT OR Apache-2.0, at your option.
