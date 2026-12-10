# Changelog

## [0.0.4] - 2026-12-10

### Changed
- kitchen-compute 0.0.3: on a machine without a GPU adapter (none, or only a software
  rasterizer), the wgpu backend steps aside and the CPU backend runs.

## [0.0.3] - 2026-12-09

### Changed
- A README for newcomers (what it holds, how to add it, the GPU features); the axes page checked
  against the code.
- serde 1.0.230: 1.0.229 was yanked.

## [0.0.2] - 2026-12-08

### Added
- `stats::describe` (no GPU): quantiles and box numbers, mean and SD, `sorted_finite`,
  `bin_counts`, the ECDF, Gaussian kernel densities (1-D and 2-D) and Silverman's and Scott's
  bandwidths, moved from kitchen-plot and garnish so every app has one copy. Tested against R and
  NumPy / SciPy.

### Changed
- `stats::host` is now `stats::describe`; `stats::host` stays as an alias for one version.

## [0.0.1] - 2026-12-02

### Added
- Statistics, linear algebra, clustering and FFT moved from dsp-kitchen's `dspk-ops` 0.0.14 (linalg
  grouped into product, factor, components); host statistics from garnish and kitchen-table.
- `Matrix<F>` (a device matrix with its shape), the `Math` context (scratch pool, progress, memory
  budget), the `way!` selector convention, and an API of checked functions returning results
  (`cluster::kmeans`, `linalg::product`, `linalg::covariance_of`, `stats::row_moments`, …).
- Variants, each a labelled choice whose `Auto` keeps the original until measured
  (`benchmarks/`): device-resident Lloyd loop (`LloydLoop`), assignment fused with the cluster
  sums, k-means++ draws on the device (`Seeding`), device-resident GMM EM (`GmmLoop`), host
  k-means and eigendecomposition for small problems (`Place`, `EigenPlace`).
- Mini-batch k-means; batched column moments and histograms (`stats::batch`); `host` modules
  and a device-versus-host test helper.

### Changed
- e-means starts from k-means++ by default (`EMeansInit::PlusPlus`; was random points).
- e-means reads the masses only when a cluster needs reviving (same results); PCA's streamed
  column means are read back once; e-means, HDBSCAN and bipartite split into folders;
  `stats::stats` is `stats::noise`; `DspFloat` is `DeviceFloat`, `OpsError` is `MathError`.
