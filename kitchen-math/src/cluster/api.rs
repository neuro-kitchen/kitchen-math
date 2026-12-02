//! The clustering API: a [`Math`] context, checked inputs, results (no panics on bad sizes).
//! The older `cluster_*` / `execute_*` functions stay for one version.

use crate::array::Matrix;
use crate::context::Math;
use crate::error::{MathError, MathResult};

use super::{
    BipartiteClustering, BipartiteOptions, DensityPeaksOptions, DensityPeaksResult, DevicePoints, EMeansOptions,
    EMeansResult, GmmClusterer, GmmResult, HdbscanOptions, KMeansOptions, KMeansResult, KdeMergeOptions,
    KdeMergeResult, MiniBatchOptions,
};

impl DevicePoints {
    /// Points from a `[n, d]` matrix of rows (transposed to feature-major on the device).
    pub fn from_rows(math: &Math, rows: &Matrix<f32>) -> Self {
        let t = rows.transposed(math.client());
        Self { handle: t.into_handle(), n: rows.rows(), d: rows.cols() }
    }

    /// Points from host rows (`[n, d]` row-major), checked.
    pub fn from_host(math: &Math, x: &[f32], n: usize, d: usize) -> MathResult<Self> {
        check_rows(x.len(), n, d)?;
        Ok(Self::upload(math.client(), x, n, d))
    }
}

fn check_rows(len: usize, n: usize, d: usize) -> MathResult<()> {
    if len == n * d && d > 0 {
        Ok(())
    } else {
        Err(MathError::ShapeMismatch { expected: vec![n, d], actual: vec![len] })
    }
}

fn check_k(k: usize, n: usize, what: &str) -> MathResult<()> {
    if (1..=n).contains(&k) {
        Ok(())
    } else {
        Err(MathError::InvalidConfig(format!("{what} needs 1 ≤ k ≤ n, got k = {k}, n = {n}")))
    }
}

/// k-means (sklearn semantics) of `points` into `k` clusters.
pub fn kmeans(math: &Math, points: &DevicePoints, k: usize, options: &KMeansOptions) -> MathResult<KMeansResult> {
    check_k(k, points.n, "k-means")?;
    Ok(super::execute_kmeans_with_progress(math.client(), points, k, options, &mut math.progress_fn()))
}

/// e-means of `points` into `k` clusters.
pub fn emeans(math: &Math, points: &DevicePoints, k: usize, options: &EMeansOptions) -> MathResult<EMeansResult> {
    check_k(k, points.n, "e-means")?;
    Ok(super::execute_emeans_with_progress(math.client(), points, k, options, &mut math.progress_fn()))
}

/// Mini-batch k-means (approximate; see [`super::minibatch`]).
pub fn minibatch_kmeans(
    math: &Math,
    points: &DevicePoints,
    k: usize,
    options: &MiniBatchOptions,
) -> MathResult<KMeansResult> {
    super::execute_minibatch_kmeans(math.client(), points, k, options)
}

/// HDBSCAN labels of `points` (`-1`: noise).
pub fn hdbscan(math: &Math, points: &DevicePoints, options: &HdbscanOptions) -> MathResult<Vec<i32>> {
    if points.n == 0 || points.d == 0 {
        return Err(MathError::InvalidConfig("HDBSCAN of no points".into()));
    }
    Ok(super::execute_hdbscan_with_progress(math.client(), points, options, &mut math.progress_fn()))
}

/// A Gaussian mixture of host rows `x` (`[n, d]`), `k` chosen by BIC over the clusterer's range.
pub fn gmm(
    math: &Math,
    x: &[f32],
    n: usize,
    d: usize,
    clusterer: &GmmClusterer,
    feature_mask: Option<&[f32]>,
) -> MathResult<GmmResult> {
    check_rows(x.len(), n, d)?;
    if let Some(mask) = feature_mask {
        check_rows(mask.len(), n, d)?;
    }
    Ok(clusterer.fit(math.client(), x, n, d, feature_mask))
}

/// Density-peaks clustering of host rows (on the host).
pub fn density_peaks(x: &[f32], n: usize, d: usize, options: &DensityPeaksOptions) -> MathResult<DensityPeaksResult> {
    check_rows(x.len(), n, d)?;
    Ok(super::cluster_density_peaks(x, n, d, options))
}

/// KDE dip-test merging of host rows (on the host).
pub fn kde_merge(x: &[f32], n: usize, d: usize, options: &KdeMergeOptions) -> MathResult<KdeMergeResult> {
    check_rows(x.len(), n, d)?;
    Ok(super::cluster_kde_merge(x, n, d, options))
}

/// Bipartite-graph (Louvain) clustering of `points`.
pub fn bipartite(math: &Math, points: &DevicePoints, options: &BipartiteOptions) -> MathResult<BipartiteClustering> {
    if points.n == 0 {
        return Err(MathError::InvalidConfig("bipartite clustering of no points".into()));
    }
    Ok(super::execute_bipartite_clustering(math.client(), points, options))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::*;

    fn bad_inputs_are_errors(client: &Client) {
        let math = Math::new(client.clone());
        assert!(DevicePoints::from_host(&math, &[1.0; 5], 2, 3).is_err());
        let points = DevicePoints::from_host(&math, &[0.0, 0.0, 10.0, 10.0, 0.1, 0.0], 3, 2).unwrap();
        assert!(kmeans(&math, &points, 0, &KMeansOptions::default()).is_err());
        assert!(kmeans(&math, &points, 4, &KMeansOptions::default()).is_err());
        let r = kmeans(&math, &points, 2, &KMeansOptions::default()).unwrap();
        assert_eq!(r.labels[0], r.labels[2]);
        let rows = Matrix::<f32>::upload(client, &[0.0, 0.0, 10.0, 10.0, 0.1, 0.0], 3, 2).unwrap();
        let again = DevicePoints::from_rows(&math, &rows);
        assert_eq!(kmeans(&math, &again, 2, &KMeansOptions::default()).unwrap().labels, r.labels);
        assert!(gmm(&math, &[1.0; 3], 2, 2, &GmmClusterer::default(), None).is_err());
    }
    runtime_test!(test_cluster_api, bad_inputs_are_errors);
}
