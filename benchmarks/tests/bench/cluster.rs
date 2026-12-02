//! Clustering variants: the Lloyd loop, k-means++ seeding, host or device for small problems,
//! and the GMM EM loop.

use kitchen_math::cluster::{
    GmmClusterer, GmmCovarianceKind, GmmLoop, KMeansOptions, LloydLoop, Place, Seeding, cluster_kmeans,
};

use crate::harness::{Row, backends, blobs, time_ms, write};

/// `bench_cluster::lloyd`: the host loop against the device-resident loop.
#[test]
#[ignore = "benchmark: run with --ignored on a quiet machine"]
fn lloyd() {
    for (target, client) in backends() {
        let mut rows = Vec::new();
        for &(n, d, k) in &[(50_000, 4, 8), (200_000, 8, 32), (200_000, 64, 128)] {
            let x = blobs(n, d, k);
            for (way, name) in [(LloydLoop::Host, "host"), (LloydLoop::Resident, "resident")] {
                let options = KMeansOptions { n_init: 1, lloyd: way, ..Default::default() };
                let mut inertia = 0.0;
                let ms = time_ms(&client, 3, || inertia = cluster_kmeans(&client, &x, n, d, k, &options).inertia);
                rows.push(Row { variant: name.into(), size: format!("n{n} d{d} k{k}"), ms, quality: inertia });
            }
        }
        write("lloyd", target, &rows);
    }
}

/// `bench_cluster::seeding`: k-means++ draws on the host or the device.
#[test]
#[ignore = "benchmark: run with --ignored on a quiet machine"]
fn seeding() {
    for (target, client) in backends() {
        let mut rows = Vec::new();
        for &(n, d, k) in &[(100_000, 4, 16), (200_000, 16, 64)] {
            let x = blobs(n, d, k);
            for (way, name) in [(Seeding::Host, "host"), (Seeding::Device, "device")] {
                let options = KMeansOptions { n_init: 1, max_iter: 1, seeding: way, ..Default::default() };
                let mut inertia = 0.0;
                let ms = time_ms(&client, 3, || inertia = cluster_kmeans(&client, &x, n, d, k, &options).inertia);
                rows.push(Row { variant: name.into(), size: format!("n{n} d{d} k{k}"), ms, quality: inertia });
            }
        }
        write("seeding", target, &rows);
    }
}

/// `bench_cluster::small`: where the host beats the device for k-means.
#[test]
#[ignore = "benchmark: run with --ignored on a quiet machine"]
fn small() {
    for (target, client) in backends() {
        let mut rows = Vec::new();
        for &(n, d, k) in &[(200, 2, 3), (1_000, 4, 4), (5_000, 4, 8), (20_000, 8, 8)] {
            let x = blobs(n, d, k);
            for (place, name) in [(Place::Host, "host"), (Place::Device, "device")] {
                let options = KMeansOptions { n_init: 3, place, ..Default::default() };
                let mut inertia = 0.0;
                let ms = time_ms(&client, 3, || inertia = cluster_kmeans(&client, &x, n, d, k, &options).inertia);
                rows.push(Row {
                    variant: name.into(),
                    size: format!("n{n} d{d} k{k} nkd{}", n * k * d),
                    ms,
                    quality: inertia,
                });
            }
        }
        write("small", target, &rows);
    }
}

/// `bench_cluster::gmm`: the host EM loop against the device-resident one.
#[test]
#[ignore = "benchmark: run with --ignored on a quiet machine"]
fn gmm() {
    for (target, client) in backends() {
        let mut rows = Vec::new();
        for &(n, d, k) in &[(20_000, 4, 4), (50_000, 8, 8), (50_000, 16, 8)] {
            let x = blobs(n, d, k);
            for (way, name) in [(GmmLoop::Host, "host"), (GmmLoop::Resident, "resident")] {
                let gmm = GmmClusterer { em_loop: way, ..GmmClusterer::new(k, k, GmmCovarianceKind::Full) };
                let mut ll = 0.0;
                let ms = time_ms(&client, 3, || ll = gmm.fit_k(&client, &x, n, d, k, None).log_likelihood);
                rows.push(Row { variant: name.into(), size: format!("n{n} d{d} k{k}"), ms, quality: ll });
            }
        }
        write("gmm", target, &rows);
    }
}
