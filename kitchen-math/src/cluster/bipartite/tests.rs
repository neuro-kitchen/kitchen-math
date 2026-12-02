use super::*;
use crate::compute::ComputeTarget;

/// Deterministic points: `blobs` Gaussian-like clusters (sums of uniforms) of `per` points in
/// `d` dimensions, centres `spread` apart along the first axis.
fn blobs(blobs: usize, per: usize, d: usize, spread: f32) -> Vec<f32> {
    let mut rng = Rng(7);
    let mut x = Vec::with_capacity(blobs * per * d);
    for b in 0..blobs {
        for _ in 0..per {
            for f in 0..d {
                let noise: f32 = (0..4).map(|_| rng.uniform() as f32 - 0.5).sum();
                x.push(noise + if f == 0 { b as f32 * spread } else { 0.0 });
            }
        }
    }
    x
}

/// Host reference of the neighbour lists: squared distances in `f64`, self skipped, ties to the
/// smaller index.
fn host_neighbours(x: &[f32], n: usize, d: usize, subset: &[u32], k: usize) -> Vec<Vec<u32>> {
    (0..n)
        .map(|i| {
            let mut cand: Vec<(f64, u32)> = subset
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s as usize != i)
                .map(|(j, &s)| {
                    ((0..d).map(|f| ((x[i * d + f] - x[s as usize * d + f]) as f64).powi(2)).sum(), j as u32)
                })
                .collect();
            cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            cand.into_iter().take(k).map(|(_, j)| j).collect()
        })
        .collect()
}

#[test]
#[ignore = "timing: run with --ignored --nocapture"]
fn time_seeding_blocks() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (n, d, k) = (1416usize, 102usize, 200usize);
    let points = DevicePoints::upload(&client, &blobs(4, n / 4, d, 3.0), n, d);
    for block in [1024usize, 256, 64, 16] {
        let _ = kmeans_plus_plus_seeds_blocked(&client, &points, k, &mut Rng(1), block);
        let t = std::time::Instant::now();
        let _ = kmeans_plus_plus_seeds_blocked(&client, &points, k, &mut Rng(1), block);
        println!("seeding n {n} d {d} k {k} block {block}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}

#[test]
fn subset_is_strided_then_thinned() {
    assert_eq!(subset_indices(10, 3, 100), vec![0, 3, 6, 9]);
    assert_eq!(subset_indices(100, 1, 4), vec![0, 25, 50, 75]);
}

/// The device neighbour lists match the host's (as sets: f32 dot products may swap near-equal
/// distances), on odd sizes spanning two row chunks' worth of alignment.
#[test]
fn neighbours_match_host() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (n, d, k) = (301usize, 13usize, 5usize);
    let x = blobs(3, n / 3 + 1, d, 4.0)[..n * d].to_vec();
    let points = DevicePoints::upload(&client, &x, n, d);
    let subset = subset_indices(n, 3, 1000);
    let nb = execute_nearest_neighbours(&client, &points, &points.gather(&client, &subset), &subset, k);
    let got = buffer::download_prefix::<u32>(&client, nb, n * k);
    let want = host_neighbours(&x, n, d, &subset, k);
    let mut differ = 0;
    for i in 0..n {
        let mut a = got[i * k..(i + 1) * k].to_vec();
        let mut b = want[i].clone();
        assert!(!a.iter().any(|&j| subset[j as usize] as usize == i), "point {i} is its own neighbour");
        a.sort_unstable();
        b.sort_unstable();
        differ += (a != b) as usize;
    }
    assert!(differ <= n / 100, "{differ} of {n} neighbour lists differ from the host");
}

/// Device k-means++ (no host round trip per seed) puts a seed in every well-separated blob and
/// never repeats a point while points remain apart from every seed.
#[test]
fn seeds_cover_separated_blobs() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (b, per, d) = (5usize, 300usize, 4usize);
    let n = b * per;
    let points = DevicePoints::upload(&client, &blobs(b, per, d, 20.0), n, d);
    let seeds = kmeans_plus_plus_seeds(&client, &points, 12, &mut Rng(3));
    assert_eq!(seeds.len(), 12);
    let covered: std::collections::BTreeSet<usize> = seeds.iter().map(|&s| s as usize / per).collect();
    assert_eq!(covered.len(), b, "seeds {seeds:?} miss a blob");
    let distinct: std::collections::BTreeSet<u32> = seeds.iter().copied().collect();
    assert_eq!(distinct.len(), seeds.len(), "repeated seed in {seeds:?}");
}

/// Well-separated blobs come out as at least that many clusters, none mixing two blobs (the
/// method oversplits by design; the merge tree joins pieces later).
#[test]
fn separated_blobs_are_not_mixed() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let client = target.client().expect("client");
    let (b, per, d) = (3usize, 400usize, 6usize);
    let n = b * per;
    let points = DevicePoints::upload(&client, &blobs(b, per, d, 12.0), n, d);
    let opts = BipartiteOptions { subset_stride: 2, init_clusters: 20, ..Default::default() };
    let res = execute_bipartite_clustering(&client, &points, &opts);
    let labels = buffer::download_prefix::<u32>(&client, res.labels.clone(), n);
    assert!(res.n_clusters >= b, "{} clusters for {b} blobs", res.n_clusters);
    assert!(labels.iter().all(|&l| (l as usize) < res.n_clusters));
    for c in 0..res.n_clusters as u32 {
        let blobs_in: std::collections::BTreeSet<usize> =
            (0..n).filter(|&i| labels[i] == c).map(|i| i / per).collect();
        assert!(blobs_in.len() <= 1, "cluster {c} mixes blobs {blobs_in:?}");
    }
    // Every edge is counted at most once (edges into a right node whose cluster lost all its
    // left nodes in the last round are dropped)
    let total: u64 = res.edges.iter().map(|&e| e as u64).sum();
    assert!(
        total <= (n * opts.neighbours) as u64 && total * 10 >= (n * opts.neighbours * 9) as u64,
        "{total} edges"
    );
}
