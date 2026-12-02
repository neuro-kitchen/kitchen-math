use super::*;
use crate::compute::{ComputeTarget, ComputeTask};

/// Relative difference under which two `f64` edge weights count as tied (the device computes
/// them in `f32`).
const TIE_TOLERANCE: f64 = 1e-6;

/// Steps 1–2 on the host (Prim, `f64`): the reference the device path is checked against.
fn spanning_tree_host(x: &[f32], n: usize, d: usize, mcs: usize) -> Vec<(usize, usize, f64)> {
    let dist = |a: usize, b: usize| -> f64 {
        x[a * d..(a + 1) * d]
            .iter()
            .zip(&x[b * d..(b + 1) * d])
            .map(|(p, q)| ((p - q) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    };

    // 1. Core distances (min_samples = min_cluster_size, self included)
    let min_samples = mcs;
    let core: Vec<f64> = (0..n)
        .map(|i| {
            let mut ds: Vec<f64> = (0..n).map(|j| dist(i, j)).collect();
            let kth = (min_samples - 1).min(n - 1);
            *ds.select_nth_unstable_by(kth, f64::total_cmp).1
        })
        .collect();
    let mreach = |a: usize, b: usize| dist(a, b).max(core[a]).max(core[b]);

    // 2. Prim's MST over mutual reachability
    let mut in_tree = vec![false; n];
    let mut best = vec![f64::INFINITY; n];
    let mut from = vec![0usize; n];
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(n - 1);
    let mut current = 0usize;
    in_tree[0] = true;
    for _ in 1..n {
        let mut next = usize::MAX;
        let mut next_d = f64::INFINITY;
        for j in 0..n {
            if in_tree[j] {
                continue;
            }
            let dj = mreach(current, j);
            if dj < best[j] {
                best[j] = dj;
                from[j] = current;
            }
            if best[j] < next_d {
                next_d = best[j];
                next = j;
            }
        }
        in_tree[next] = true;
        edges.push((from[next], next, next_d));
        current = next;
    }
    edges
}

fn blobs() -> Vec<f32> {
    let mut x = Vec::new();
    for (cx, cy) in [(0.0f32, 0.0f32), (20.0, 0.0)] {
        for i in 0..25 {
            let a = i as f32 * 0.7;
            x.extend_from_slice(&[cx + a.cos() * (0.2 + 0.02 * i as f32), cy + a.sin() * 0.3]);
        }
    }
    x.extend_from_slice(&[100.0, 100.0]);
    x
}

struct Labels(Vec<f32>, usize, usize, usize);
impl ComputeTask for Labels {
    type Output = Vec<i32>;
    fn run(self, client: Client) -> Self::Output {
        cluster_hdbscan(&client, &self.0, self.1, self.2, &HdbscanOptions::new(self.3))
    }
}

#[test]
fn allow_single_keeps_one_blob_whole() {
    // One elongated blob: without the option HDBSCAN must split it; with it, the root may stay
    let mut state = 3u64;
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) as f32
    };
    let n = 400;
    let x: Vec<f32> = (0..n).flat_map(|_| [rnd(), rnd()]).collect();
    let tree = super::tests::spanning_tree_host(&x, n, 2, 20);
    let single = labels_from_spanning_tree(n, 20, tree.clone(), true);
    let k_single = single.iter().copied().max().unwrap_or(-1) + 1;
    let k = labels_from_spanning_tree(n, 20, tree, false).iter().copied().max().unwrap_or(-1) + 1;
    assert!(k_single <= 1, "uniform square kept as at most one cluster: {k_single}");
    assert!(k != 1, "without the option the root is never chosen: {k}");
}

#[test]
fn two_blobs_and_an_outlier() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let labels = target.run(Labels(blobs(), 51, 2, 5)).expect("target run");
    assert_eq!(labels[50], -1, "outlier is noise");
    let (a, b) = (labels[0], labels[25]);
    assert!(a >= 0 && b >= 0 && a != b, "{labels:?}");
    assert!(labels[..25].iter().all(|&l| l == a || l == -1));
    assert!(labels[25..50].iter().all(|&l| l == b || l == -1));
}

/// The shortcuts of step 2 give the same labels as scanning every point in every round, on
/// clip-like data with clusters of different spreads, scattered points and exact duplicates
/// (distance ties).
#[test]
fn pruning_is_exact() {
    struct Both(Vec<f32>, usize, usize, usize);
    impl ComputeTask for Both {
        type Output = (Vec<i32>, Vec<i32>);
        fn run(self, client: Client) -> Self::Output {
            let points = DevicePoints::upload(&client, &self.0, self.1, self.2);
            let pruned = spanning_tree_labels(&client, &points, self.3, false, true, &mut |_, _| {});
            let full = spanning_tree_labels(&client, &points, self.3, false, false, &mut |_, _| {});
            (pruned, full)
        }
    }
    let Ok(target) = ComputeTarget::from_env() else { return };
    let (n, d, mcs) = (3_000usize, 61usize, 20usize);
    let mut state = 0x2545_f491u32;
    let mut uniform = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut x = vec![0.0f32; n * d];
    for i in 0..n {
        let row = i * d;
        if i % 97 == 96 {
            x.copy_within(row - d..row, row);
            continue;
        }
        let (k, spread, amp) = if i % 23 == 0 {
            (0, 6.0, 0.0)
        } else {
            (i % 9, 0.1 + 0.08 * (i % 9) as f32, 1.0 + 0.3 * (i % 9) as f32)
        };
        for t in 0..d {
            let tau = (t as f32 - 20.0 - k as f32) / (2.0 + k as f32 * 0.5);
            x[row + t] = -amp * (-tau * tau).exp() + spread * uniform();
        }
    }
    let (pruned, full) = target.run(Both(x, n, d, mcs)).expect("target run");
    assert!(full.iter().any(|&l| l >= 0), "the data form clusters");
    assert_eq!(pruned, full, "pruned and full Borůvka disagree");
}

#[test]
fn device_matches_host_reference() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    // Three blobs of different spreads in 5 dimensions, plus scattered points
    let (n, d, mcs) = (240usize, 5usize, 8usize);
    let mut state = 0x9e37_79b9u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let x: Vec<f32> = (0..n)
        .flat_map(|i| {
            let (centre, spread) = match i % 4 {
                0 => (0.0, 1.0),
                1 => (10.0, 0.5),
                2 => (-12.0, 2.0),
                _ => (0.0, 40.0),
            };
            (0..d).map(|_| centre + spread * next()).collect::<Vec<_>>()
        })
        .collect();
    let host_edges = spanning_tree_host(&x, n, d, mcs);
    let want = labels_from_spanning_tree(n, mcs, host_edges, false);
    let got = target.run(Labels(x.clone(), n, d, mcs)).expect("target run");
    // Equal mutual-reachability weights are common (`max(core_i, core_j, d) = core_i` for
    // every close neighbour with a smaller core distance): Prim (the host) and Borůvka (the
    // device) then pick different, equally minimal edges, and a point attached through a tie
    // may end up in a cluster in one tree and noise in the other. Every other point must agree.
    let tied = |p: usize| {
        let dist = |a: usize, b: usize| {
            x[a * d..(a + 1) * d]
                .iter()
                .zip(&x[b * d..(b + 1) * d])
                .map(|(u, v)| ((u - v) as f64).powi(2))
                .sum::<f64>()
        };
        let core = |a: usize| {
            let mut ds: Vec<f64> = (0..n).map(|b| dist(a, b)).collect();
            *ds.select_nth_unstable_by(mcs - 1, f64::total_cmp).1
        };
        let weights: Vec<f64> = (0..n).filter(|&j| j != p).map(|j| dist(p, j).max(core(p)).max(core(j))).collect();
        let lightest = weights.iter().copied().fold(f64::INFINITY, f64::min);
        weights.iter().filter(|&&w| w <= lightest * (1.0 + TIE_TOLERANCE)).count() > 1
    };
    for p in (0..n).filter(|&p| got[p] != want[p]) {
        assert!(tied(p), "point {p}: device label {} vs host {} without a tie", got[p], want[p]);
    }
}
