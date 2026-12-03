use super::*;

use crate::cluster::kmeans::{KMeansOptions, cluster_kmeans};
use crate::compute::{ComputeTarget, ComputeTask};

/// e-means through the norm identity (`d = 32`, `k = 128`, where `Auto` picks it: mini-batches
/// at any offset) reaches the original's inertia within rounding.
#[test]
fn norm_identity_batches_give_the_direct_run() {
    let (n, d, k) = (20_000usize, 32usize, 128usize);
    assert!(norm_identity::prefers_emeans(d, k));
    let v = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 9) % 10_000) as f32 / 1_000.0 - 5.0;
    let x: Vec<f32> = (0..n * d).map(|e| v(e) + (e / d % 40) as f32 * 4.0).collect();
    for target in ComputeTarget::for_tests() {
        let Ok(client) = target.client() else { continue };
        let points = DevicePoints::upload(&client, &x, n, d);
        let run = |assign| execute_emeans(&client, &points, k, &EMeansOptions { assign, ..Default::default() });
        let direct = run(Assign::Original).kmeans.inertia;
        let norms = run(Assign::NormIdentity).kmeans.inertia;
        assert!(
            (direct - norms).abs() <= 1e-2 * direct.abs().max(1.0),
            "{}: inertia {direct} vs {norms}",
            target.name()
        );
    }
}

fn sq_dist(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum()
}

/// e-means on the host in `f64`: the same shuffles, batches, updates and revivals as the
/// device (which keeps its state in `f32`).
fn emeans_host(x: &[f32], n: usize, d: usize, k: usize, options: &EMeansOptions) -> (Vec<f32>, Vec<usize>, f64) {
    assert!(matches!(options.init, EMeansInit::Random), "the host reference starts at random points");
    let recipe = emeans_recipe(n, d, k, options);
    let mut rng = Rng(options.seed);
    let mut centres: Vec<f64> = sample_distinct(n, k, &mut rng)
        .into_iter()
        .flat_map(|i| x[i * d..(i + 1) * d].iter().map(|&v| v as f64).collect::<Vec<_>>())
        .collect();
    let mut mass = vec![INIT_MASS; k];
    let tau = options.revival.unwrap_or(if d <= NO_REVIVAL_MAX_D { 0.0 } else { REVIVAL_THRESHOLD });
    let mut split_rng = Rng(options.seed ^ 0x5DEE_CE66_D1CE_4E5B);
    let epochs = epoch_rows(n, options.epochs);
    let mut t = 0;
    let (mut close_sums, mut close_counts) = (vec![0.0f64; k * d], vec![0usize; k]);
    for (e, &rows) in epochs.iter().enumerate() {
        let shuffle = Shuffle::new(n, &mut rng);
        let last = e + 1 == epochs.len();
        let mut start = 0;
        while start < rows {
            let len = recipe.batch_size.min(rows - start);
            // The device compares f32 distances to f32 centres
            let c32: Vec<f32> = centres.iter().map(|&v| v as f32).collect();
            let (mut sums, mut counts) = (vec![0.0f64; k * d], vec![0usize; k]);
            for j in start..start + len {
                let i = shuffle.index(j as u32, n as u32) as usize;
                let xi = &x[i * d..(i + 1) * d];
                let c = (0..k)
                    .map(|c| (c, xi.iter().zip(&c32[c * d..(c + 1) * d]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()))
                    .fold((0, f32::MAX), |b, c| if c.1 < b.1 { c } else { b })
                    .0;
                counts[c] += 1;
                for f in 0..d {
                    sums[c * d + f] += xi[f] as f64;
                }
            }
            let alpha = scheduled_alpha(recipe.alpha0, t, recipe.total_batches);
            for c in 0..k {
                let n_c = counts[c] as f64;
                let m = (1.0 - alpha) * mass[c] + alpha * n_c;
                if counts[c] > 0 {
                    for f in 0..d {
                        centres[c * d + f] += alpha * n_c / m * (sums[c * d + f] / n_c - centres[c * d + f]);
                    }
                }
                mass[c] = m;
            }
            if last {
                close_sums.iter_mut().zip(&sums).for_each(|(a, b)| *a += b);
                close_counts.iter_mut().zip(&counts).for_each(|(a, b)| *a += b);
            }
            t += 1;
            if t % REVIVAL_EVERY == 0 {
                // The device reads its masses as f32
                let m32: Vec<f64> = mass.iter().map(|&v| v as f32 as f64).collect();
                let pairs = plan_splits(&m32, tau, &mut split_rng);
                apply_splits(&mut centres, &mut mass, d, &pairs);
            }
            start += len;
        }
    }
    for c in 0..k {
        if close_counts[c] > 0 {
            for f in 0..d {
                centres[c * d + f] = close_sums[c * d + f] / close_counts[c] as f64;
            }
        }
    }
    let mut labels = vec![0; n];
    let mut inertia = 0.0;
    for i in 0..n {
        let xi = &x[i * d..(i + 1) * d];
        let (c, dist) = (0..k)
            .map(|c| (c, sq_dist(xi, &centres[c * d..(c + 1) * d])))
            .fold((0, f64::INFINITY), |b, c| if c.1 < b.1 { c } else { b });
        labels[i] = c;
        inertia += dist;
    }
    (centres.iter().map(|&v| v as f32).collect(), labels, inertia)
}

/// The epoch's shuffle is a permutation of `0..n`, for sizes on and off a power of two.
#[test]
fn the_shuffle_is_a_permutation() {
    for n in [1usize, 2, 3, 7, 64, 1000, 4097] {
        let s = Shuffle::new(n, &mut Rng(n as u64));
        let mut seen = vec![false; n];
        for j in 0..n {
            let i = s.index(j as u32, n as u32) as usize;
            assert!(i < n && !seen[i], "n {n}: {j} → {i}");
            seen[i] = true;
        }
    }
}

struct Gather(Vec<f32>, usize, usize, usize);
impl ComputeTask for Gather {
    type Output = (Vec<f32>, Vec<u32>);
    fn run(self, client: Client) -> Self::Output {
        let points = DevicePoints::upload(&client, &self.0, self.1, self.2);
        let shuffle = Shuffle::new(self.1, &mut Rng(9));
        let out = gather_shuffled(&client, &points, self.3, &shuffle);
        let want = (0..self.3 as u32).map(|j| shuffle.index(j, self.1 as u32)).collect();
        (buffer::download_prefix::<f32>(&client, out.handle, self.2 * self.3), want)
    }
}

/// The device's shuffle is the host's, bit for bit (a prefix, as a fractional epoch takes).
#[test]
fn the_device_shuffles_as_the_host() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let (n, d, m) = (1000usize, 3usize, 700usize);
    let x: Vec<f32> = (0..n * d).map(|v| v as f32).collect();
    let (got, index) = target.run(Gather(x.clone(), n, d, m)).expect("target run");
    for (j, &i) in index.iter().enumerate() {
        for f in 0..d {
            assert_eq!(got[f * m + j], x[i as usize * d + f], "position {j}, feature {f}");
        }
    }
}

/// `n` points around `k` well-apart centres in `d` dimensions (seeded).
fn blobs(n: usize, d: usize, k: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    (0..n).flat_map(|i| (0..d).map(|f| ((i % k) * 7 + f) as f32 + next()).collect::<Vec<_>>()).collect()
}

struct Fit(Vec<f32>, usize, usize, usize, EMeansOptions);
impl ComputeTask for Fit {
    type Output = EMeansResult;
    fn run(self, client: Client) -> Self::Output {
        cluster_emeans(&client, &self.0, self.1, self.2, self.3, &self.4)
    }
}

struct Lloyd(Vec<f32>, usize, usize, usize);
impl ComputeTask for Lloyd {
    type Output = KMeansResult;
    fn run(self, client: Client) -> Self::Output {
        cluster_kmeans(&client, &self.0, self.1, self.2, self.3, &KMeansOptions { seed: 1, ..Default::default() })
    }
}

/// The laws as the reference computes them (values from its Python, `n = 100000`).
#[test]
fn the_recipe_follows_the_reference_laws() {
    let throughput = emeans_recipe(100_000, 128, 1024, &EMeansOptions::default());
    assert_eq!(throughput.batch_size, 8192);
    assert!((throughput.alpha0 - 0.532876).abs() < 1e-5, "alpha0 {}", throughput.alpha0);
    let quality = emeans_recipe(100_000, 8, 1024, &EMeansOptions::default());
    assert_eq!(quality.batch_size, 1024);
    assert!((quality.alpha0 - 0.081955).abs() < 1e-5, "alpha0 {}", quality.alpha0);
    // Whole epochs, then a fraction runs a prefix of one more
    assert_eq!(epoch_rows(1000, 2.0), vec![1000, 1000]);
    assert_eq!(epoch_rows(1000, 1.5), vec![500, 1000]);
    assert_eq!(epoch_rows(1000, 0.25), vec![250]);
    // The step falls from α₀ to a tenth of it
    assert!((scheduled_alpha(0.5, 0, 100) - 0.5).abs() < 1e-12);
    assert!((scheduled_alpha(0.5, 100, 100) - 0.05).abs() < 1e-12);
}

#[test]
fn device_matches_host_reference() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    // Several batches per epoch and revivals (d > 2)
    let (n, d, k) = (5000usize, 6usize, 8usize);
    let x = blobs(n, d, k, 0x2545_f491);
    let options =
        EMeansOptions { epochs: 3.0, init: EMeansInit::Random, batch_size: Some(512), seed: 5, ..Default::default() };
    let (_, want_labels, want_inertia) = emeans_host(&x, n, d, k, &options);
    let got = target.run(Fit(x, n, d, k, options)).expect("target run");
    assert!(
        (got.kmeans.inertia - want_inertia).abs() <= 1e-3 * want_inertia,
        "inertia {} vs {}",
        got.kmeans.inertia,
        want_inertia
    );
    let mut map = vec![usize::MAX; k];
    for (&g, &w) in got.kmeans.labels.iter().zip(&want_labels) {
        assert!(map[g] == usize::MAX || map[g] == w, "partitions differ");
        map[g] = w;
    }
}

/// In the regime of the paper (many clusters in unstructured data), 3 epochs of e-means come
/// within 2 % of Lloyd's inertia (k-means++, 10 restarts). The reference implementation on the
/// same points: e-means 17,168–17,185 at 3 epochs, Lloyd at 25 iterations 17,265.
#[test]
fn many_clusters_as_well_as_lloyd() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let (n, d, k) = (20_000usize, 16usize, 64usize);
    let mut state = 0x2545_f491u32;
    let x: Vec<f32> = (0..n * d)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect();
    let e = target
        .run(Fit(
            x.clone(),
            n,
            d,
            k,
            EMeansOptions { epochs: 3.0, init: EMeansInit::Random, seed: 1, ..Default::default() },
        ))
        .expect("target run");
    let l = target.run(Lloyd(x, n, d, k)).expect("target run");
    assert!(e.kmeans.inertia <= 1.02 * l.inertia, "e-means {} vs Lloyd {}", e.kmeans.inertia, l.inertia);
}

/// Few, well-separated clusters: from random starts e-means can merge two blobs (the reference
/// does the same on these points: inertia 162,158–318,882 against Lloyd's 5,329), so a small
/// `k` starts from k-means++, which finds every blob.
#[test]
fn few_blobs_from_kmeans_plus_plus() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    let (n, d, k) = (8000usize, 8usize, 10usize);
    let x = blobs(n, d, k, 0x9e37_79b9);
    let e = target
        .run(Fit(
            x.clone(),
            n,
            d,
            k,
            EMeansOptions { epochs: 3.0, init: EMeansInit::PlusPlus, seed: 2, ..Default::default() },
        ))
        .expect("target run");
    let l = target.run(Lloyd(x, n, d, k)).expect("target run");
    assert!(e.kmeans.inertia <= 1.02 * l.inertia, "e-means {} vs Lloyd {}", e.kmeans.inertia, l.inertia);
    for block in 0..k {
        let first = e.kmeans.labels[block];
        assert!((0..n).filter(|i| i % k == block).all(|i| e.kmeans.labels[i] == first), "blob {block} split");
    }
}

struct Time(Vec<f32>, usize, usize, usize, bool);
impl ComputeTask for Time {
    type Output = (f64, f64);
    fn run(self, client: Client) -> Self::Output {
        let points = DevicePoints::upload(&client, &self.0, self.1, self.2);
        let t0 = std::time::Instant::now();
        let inertia = if self.4 {
            execute_emeans(
                &client,
                &points,
                self.3,
                &EMeansOptions { epochs: 3.0, init: EMeansInit::PlusPlus, seed: 1, ..Default::default() },
            )
            .kmeans
            .inertia
        } else {
            crate::cluster::kmeans::execute_kmeans(
                &client,
                &points,
                self.3,
                &KMeansOptions { seed: 1, ..Default::default() },
            )
            .inertia
        };
        (t0.elapsed().as_secs_f64(), inertia)
    }
}

/// Times k-means (k-means++, 10 restarts) against e-means (k-means++, 3 epochs) on the same
/// device points, at a kilosort-like small `k` and a larger one. Run by hand:
/// `cargo test -p dspk-synapse --release --lib emeans_against_kmeans_timings -- --ignored --nocapture`
#[test]
#[ignore]
fn emeans_against_kmeans_timings() {
    let Ok(target) = ComputeTarget::from_env() else { return };
    for (n, d, k) in [(50_000usize, 6usize, 6usize), (200_000, 16, 64), (500_000, 32, 256)] {
        let mut state = 0x2545_f491u32;
        let x: Vec<f32> = (0..n * d)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        // Warm the kernels (compilation and tuning out of the timings)
        let _ = target.run(Time(x[..2000 * d].to_vec(), 2000, d, k.min(20), true));
        let _ = target.run(Time(x[..2000 * d].to_vec(), 2000, d, k.min(20), false));
        let (te, ie) = target.run(Time(x.clone(), n, d, k, true)).expect("target run");
        let (tk, ik) = target.run(Time(x, n, d, k, false)).expect("target run");
        println!(
            "n {n} d {d} k {k}: e-means {te:.3} s (inertia {ie:.1}) · k-means {tk:.3} s (inertia {ik:.1}) · {:.1}× faster, inertia {:+.2} %",
            tk / te,
            100.0 * (ie - ik) / ik
        );
    }
}
