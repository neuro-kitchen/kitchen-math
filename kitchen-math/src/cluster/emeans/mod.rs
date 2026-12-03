//! e-means: mini-batch k-means whose centres follow an exponential moving average of the batches'
//! per-cluster counts and sums, with the step annealed on a cosine and set, with the batch size, by
//! fitted scaling laws (Bessa et al., "e-means: outperforming k-means (in one-tenth the epochs)",
//! arXiv:2611.09501; the constants and the details below are those of the authors' reference,
//! faiss `contrib/e_means`). Same inputs and result as [`super::kmeans`], to compare them.
//!
//! Per run of `T` epochs (passes over the points in a fresh shuffle each), in batches of `B`:
//! - **Init**: `k` distinct points drawn at random (or k-means++), each with mass `N_j = 2⁻¹⁶`.
//! - **Batch**: assign each point to the nearest current centre; per cluster, its count `n_j` and
//!   the mean `m_j` of its points. With `α` the step and `γ = 1 − α`: `N_j ← γ N_j + α n_j`, and a
//!   cluster with points moves `c_j ← c_j + (α n_j / N_j)(m_j − c_j)` (the same as the EMA of sums
//!   over counts); one without keeps its position while its mass decays.
//! - **Step**: `α_t = α₀ (0.1 + 0.9 · ½(1 + cos(π t / M)))` over the `M` batches of the run.
//! - **Revival**, every 5 batches (not for `d ≤ 2`): clusters with `N_j < 0.1 · mean(N)` take the
//!   place of a donor drawn without replacement with probability ∝ `N` (Gumbel keys); donor and
//!   child split the donor's mass and sit at `c ⊙ (1 ∓ 10⁻⁴ s)`, `s = (+1, −1, +1, …)`.
//! - **Close**: each centre becomes the mean of the points assigned to it during the last epoch
//!   (centres without any keep their position).
//! - **Laws** (`n` points, `k` clusters): `B = C_B k^0.1347 n^0.8765 T^0.8133` rounded to a power of
//!   two (`C_B = 0.035134`, "throughput", for `d > 16`; an eighth of it, "quality", for `d ≤ 16`),
//!   capped at `n/2`; `α₀ = 0.8244 k^-0.4617 B^0.9003 n^-0.4498 T^-0.1057`, within `[10⁻⁴, 1]`.
//!
//! Unlike the reference, the result's labels and inertia are a final assignment to the closed
//! centres (as [`super::kmeans`] reports them), so the two can be compared on the same terms.
//!
//! Data stays on the device ([`DevicePoints`], uploaded once): the epoch's shuffle is a keyed
//! permutation computed per point (only four keys cross per epoch); the batch assignments and sums,
//! the EMA update of the centres and masses, the last epoch's sums and the closing means are
//! kernels on device buffers. A batch launches four kernels and transfers nothing but scalar
//! arguments. Revival reads the `k` masses every fifth batch, and the centres (written back with
//! the masses) only when a cluster is revived. The result reads the labels, the centres and one
//! sum (the inertia).

use crate::array::buffer;
use crate::compute::LaunchGeometry;
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::cluster::assign::{Assign, norm_identity, original};
use crate::cluster::kernels::emeans::{
    batch_sums_kernel, close_centres_kernel, ema_update_kernel, gather_centres_kernel, gather_shuffled_kernel,
    revival_needed_kernel,
};
use crate::cluster::kmeans::{KMeansResult, Rng, kmeans_plus_plus};
use crate::cluster::points::{DevicePoints, device_sum};
use crate::cluster::seeding::{Seeding, kmeans_plus_plus_device};

mod init;
mod recipe;
mod run;
mod split;
#[cfg(test)]
mod tests;

use init::*;
pub use recipe::emeans_recipe;
use recipe::*;
use run::*;
use split::*;

/// The reference's default epoch budget `T`.
pub const DEFAULT_EPOCHS: f64 = 5.0;
/// Initial mass of every centre (the paper: 10⁻¹⁰; the reference: 2⁻¹⁶).
const INIT_MASS: f64 = 1.0 / 65536.0;
/// The step's floor, as a fraction of `α₀`, at the end of the cosine.
const ALPHA_FLOOR: f64 = 0.1;
/// Revival: every this many batches, clusters below `REVIVAL_THRESHOLD · mean mass`.
const REVIVAL_EVERY: usize = 5;
const REVIVAL_THRESHOLD: f64 = 0.1;
/// No revival at or below this dimension (it cost held-out error on 2-D data in the reference).
const NO_REVIVAL_MAX_D: usize = 2;
/// Relative coordinate offset of a split's donor and child.
const SPLIT_EPSILON: f64 = 1e-4;
/// The quality batch law at or below this dimension, the throughput law above it.
const QUALITY_MAX_D: usize = 16;
/// Batch law `(C_B, b_k, b_n, b_T)`; quality is an eighth of throughput's coefficient.
const THROUGHPUT_LAW: (f64, f64, f64, f64) = (0.035134, 0.134749, 0.876473, 0.813344);
const QUALITY_LAW: (f64, f64, f64, f64) = (0.00439175, 0.134749, 0.876473, 0.813344);
/// Step law `(C_α, a_k, a_B, a_n, a_T)`.
const STEP_LAW: (f64, f64, f64, f64, f64) = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057);
/// Batch points each unit of the batch sums adds before the host adds the splits in `f64`.
const SUM_SPLIT: usize = 4096;

/// Which batch law sets the batch size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BatchLaw {
    /// Quality for `d ≤ 16`, throughput above (the reference's default).
    #[default]
    Auto,
    /// Larger batches: fewer updates per epoch.
    Throughput,
    /// Batches eight times smaller: more updates per epoch.
    Quality,
}

/// How the centres start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EMeansInit {
    /// `k` distinct points drawn at random (the paper's choice).
    Random,
    /// Greedy k-means++, as [`super::kmeans`]. The default: on well separated clusters random
    /// starts left up to 3 times the inertia (measured on cuda, 2026-12-02); it takes 1.1 to 3.5
    /// times as long.
    #[default]
    PlusPlus,
}

/// Options of [`cluster_emeans`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EMeansOptions {
    /// Epoch budget `T` (fractions run a prefix of one more shuffle).
    pub epochs: f64,
    /// Batch size `B` (`None`: the batch law).
    pub batch_size: Option<usize>,
    /// Initial step `α₀` (`None`: the step law at `B`).
    pub alpha0: Option<f64>,
    pub batch_law: BatchLaw,
    /// Revival threshold `τ` (`None`: 0.1, or none for `d ≤ 2`; `Some(0.0)`: never).
    pub revival: Option<f64>,
    pub init: EMeansInit,
    pub seed: u64,
    /// How each point's nearest centre is found ([`Assign::Auto`] by default).
    pub assign: Assign,
    /// Where k-means++ draws its seeds when `init` is [`EMeansInit::PlusPlus`].
    pub seeding: Seeding,
}

impl Default for EMeansOptions {
    fn default() -> Self {
        Self {
            epochs: DEFAULT_EPOCHS,
            batch_size: None,
            alpha0: None,
            batch_law: BatchLaw::Auto,
            revival: None,
            init: EMeansInit::default(),
            seed: 0,
            assign: Assign::Auto,
            seeding: Seeding::Auto,
        }
    }
}

/// The batch size and initial step a run uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EMeansRecipe {
    pub batch_size: usize,
    pub alpha0: f64,
    /// The batches of the whole run (`M`).
    pub total_batches: usize,
}

/// Result of [`cluster_emeans`]: as [`KMeansResult`], with the recipe used and the splits made.
#[derive(Debug, Clone, PartialEq)]
pub struct EMeansResult {
    pub kmeans: KMeansResult,
    pub recipe: EMeansRecipe,
    /// Dead clusters revived (donor splits).
    pub splits: usize,
}

/// e-means of host points `x` (`[n, d]` row-major) into `k` clusters (`k ≤ n`), uploaded once.
pub fn cluster_emeans(
    client: &Client,
    x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    options: &EMeansOptions,
) -> EMeansResult {
    execute_emeans(client, &DevicePoints::upload(client, x, n, d), k, options)
}

/// e-means of device points into `k` clusters (`k ≤ n`). See the module docs.
pub fn execute_emeans(client: &Client, points: &DevicePoints, k: usize, options: &EMeansOptions) -> EMeansResult {
    execute_emeans_with_progress(client, points, k, options, &mut |_, _| {})
}

/// [`execute_emeans`], calling `progress(done, total)` after each epoch.
pub fn execute_emeans_with_progress(
    client: &Client,
    points: &DevicePoints,
    k: usize,
    options: &EMeansOptions,
    progress: &mut dyn FnMut(u64, u64),
) -> EMeansResult {
    let (n, d) = (points.n, points.d);
    assert!(k >= 1 && k <= n, "emeans: need 1 ≤ k ≤ n");
    let recipe = emeans_recipe(n, d, k, options);
    let mut rng = Rng(options.seed);
    // Starting centres, on the device
    let centres = match options.init {
        EMeansInit::Random => {
            let index: Vec<u32> = sample_distinct(n, k, &mut rng).into_iter().map(|i| i as u32).collect();
            let centres = buffer::empty::<f32>(client, k * d);
            let geom = LaunchGeometry::elementwise(client, k * d);
            // SAFETY: `points` holds `d · n`, `index` `k` values (all < n), `centres` `k · d`
            unsafe {
                gather_centres_kernel::launch::<f32>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    BufferArg::from_raw_parts(points.handle.clone(), d * n),
                    BufferArg::from_raw_parts(buffer::upload(client, &index), k),
                    BufferArg::from_raw_parts(centres.clone(), k * d),
                    n as u32,
                    k as u32,
                    d as u32,
                );
            }
            centres
        }
        EMeansInit::PlusPlus => {
            let unreached = buffer::upload(client, &vec![f32::MAX; n]);
            let centres = if options.seeding.on_device() {
                kmeans_plus_plus_device(client, points, k, &unreached, &mut rng)
            } else {
                kmeans_plus_plus(client, points, k, &unreached, &mut rng)
            };
            buffer::upload(client, &centres)
        }
    };
    let epochs = epoch_rows(n, options.epochs);
    let max_splits = recipe.batch_size.min(n).div_ceil(SUM_SPLIT).max(1);
    let mut run = DeviceRun {
        centres,
        mass: buffer::upload(client, &vec![INIT_MASS as f32; k]),
        close_sums: buffer::upload(client, &vec![0.0f32; k * d]),
        close_counts: buffer::upload(client, &vec![0u32; k]),
        label: buffer::empty::<u32>(client, n),
        sums: buffer::empty::<f32>(client, max_splits * k * d),
        counts: buffer::empty::<u32>(client, max_splits * k),
        k,
        d,
    };
    let tau = options.revival.unwrap_or(if d <= NO_REVIVAL_MAX_D { 0.0 } else { REVIVAL_THRESHOLD });
    // Revival draws its own stream (independent of the shuffles)
    let mut split_rng = Rng(options.seed ^ 0x5DEE_CE66_D1CE_4E5B);
    let mut splits = 0;
    let mut t = 0usize;
    for (e, &rows) in epochs.iter().enumerate() {
        let shuffle = Shuffle::new(n, &mut rng);
        let shuffled = gather_shuffled(client, points, rows, &shuffle);
        let last = e + 1 == epochs.len();
        let mut start = 0;
        while start < rows {
            let len = recipe.batch_size.min(rows - start);
            run.batch(
                client,
                &shuffled,
                start,
                len,
                scheduled_alpha(recipe.alpha0, t, recipe.total_batches),
                last,
                options.assign,
            );
            t += 1;
            if t.is_multiple_of(REVIVAL_EVERY) {
                splits += run.revive(client, tau, &mut split_rng);
            }
            start += len;
        }
        progress(e as u64 + 1, epochs.len() as u64);
    }
    // Close, then the final assignment to the closed centres (labels and inertia as k-means)
    let geom = LaunchGeometry::elementwise(client, k * d);
    // SAFETY: `centres`, `close_sums` hold `k · d`, `close_counts` `k` values
    unsafe {
        close_centres_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(run.centres.clone(), k * d),
            BufferArg::from_raw_parts(run.close_sums.clone(), k * d),
            BufferArg::from_raw_parts(run.close_counts.clone(), k),
            k as u32,
            d as u32,
        );
    }
    let dist = buffer::empty::<f32>(client, n);
    if options.assign.norm_identity(norm_identity::prefers_emeans(d, k)) {
        norm_identity::nearest(client, points, &run.centres, k, 0..n, &run.label, &dist);
    } else {
        original::nearest(client, points, &run.centres, k, &run.label, &dist);
    }
    let inertia = device_sum(client, &dist, n);
    let labels = buffer::download_prefix::<u32>(client, run.label, n).into_iter().map(|l| l as usize).collect();
    let centers = buffer::download_prefix::<f32>(client, run.centres, k * d);
    EMeansResult { kmeans: KMeansResult { centers, labels, inertia }, recipe, splits }
}
