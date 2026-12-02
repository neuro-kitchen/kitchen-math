//! The run's device state and one mini-batch: assignment, split sums, the centre and mass update,
//! and revival (reading the masses only when a cluster needs it).

use super::*;

/// The run's device state: centres `[k, d]`, masses, the last epoch's sums and counts, the
/// labels, and the batch's split sums (allocated once).
pub(super) struct DeviceRun {
    pub(super) centres: Handle,
    pub(super) mass: Handle,
    pub(super) close_sums: Handle,
    pub(super) close_counts: Handle,
    pub(super) label: Handle,
    pub(super) sums: Handle,
    pub(super) counts: Handle,
    pub(super) k: usize,
    pub(super) d: usize,
}

impl DeviceRun {
    /// The masses on the host (`k` values).
    pub(super) fn masses(&self, client: &Client) -> Vec<f64> {
        buffer::download_prefix::<f32>(client, self.mass.clone(), self.k).into_iter().map(f64::from).collect()
    }

    /// Whether a mass is below `tau ·` the mean (one number read back).
    pub(super) fn revival_needed(&self, client: &Client, tau: f64) -> bool {
        let out = buffer::empty::<u32>(client, 1);
        let geom = LaunchGeometry::elementwise(client, 1);
        // SAFETY: `mass` holds `k` values, `out` one
        unsafe {
            revival_needed_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(self.mass.clone(), self.k),
                BufferArg::from_raw_parts(out.clone(), 1),
                // A little above τ: the f32 check may only over-report, and then the f64 plan decides
                (tau * (1.0 + 1e-4)) as f32,
                self.k as u32,
            );
        }
        buffer::download_prefix::<u32>(client, out, 1)[0] != 0
    }

    /// Revives dead clusters: reads the masses; only when a cluster is revived, the centres too,
    /// and writes both back. The number revived.
    pub(super) fn revive(&mut self, client: &Client, tau: f64, rng: &mut Rng) -> usize {
        if tau <= 0.0 {
            return 0;
        }
        if !self.revival_needed(client, tau) {
            // The draws `plan_splits` would make, so the stream stays the reference's
            for _ in 0..self.k {
                rng.uniform();
            }
            return 0;
        }
        let mut mass = self.masses(client);
        let pairs = plan_splits(&mass, tau, rng);
        if pairs.is_empty() {
            return 0;
        }
        let (k, d) = (self.k, self.d);
        let mut centres: Vec<f64> =
            buffer::download_prefix::<f32>(client, self.centres.clone(), k * d).into_iter().map(f64::from).collect();
        apply_splits(&mut centres, &mut mass, d, &pairs);
        self.centres = buffer::upload(client, &centres.iter().map(|&v| v as f32).collect::<Vec<_>>());
        self.mass = buffer::upload(client, &mass.iter().map(|&v| v as f32).collect::<Vec<_>>());
        pairs.len()
    }

    /// One batch, all on the device: assign `[start, start + len)` of `shuffled`, sum per cluster,
    /// update the centres and masses with step `alpha` (and the closing sums when `close`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batch(
        &self,
        client: &Client,
        shuffled: &DevicePoints,
        start: usize,
        len: usize,
        alpha: f64,
        close: bool,
        way: Assign,
    ) {
        let (n, d, k) = (shuffled.n, self.d, self.k);
        if way.norm_identity(norm_identity::prefers_emeans(d, k)) {
            let dist = buffer::empty::<f32>(client, n);
            norm_identity::nearest(client, shuffled, &self.centres, k, start..start + len, &self.label, &dist);
        } else {
            original::batch_labels(client, shuffled, &self.centres, k, start, len, &self.label);
        }
        self.batch_update(client, shuffled, start, len, alpha, close);
    }

    /// The batch's per-cluster sums and the centre and mass update (the closing sums when `close`).
    pub(super) fn batch_update(
        &self,
        client: &Client,
        shuffled: &DevicePoints,
        start: usize,
        len: usize,
        alpha: f64,
        close: bool,
    ) {
        let (n, d, k) = (shuffled.n, self.d, self.k);
        let splits = len.div_ceil(SUM_SPLIT).max(1);
        let geom = LaunchGeometry::elementwise(client, splits * k * d);
        // SAFETY: `shuffled` holds `d · n`, `label` `n`; `sums` and `counts` were allocated for at
        // least `splits` splits (the most a batch of the run has)
        unsafe {
            batch_sums_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(shuffled.handle.clone(), d * n),
                BufferArg::from_raw_parts(self.label.clone(), n),
                BufferArg::from_raw_parts(self.sums.clone(), splits * k * d),
                BufferArg::from_raw_parts(self.counts.clone(), splits * k),
                n as u32,
                start as u32,
                len as u32,
                d as u32,
                k as u32,
                SUM_SPLIT as u32,
                splits as u32,
            );
        }
        let geom = LaunchGeometry::elementwise(client, k);
        // SAFETY: `sums` holds `splits · k · d`, `counts` `splits · k`; `centres`, `close_sums`
        // `k · d`; `mass`, `close_counts` `k` values
        unsafe {
            ema_update_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(self.sums.clone(), splits * k * d),
                BufferArg::from_raw_parts(self.counts.clone(), splits * k),
                BufferArg::from_raw_parts(self.centres.clone(), k * d),
                BufferArg::from_raw_parts(self.mass.clone(), k),
                BufferArg::from_raw_parts(self.close_sums.clone(), k * d),
                BufferArg::from_raw_parts(self.close_counts.clone(), k),
                k as u32,
                d as u32,
                splits as u32,
                alpha as f32,
                u32::from(close),
            );
        }
    }
}
