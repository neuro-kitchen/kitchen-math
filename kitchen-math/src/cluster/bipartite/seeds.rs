//! The k-means++ seeds of the subset clustering and value counts.

use super::*;

/// Greedy k-means++ seeds: per seed, `2 + ln k` candidates drawn by squared distance to the nearest
/// seed, all scored in one launch, the lowest potential kept (the first on ties). Everything stays on
/// the device: the uniforms of every draw are made on the host and uploaded once, each seed is five
/// queued launches (block sums, draws, potentials, pick, distance update) and the `k` seed indices
/// come back once at the end. Where every point already coincides with a seed, later draws repeat
/// points (their clusters stay empty and are dropped by the compaction).
pub(super) fn kmeans_plus_plus_seeds(client: &Client, points: &DevicePoints, k: usize, rng: &mut Rng) -> Vec<u32> {
    kmeans_plus_plus_seeds_blocked(client, points, k, rng, TRIAL_BLOCK)
}

pub(super) fn kmeans_plus_plus_seeds_blocked(
    client: &Client,
    points: &DevicePoints,
    k: usize,
    rng: &mut Rng,
    block: usize,
) -> Vec<u32> {
    let (n, d) = (points.n, points.d);
    let trials = 2 + (k as f64).ln() as usize;
    let blocks = n.div_ceil(block);
    let first = (rng.next_u64() % n as u64) as u32;
    let uniforms: Vec<f32> = (0..k * trials).map(|_| rng.uniform() as f32).collect();
    let uniforms = buffer::upload(client, &uniforms);
    let mut init = vec![first; k];
    init.iter_mut().skip(1).for_each(|s| *s = 0);
    let seeds = buffer::upload(client, &init);
    let chosen = buffer::upload(client, &[first]);
    let closest = buffer::upload(client, &vec![f32::MAX; n]);
    // Trial potentials: one unit per point, a partial sum per cube of `units` points
    let units = LaunchGeometry::per_row(client, 1, POTENTIAL_UNITS).cube_dim.x as usize;
    let cubes = n.div_ceil(units);
    let per_cube = LaunchGeometry::per_row(client, cubes, POTENTIAL_UNITS);
    let (sums, cand, partial) = (
        buffer::empty::<f32>(client, blocks),
        buffer::empty::<u32>(client, trials),
        buffer::empty::<f32>(client, trials * cubes),
    );
    let per_point = LaunchGeometry::elementwise(client, n);
    let per_block = LaunchGeometry::elementwise(client, blocks);
    let per_trial = LaunchGeometry::elementwise(client, trials);
    // Initial distance update for `first`
    // SAFETY: `points` holds `d · n`, `closest` `n`, `chosen` one value
    unsafe {
        closest_update_chosen_kernel::launch::<f32>(
            client,
            per_point.cube_count.clone(),
            per_point.cube_dim.clone(),
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(closest.clone(), n),
            BufferArg::from_raw_parts(chosen, 1),
            n as u32,
            d as u32,
        );
    }
    for s in 1..k {
        // SAFETY: `closest` holds `n`, `sums` `blocks`, `uniforms` `k · trials`, `cand` `trials`,
        // `partial` `trials · cubes`, `seeds` `k`
        unsafe {
            block_sums_kernel::launch::<f32>(
                client,
                per_block.cube_count.clone(),
                per_block.cube_dim.clone(),
                BufferArg::from_raw_parts(closest.clone(), n),
                BufferArg::from_raw_parts(sums.clone(), blocks),
                n as u32,
                block as u32,
                blocks as u32,
            );
            draw_candidates_kernel::launch::<f32>(
                client,
                per_trial.cube_count.clone(),
                per_trial.cube_dim.clone(),
                BufferArg::from_raw_parts(closest.clone(), n),
                BufferArg::from_raw_parts(sums.clone(), blocks),
                BufferArg::from_raw_parts(uniforms.clone(), k * trials),
                BufferArg::from_raw_parts(cand.clone(), trials),
                n as u32,
                block as u32,
                blocks as u32,
                trials as u32,
                s as u32,
            );
            trial_potentials_kernel::launch::<f32>(
                client,
                per_cube.cube_count.clone(),
                per_cube.cube_dim.clone(),
                BufferArg::from_raw_parts(points.handle.clone(), d * n),
                BufferArg::from_raw_parts(closest.clone(), n),
                BufferArg::from_raw_parts(cand.clone(), trials),
                BufferArg::from_raw_parts(partial.clone(), trials * cubes),
                n as u32,
                d as u32,
                cubes as u32,
                trials as u32,
                units as u32,
            );
            pick_and_update_closest_kernel::launch::<f32>(
                client,
                per_point.cube_count.clone(),
                per_point.cube_dim.clone(),
                BufferArg::from_raw_parts(points.handle.clone(), d * n),
                BufferArg::from_raw_parts(closest.clone(), n),
                BufferArg::from_raw_parts(partial.clone(), trials * cubes),
                BufferArg::from_raw_parts(cand.clone(), trials),
                BufferArg::from_raw_parts(seeds.clone(), k),
                n as u32,
                d as u32,
                trials as u32,
                cubes as u32,
                s as u32,
            );
        }
    }
    buffer::download_prefix::<u32>(client, seeds, k)
}

/// `counts[v]` of the `n` device values below `bins`.
pub(super) fn count_values(client: &Client, values: &Handle, n: usize, bins: usize) -> Handle {
    let counts = buffer::zeros::<u32>(client, bins);
    let geom = LaunchGeometry::elementwise(client, n);
    // SAFETY: `values` holds `n`, `counts` `bins` values
    unsafe {
        count_values_kernel::launch(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(values.clone(), n),
            BufferArg::from_raw_parts(counts.clone(), bins),
            n as u32,
            bins as u32,
        );
    }
    counts
}
