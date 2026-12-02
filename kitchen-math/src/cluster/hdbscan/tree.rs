//! The mutual-reachability minimum spanning tree, Borůvka rounds on the device.

use super::*;

/// Steps 1–3; `prune = false` scans every point in every round (the reference the shortcuts are
/// tested against).
pub(super) fn spanning_tree_labels(
    client: &Client,
    points: &DevicePoints,
    min_cluster_size: usize,
    allow_single: bool,
    prune: bool,
    progress: &mut dyn FnMut(u64, u64),
) -> Vec<i32> {
    let (n, d) = (points.n, points.d);
    let mcs = min_cluster_size.max(2);
    if n < mcs {
        return vec![-1; n];
    }
    let total = cluster_hdbscan_progress_total(n);
    let mut done = 0u64;
    let mut report = |done: u64| progress(done.min(total), total);

    // 1. Nearest neighbours: `list` = min_samples + 1 entries, core distance at min_samples − 1
    let list = mcs + 1;
    let best_d = buffer::filled::<f32>(client, n * list, f32::MAX);
    let best_j = buffer::zeros::<u32>(client, n * list);
    let core = buffer::empty::<f32>(client, n);
    let geom = LaunchGeometry::tiles(client, n, shared_bytes_per_unit(d));
    let units = geom.cube_dim.x;
    Launches::new(n, n, d, units as usize).run(
        client,
        |j0, j1| {
            // SAFETY: `points` holds `d · n`, `best_d` / `best_j` `n · list`, `core` `n` values
            unsafe {
                knn_tile_kernel::launch::<f32>(
                    client,
                    geom.cube_count.clone(),
                    geom.cube_dim.clone(),
                    BufferArg::from_raw_parts(points.handle.clone(), d * n),
                    BufferArg::from_raw_parts(best_d.clone(), n * list),
                    BufferArg::from_raw_parts(best_j.clone(), n * list),
                    BufferArg::from_raw_parts(core.clone(), n),
                    n as u32,
                    j0 as u32,
                    j1 as u32,
                    d as u32,
                    list as u32,
                    (mcs - 1) as u32,
                    units,
                );
            }
        },
        |c| {
            done += c as u64;
            report(done);
        },
    );
    let core_host = buffer::download::<f32>(client, core.clone());

    // 2. Borůvka over the mutual-reachability graph
    let mut parent: Vec<usize> = (0..n).collect();
    pub(super) fn root(parent: &mut [usize], mut a: usize) -> usize {
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        a
    }
    let (cand_w, cand_j, resolved) =
        (buffer::empty::<f32>(client, n), buffer::empty::<u32>(client, n), buffer::empty::<u32>(client, n));
    let (scan_w, scan_j) = (buffer::empty::<f32>(client, n), buffer::empty::<u32>(client, n));
    let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(n - 1);
    let mut component: Vec<u32> = (0..n as u32).collect();
    let mut round = 0u64;
    while edges.len() < n - 1 {
        let components = buffer::upload(client, &component);
        // Neighbour edges (all points, one launch)
        let geom_n = LaunchGeometry::elementwise(client, n);
        // SAFETY: the neighbour lists hold `n · list`, the other buffers `n` values
        unsafe {
            knn_candidate_kernel::launch::<f32>(
                client,
                geom_n.cube_count,
                geom_n.cube_dim,
                BufferArg::from_raw_parts(best_d.clone(), n * list),
                BufferArg::from_raw_parts(best_j.clone(), n * list),
                BufferArg::from_raw_parts(core.clone(), n),
                BufferArg::from_raw_parts(components.clone(), n),
                BufferArg::from_raw_parts(cand_w.clone(), n),
                BufferArg::from_raw_parts(cand_j.clone(), n),
                BufferArg::from_raw_parts(resolved.clone(), n),
                n as u32,
                list as u32,
                mcs as u32,
            );
        }
        let mut w = buffer::download::<f32>(client, cand_w.clone());
        let mut j = buffer::download::<u32>(client, cand_j.clone());
        let settled = buffer::download::<u32>(client, resolved.clone());

        // Points that must be scanned: not settled, and able to beat their component's bound
        let mut bound = vec![f32::INFINITY; n];
        for i in 0..n {
            if (j[i] as usize) < n {
                let c = component[i] as usize;
                bound[c] = bound[c].min(w[i]);
            }
        }
        let active: Vec<u32> = (0..n as u32)
            .filter(|&i| {
                let i = i as usize;
                !prune || (settled[i] == 0 && core_host[i] <= bound[component[i] as usize])
            })
            .collect();
        let m = active.len();
        if m > 0 {
            let active_handle = buffer::upload(client, &active);
            let geom_m = LaunchGeometry::tiles(client, m, shared_bytes_per_unit(d));
            let units_m = geom_m.cube_dim.x;
            Launches::new(n, m, d, units_m as usize).run(
                client,
                |j0, j1| {
                    // SAFETY: as in step 1; `active_handle`, `scan_w`, `scan_j` hold ≥ `m` values
                    unsafe {
                        cheapest_edge_tile_kernel::launch::<f32>(
                            client,
                            geom_m.cube_count.clone(),
                            geom_m.cube_dim.clone(),
                            BufferArg::from_raw_parts(points.handle.clone(), d * n),
                            BufferArg::from_raw_parts(core.clone(), n),
                            BufferArg::from_raw_parts(components.clone(), n),
                            BufferArg::from_raw_parts(active_handle.clone(), m),
                            BufferArg::from_raw_parts(scan_w.clone(), m),
                            BufferArg::from_raw_parts(scan_j.clone(), m),
                            n as u32,
                            m as u32,
                            j0 as u32,
                            j1 as u32,
                            u32::from(j0 == 0),
                            d as u32,
                            units_m,
                        );
                    }
                },
                |c| {
                    done += c as u64 * m as u64 / n as u64;
                    report(done);
                },
            );
            let sw = buffer::download_prefix::<f32>(client, scan_w.clone(), m);
            let sj = buffer::download_prefix::<u32>(client, scan_j.clone(), m);
            for (a, &i) in active.iter().enumerate() {
                w[i as usize] = sw[a];
                j[i as usize] = sj[a];
            }
        }
        // The skipped share of this round is done
        round += 1;
        done = round * n as u64 + n as u64;
        report(done);

        // Each component's cheapest edge, under the total order (weight, lower index, higher index)
        let mut cheapest: Vec<Option<(f32, usize, usize)>> = vec![None; n];
        for i in 0..n {
            if j[i] as usize >= n {
                continue;
            }
            let (lo, hi) = (i.min(j[i] as usize), i.max(j[i] as usize));
            let slot = &mut cheapest[component[i] as usize];
            let better = slot.is_none_or(|(bw, blo, bhi)| (w[i], lo, hi) < (bw, blo, bhi));
            if better {
                *slot = Some((w[i], lo, hi));
            }
        }
        let before = edges.len();
        for (weight, a, b) in cheapest.into_iter().flatten() {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
                edges.push((a, b, (weight as f64).sqrt()));
            }
        }
        assert!(edges.len() > before, "hdbscan: Borůvka round added no edge");
        for (i, c) in component.iter_mut().enumerate() {
            *c = root(&mut parent, i) as u32;
        }
    }
    report(total);
    labels_from_spanning_tree(n, mcs, edges, allow_single)
}
