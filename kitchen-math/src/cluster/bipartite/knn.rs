//! k nearest neighbours between two point sets, by blocks of matmul dots.

use super::*;

pub(super) fn launch_norms(client: &Client, points: &DevicePoints) -> Handle {
    let (n, d) = (points.n, points.d);
    let out = buffer::empty::<f32>(client, n);
    let geom = LaunchGeometry::elementwise(client, n);
    // SAFETY: `points` holds `d · n` values, `out` `n`
    unsafe {
        sq_norms_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
            d as u32,
        );
    }
    out
}

/// The `k` nearest `right` points of every `left` point (`[n_left · k]` indices into `right`,
/// nearest first). `right_ids[j]` is right point `j`'s index among the left points, so a point is
/// not its own neighbour ([`NO_LABEL`] for right points that are none of them). Needs
/// `k ≤ right.n` (`k < right.n` when the right points are a subset of the left ones).
pub fn execute_nearest_neighbours(
    client: &Client,
    left: &DevicePoints,
    right: &DevicePoints,
    right_ids: &[u32],
    k: usize,
) -> Handle {
    let (n, m, d) = (left.n, right.n, left.d);
    assert_eq!(right.d, d, "nearest_neighbours: feature counts differ");
    assert_eq!(right_ids.len(), m, "nearest_neighbours: one id per right point");
    assert!(k >= 1 && k <= m, "nearest_neighbours: need 1 ≤ k ≤ right points");
    let nb = buffer::empty::<u32>(client, n * k);
    let (left_norms, right_norms) = (launch_norms(client, left), launch_norms(client, right));
    let ids = buffer::upload(client, right_ids);
    let chunk = ((MAX_CHUNK_DOTS / m.max(1)) / CHUNK_ROWS_ALIGN * CHUNK_ROWS_ALIGN)
        .max(CHUNK_ROWS_ALIGN)
        .min(n.next_multiple_of(CHUNK_ROWS_ALIGN));
    let dots = buffer::empty::<f32>(client, chunk * m);
    // X is the transpose of the feature-major `[d, n]` buffer; Yᵀ is the right points as stored
    let lhs_all = MatrixView::row_major(&left.handle, d * n, d, n);
    let rhs = MatrixView::row_major(&right.handle, d * m, d, m);
    let mut row0 = 0;
    while row0 < n {
        let rows = chunk.min(n - row0);
        let lhs = lhs_all.columns(row0..row0 + rows).transposed();
        matmul::<f32>(client, &lhs, &rhs, &dots, rows * m);
        let geom = LaunchGeometry::elementwise(client, rows);
        // SAFETY: `dots` holds `rows · m`, the norms `n` / `m`, `ids` `m`, `nb` `n · k` values
        unsafe {
            select_neighbours_kernel::launch::<f32>(
                client,
                geom.cube_count,
                geom.cube_dim,
                BufferArg::from_raw_parts(dots.clone(), rows * m),
                BufferArg::from_raw_parts(left_norms.clone(), n),
                BufferArg::from_raw_parts(right_norms.clone(), m),
                BufferArg::from_raw_parts(ids.clone(), m),
                BufferArg::from_raw_parts(nb.clone(), n * k),
                row0 as u32,
                rows as u32,
                m as u32,
                k as u32,
            );
        }
        row0 += rows;
    }
    nb
}
