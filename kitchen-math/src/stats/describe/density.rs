//! Gaussian kernel density estimates: density curves, violins (1-D), contours (2-D).

/// The density of ascending `sorted` at `points` evenly spaced values from `lo` to `hi` with
/// bandwidth `bw`: `(x, density)` pairs integrating to 1 over the line.
pub fn gaussian(sorted: &[f64], bw: f64, lo: f64, hi: f64, points: usize) -> Vec<(f64, f64)> {
    let points = points.max(2);
    let n = sorted.len().max(1) as f64;
    let norm = 1.0 / (n * bw * (2.0 * std::f64::consts::PI).sqrt());
    let step = (hi - lo) / (points - 1) as f64;
    // Only values within 6 bandwidths count (the rest add less than 1e-8 each)
    let reach = 6.0 * bw;
    (0..points)
        .map(|i| {
            let x = lo + i as f64 * step;
            let (a, b) = (sorted.partition_point(|&v| v < x - reach), sorted.partition_point(|&v| v <= x + reach));
            let d: f64 = sorted[a..b].iter().map(|&v| (-0.5 * ((x - v) / bw).powi(2)).exp()).sum();
            (x, d * norm)
        })
        .collect()
}

/// The range a density is drawn over: the data's, three bandwidths wider on each side (R's
/// `cut = 3`), so the tails reach zero.
pub fn support(sorted: &[f64], bw: f64) -> (f64, f64) {
    (sorted[0] - 3.0 * bw, sorted[sorted.len() - 1] + 3.0 * bw)
}

/// A 2-D density on an `nx × ny` grid over `x × y` (row-major, row 0 at y's low end): points
/// binned, then a separable Gaussian of `bw` (data units per axis). Linear in the points, so a
/// million points take as long as their bins.
pub fn gaussian_2d(
    points: &[(f32, f32)],
    bw: (f64, f64),
    x: (f64, f64),
    y: (f64, f64),
    nx: usize,
    ny: usize,
) -> Vec<f64> {
    let (nx, ny) = (nx.max(2), ny.max(2));
    let mut grid = vec![0.0f64; nx * ny];
    let (dx, dy) = ((x.1 - x.0) / nx as f64, (y.1 - y.0) / ny as f64);
    for &(px, py) in points {
        let (i, j) = (((px as f64 - x.0) / dx).floor(), ((py as f64 - y.0) / dy).floor());
        if i >= 0.0 && j >= 0.0 && (i as usize) < nx && (j as usize) < ny {
            grid[j as usize * nx + i as usize] += 1.0;
        }
    }
    blur(&mut grid, nx, ny, bw.0 / dx, true);
    blur(&mut grid, nx, ny, bw.1 / dy, false);
    let total: f64 = grid.iter().sum::<f64>() * dx * dy;
    if total > 0.0 {
        grid.iter_mut().for_each(|v| *v /= total);
    }
    grid
}

/// A Gaussian of `sigma` bins along rows (`along_x`) or columns.
fn blur(grid: &mut [f64], nx: usize, ny: usize, sigma: f64, along_x: bool) {
    let sigma = sigma.max(0.3);
    let r = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-r..=r).map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp()).collect();
    let (lines, len) = if along_x { (ny, nx) } else { (nx, ny) };
    let at = |line: usize, k: usize| if along_x { line * nx + k } else { k * nx + line };
    let mut row = vec![0.0f64; len];
    for line in 0..lines {
        for (k, v) in row.iter_mut().enumerate() {
            *v = grid[at(line, k)];
        }
        for k in 0..len {
            let mut acc = 0.0;
            for (o, w) in kernel.iter().enumerate() {
                let src = k as isize + o as isize - r;
                if src >= 0 && (src as usize) < len {
                    acc += w * row[src as usize];
                }
            }
            grid[at(line, k)] = acc;
        }
    }
}
