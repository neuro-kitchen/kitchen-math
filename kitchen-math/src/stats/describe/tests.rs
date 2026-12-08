//! Against R and NumPy / SciPy: quantile(type = 7), bw.nrd0, gaussian_kde, ecdf, density's area.

use super::*;

#[test]
fn moments_and_quantiles_match_numpy() {
    let x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    assert_eq!(mean(&x), 5.0);
    assert!((variance(&x) - 32.0 / 7.0).abs() < 1e-12);
    let (m, sd) = mean_sd(&x);
    assert!((m - 5.0).abs() < 1e-12 && (sd - (32.0f64 / 7.0).sqrt()).abs() < 1e-12);
    // numpy.quantile([2,4,4,4,5,5,7,9], [0, .25, .5, .9, 1])
    for (p, want) in [(0.0, 2.0), (0.25, 4.0), (0.5, 4.5), (0.9, 7.6), (1.0, 9.0)] {
        assert!((quantile_sorted(&x, p) - want).abs() < 1e-12, "p {p}");
    }
    assert!(quantile_sorted(&[], 0.5).is_nan());
    let b = box_stats(&[1.0, 2.0, 3.0, 4.0, 100.0]).unwrap();
    assert_eq!((b.low, b.high, b.outliers), (1.0, 4.0, vec![100.0]));
    assert_eq!(sorted_finite(&[3.0, f64::NAN, 1.0]), vec![1.0, 3.0]);
}

#[test]
fn histograms_count_every_finite_value() {
    let (min, max, counts) = histogram(&[Some(0.0), None, Some(1.0), Some(f64::NAN), Some(0.5)], 2).unwrap();
    assert_eq!((min, max, counts), (0.0, 1.0, vec![1, 2]));
    assert!(histogram(&[None], 3).is_none());
    assert_eq!(bin_counts(&[-1.0, 0.0, 0.25, 0.99, 1.0, 2.0], 0.0, 1.0, 4), vec![1, 1, 0, 2]);
}

#[test]
fn bandwidths_match_r_and_scipy() {
    // R: bw.nrd0(1:10) = 1.719286
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    assert!((bandwidth::silverman(&x) - 1.719_286).abs() < 1e-5);
    // SciPy: gaussian_kde(1..10).factor * std(ddof=1) = 10^-0.2 * 3.02765 = 1.910310
    assert!((bandwidth::scott(&x) - 1.910_310).abs() < 1e-5);
}

#[test]
fn densities_integrate_to_one() {
    let x = [1.0, 2.0, 2.5, 3.0, 7.0];
    let bw = bandwidth::silverman(&x);
    let (lo, hi) = density::support(&x, bw);
    let d = density::gaussian(&x, bw, lo, hi, 512);
    let area: f64 = d.iter().map(|p| p.1).sum::<f64>() * (hi - lo) / 511.0;
    assert!((area - 1.0).abs() < 0.01, "area {area}");
    let grid = density::gaussian_2d(&[(0.0, 0.0), (1.0, 1.0)], (0.3, 0.3), (-2.0, 3.0), (-2.0, 3.0), 50, 50);
    let area2: f64 = grid.iter().sum::<f64>() * 0.1 * 0.1;
    assert!((area2 - 1.0).abs() < 1e-6, "{area2}");
}

#[test]
fn ecdf_steps_through_ties() {
    let s = ecdf::steps(&[1.0, 2.0, 2.0, 3.0]);
    assert_eq!(s.first(), Some(&(1.0, 0.0)));
    assert_eq!(s.last(), Some(&(3.0, 1.0)));
    assert!(s.contains(&(2.0, 0.75)));
    assert_eq!(ecdf::at(&[1.0, 2.0, 2.0, 3.0], 2.0), 0.75);
}
