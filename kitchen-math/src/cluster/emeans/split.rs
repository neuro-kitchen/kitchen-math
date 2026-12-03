//! Revival: clusters whose mass fell below `τ ·` the mean take the place of donors, each donor
//! split in two.

use super::*;

/// Dead clusters to revive and their donors, from the masses: the clusters below `τ · mean mass`
/// take the place of donors drawn without replacement ∝ mass (Gumbel keys on one uniform per
/// cluster, all drawn as the reference does). Pairs `(donor, revived)`.
pub(super) fn plan_splits(mass: &[f64], tau: f64, rng: &mut Rng) -> Vec<(usize, usize)> {
    let k = mass.len();
    if tau <= 0.0 {
        return Vec::new();
    }
    let threshold = tau * mass.iter().sum::<f64>() / k as f64;
    let unused: Vec<usize> = (0..k).filter(|&c| mass[c] < threshold).collect();
    let uniform: Vec<f64> = (0..k).map(|_| rng.uniform().max(f64::MIN_POSITIVE)).collect();
    let mut donors: Vec<(f64, usize)> = (0..k)
        .filter(|&c| mass[c] >= threshold && mass[c] > 0.0)
        .map(|c| (mass[c].ln() - (-uniform[c].ln()).ln(), c))
        .collect();
    donors.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    donors.into_iter().map(|(_, c)| c).zip(unused).collect()
}

/// Splits each donor of `pairs` with its revived cluster: the two share the donor's mass and sit
/// at `c ⊙ (1 ∓ 10⁻⁴ s)`, `s = (+1, −1, …)`; a zero donor moves the child's first coordinate by one
/// `f32` step so the two differ. `centres` is `[k, d]`.
pub(super) fn apply_splits(centres: &mut [f64], mass: &mut [f64], d: usize, pairs: &[(usize, usize)]) {
    for &(source, target) in pairs {
        let half = mass[source] / 2.0;
        for f in 0..d {
            let s = if f % 2 == 0 { 1.0 } else { -1.0 };
            let c = centres[source * d + f];
            centres[source * d + f] = c * (1.0 - SPLIT_EPSILON * s);
            centres[target * d + f] = c * (1.0 + SPLIT_EPSILON * s);
        }
        if d > 0 && (0..d).all(|f| centres[source * d + f] == centres[target * d + f]) {
            let v = centres[target * d] as f32;
            centres[target * d] = f32::from_bits(if v >= 0.0 { v.to_bits() + 1 } else { v.to_bits() - 1 }) as f64;
        }
        mass[source] = half;
        mass[target] = half;
    }
}
