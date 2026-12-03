//! A run's starting points: the epochs' shuffles (a Feistel network, gathered on the device) and
//! the random distinct starting centres.

use super::*;

/// The epoch's shuffle: a Feistel network on `2 · half` bits with four round keys.
#[derive(Clone, Copy)]
pub(super) struct Shuffle {
    pub(super) half: u32,
    pub(super) mask: u32,
    pub(super) keys: [u32; 4],
}

impl Shuffle {
    /// The shuffle of `0..n` for one epoch (four keys from `rng`).
    pub(super) fn new(n: usize, rng: &mut Rng) -> Self {
        let bits = usize::BITS - (n.max(4) - 1).leading_zeros();
        let half = bits.div_ceil(2);
        let keys = [rng.next_u64() as u32, rng.next_u64() as u32, rng.next_u64() as u32, rng.next_u64() as u32];
        Self { half, mask: (1u32 << half) - 1, keys }
    }

    /// Position `j` of the shuffle of `0..n` (the kernels' `shuffle_index`, bit for bit).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn index(&self, j: u32, n: u32) -> u32 {
        let mix = |x: u32, key: u32| {
            let mut h = x ^ key;
            h = h.wrapping_mul(0x9E37_79B1);
            h ^= h >> 15;
            h = h.wrapping_mul(0x85EB_CA6B);
            h ^ (h >> 13)
        };
        let mut x = j;
        loop {
            let (mut l, mut r) = (x >> self.half, x & self.mask);
            for key in self.keys {
                let t = l ^ (mix(r, key) & self.mask);
                l = r;
                r = t;
            }
            x = (l << self.half) | r;
            if x < n {
                return x;
            }
        }
    }
}

/// `k` distinct indices of `0..n`, drawn from `rng` (a partial Fisher-Yates).
pub(super) fn sample_distinct(n: usize, k: usize, rng: &mut Rng) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = i + (rng.next_u64() % (n - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx.truncate(k);
    idx
}

/// The first `rows` points of the epoch's shuffle of `points`, gathered on the device.
pub(super) fn gather_shuffled(client: &Client, points: &DevicePoints, rows: usize, shuffle: &Shuffle) -> DevicePoints {
    let (n, d) = (points.n, points.d);
    let out = buffer::empty::<f32>(client, d * rows);
    let geom = LaunchGeometry::elementwise(client, rows);
    let [k0, k1, k2, k3] = shuffle.keys;
    // SAFETY: `points` holds `d · n`, `out` `d · rows` values; the shuffle maps `0..rows` into `0..n`
    unsafe {
        gather_shuffled_kernel::launch::<f32>(
            client,
            geom.cube_count,
            geom.cube_dim,
            BufferArg::from_raw_parts(points.handle.clone(), d * n),
            BufferArg::from_raw_parts(out.clone(), d * rows),
            n as u32,
            rows as u32,
            d as u32,
            shuffle.half,
            shuffle.mask,
            k0,
            k1,
            k2,
            k3,
        );
    }
    DevicePoints { handle: out, n: rows, d }
}
