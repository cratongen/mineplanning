/// Single SplitMix64 finalizer step.
#[inline]
pub const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic float in `[0, 1)` from a 64-bit integer via SplitMix64.
#[inline]
pub fn splitmix64_unit(z: u64) -> f64 {
    (splitmix64_mix(z) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// SplitMix64 expands one seed into the four words [`Xoshiro256PlusPlus`] stores.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64_mix(self.state)
    }
}

/// xoshiro256++. One stream per `(seed, index)` so Monte Carlo draws do not
/// share a mutable generator.
#[derive(Clone, Debug)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    #[inline]
    pub fn seed(seed: u64) -> Self {
        let mut mix = SplitMix64::new(seed);
        Self {
            s: [
                mix.next_u64(),
                mix.next_u64(),
                mix.next_u64(),
                mix.next_u64(),
            ],
        }
    }

    /// Independent stream for one numbered draw. `index` is mixed into the seed
    /// before SplitMix64 runs, so stream `i` does not depend on stream `i - 1`.
    #[inline]
    pub fn stream(seed: u64, index: u64) -> Self {
        Self::seed(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::Xoshiro256PlusPlus;

    #[test]
    fn same_seed_repeats_and_other_seeds_differ() {
        let mut a = Xoshiro256PlusPlus::seed(20261119);
        let mut b = Xoshiro256PlusPlus::seed(20261119);
        let mut c = Xoshiro256PlusPlus::seed(7);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a[0], c.next_u64());
        let s0 = Xoshiro256PlusPlus::stream(1, 0).next_u64();
        let s1 = Xoshiro256PlusPlus::stream(1, 1).next_u64();
        assert_ne!(s0, s1);
    }
}
