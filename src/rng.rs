//! Deterministic, seedable random number generation.
//!
//! Procedural generation lives and dies by reproducibility: the same seed must
//! produce the same world on every run. [`Rng`] is a small xoshiro256** generator
//! seeded through SplitMix64, with no global state.
//!
//! Every function that draws a number moves the generator forward, so the order of
//! the calls matters. To keep one part of a world from changing another, give each
//! part its own generator with [`Rng::from_coords`] or [`Rng::fork`].
//!
//! Not for passwords, keys or anything else that must be secret: the output can be
//! predicted.

/// A fast, deterministic pseudo-random number generator (xoshiro256**).
///
/// Rep invariant:
/// - the 4 state words are not all 0, or the generator would only return 0
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rng {
    s: [u64; 4],
}

/// SplitMix64: step the state and return 64 well-mixed bits. Turns similar seeds,
/// such as 1 and 2, into unrelated numbers.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Mix a world seed with any number of integer coordinates into a new seed.
///
/// Useful for chunked worlds: `Rng::new(hash_seed(world_seed, &[chunk_x, chunk_y]))`
/// gives every chunk its own stable stream regardless of generation order.
///
/// Parameters:
/// - seed: the world seed.
/// - parts: the coordinates, or any other numbers that identify the place.
///
/// Returns:
/// - The new seed.
///
/// Notes:
/// - The order of the parts matters: (1, 2) and (2, 1) give different seeds.
/// - Add an extra number to get separate streams for the same place, e.g. 0 for
///   terrain and 1 for loot.
///
/// Side Effects:
/// - None.
///
/// Complexity:
/// - Time: O(parts.len()).
pub fn hash_seed(seed: u64, parts: &[i64]) -> u64 {
    let mut state = seed;
    let mut out = splitmix64(&mut state);
    for &p in parts {
        state ^= (p as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        out ^= splitmix64(&mut state);
        // Rotating makes each part's effect depend on its position.
        out = out.rotate_left(27);
    }
    let mut finish = out;
    splitmix64(&mut finish)
}

impl Rng {
    // ##################################
    // Creating Generators
    // ##################################

    /// Create a generator from a seed.
    ///
    /// Parameters:
    /// - seed: any number, including 0.
    ///
    /// Returns:
    /// - The generator. The same seed always gives the same sequence of numbers.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut s = [0u64; 4];
        for x in s.iter_mut() {
            *x = splitmix64(&mut sm);
        }
        Rng { s }
    }

    /// Create a generator for a position in a world, e.g. a chunk or a tile.
    ///
    /// Parameters:
    /// - seed: the world seed.
    /// - coords: the position. See [`hash_seed`].
    ///
    /// Returns:
    /// - A generator that depends only on the seed and the position.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(coords.len()).
    pub fn from_coords(seed: u64, coords: &[i64]) -> Self {
        Rng::new(hash_seed(seed, coords))
    }

    // ##################################
    // Uniform Numbers
    // ##################################

    /// Get the next 64 random bits. Everything else here is built on this.
    ///
    /// Returns:
    /// - A uniform integer from 0 to 2^64 - 1.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Get the next 32 random bits.
    ///
    /// Returns:
    /// - A uniform integer from 0 to 2^32 - 1.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Get a random `f32` from 0 up to, but not including, 1.
    ///
    /// Returns:
    /// - A uniform number in `[0, 1)`.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn next_f32(&mut self) -> f32 {
        // An f32 holds 24 bits exactly. Using more could round up to 1.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Get a random `f64` from 0 up to, but not including, 1.
    ///
    /// Returns:
    /// - A uniform number in `[0, 1)`.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn next_f64(&mut self) -> f64 {
        // An f64 holds 53 bits exactly.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Get a random `f32` between two numbers.
    ///
    /// Parameters:
    /// - lo: lowest value.
    /// - hi: highest value.
    ///
    /// Returns:
    /// - A uniform number in `[lo, hi)`. Rounding can occasionally give hi itself.
    ///
    /// Preconditions:
    /// - `lo <= hi`. This is not checked.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Get a random integer below n. Good for picking an index.
    ///
    /// Parameters:
    /// - n: number of possible values.
    ///
    /// Returns:
    /// - A uniform integer from 0 to n - 1.
    ///
    /// Preconditions:
    /// - `n > 0`.
    ///
    /// Error Conditions:
    /// - Panics if n is 0.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "Rng::below called with n == 0");
        // Scale the 64 random bits down to the range. This is faster than a remainder,
        // and the bias is far too small to notice for any n a game would use.
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Get a random integer between two numbers.
    ///
    /// Parameters:
    /// - lo: lowest value.
    /// - hi: one more than the highest value.
    ///
    /// Returns:
    /// - A uniform integer from lo to hi - 1.
    ///
    /// Preconditions:
    /// - `lo < hi`.
    /// - `hi - lo` fits in an `i64`.
    ///
    /// Error Conditions:
    /// - Panics if the range is empty.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(hi > lo, "Rng::range_i64 called with an empty range");
        let span = (hi - lo) as u64;
        lo + ((self.next_u64() as u128 * span as u128) >> 64) as i64
    }

    /// Flip a weighted coin.
    ///
    /// Parameters:
    /// - p: probability of `true`. 0 or less is never, 1 or more is always.
    ///
    /// Returns:
    /// - `true` with probability p.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn chance(&mut self, p: f32) -> bool {
        self.next_f32() < p
    }

    // ##################################
    // Other Distributions
    // ##################################

    /// Get a random number from the standard normal distribution.
    ///
    /// Returns:
    /// - A number with mean 0 and standard deviation 1. Use `mean + std * rng.normal()`
    ///   for other values.
    ///
    /// Side Effects:
    /// - Advances the generator by two steps.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn normal(&mut self) -> f32 {
        // Box-Muller turns two uniform numbers into a normal one. 1 - u keeps the
        // number away from 0, where the log would be infinite.
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    /// Pick an index with probability proportional to its weight.
    ///
    /// Parameters:
    /// - weights: how likely each index is. They don't need to add up to 1.
    ///
    /// Returns:
    /// - The chosen index.
    /// - `None` if the slice is empty or has no weight above 0.
    ///
    /// Notes:
    /// - Negative, infinite and NaN weights count as 0.
    ///
    /// Side Effects:
    /// - Advances the generator by one step, unless the result is `None`.
    ///
    /// Complexity:
    /// - Time: O(weights.len()).
    pub fn weighted_index(&mut self, weights: &[f32]) -> Option<usize> {
        let clean = |w: f32| if w.is_finite() && w > 0.0 { w as f64 } else { 0.0 };
        let total: f64 = weights.iter().map(|&w| clean(w)).sum();
        if total <= 0.0 {
            return None;
        }
        // Walk along the weights until `target` of the total is used up.
        let mut target = self.next_f64() * total;
        let mut last = None;
        for (i, &w) in weights.iter().enumerate() {
            let w = clean(w);
            if w <= 0.0 {
                continue;
            }
            last = Some(i);
            if target < w {
                return Some(i);
            }
            target -= w;
        }
        // Rounding can leave a little of the target over. Use the last index that
        // has any weight.
        last
    }

    // ##################################
    // Working with Lists
    // ##################################

    /// Pick a random element of a slice.
    ///
    /// Parameters:
    /// - items: elements to pick from, all equally likely.
    ///
    /// Returns:
    /// - The chosen element, or `None` if the slice is empty.
    ///
    /// Side Effects:
    /// - Advances the generator by one step, unless the slice is empty.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            None
        } else {
            Some(&items[self.below(items.len())])
        }
    }

    /// Shuffle a slice in place with the Fisher-Yates algorithm.
    ///
    /// Parameters:
    /// - items: elements to shuffle.
    ///
    /// Postconditions:
    /// - items holds the same elements, with every order equally likely.
    ///
    /// Side Effects:
    /// - Changes the order of items.
    /// - Advances the generator by one step per element after the first.
    ///
    /// Complexity:
    /// - Time: O(items.len()).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    /// Split off a second generator and keep using this one.
    ///
    /// Useful for handing a generator to one part of the work, so that the number of
    /// values it draws doesn't affect the rest.
    ///
    /// Returns:
    /// - A new generator, seeded from this one.
    ///
    /// Side Effects:
    /// - Advances the generator by one step.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn fork(&mut self) -> Rng {
        Rng::new(self.next_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn floats_in_range() {
        let mut r = Rng::new(1);
        for _ in 0..10_000 {
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f));
            let g = r.range_f32(-3.0, 5.0);
            assert!((-3.0..5.0).contains(&g));
            let i = r.range_i64(-4, 4);
            assert!((-4..4).contains(&i));
        }
    }

    #[test]
    fn coords_are_stable_and_distinct() {
        assert_eq!(hash_seed(7, &[1, 2]), hash_seed(7, &[1, 2]));
        assert_ne!(hash_seed(7, &[1, 2]), hash_seed(7, &[2, 1]));
        assert_ne!(hash_seed(7, &[1, 2]), hash_seed(8, &[1, 2]));
    }

    #[test]
    fn weighted_index_respects_zero_weights() {
        let mut r = Rng::new(3);
        for _ in 0..1000 {
            let i = r.weighted_index(&[0.0, 1.0, 0.0, 2.0]).unwrap();
            assert!(i == 1 || i == 3);
        }
        assert_eq!(r.weighted_index(&[0.0, 0.0]), None);
    }

    #[test]
    fn normal_has_sane_moments() {
        let mut r = Rng::new(9);
        let n = 20_000;
        let xs: Vec<f32> = (0..n).map(|_| r.normal()).collect();
        let mean = xs.iter().sum::<f32>() / n as f32;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.1, "var {var}");
    }
}
