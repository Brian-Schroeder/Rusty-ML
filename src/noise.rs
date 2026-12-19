//! Seeded gradient noise for terrain, moisture, temperature and other fields.
//!
//! Noise fields are the usual *inputs* to learned procgen models: feed height
//! and moisture from [`Perlin::fbm`] into an [`Mlp`](crate::Mlp) biome
//! classifier, for example.

use crate::rng::Rng;

/// 2D and 3D Perlin noise with a seeded permutation table.
///
/// Noise is smooth and random-looking: nearby points get similar values, and the
/// same point always gets the same value.
///
/// Rep invariant:
/// - `perm` holds the numbers 0 to 255 in shuffled order, twice in a row
#[derive(Clone, Debug)]
pub struct Perlin {
    /// The second copy saves wrapping the index when two lookups are added together.
    perm: [u8; 512],
}

/// Settings for fractal Brownian motion (layered noise).
///
/// Each layer (octave) is normally finer and weaker than the one before it. The
/// first layers give the overall shape and the later ones add detail.
///
/// Rep invariant:
/// - `gain > 0`, so that the layers don't cancel out. This is not checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fbm {
    /// Number of layers. 0 is treated as 1.
    pub octaves: u32,
    /// Frequency of the first layer (1 / feature size).
    pub frequency: f32,
    /// Frequency multiplier per octave. 2 doubles the detail each time.
    pub lacunarity: f32,
    /// Amplitude multiplier per octave. Higher values give rougher noise.
    pub gain: f32,
}

impl Default for Fbm {
    // Features about 50 units wide, with each octave twice as fine and half as strong.
    fn default() -> Self {
        Fbm { octaves: 5, frequency: 0.02, lacunarity: 2.0, gain: 0.5 }
    }
}

/// Perlin's smoothing curve, 6t^5 - 15t^4 + 10t^3. Its slope is 0 at both ends, so
/// no creases show up along the cell edges.
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Linear interpolation: a when t is 0, b when t is 1.
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

/// Dot product of (x, y) with one of 8 directions, picked by the hash.
fn grad2(hash: u8, x: f32, y: f32) -> f32 {
    match hash & 7 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x,
        5 => -x,
        6 => y,
        _ => -y,
    }
}

/// Dot product of (x, y, z) with one of the 12 edge directions of a cube, picked by
/// the hash. This is the bit trick from Perlin's reference code: 16 cases are cheaper
/// to pick than 12, so 4 of the directions are used twice.
fn grad3(hash: u8, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

impl Perlin {
    /// Create a noise field from a seed.
    ///
    /// Parameters:
    /// - seed: any number. Different seeds give different fields.
    ///
    /// Returns:
    /// - The noise generator. The same seed always gives the same one.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut p: Vec<u8> = (0..=255).collect();
        rng.shuffle(&mut p);
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Perlin { perm }
    }

    /// Look up the permutation table, wrapping the index to stay inside it.
    #[inline]
    fn p(&self, i: i32) -> u8 {
        self.perm[(i & 511) as usize]
    }

    // ##################################
    // Single-Layer Noise
    // ##################################

    /// Compute 2D Perlin noise at a point.
    ///
    /// Parameters:
    /// - x: horizontal position.
    /// - y: vertical position.
    ///
    /// Returns:
    /// - The noise value, from -1 to 1.
    ///
    /// Notes:
    /// - The value is always 0 where x and y are both whole numbers. Multiply tile
    ///   coordinates by a fraction such as 0.05 first, or use [`Perlin::fbm`].
    /// - The pattern repeats every 256 units in each direction.
    ///
    /// Preconditions:
    /// - x and y are finite.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn noise2(&self, x: f32, y: f32) -> f32 {
        // Split the position into a grid cell and an offset inside it.
        let (xf, yf) = (x.floor(), y.floor());
        let (xi, yi) = ((xf as i32) & 255, (yf as i32) & 255);
        let (x, y) = (x - xf, y - yf);
        let (u, v) = (fade(x), fade(y));
        // Hash the 4 corners of the cell. The first letter is the corner's x and the
        // second is its y: a is the lower side and b is the upper side.
        let aa = self.p(self.p(xi) as i32 + yi);
        let ab = self.p(self.p(xi) as i32 + yi + 1);
        let ba = self.p(self.p(xi + 1) as i32 + yi);
        let bb = self.p(self.p(xi + 1) as i32 + yi + 1);
        // Blend the corners along x, then along y.
        let x1 = lerp(grad2(aa, x, y), grad2(ba, x - 1.0, y), u);
        let x2 = lerp(grad2(ab, x, y - 1.0), grad2(bb, x - 1.0, y - 1.0), u);
        // Scale so the output fills [-1, 1] more evenly.
        (lerp(x1, x2, v) * 0.75).clamp(-1.0, 1.0)
    }

    /// Compute 3D Perlin noise at a point. Use z as time to animate a 2D field.
    ///
    /// Parameters:
    /// - x: horizontal position.
    /// - y: vertical position.
    /// - z: depth, or time.
    ///
    /// Returns:
    /// - The noise value, from -1 to 1.
    ///
    /// Notes:
    /// - The value is always 0 where x, y and z are all whole numbers.
    /// - The pattern repeats every 256 units in each direction.
    /// - `noise3(x, y, 0.0)` is a different field from `noise2(x, y)`.
    ///
    /// Preconditions:
    /// - x, y and z are finite.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn noise3(&self, x: f32, y: f32, z: f32) -> f32 {
        // Split the position into a grid cell and an offset inside it.
        let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
        let (xi, yi, zi) = ((xf as i32) & 255, (yf as i32) & 255, (zf as i32) & 255);
        let (x, y, z) = (x - xf, y - yf, z - zf);
        let (u, v, w) = (fade(x), fade(y), fade(z));
        // Hash the corners of the cell, one axis at a time.
        let a = self.p(xi) as i32 + yi;
        let aa = self.p(a) as i32 + zi;
        let ab = self.p(a + 1) as i32 + zi;
        let b = self.p(xi + 1) as i32 + yi;
        let ba = self.p(b) as i32 + zi;
        let bb = self.p(b + 1) as i32 + zi;
        // Blend the 8 corners along x, then along y, then along z.
        let r = lerp(
            lerp(
                lerp(grad3(self.p(aa), x, y, z), grad3(self.p(ba), x - 1.0, y, z), u),
                lerp(grad3(self.p(ab), x, y - 1.0, z), grad3(self.p(bb), x - 1.0, y - 1.0, z), u),
                v,
            ),
            lerp(
                lerp(grad3(self.p(aa + 1), x, y, z - 1.0), grad3(self.p(ba + 1), x - 1.0, y, z - 1.0), u),
                lerp(grad3(self.p(ab + 1), x, y - 1.0, z - 1.0), grad3(self.p(bb + 1), x - 1.0, y - 1.0, z - 1.0), u),
                v,
            ),
            w,
        );
        r.clamp(-1.0, 1.0)
    }

    // ##################################
    // Layered Noise
    // ##################################

    /// Compute layered 2D noise (fractal Brownian motion) at a point.
    ///
    /// Adds up several octaves of [`Perlin::noise2`], which looks much more like real
    /// terrain than a single layer.
    ///
    /// Parameters:
    /// - x: horizontal position, e.g. a tile's column.
    /// - y: vertical position, e.g. a tile's row.
    /// - cfg: number of layers and how they change. See [`Fbm`].
    ///
    /// Returns:
    /// - The noise value, from -1 to 1. Most values are near 0.
    ///
    /// Preconditions:
    /// - x and y are finite.
    /// - `cfg.gain > 0`.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(octaves).
    pub fn fbm(&self, x: f32, y: f32, cfg: &Fbm) -> f32 {
        let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, cfg.frequency, 0.0);
        for _ in 0..cfg.octaves.max(1) {
            sum += amp * self.noise2(x * freq, y * freq);
            norm += amp;
            amp *= cfg.gain;
            freq *= cfg.lacunarity;
        }
        // Dividing by the total amplitude keeps the result in the same range however
        // many octaves there are.
        sum / norm
    }

    /// Compute layered 2D noise as a number from 0 to 1. Handy for heights.
    ///
    /// Parameters:
    /// - x: horizontal position.
    /// - y: vertical position.
    /// - cfg: number of layers and how they change. See [`Fbm`].
    ///
    /// Returns:
    /// - The noise value, from 0 to 1. Most values are near 0.5.
    ///
    /// Preconditions:
    /// - x and y are finite.
    /// - `cfg.gain > 0`.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(octaves).
    pub fn fbm01(&self, x: f32, y: f32, cfg: &Fbm) -> f32 {
        (self.fbm(x, y, cfg) * 0.5 + 0.5).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_and_deterministic() {
        let a = Perlin::new(1);
        let b = Perlin::new(1);
        let c = Perlin::new(2);
        let mut differs = false;
        for i in 0..500 {
            let (x, y) = (i as f32 * 0.37, i as f32 * 0.91 - 40.0);
            let v = a.noise2(x, y);
            assert!((-1.0..=1.0).contains(&v));
            assert_eq!(v, b.noise2(x, y));
            differs |= v != c.noise2(x, y);
            let f = a.fbm01(x, y, &Fbm::default());
            assert!((0.0..=1.0).contains(&f));
            assert!((-1.0..=1.0).contains(&a.noise3(x, y, i as f32 * 0.1)));
        }
        assert!(differs);
    }

    #[test]
    fn zero_at_lattice_points() {
        let p = Perlin::new(3);
        assert_eq!(p.noise2(4.0, 7.0), 0.0);
    }

    #[test]
    fn has_variation() {
        let p = Perlin::new(5);
        let vals: Vec<f32> = (0..200).map(|i| p.fbm(i as f32, 13.0, &Fbm::default())).collect();
        let min = vals.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(max - min > 0.2);
    }
}
