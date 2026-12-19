//! Seeded gradient noise for terrain, moisture, temperature and other fields.
//!
//! Noise fields are the usual *inputs* to learned procgen models: feed height
//! and moisture from [`Perlin::fbm`] into an [`Mlp`](crate::Mlp) biome
//! classifier, for example.

use crate::rng::Rng;

/// 2D and 3D Perlin noise with a seeded permutation table.
#[derive(Clone, Debug)]
pub struct Perlin {
    perm: [u8; 512],
}

/// Settings for fractal Brownian motion (layered noise).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fbm {
    pub octaves: u32,
    /// Base frequency (1 / feature size).
    pub frequency: f32,
    /// Frequency multiplier per octave.
    pub lacunarity: f32,
    /// Amplitude multiplier per octave.
    pub gain: f32,
}

impl Default for Fbm {
    fn default() -> Self {
        Fbm { octaves: 5, frequency: 0.02, lacunarity: 2.0, gain: 0.5 }
    }
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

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

    #[inline]
    fn p(&self, i: i32) -> u8 {
        self.perm[(i & 511) as usize]
    }

    /// 2D noise, roughly in `[-1, 1]`.
    pub fn noise2(&self, x: f32, y: f32) -> f32 {
        let (xf, yf) = (x.floor(), y.floor());
        let (xi, yi) = ((xf as i32) & 255, (yf as i32) & 255);
        let (x, y) = (x - xf, y - yf);
        let (u, v) = (fade(x), fade(y));
        let aa = self.p(self.p(xi) as i32 + yi);
        let ab = self.p(self.p(xi) as i32 + yi + 1);
        let ba = self.p(self.p(xi + 1) as i32 + yi);
        let bb = self.p(self.p(xi + 1) as i32 + yi + 1);
        let x1 = lerp(grad2(aa, x, y), grad2(ba, x - 1.0, y), u);
        let x2 = lerp(grad2(ab, x, y - 1.0), grad2(bb, x - 1.0, y - 1.0), u);
        // Scale so the output fills [-1, 1] more evenly.
        (lerp(x1, x2, v) * 0.75).clamp(-1.0, 1.0)
    }

    /// 3D noise, roughly in `[-1, 1]`. Use z as time to animate a 2D field.
    pub fn noise3(&self, x: f32, y: f32, z: f32) -> f32 {
        let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
        let (xi, yi, zi) = ((xf as i32) & 255, (yf as i32) & 255, (zf as i32) & 255);
        let (x, y, z) = (x - xf, y - yf, z - zf);
        let (u, v, w) = (fade(x), fade(y), fade(z));
        let a = self.p(xi) as i32 + yi;
        let aa = self.p(a) as i32 + zi;
        let ab = self.p(a + 1) as i32 + zi;
        let b = self.p(xi + 1) as i32 + yi;
        let ba = self.p(b) as i32 + zi;
        let bb = self.p(b + 1) as i32 + zi;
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

    /// Layered 2D noise, normalised to roughly `[-1, 1]`.
    pub fn fbm(&self, x: f32, y: f32, cfg: &Fbm) -> f32 {
        let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, cfg.frequency, 0.0);
        for _ in 0..cfg.octaves.max(1) {
            sum += amp * self.noise2(x * freq, y * freq);
            norm += amp;
            amp *= cfg.gain;
            freq *= cfg.lacunarity;
        }
        sum / norm
    }

    /// Layered 2D noise remapped to `[0, 1]`.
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
