//! Wave Function Collapse that learns its rules from an example map.
//!
//! Paint (or type) a small sample level and pick a model:
//!
//! * [`WfcModel`] (simple tiled) records which tiles may touch, and how common
//!   each tile is. Fast; good for terrain and textures.
//! * [`OverlappingModel`] records every `N x N` window of the sample, so rooms,
//!   doors in walls and roads of fixed width survive. Slower; best for levels.
//!
//! Both build new maps of any size that obey the learned local rules, and both
//! accept fixed cells (an entrance, a boss room) through [`WfcOptions`].
//!
//! ```
//! use rusty_ml::{Rng, WfcModel};
//!
//! let sample: Vec<Vec<char>> = [
//!     "~~~~~~",
//!     "~...~~",
//!     "~.##.~",
//!     "~....~",
//!     "~~~~~~",
//! ].iter().map(|r| r.chars().collect()).collect();
//! let model = WfcModel::learn(&sample, false);
//! let map = model.generate(20, 10, &mut Rng::new(1)).unwrap();
//! assert_eq!(map.len(), 10);
//! assert_eq!(map[0].len(), 20);
//! ```

use crate::rng::Rng;
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

/// Up, right, down, left as (dx, dy) with y growing downwards.
const DIRS: [(i64, i64); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

fn opposite(d: usize) -> usize {
    (d + 2) % 4
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn empty(n: usize) -> Self {
        BitSet { words: vec![0; n.div_ceil(64)] }
    }
    fn full(n: usize) -> Self {
        let mut b = Self::empty(n);
        for i in 0..n {
            b.insert(i);
        }
        b
    }
    fn insert(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }
    fn contains(&self, i: usize) -> bool {
        self.words[i / 64] & (1 << (i % 64)) != 0
    }
    fn count(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
    fn union_with(&mut self, other: &BitSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }
    /// Intersects in place; returns true if anything was removed.
    fn intersect_with(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            let n = *a & b;
            changed |= n != *a;
            *a = n;
        }
        changed
    }
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(wi, &w)| (0..64).filter(move |b| w & (1u64 << b) != 0).map(move |b| wi * 64 + b))
    }
}

/// Why generation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WfcError {
    /// Every attempt ran into a cell with no legal tile.
    Contradiction { attempts: usize },
    /// A fixed cell used a tile the model has never seen.
    UnknownTile { x: usize, y: usize },
    /// A fixed cell lies outside the requested map.
    OutOfBounds { x: usize, y: usize },
}

impl fmt::Display for WfcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WfcError::Contradiction { attempts } => write!(f, "no valid map found after {attempts} attempts"),
            WfcError::UnknownTile { x, y } => write!(f, "fixed tile at ({x}, {y}) never appears in the sample"),
            WfcError::OutOfBounds { x, y } => write!(f, "fixed tile at ({x}, {y}) is outside the map"),
        }
    }
}

impl std::error::Error for WfcError {}

/// Options for [`WfcModel::generate_with`] and [`OverlappingModel::generate_with`].
#[derive(Clone, Debug)]
pub struct WfcOptions<T> {
    /// Cells forced to a tile before generation: `(x, y, tile)`.
    pub fixed: Vec<(usize, usize, T)>,
    /// Wrap the output at its edges (for tileable textures and looping maps).
    pub periodic: bool,
    /// Restarts allowed after a contradiction.
    pub attempts: usize,
}

impl<T> Default for WfcOptions<T> {
    fn default() -> Self {
        WfcOptions { fixed: Vec::new(), periodic: false, attempts: 20 }
    }
}

/// The solver shared by both models: per-state weights and, for each
/// direction, which states may sit next to which.
#[derive(Clone, Debug)]
struct Rules {
    weights: Vec<f32>,
    /// allowed[dir][state] = states that may appear in direction `dir` from `state`.
    allowed: [Vec<BitSet>; 4],
}

impl Rules {
    fn len(&self) -> usize {
        self.weights.len()
    }

    fn neighbor(x: usize, y: usize, d: usize, w: usize, h: usize, periodic: bool) -> Option<usize> {
        let (dx, dy) = DIRS[d];
        let (mut nx, mut ny) = (x as i64 + dx, y as i64 + dy);
        if periodic {
            nx = nx.rem_euclid(w as i64);
            ny = ny.rem_euclid(h as i64);
        } else if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
            return None;
        }
        Some(ny as usize * w + nx as usize)
    }

    fn propagate(&self, wave: &mut [BitSet], stack: &mut Vec<usize>, w: usize, h: usize, periodic: bool) -> bool {
        let n = self.len();
        while let Some(cell) = stack.pop() {
            let (x, y) = (cell % w, cell / w);
            for (d, allowed) in self.allowed.iter().enumerate() {
                let Some(nb) = Self::neighbor(x, y, d, w, h, periodic) else { continue };
                let mut possible = BitSet::empty(n);
                for t in wave[cell].iter() {
                    possible.union_with(&allowed[t]);
                }
                if wave[nb].intersect_with(&possible) {
                    if wave[nb].count() == 0 {
                        return false;
                    }
                    stack.push(nb);
                }
            }
        }
        true
    }

    /// Solves a `w x h` grid. `fixed` restricts cells to subsets of states.
    /// Returns one state per cell, row-major, or `None` on contradiction.
    fn solve(
        &self,
        w: usize,
        h: usize,
        fixed: &[(usize, BitSet)],
        periodic: bool,
        rng: &mut Rng,
    ) -> Option<Vec<usize>> {
        let n = self.len();
        if n == 0 {
            return None;
        }
        let mut wave = vec![BitSet::full(n); w * h];
        let mut stack = Vec::new();
        for (cell, set) in fixed {
            if wave[*cell].intersect_with(set) {
                if wave[*cell].count() == 0 {
                    return None;
                }
                stack.push(*cell);
            }
        }
        if !self.propagate(&mut wave, &mut stack, w, h, periodic) {
            return None;
        }

        loop {
            // Pick the undecided cell with the lowest entropy (noise breaks ties).
            let mut best: Option<(usize, f64)> = None;
            for (cell, options) in wave.iter().enumerate() {
                let count = options.count();
                if count == 0 {
                    return None;
                }
                if count == 1 {
                    continue;
                }
                let (mut sum, mut sum_log) = (0.0f64, 0.0f64);
                for t in options.iter() {
                    let wt = self.weights[t].max(1e-6) as f64;
                    sum += wt;
                    sum_log += wt * wt.ln();
                }
                let entropy = sum.ln() - sum_log / sum + rng.next_f64() * 1e-6;
                if best.is_none_or(|(_, e)| entropy < e) {
                    best = Some((cell, entropy));
                }
            }
            let Some((cell, _)) = best else { break };

            let options: Vec<usize> = wave[cell].iter().collect();
            let weights: Vec<f32> = options.iter().map(|&t| self.weights[t]).collect();
            let pick = match rng.weighted_index(&weights) {
                Some(i) => options[i],
                None => options[rng.below(options.len())],
            };
            let mut only = BitSet::empty(n);
            only.insert(pick);
            wave[cell] = only;
            stack.push(cell);
            if !self.propagate(&mut wave, &mut stack, w, h, periodic) {
                return None;
            }
        }
        Some(wave.iter().map(|b| b.iter().next().unwrap()).collect())
    }
}

/// Shared retry loop and fixed-cell checks for both models.
fn generate_grid<T: Clone + Eq + Hash>(
    rules: &Rules,
    width: usize,
    height: usize,
    opts: &WfcOptions<T>,
    rng: &mut Rng,
    states_for_tile: impl Fn(&T) -> Option<BitSet>,
    tile_of_state: impl Fn(usize) -> T,
) -> Result<Vec<Vec<T>>, WfcError> {
    let mut fixed = Vec::with_capacity(opts.fixed.len());
    for (x, y, t) in &opts.fixed {
        if *x >= width || *y >= height {
            return Err(WfcError::OutOfBounds { x: *x, y: *y });
        }
        let set = states_for_tile(t).ok_or(WfcError::UnknownTile { x: *x, y: *y })?;
        fixed.push((y * width + x, set));
    }
    if width == 0 || height == 0 {
        return Ok(vec![Vec::new(); height]);
    }
    let attempts = opts.attempts.max(1);
    for _ in 0..attempts {
        let mut attempt_rng = rng.fork();
        if let Some(ids) = rules.solve(width, height, &fixed, opts.periodic, &mut attempt_rng) {
            return Ok(ids.chunks(width).map(|row| row.iter().map(|&i| tile_of_state(i)).collect()).collect());
        }
    }
    Err(WfcError::Contradiction { attempts })
}

/// Reads a sample cell, wrapping or rejecting out-of-range coordinates.
fn sample_at<T>(sample: &[Vec<T>], x: i64, y: i64, periodic: bool) -> Option<&T> {
    let h = sample.len() as i64;
    if h == 0 {
        return None;
    }
    let y = if periodic { y.rem_euclid(h) } else { y };
    if y < 0 || y >= h {
        return None;
    }
    let row = &sample[y as usize];
    let w = row.len() as i64;
    if w == 0 {
        return None;
    }
    let x = if periodic { x.rem_euclid(w) } else { x };
    if x < 0 || x >= w {
        return None;
    }
    Some(&row[x as usize])
}

/// The simple tiled model: rules are learned from which tiles touch in the sample.
///
/// Fast and good for textures and terrain-like maps. For structure larger than
/// one tile (rooms, roads, buildings) use [`OverlappingModel`].
#[derive(Clone, Debug)]
pub struct WfcModel<T: Clone + Eq + Hash> {
    tiles: Vec<T>,
    index: HashMap<T, usize>,
    rules: Rules,
}

impl<T: Clone + Eq + Hash> WfcModel<T> {
    /// Learns rules from a sample given as rows. Rows may differ in length.
    /// With `periodic_sample`, the sample's edges wrap around when learning.
    pub fn learn(sample: &[Vec<T>], periodic_sample: bool) -> Self {
        let mut tiles = Vec::new();
        let mut index = HashMap::new();
        let mut counts: Vec<f32> = Vec::new();
        for row in sample {
            for t in row {
                let i = *index.entry(t.clone()).or_insert_with(|| {
                    tiles.push(t.clone());
                    counts.push(0.0);
                    tiles.len() - 1
                });
                counts[i] += 1.0;
            }
        }
        let n = tiles.len();
        let mut allowed: [Vec<BitSet>; 4] = std::array::from_fn(|_| vec![BitSet::empty(n); n]);
        for (y, row) in sample.iter().enumerate() {
            for (x, t) in row.iter().enumerate() {
                let a = index[t];
                for (d, (dx, dy)) in DIRS.iter().enumerate() {
                    if let Some(nt) = sample_at(sample, x as i64 + dx, y as i64 + dy, periodic_sample) {
                        let b = index[nt];
                        allowed[d][a].insert(b);
                        allowed[opposite(d)][b].insert(a);
                    }
                }
            }
        }
        WfcModel { tiles, index, rules: Rules { weights: counts, allowed } }
    }

    /// The distinct tiles seen in the sample, in first-seen order.
    pub fn tiles(&self) -> &[T] {
        &self.tiles
    }

    /// Overrides how often a tile is chosen (default: its count in the sample).
    /// Returns false if the tile is unknown.
    pub fn set_weight(&mut self, tile: &T, weight: f32) -> bool {
        match self.index.get(tile) {
            Some(&i) => {
                self.rules.weights[i] = weight.max(0.0);
                true
            }
            None => false,
        }
    }

    /// Whether `b` may appear directly to the right of `a` in generated maps.
    pub fn allows_right(&self, a: &T, b: &T) -> bool {
        match (self.index.get(a), self.index.get(b)) {
            (Some(&a), Some(&b)) => self.rules.allowed[1][a].contains(b),
            _ => false,
        }
    }

    /// Whether `b` may appear directly below `a` in generated maps.
    pub fn allows_below(&self, a: &T, b: &T) -> bool {
        match (self.index.get(a), self.index.get(b)) {
            (Some(&a), Some(&b)) => self.rules.allowed[2][a].contains(b),
            _ => false,
        }
    }

    /// Generates a `width x height` map (as rows) with default options.
    pub fn generate(&self, width: usize, height: usize, rng: &mut Rng) -> Result<Vec<Vec<T>>, WfcError> {
        self.generate_with(width, height, &WfcOptions::default(), rng)
    }

    /// Generates a map with fixed cells, wrapping, or a custom retry budget.
    pub fn generate_with(
        &self,
        width: usize,
        height: usize,
        opts: &WfcOptions<T>,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<T>>, WfcError> {
        let n = self.tiles.len();
        generate_grid(
            &self.rules,
            width,
            height,
            opts,
            rng,
            |t| {
                self.index.get(t).map(|&i| {
                    let mut s = BitSet::empty(n);
                    s.insert(i);
                    s
                })
            },
            |i| self.tiles[i].clone(),
        )
    }
}

/// The overlapping model: learns every `N x N` window of the sample and only
/// produces maps where every `N x N` window also appears in the sample.
///
/// This captures structure bigger than a single tile, such as rooms with
/// walls, doors that sit inside walls, or roads that keep their width.
/// `N = 3` is the usual choice; `N = 2` is looser and faster.
#[derive(Clone, Debug)]
pub struct OverlappingModel<T: Clone + Eq + Hash> {
    n: usize,
    tiles: Vec<T>,
    index: HashMap<T, usize>,
    /// Each pattern is `n * n` tile indices, row-major.
    patterns: Vec<Vec<usize>>,
    rules: Rules,
}

impl<T: Clone + Eq + Hash> OverlappingModel<T> {
    /// Learns `n x n` patterns from a rectangular sample.
    ///
    /// With `periodic_sample`, windows wrap around the sample's edges.
    /// Panics if `n == 0` or the sample is not rectangular.
    pub fn learn(sample: &[Vec<T>], n: usize, periodic_sample: bool) -> Self {
        assert!(n >= 1, "pattern size must be at least 1");
        let h = sample.len();
        let w = sample.first().map_or(0, |r| r.len());
        assert!(sample.iter().all(|r| r.len() == w), "OverlappingModel needs a rectangular sample");

        let mut tiles = Vec::new();
        let mut index = HashMap::new();
        let grid: Vec<Vec<usize>> = sample
            .iter()
            .map(|row| {
                row.iter()
                    .map(|t| {
                        *index.entry(t.clone()).or_insert_with(|| {
                            tiles.push(t.clone());
                            tiles.len() - 1
                        })
                    })
                    .collect()
            })
            .collect();

        let mut patterns: Vec<Vec<usize>> = Vec::new();
        let mut pattern_index: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut weights: Vec<f32> = Vec::new();
        let (ymax, xmax) =
            if periodic_sample { (h, w) } else { ((h + 1).saturating_sub(n), (w + 1).saturating_sub(n)) };
        for y in 0..ymax {
            for x in 0..xmax {
                let mut p = Vec::with_capacity(n * n);
                for dy in 0..n {
                    for dx in 0..n {
                        p.push(grid[(y + dy) % h][(x + dx) % w]);
                    }
                }
                let i = *pattern_index.entry(p.clone()).or_insert_with(|| {
                    patterns.push(p);
                    weights.push(0.0);
                    patterns.len() - 1
                });
                weights[i] += 1.0;
            }
        }

        // Two patterns are compatible in a direction if they agree where they overlap.
        let count = patterns.len();
        let agrees = |a: &[usize], b: &[usize], dx: i64, dy: i64| -> bool {
            let n = n as i64;
            for y in 0.max(dy)..n.min(n + dy) {
                for x in 0.max(dx)..n.min(n + dx) {
                    if a[(y * n + x) as usize] != b[((y - dy) * n + (x - dx)) as usize] {
                        return false;
                    }
                }
            }
            true
        };
        let mut allowed: [Vec<BitSet>; 4] = std::array::from_fn(|_| vec![BitSet::empty(count); count]);
        for (d, &(dx, dy)) in DIRS.iter().enumerate() {
            for a in 0..count {
                for b in 0..count {
                    if agrees(&patterns[a], &patterns[b], dx, dy) {
                        allowed[d][a].insert(b);
                    }
                }
            }
        }
        OverlappingModel { n, tiles, index, patterns, rules: Rules { weights, allowed } }
    }

    /// Makes patterns containing `tile` more (`factor > 1`) or less (`factor < 1`)
    /// likely, in proportion to how much of the pattern that tile covers.
    ///
    /// The main knob for "more open floor, fewer walls" without redrawing the
    /// sample. Returns false if the tile is unknown.
    pub fn bias_tile(&mut self, tile: &T, factor: f32) -> bool {
        let Some(&ti) = self.index.get(tile) else { return false };
        let factor = factor.max(0.0);
        let cells = (self.n * self.n) as f32;
        for (w, p) in self.rules.weights.iter_mut().zip(&self.patterns) {
            let share = p.iter().filter(|&&t| t == ti).count() as f32 / cells;
            *w *= factor.powf(share);
        }
        true
    }

    /// The pattern size `N`.
    pub fn pattern_size(&self) -> usize {
        self.n
    }

    /// Number of distinct `N x N` patterns learned.
    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }

    /// The distinct tiles seen in the sample.
    pub fn tiles(&self) -> &[T] {
        &self.tiles
    }

    /// Generates a `width x height` map with default options.
    pub fn generate(&self, width: usize, height: usize, rng: &mut Rng) -> Result<Vec<Vec<T>>, WfcError> {
        self.generate_with(width, height, &WfcOptions::default(), rng)
    }

    /// Generates a map with fixed cells, wrapping, or a custom retry budget.
    ///
    /// Without `periodic`, the result is cut from a slightly larger solved grid
    /// so that every window in it, including along the edges, comes from the sample.
    pub fn generate_with(
        &self,
        width: usize,
        height: usize,
        opts: &WfcOptions<T>,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<T>>, WfcError> {
        let count = self.patterns.len();
        let n = self.n;
        if opts.periodic || width == 0 || height == 0 {
            return generate_grid(
                &self.rules,
                width,
                height,
                opts,
                rng,
                |t| self.patterns_with_corner(t, 0, 0, count),
                |i| self.tiles[self.patterns[i][0]].clone(),
            );
        }

        // Solve a grid of pattern positions; each output tile is read from the
        // pattern that covers it. Pattern grid is (w - n + 1) x (h - n + 1).
        let pw = width.saturating_sub(n - 1).max(1);
        let ph = height.saturating_sub(n - 1).max(1);
        let mut fixed = Vec::with_capacity(opts.fixed.len());
        for (x, y, t) in &opts.fixed {
            if *x >= width || *y >= height {
                return Err(WfcError::OutOfBounds { x: *x, y: *y });
            }
            let (px, py) = ((*x).min(pw - 1), (*y).min(ph - 1));
            let set =
                self.patterns_with_corner(t, x - px, y - py, count).ok_or(WfcError::UnknownTile { x: *x, y: *y })?;
            fixed.push((py * pw + px, set));
        }
        let attempts = opts.attempts.max(1);
        for _ in 0..attempts {
            let mut attempt_rng = rng.fork();
            if let Some(ids) = self.rules.solve(pw, ph, &fixed, false, &mut attempt_rng) {
                let mut out = Vec::with_capacity(height);
                for y in 0..height {
                    let mut row = Vec::with_capacity(width);
                    for x in 0..width {
                        let (px, py) = (x.min(pw - 1), y.min(ph - 1));
                        let p = &self.patterns[ids[py * pw + px]];
                        let (ox, oy) = (x - px, y - py);
                        if ox >= n || oy >= n {
                            // Output smaller than a pattern in this axis.
                            row.push(self.tiles[p[0]].clone());
                        } else {
                            row.push(self.tiles[p[oy * n + ox]].clone());
                        }
                    }
                    out.push(row);
                }
                return Ok(out);
            }
        }
        Err(WfcError::Contradiction { attempts })
    }

    /// Patterns whose tile at offset (ox, oy) is `t`.
    fn patterns_with_corner(&self, t: &T, ox: usize, oy: usize, count: usize) -> Option<BitSet> {
        let ti = *self.index.get(t)?;
        if ox >= self.n || oy >= self.n {
            return None;
        }
        let mut s = BitSet::empty(count);
        for (i, p) in self.patterns.iter().enumerate() {
            if p[oy * self.n + ox] == ti {
                s.insert(i);
            }
        }
        if s.count() == 0 {
            None
        } else {
            Some(s)
        }
    }
}

/// Convenience: turns lines of text into a `char` grid for [`WfcModel::learn`].
pub fn char_grid(lines: &[&str]) -> Vec<Vec<char>> {
    lines.iter().map(|l| l.chars().collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_rules(model: &WfcModel<char>, map: &[Vec<char>]) {
        for y in 0..map.len() {
            for x in 0..map[y].len() {
                if x + 1 < map[y].len() {
                    assert!(model.allows_right(&map[y][x], &map[y][x + 1]), "bad pair at ({x},{y})");
                }
                if y + 1 < map.len() {
                    assert!(model.allows_below(&map[y][x], &map[y + 1][x]), "bad pair at ({x},{y})");
                }
            }
        }
    }

    #[test]
    fn output_follows_learned_rules() {
        let sample = char_grid(&["~~~~~~~~", "~~....~~", "~..TT..~", "~..TT..~", "~~....~~", "~~~~~~~~"]);
        let model = WfcModel::learn(&sample, false);
        let map = model.generate(30, 15, &mut Rng::new(4)).unwrap();
        assert_eq!(map.len(), 15);
        assert!(map.iter().all(|r| r.len() == 30));
        check_rules(&model, &map);
    }

    #[test]
    fn same_seed_same_map() {
        let sample = char_grid(&["#####", "#...#", "#.+.#", "#...#", "#####"]);
        let model = WfcModel::learn(&sample, true);
        let a = model.generate(16, 16, &mut Rng::new(99));
        let b = model.generate(16, 16, &mut Rng::new(99));
        assert_eq!(a, b);
    }

    #[test]
    fn fixed_cells_are_respected() {
        let sample = char_grid(&["~~~~~~", "~....~", "~.TT.~", "~....~", "~~~~~~"]);
        let model = WfcModel::learn(&sample, false);
        let opts = WfcOptions { fixed: vec![(5, 5, 'T'), (0, 0, '~')], ..Default::default() };
        let map = model.generate_with(12, 12, &opts, &mut Rng::new(1)).unwrap();
        assert_eq!(map[5][5], 'T');
        assert_eq!(map[0][0], '~');
        check_rules(&model, &map);
    }

    #[test]
    fn errors_are_reported() {
        let sample = char_grid(&["ab", "ba"]);
        let model = WfcModel::learn(&sample, false);
        let bad = WfcOptions { fixed: vec![(0, 0, 'z')], ..Default::default() };
        assert_eq!(model.generate_with(4, 4, &bad, &mut Rng::new(0)), Err(WfcError::UnknownTile { x: 0, y: 0 }));
        let oob = WfcOptions { fixed: vec![(9, 0, 'a')], ..Default::default() };
        assert_eq!(model.generate_with(4, 4, &oob, &mut Rng::new(0)), Err(WfcError::OutOfBounds { x: 9, y: 0 }));
        // 'a' can only sit beside 'b', so two adjacent forced 'a's must fail.
        let clash = WfcOptions { fixed: vec![(0, 0, 'a'), (1, 0, 'a')], attempts: 3, ..Default::default() };
        assert_eq!(model.generate_with(4, 4, &clash, &mut Rng::new(0)), Err(WfcError::Contradiction { attempts: 3 }));
    }

    #[test]
    fn many_tiles_use_multiple_words() {
        // 100 distinct tiles in a diagonal pattern exercises bitsets wider than 64.
        let sample: Vec<Vec<u32>> = (0..100).map(|y| (0..100).map(|x| (x + y) % 100).collect()).collect();
        let model = WfcModel::learn(&sample, true);
        assert_eq!(model.tiles().len(), 100);
        let map = model.generate(10, 10, &mut Rng::new(2)).unwrap();
        for row in &map {
            for pair in row.windows(2) {
                assert_eq!((pair[0] + 1) % 100, pair[1]);
            }
        }
    }

    #[test]
    fn overlapping_windows_come_from_sample() {
        let sample = char_grid(&[
            "##########",
            "#....#...#",
            "#....+...#",
            "#....#...#",
            "##+#######",
            "#........#",
            "#........#",
            "##########",
        ]);
        let model = OverlappingModel::learn(&sample, 3, false);
        let opts = WfcOptions { attempts: 50, ..Default::default() };
        let map = model.generate_with(24, 14, &opts, &mut Rng::new(3)).unwrap();
        assert_eq!(map.len(), 14);
        assert!(map.iter().all(|r| r.len() == 24));
        let windows = |g: &[Vec<char>]| {
            let mut set = std::collections::HashSet::new();
            for y in 0..g.len() - 2 {
                for x in 0..g[0].len() - 2 {
                    let w: Vec<char> = (0..3)
                        .flat_map(|dy| (0..3).map(move |dx| (dx, dy)))
                        .map(|(dx, dy)| g[y + dy][x + dx])
                        .collect();
                    set.insert(w);
                }
            }
            set
        };
        let allowed = windows(&sample);
        for w in windows(&map) {
            assert!(allowed.contains(&w), "window {w:?} not in sample");
        }
    }

    #[test]
    fn overlapping_fixed_and_periodic() {
        let sample = char_grid(&["~~~~~~", "~....~", "~.TT.~", "~....~", "~~~~~~"]);
        let model = OverlappingModel::learn(&sample, 2, true);
        assert!(model.pattern_count() > 0);
        let opts = WfcOptions { fixed: vec![(4, 4, 'T')], periodic: true, attempts: 30 };
        let map = model.generate_with(12, 12, &opts, &mut Rng::new(8)).unwrap();
        assert_eq!(map[4][4], 'T');
        let opts = WfcOptions { fixed: vec![(11, 11, '~')], attempts: 30, ..Default::default() };
        let map = model.generate_with(12, 12, &opts, &mut Rng::new(8)).unwrap();
        assert_eq!(map[11][11], '~');
    }
}
