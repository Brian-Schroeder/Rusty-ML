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
//!
//! How it works: every cell starts out able to be anything. The solver picks the cell
//! with the fewest choices left, settles it at random, and removes whatever no longer
//! fits from the cells around it. It repeats this until every cell is settled. If a
//! cell runs out of choices, it starts again.

use crate::rng::Rng;
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

// ##################################
// Directions and Sets
// ##################################

/// Up, right, down, left as (dx, dy), with y growing downwards. The learned rules are
/// indexed in this order.
const DIRS: [(i64, i64); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

/// Index of the opposite direction, e.g. right for left.
fn opposite(d: usize) -> usize {
    (d + 2) % 4
}

/// A set of small numbers, one bit each. The solver spends nearly all its time
/// combining sets, and this handles 64 entries at once.
///
/// Rep invariant:
/// - bits past the size given to `empty` or `full` are 0
#[derive(Clone, Debug, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    /// A set with room for the numbers 0 to n - 1, holding none of them.
    fn empty(n: usize) -> Self {
        BitSet { words: vec![0; n.div_ceil(64)] }
    }
    /// A set holding every number from 0 to n - 1.
    fn full(n: usize) -> Self {
        let mut b = Self::empty(n);
        for i in 0..n {
            b.insert(i);
        }
        b
    }
    /// Add i to the set.
    fn insert(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }
    /// Whether i is in the set.
    fn contains(&self, i: usize) -> bool {
        self.words[i / 64] & (1 << (i % 64)) != 0
    }
    /// Number of entries in the set.
    fn count(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
    /// Add every entry of the other set.
    fn union_with(&mut self, other: &BitSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }
    /// Keep only the entries that are also in the other set. Returns `true` if anything
    /// was removed.
    fn intersect_with(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            let n = *a & b;
            changed |= n != *a;
            *a = n;
        }
        changed
    }
    /// Go through the entries from smallest to largest.
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(wi, &w)| (0..64).filter(move |b| w & (1u64 << b) != 0).map(move |b| wi * 64 + b))
    }
}

// ##################################
// Errors and Options
// ##################################

/// Why a map could not be generated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WfcError {
    /// Every attempt ran into a cell with no legal tile. Try more attempts, fewer fixed
    /// cells or a more varied sample. An empty sample always gives this error.
    Contradiction { attempts: usize },
    /// A fixed cell used a tile that the model can't put there: the tile is not in the
    /// sample or, in the overlapping model, never at that place in a pattern.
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
///
/// The default is no fixed cells, no wrapping and 20 attempts.
#[derive(Clone, Debug)]
pub struct WfcOptions<T> {
    /// Cells forced to a tile before generation: `(x, y, tile)`.
    pub fixed: Vec<(usize, usize, T)>,
    /// Make the edges of the map fit together (for tileable textures and looping maps).
    pub periodic: bool,
    /// How many times to try before giving up. 0 is treated as 1.
    pub attempts: usize,
}

impl<T> Default for WfcOptions<T> {
    fn default() -> Self {
        WfcOptions { fixed: Vec::new(), periodic: false, attempts: 20 }
    }
}

// ##################################
// Solver
// ##################################

/// The solver shared by both models. It works with numbered states: a state is a tile
/// in the tiled model and a pattern in the overlapping one.
///
/// Rep invariant:
/// - `weights` and every `allowed[dir]` have one entry per state
/// - the rules agree both ways: if b may be to the right of a, then a may be to the
///   left of b
#[derive(Clone, Debug)]
struct Rules {
    /// How often each state should be picked.
    weights: Vec<f32>,
    /// `allowed[dir][state]` = states that may appear in direction `dir` from `state`.
    allowed: [Vec<BitSet>; 4],
}

impl Rules {
    /// Number of states.
    fn len(&self) -> usize {
        self.weights.len()
    }

    /// Index of the cell next to (x, y) in direction d, or `None` past the edge of a map
    /// that doesn't wrap.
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

    /// Remove every state that no longer fits, starting from the cells on the stack.
    ///
    /// A cell that loses a state can make states of its own neighbors impossible, so it
    /// goes on the stack too. Returns `false` if a cell has nothing left.
    fn propagate(&self, wave: &mut [BitSet], stack: &mut Vec<usize>, w: usize, h: usize, periodic: bool) -> bool {
        let n = self.len();
        while let Some(cell) = stack.pop() {
            let (x, y) = (cell % w, cell / w);
            for (d, allowed) in self.allowed.iter().enumerate() {
                let Some(nb) = Self::neighbor(x, y, d, w, h, periodic) else { continue };
                // Everything that fits next to at least one state this cell can still be.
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

    /// Fill a (w x h) grid. fixed limits some cells to a set of states.
    ///
    /// Returns one state per cell in row-major order, or `None` if a cell ran out of
    /// states. Scanning for the next cell takes O((w * h)^2 * states) over a whole map,
    /// so large maps get slow quickly.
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
        // wave holds the states that each cell can still be.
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
            // Pick the undecided cell with the lowest entropy, the one closest to being
            // settled. A little noise breaks ties.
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
                    // The log of 0 is infinite, so a weight of 0 counts as a tiny one.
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

            // Settle the cell, with common states more likely. If only states of
            // weight 0 are left, any of them will do.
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

/// Check the fixed cells, then try to solve the grid until an attempt works. Used by
/// both models.
///
/// states_for_tile gives the states that can show a tile, and tile_of_state gives the
/// tile that a state shows.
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
        // A failed attempt draws an unpredictable number of values. Forking keeps
        // the caller's generator from depending on that.
        let mut attempt_rng = rng.fork();
        if let Some(ids) = rules.solve(width, height, &fixed, opts.periodic, &mut attempt_rng) {
            return Ok(ids.chunks(width).map(|row| row.iter().map(|&i| tile_of_state(i)).collect()).collect());
        }
    }
    Err(WfcError::Contradiction { attempts })
}

/// Read a cell of the sample, or `None` outside it. With periodic, positions outside
/// wrap around instead.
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

// ##################################
// Tiled Model
// ##################################

/// The simple tiled model: rules are learned from which tiles touch in the sample.
///
/// Fast and good for textures and terrain-like maps. For structure larger than one
/// tile (rooms, roads, buildings) use [`OverlappingModel`].
///
/// Rep invariant:
/// - `tiles` has no duplicates, and `index` maps each tile to its place in it
/// - state i of the rules is tile i
#[derive(Clone, Debug)]
pub struct WfcModel<T: Clone + Eq + Hash> {
    tiles: Vec<T>,
    index: HashMap<T, usize>,
    rules: Rules,
}

impl<T: Clone + Eq + Hash> WfcModel<T> {
    /// Learn the rules from a sample map.
    ///
    /// Parameters:
    /// - sample: the map as a list of rows. The rows may have different lengths.
    /// - periodic_sample: whether the sample's edges wrap around. If not, a tile that is
    ///   only on the sample's right edge can't have anything to its right, which makes
    ///   contradictions more likely.
    ///
    /// Returns:
    /// - The model. Tiles start with their count in the sample as their weight.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(cells in the sample + tiles^2).
    pub fn learn(sample: &[Vec<T>], periodic_sample: bool) -> Self {
        // Number the tiles in the order they appear, and count each one.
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
        // Record every pair of tiles that touch, in both directions.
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

    /// Get the different tiles of the sample.
    ///
    /// Returns:
    /// - The tiles, in the order they first appear.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn tiles(&self) -> &[T] {
        &self.tiles
    }

    /// Change how often a tile is picked.
    ///
    /// Parameters:
    /// - tile: the tile to change.
    /// - weight: the new weight, compared with the weights of the other tiles. The
    ///   default is the tile's count in the sample. Below 0 is treated as 0.
    ///
    /// Returns:
    /// - `true` on success.
    /// - `false` if the tile is not in the sample.
    ///
    /// Notes:
    /// - A weight of 0 doesn't ban the tile. It is still used where nothing else fits.
    ///
    /// Side Effects:
    /// - Changes the maps generated from now on.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn set_weight(&mut self, tile: &T, weight: f32) -> bool {
        match self.index.get(tile) {
            Some(&i) => {
                self.rules.weights[i] = weight.max(0.0);
                true
            }
            None => false,
        }
    }

    /// Check whether one tile may be directly to the right of another.
    ///
    /// Parameters:
    /// - a: the left tile.
    /// - b: the right tile.
    ///
    /// Returns:
    /// - `true` if b may be to the right of a. `false` if not, or if either tile is not in
    ///   the sample.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn allows_right(&self, a: &T, b: &T) -> bool {
        match (self.index.get(a), self.index.get(b)) {
            (Some(&a), Some(&b)) => self.rules.allowed[1][a].contains(b),
            _ => false,
        }
    }

    /// Check whether one tile may be directly below another.
    ///
    /// Parameters:
    /// - a: the upper tile.
    /// - b: the lower tile.
    ///
    /// Returns:
    /// - `true` if b may be below a. `false` if not, or if either tile is not in the
    ///   sample.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn allows_below(&self, a: &T, b: &T) -> bool {
        match (self.index.get(a), self.index.get(b)) {
            (Some(&a), Some(&b)) => self.rules.allowed[2][a].contains(b),
            _ => false,
        }
    }

    /// Generate a map with the default options.
    ///
    /// Parameters:
    /// - width: number of columns.
    /// - height: number of rows.
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The map as a list of rows, read as `map[y][x]`.
    ///
    /// Error Conditions:
    /// - Returns [`WfcError::Contradiction`] if every attempt failed.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: the same as [`WfcModel::generate_with`].
    pub fn generate(&self, width: usize, height: usize, rng: &mut Rng) -> Result<Vec<Vec<T>>, WfcError> {
        self.generate_with(width, height, &WfcOptions::default(), rng)
    }

    /// Generate a map with fixed cells, wrapping edges or a different number of attempts.
    ///
    /// Parameters:
    /// - width: number of columns.
    /// - height: number of rows.
    /// - opts: see [`WfcOptions`].
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The map as a list of rows, read as `map[y][x]`.
    ///
    /// Postconditions:
    /// - Every pair of tiles that touch in the map also touches that way in the sample.
    /// - Every fixed cell has its tile.
    ///
    /// Error Conditions:
    /// - Returns [`WfcError::OutOfBounds`] if a fixed cell is outside the map.
    /// - Returns [`WfcError::UnknownTile`] if a fixed tile is not in the sample.
    /// - Returns [`WfcError::Contradiction`] if every attempt failed.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: grows with (width * height)^2 * tiles for each attempt.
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

// ##################################
// Overlapping Model
// ##################################

/// The overlapping model: learns every `N x N` window of the sample and only
/// produces maps where every `N x N` window also appears in the sample.
///
/// This captures structure bigger than a single tile, such as rooms with
/// walls, doors that sit inside walls, or roads that keep their width.
/// `N = 3` is the usual choice; `N = 2` is looser and faster.
///
/// Rep invariant:
/// - `n >= 1`
/// - `tiles` and `patterns` have no duplicates, and `index` maps each tile to its
///   place in `tiles`
/// - state i of the rules is pattern i
#[derive(Clone, Debug)]
pub struct OverlappingModel<T: Clone + Eq + Hash> {
    /// Width and height of a pattern.
    n: usize,
    tiles: Vec<T>,
    index: HashMap<T, usize>,
    /// Each pattern is `n * n` tile indices, row-major.
    patterns: Vec<Vec<usize>>,
    rules: Rules,
}

impl<T: Clone + Eq + Hash> OverlappingModel<T> {
    /// Learn the patterns of a sample map.
    ///
    /// Parameters:
    /// - sample: the map as a list of rows, all of the same length.
    /// - n: width and height of the patterns. With 1, any tile can go next to any other.
    /// - periodic_sample: whether the windows wrap around the sample's edges. This gives
    ///   more windows to learn from and usually fewer contradictions.
    ///
    /// Returns:
    /// - The model. Patterns start with their count in the sample as their weight.
    ///
    /// Notes:
    /// - A sample smaller than n, without wrapping, has no patterns. Generating from it
    ///   always fails with [`WfcError::Contradiction`].
    ///
    /// Preconditions:
    /// - `n >= 1`.
    /// - Every row of the sample has the same length.
    ///
    /// Error Conditions:
    /// - Panics if n is 0.
    /// - Panics if the rows have different lengths.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O((cells in the sample + patterns^2) * n^2).
    pub fn learn(sample: &[Vec<T>], n: usize, periodic_sample: bool) -> Self {
        assert!(n >= 1, "pattern size must be at least 1");
        let h = sample.len();
        let w = sample.first().map_or(0, |r| r.len());
        assert!(sample.iter().all(|r| r.len() == w), "OverlappingModel needs a rectangular sample");

        // Number the tiles in the order they appear.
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

        // Collect every window of the sample, and count each different one.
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

        // Two patterns fit together in a direction if they agree where they overlap
        // when the second one is moved one step that way.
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

    /// Make a tile more or less common.
    ///
    /// The main knob for "more open floor, fewer walls" without redrawing the sample.
    ///
    /// Parameters:
    /// - tile: the tile to change.
    /// - factor: above 1 makes the tile more common and below 1 less common. Below 0 is
    ///   treated as 0.
    ///
    /// Returns:
    /// - `true` on success.
    /// - `false` if the tile is not in the sample.
    ///
    /// Notes:
    /// - Calling this again adds to the effect: 2 and then 3 is the same as 6.
    /// - A factor of 0 doesn't ban the tile. It is still used where nothing else fits.
    ///
    /// Side Effects:
    /// - Changes the maps generated from now on.
    ///
    /// Complexity:
    /// - Time: O(patterns * n^2).
    pub fn bias_tile(&mut self, tile: &T, factor: f32) -> bool {
        let Some(&ti) = self.index.get(tile) else { return false };
        let factor = factor.max(0.0);
        let cells = (self.n * self.n) as f32;
        for (w, p) in self.rules.weights.iter_mut().zip(&self.patterns) {
            // The more of a pattern the tile covers, the more its weight changes.
            let share = p.iter().filter(|&&t| t == ti).count() as f32 / cells;
            *w *= factor.powf(share);
        }
        true
    }

    /// Get the pattern size.
    ///
    /// Returns:
    /// - The width and height of a pattern, N.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn pattern_size(&self) -> usize {
        self.n
    }

    /// Get the number of patterns.
    ///
    /// Returns:
    /// - How many different `N x N` patterns were learned.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }

    /// Get the different tiles of the sample.
    ///
    /// Returns:
    /// - The tiles, in the order they first appear.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn tiles(&self) -> &[T] {
        &self.tiles
    }

    /// Generate a map with the default options.
    ///
    /// Parameters:
    /// - width: number of columns.
    /// - height: number of rows.
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The map as a list of rows, read as `map[y][x]`.
    ///
    /// Error Conditions:
    /// - Returns [`WfcError::Contradiction`] if every attempt failed.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: the same as [`OverlappingModel::generate_with`].
    pub fn generate(&self, width: usize, height: usize, rng: &mut Rng) -> Result<Vec<Vec<T>>, WfcError> {
        self.generate_with(width, height, &WfcOptions::default(), rng)
    }

    /// Generate a map with fixed cells, wrapping edges or a different number of attempts.
    ///
    /// Parameters:
    /// - width: number of columns.
    /// - height: number of rows.
    /// - opts: see [`WfcOptions`].
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The map as a list of rows, read as `map[y][x]`.
    ///
    /// Postconditions:
    /// - Every `N x N` window of the map appears in the sample.
    /// - Every fixed cell has its tile.
    ///
    /// Error Conditions:
    /// - Returns [`WfcError::OutOfBounds`] if a fixed cell is outside the map.
    /// - Returns [`WfcError::UnknownTile`] if no pattern can put a fixed tile in its cell.
    /// - Returns [`WfcError::Contradiction`] if every attempt failed.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: grows with (width * height)^2 * patterns for each attempt.
    pub fn generate_with(
        &self,
        width: usize,
        height: usize,
        opts: &WfcOptions<T>,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<T>>, WfcError> {
        let count = self.patterns.len();
        let n = self.n;
        // A wrapping map has one pattern per cell, and each cell shows its pattern's
        // top-left tile.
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

        // Without wrapping, patterns can't hang over the edge, so there are fewer of
        // them than cells: (width - n + 1) x (height - n + 1). The last columns and
        // rows are read from the inside of the last patterns.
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
                            // Not reached: ox and oy are always less than n.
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

    /// Patterns that have tile t at offset (ox, oy), or `None` if there aren't any.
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

// ##################################
// Helpers
// ##################################

/// Turn lines of text into a grid of characters, ready to learn from.
///
/// Parameters:
/// - lines: the rows of the map, one character per tile.
///
/// Returns:
/// - The grid as a list of rows, read as `grid[y][x]`.
///
/// Side Effects:
/// - None.
///
/// Complexity:
/// - Time: O(total characters).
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
