//! # rusty-ml
//!
//! A small, dependency-free machine learning toolkit for procedural generation
//! in games. Everything is seeded and deterministic: the same seed produces the
//! same output every time, so worlds can be regenerated from a number.
//!
//! | Module | What it gives you | Typical use |
//! |---|---|---|
//! | [`rng`] | Seedable RNG, per-coordinate seeds | Reproducible worlds, chunked generation |
//! | [`nn`] | Multi-layer perceptrons, Adam/SGD, save/load | Learn designer rules, classify, sample with temperature |
//! | [`markov`] | N-gram Markov chains, name generator | Names, words, room sequences |
//! | [`wfc`] | Wave Function Collapse (tiled and overlapping) learned from an example map | Levels, dungeons, tile maps |
//! | [`noise`] | Perlin noise and fBm | Height, moisture and temperature fields |
//! | [`cluster`] | K-means | Palettes, archetypes, region centers |
//! | [`matrix`] | Minimal `f32` matrix | Data for the models above |
//!
//! Conventions:
//! - Every matrix is a flat array of floats in row-major order: the element at
//!   row r, column c of a matrix with `cols` columns is `data[r * cols + c]`.
//! - Datasets hold one sample per row and one feature per column (m x n).
//! - Grids and maps are lists of rows, so a tile is read as `map[y][x]`, with y
//!   growing downwards.
//! - Nothing uses global random state. Functions that need randomness take a
//!   `&mut Rng`, and using it moves that generator forward.
//! - Invalid arguments panic. Failures that can happen with valid arguments are
//!   returned as a `Result` or an `Option`.
//!
//! Notes:
//! - The random integers are identical on every platform. Functions such as ln,
//!   exp and cos come from the platform's math library, so results that use them
//!   (normal samples, trained weights) can differ in the last digits between
//!   platforms.

// ##################################
// Modules
// ##################################

pub mod cluster;
pub mod markov;
pub mod matrix;
pub mod nn;
pub mod noise;
pub mod rng;
pub mod wfc;

// ##################################
// Shortcuts to the main types
// ##################################

pub use cluster::KMeans;
pub use markov::{capitalize, MarkovChain, NameGenerator, NameOptions};
pub use matrix::Matrix;
pub use nn::{one_hot, sample_with_temperature, Activation, Dense, Loss, Mlp, Optimizer, TrainConfig};
pub use noise::{Fbm, Perlin};
pub use rng::{hash_seed, Rng};
pub use wfc::{char_grid, OverlappingModel, WfcError, WfcModel, WfcOptions};
