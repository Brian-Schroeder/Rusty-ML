//! # rusty-ml
//!
//! A small, dependency-free machine learning toolkit for procedural generation
//! in games. Everything is seeded and deterministic: the same seed produces the
//! same output on every platform, so worlds can be regenerated from a number.
//!
//! | Module | What it gives you | Typical use |
//! |---|---|---|
//! | [`rng`] | Seedable RNG, per-coordinate seeds | Reproducible worlds, chunked generation |
//! | [`nn`] | Multi-layer perceptrons, Adam/SGD, save/load | Learn designer rules, classify, sample with temperature |
//! | [`markov`] | N-gram Markov chains, name generator | Names, words, room sequences |
//! | [`wfc`] | Wave Function Collapse (tiled and overlapping) learned from an example map | Levels, dungeons, tile maps |
//! | [`noise`] | Perlin noise and fBm | Height, moisture and temperature fields |
//! | [`cluster`] | K-means | Palettes, archetypes, region centres |
//! | [`matrix`] | Minimal `f32` matrix | Data for the models above |

pub mod cluster;
pub mod markov;
pub mod matrix;
pub mod nn;
pub mod noise;
pub mod rng;
pub mod wfc;

pub use cluster::KMeans;
pub use markov::{capitalize, MarkovChain, NameGenerator, NameOptions};
pub use matrix::Matrix;
pub use nn::{one_hot, sample_with_temperature, Activation, Dense, Loss, Mlp, Optimizer, TrainConfig};
pub use noise::{Fbm, Perlin};
pub use rng::{hash_seed, Rng};
pub use wfc::{char_grid, OverlappingModel, WfcError, WfcModel, WfcOptions};
