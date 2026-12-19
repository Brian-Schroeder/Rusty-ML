# Rusty-ML

A small, dependency-free machine learning library in Rust, built for
procedural generation in games.

Everything is seeded and deterministic: with the same build on the same
platform, the same seed always gives the same names, maps and worlds, so a whole
world can be stored as one number. The random integers are identical on every
platform. Floating-point results, such as normal samples and trained weights, can
differ in the last digits between platforms.

## What's inside

| Module | What it does | Use it for |
|---|---|---|
| `rng` | Seedable RNG, per-coordinate seeds (`Rng::from_coords`) | Reproducible worlds, chunked generation |
| `nn` | Multi-layer perceptrons, Adam/SGD, MSE and cross-entropy, save/load as text, temperature sampling | Learning designer rules, classification, "same rules, more variety" |
| `markov` | Generic n-gram Markov chains and a name generator | Town/NPC names, words, room sequences |
| `wfc` | Wave Function Collapse that learns from an example map (tiled and overlapping models, fixed cells, wrapping) | Dungeons, levels, tile maps |
| `noise` | Perlin noise (2D/3D) and fBm | Height, moisture and temperature fields |
| `cluster` | K-means with k-means++ seeding | Palettes, enemy archetypes, region centres |
| `matrix` | Minimal `f32` matrix | Feeding data to the models above |

## Quick start

```toml
[dependencies]
rusty-ml = { git = "https://github.com/Brian-Schroeder/Rusty-ML" }
```

### Names from examples

```rust
use rusty_ml::{capitalize, NameGenerator, NameOptions, Rng};

let generator = NameGenerator::train(&["aldermoor", "briarwick", "dunhollow", "fallowmere"], 2);
let mut rng = Rng::new(42);
let opts = NameOptions { min_len: 5, max_len: 10, ..Default::default() };
for name in generator.generate_unique(&mut rng, 5, &opts) {
    println!("{}", capitalize(&name));
}
```

### A dungeon from a hand-drawn sample

```rust
use rusty_ml::{char_grid, OverlappingModel, Rng, WfcOptions};

let sample = char_grid(&[
    "##########",
    "#....#...#",
    "#....+...#",
    "#....#...#",
    "##+#######",
    "#........#",
    "##########",
]);
let model = OverlappingModel::learn(&sample, 3, false);
let opts = WfcOptions { fixed: vec![(2, 2, '.')], attempts: 50, ..Default::default() };
let map = model.generate_with(40, 20, &opts, &mut Rng::new(7))?;
```

Every 3x3 window of the output appears somewhere in the sample, so walls,
doors and rooms keep their shape. `WfcModel` is the faster, looser
tile-adjacency version for terrain and textures. `bias_tile` nudges how much
of a tile you get without redrawing the sample.

### A learned biome rule over noise

```rust
use rusty_ml::{one_hot, Activation, Fbm, Loss, Matrix, Mlp, Optimizer, Perlin, Rng, TrainConfig};

let mut rng = Rng::new(3);
// (height, moisture) examples labelled by a designer
let x = Matrix::from_rows(&[[0.2, 0.5], [0.5, 0.8], [0.5, 0.1], [0.9, 0.5]]);
let y = one_hot(&[0, 1, 2, 3], 4); // ocean, forest, desert, snow
let mut net = Mlp::new(&[2, 16, 4], Activation::Relu, Activation::Softmax, &mut rng);
let cfg = TrainConfig { epochs: 500, batch_size: 4, loss: Loss::CrossEntropy, optimizer: Optimizer::adam(0.02) };
net.fit(&x, &y, &cfg, &mut rng);

let height = Perlin::new(3);
let h = height.fbm01(10.0, 20.0, &Fbm::default());
let biome = net.classify(&[h, 0.5]);               // most likely biome
let varied = net.sample(&[h, 0.5], 1.5, &mut rng); // a more surprising pick

// Ship the trained model with your game
let text = net.to_text();
let loaded = Mlp::from_text(&text)?;
```

## Examples

```sh
cargo run --example names -- 42             # fantasy town names at three temperatures
cargo run --example dungeon -- 7            # dungeon learned from a 17x10 sample
cargo run --release --example biomes -- 3   # MLP biome classifier painted over Perlin noise
```

The number is the seed. Change it for a new result; keep it to get the same one.

## Development

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

CI runs the same checks on every push and pull request.

## Ideas for later

- Convolutional or recurrent layers for learning from larger samples
- Overlapping WFC with rotated and mirrored patterns
- A `serde` feature for saving models in binary or JSON
- Genetic algorithms or novelty search for tuning generator parameters
