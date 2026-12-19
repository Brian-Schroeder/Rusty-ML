//! A designer labels a few (height, moisture) points with biomes; a small
//! neural network generalizes the rule; we paint a noise world with it.
//!
//!     cargo run --release --example biomes -- 3
//!
//! Each step uses a different part of the library: noise for the land, a network for
//! the rules, and text for saving the result.

use rusty_ml::{one_hot, Activation, Fbm, Loss, Matrix, Mlp, Optimizer, Perlin, Rng, TrainConfig};

/// Character and name of each biome. A biome's place in the list is its class number.
const BIOMES: &[(char, &str)] = &[
    ('~', "ocean"),
    (':', "beach"),
    ('"', "grassland"),
    ('T', "forest"),
    ('_', "desert"),
    ('^', "mountain"),
    ('*', "snow"),
];

/// (height, moisture, biome index). Hand-placed examples, not a formula.
const LABELS: &[(f32, f32, usize)] = &[
    (0.10, 0.5, 0),
    (0.25, 0.2, 0),
    (0.30, 0.8, 0),
    (0.38, 0.5, 0),
    (0.44, 0.3, 1),
    (0.45, 0.7, 1),
    (0.55, 0.45, 2),
    (0.62, 0.35, 2),
    (0.66, 0.5, 2),
    (0.55, 0.8, 3),
    (0.62, 0.7, 3),
    (0.68, 0.9, 3),
    (0.55, 0.1, 4),
    (0.63, 0.15, 4),
    (0.68, 0.05, 4),
    (0.76, 0.3, 5),
    (0.80, 0.6, 5),
    (0.78, 0.9, 5),
    (0.90, 0.4, 6),
    (0.95, 0.8, 6),
    (0.88, 0.1, 6),
];

/// Train the network, draw a map with it, then save it and load it again. The seed
/// comes from the command line, or is 3.
fn main() {
    let seed = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3u64);
    let mut rng = Rng::new(seed);

    // Step 1: build the training data. Jittered copies of the hand labels make the
    // borders between biomes smooth.
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &(h, m, b) in LABELS {
        for _ in 0..40 {
            xs.push([h + rng.normal() * 0.02, m + rng.normal() * 0.04]);
            ys.push(b);
        }
    }
    let x = Matrix::from_rows(&xs);
    let y = one_hot(&ys, BIOMES.len());

    // Step 2: train the network. It has 2 inputs (height and moisture) and gives the
    // probability of each biome.
    let mut net = Mlp::new(&[2, 24, 24, BIOMES.len()], Activation::Relu, Activation::Softmax, &mut rng);
    let cfg = TrainConfig { epochs: 150, batch_size: 32, loss: Loss::CrossEntropy, optimizer: Optimizer::adam(0.01) };
    let history = net.fit(&x, &y, &cfg, &mut rng);
    println!("Seed {seed}. Training loss {:.3} -> {:.3}\n", history[0], history.last().unwrap());

    // Step 3: make the land. Height and moisture use different seeds so that they
    // don't follow each other.
    let height = Perlin::new(seed);
    let moisture = Perlin::new(seed.wrapping_add(1));
    let h_cfg = Fbm { frequency: 0.04, ..Default::default() };
    let m_cfg = Fbm { frequency: 0.03, octaves: 3, ..Default::default() };

    // Step 4: draw the map, with the network picking the biome of every tile.
    // Terminal cells are about twice as tall as they are wide, so each row moves
    // twice as far.
    for row in 0..28 {
        let line: String = (0..72)
            .map(|col| {
                let (fx, fy) = (col as f32, row as f32 * 2.0);
                // fBm clusters around the middle; stretch it to use the full range.
                let h = (height.fbm(fx, fy, &h_cfg) * 1.6 * 0.5 + 0.5).clamp(0.0, 1.0);
                let m = (moisture.fbm(fx + 500.0, fy, &m_cfg) * 1.8 * 0.5 + 0.5).clamp(0.0, 1.0);
                BIOMES[net.classify(&[h, m])].0
            })
            .collect();
        println!("{line}");
    }
    println!();
    // Print the legend.
    for (c, name) in BIOMES {
        print!("{c} {name}   ");
    }
    println!();

    // Step 5: save the network as text, which a game can ship as an asset.
    let saved = net.to_text();
    let reloaded = Mlp::from_text(&saved).expect("round trip");
    assert_eq!(reloaded.classify(&[0.5, 0.5]), net.classify(&[0.5, 0.5]));
    println!("\nModel saves to {} bytes of text.", saved.len());
}
