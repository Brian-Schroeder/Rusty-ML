//! A designer labels a few (height, moisture) points with biomes; a small
//! neural network generalises the rule; we paint a noise world with it.
//!
//!     cargo run --release --example biomes -- 3

use rusty_ml::{one_hot, Activation, Fbm, Loss, Matrix, Mlp, Optimizer, Perlin, Rng, TrainConfig};

const BIOMES: &[(char, &str)] = &[
    ('~', "ocean"),
    (':', "beach"),
    ('"', "grassland"),
    ('T', "forest"),
    ('_', "desert"),
    ('^', "mountain"),
    ('*', "snow"),
];

// (height, moisture, biome index). Hand-placed examples, not a formula.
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

fn main() {
    let seed = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3u64);
    let mut rng = Rng::new(seed);

    // Augment the hand labels with jittered copies so the boundaries are smooth.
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

    let mut net = Mlp::new(&[2, 24, 24, BIOMES.len()], Activation::Relu, Activation::Softmax, &mut rng);
    let cfg = TrainConfig { epochs: 150, batch_size: 32, loss: Loss::CrossEntropy, optimizer: Optimizer::adam(0.01) };
    let history = net.fit(&x, &y, &cfg, &mut rng);
    println!("Seed {seed}. Training loss {:.3} -> {:.3}\n", history[0], history.last().unwrap());

    let height = Perlin::new(seed);
    let moisture = Perlin::new(seed.wrapping_add(1));
    let h_cfg = Fbm { frequency: 0.04, ..Default::default() };
    let m_cfg = Fbm { frequency: 0.03, octaves: 3, ..Default::default() };

    for row in 0..28 {
        let line: String = (0..72)
            .map(|col| {
                let (fx, fy) = (col as f32, row as f32 * 2.0); // terminal cells are tall
                                                               // fBm clusters around the middle; stretch it to use the full range.
                let h = (height.fbm(fx, fy, &h_cfg) * 1.6 * 0.5 + 0.5).clamp(0.0, 1.0);
                let m = (moisture.fbm(fx + 500.0, fy, &m_cfg) * 1.8 * 0.5 + 0.5).clamp(0.0, 1.0);
                BIOMES[net.classify(&[h, m])].0
            })
            .collect();
        println!("{line}");
    }
    println!();
    for (c, name) in BIOMES {
        print!("{c} {name}   ");
    }
    println!();

    // The trained network can be shipped as a text asset.
    let saved = net.to_text();
    let reloaded = Mlp::from_text(&saved).expect("round trip");
    assert_eq!(reloaded.classify(&[0.5, 0.5]), net.classify(&[0.5, 0.5]));
    println!("\nModel saves to {} bytes of text.", saved.len());
}
