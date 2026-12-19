//! Generate fantasy town names from a handful of examples.
//!
//!     cargo run --example names -- 42

use rusty_ml::{capitalize, NameGenerator, NameOptions, Rng};

const TOWNS: &[&str] = &[
    "aldermoor",
    "ashbury",
    "blackwater",
    "briarwick",
    "caldermere",
    "corrowdale",
    "dunhollow",
    "eastmarch",
    "elderglen",
    "fallowmere",
    "frostford",
    "glenhaven",
    "greywatch",
    "hollowfen",
    "ironhold",
    "kingsbarrow",
    "lakeshire",
    "marrowby",
    "northwold",
    "oakenshaw",
    "ravenholt",
    "redbrook",
    "saltmarsh",
    "stonereach",
    "thornbury",
    "underhill",
    "westerfold",
    "willowmere",
    "wyvernstead",
    "yarrowby",
];

fn main() {
    let seed = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1u64);
    let mut rng = Rng::new(seed);
    let generator = NameGenerator::train(TOWNS, 3);

    println!("Seed {seed}\n");
    for (label, temperature) in [("Conservative (0.6)", 0.6), ("As learned (1.0)", 1.0), ("Wild (1.6)", 1.6)] {
        let opts = NameOptions { min_len: 5, max_len: 12, temperature, ..Default::default() };
        let names: Vec<String> = generator.generate_unique(&mut rng, 6, &opts).iter().map(|n| capitalize(n)).collect();
        println!("{label:20} {}", names.join(", "));
    }
}
