//! Learn tile rules from a small hand-drawn dungeon and generate a bigger one.
//!
//!     cargo run --example dungeon -- 7

use rusty_ml::{char_grid, OverlappingModel, Rng, WfcOptions};

/// The hand-drawn map to learn from: '#' wall, '.' floor, '+' door, '~' water,
/// 'T' treasure. '@' marks the entrance in the output.
const SAMPLE: &[&str] = &[
    "#################",
    "#.....#....#....#",
    "#..T..+....#.~~.#",
    "#.....#....+.~~.#",
    "###+###....#....#",
    "#.....###+#######",
    "#.....#.....#...#",
    "#.~~..+.....+.T.#",
    "#.....#.....#...#",
    "#################",
];

/// Learn the sample, generate a dungeon and print it. The seed comes from the command
/// line, or is 7.
fn main() {
    let seed = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(7u64);
    let mut rng = Rng::new(seed);

    // Step 1: learn the sample. Every 3x3 window of the output will be one that
    // appears in it, so rooms keep their walls and doors stay inside walls.
    let mut model = OverlappingModel::learn(&char_grid(SAMPLE), 3, false);
    // Favor walls a little so rooms get split up more often; 1.0 follows the
    // sample as drawn, lower values give long open halls.
    model.bias_tile(&'#', 2.0);
    println!("Learned {} patterns from the sample.", model.pattern_count());

    let (w, h) = (48, 20);
    // Step 2: put the entrance in the top-left room. (Forcing a full wall border as
    // fixed cells over-constrains room sizes, so we close the edge afterwards.)
    let opts = WfcOptions { fixed: vec![(2, 2, '.')], attempts: 100, ..Default::default() };

    // Step 3: generate the map, close its edge and print it.
    match model.generate_with(w, h, &opts, &mut rng) {
        Ok(mut map) => {
            for (y, row) in map.iter_mut().enumerate() {
                for (x, cell) in row.iter_mut().enumerate() {
                    if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                        *cell = '#';
                    }
                }
            }
            map[2][2] = '@';
            println!("Seed {seed}\n");
            for row in map {
                println!("{}", row.into_iter().collect::<String>());
            }
        }
        Err(e) => eprintln!("generation failed: {e}"),
    }
}
