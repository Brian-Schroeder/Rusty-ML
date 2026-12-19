//! N-gram Markov chains for sequences: names, words, quest titles, or any
//! sequence of tokens (room types along a dungeon path, notes in a melody).
//!
//! ```
//! use rusty_ml::{NameGenerator, Rng};
//!
//! let names = ["aldermoor", "briarwick", "caldera", "dunmere", "eastholt", "fallowmere"];
//! let generator = NameGenerator::train(&names, 2);
//! let mut rng = Rng::new(7);
//! let name = generator.generate(&mut rng).unwrap();
//! assert!(!name.is_empty());
//! ```

use crate::rng::Rng;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

type Transitions<T> = HashMap<Vec<Option<T>>, Vec<(Option<T>, u32)>>;

/// A Markov chain over tokens of type `T`, with a fixed context length (`order`).
///
/// Sequences are padded with an implicit start/end marker, so generated
/// sequences begin and end the way training sequences did.
#[derive(Clone, Debug)]
pub struct MarkovChain<T: Clone + Eq + Hash> {
    order: usize,
    // context -> list of (next token or end-marker, count), in first-seen order
    // so that generation is deterministic for a given seed.
    table: Transitions<T>,
}

impl<T: Clone + Eq + Hash> MarkovChain<T> {
    /// An empty chain. `order` is how many previous tokens predict the next (at least 1).
    pub fn new(order: usize) -> Self {
        assert!(order >= 1, "MarkovChain order must be at least 1");
        MarkovChain { order, table: HashMap::new() }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// True if nothing has been trained yet.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Adds one training sequence.
    pub fn train(&mut self, sequence: &[T]) {
        let mut padded: Vec<Option<T>> = vec![None; self.order];
        padded.extend(sequence.iter().cloned().map(Some));
        padded.push(None);
        for i in self.order..padded.len() {
            let context = padded[i - self.order..i].to_vec();
            let next = padded[i].clone();
            let entry = self.table.entry(context).or_default();
            match entry.iter_mut().find(|(t, _)| *t == next) {
                Some((_, c)) => *c += 1,
                None => entry.push((next, 1)),
            }
        }
    }

    /// Generates one sequence of at most `max_len` tokens.
    ///
    /// `temperature` reshapes the learned probabilities: 1.0 follows the data,
    /// lower values favour the most common transitions, higher values favour
    /// rare ones.
    pub fn generate(&self, rng: &mut Rng, max_len: usize, temperature: f32) -> Vec<T> {
        let mut context: Vec<Option<T>> = vec![None; self.order];
        let mut out = Vec::new();
        while out.len() < max_len {
            let Some(options) = self.table.get(&context) else { break };
            let weights: Vec<f32> = options
                .iter()
                .map(|(_, c)| {
                    let c = *c as f32;
                    if (temperature - 1.0).abs() < 1e-6 {
                        c
                    } else {
                        c.powf(1.0 / temperature.max(1e-3))
                    }
                })
                .collect();
            let Some(i) = rng.weighted_index(&weights) else { break };
            match &options[i].0 {
                None => break,
                Some(tok) => {
                    out.push(tok.clone());
                    context.remove(0);
                    context.push(Some(tok.clone()));
                }
            }
        }
        out
    }
}

/// Settings for [`NameGenerator::generate_with`].
#[derive(Clone, Debug, PartialEq)]
pub struct NameOptions {
    pub min_len: usize,
    pub max_len: usize,
    /// Reject names that appear verbatim in the training data.
    pub reject_training_names: bool,
    /// Optional required prefix (case-insensitive is up to you: training data is used as given).
    pub starts_with: Option<String>,
    pub temperature: f32,
    /// How many candidates to try before giving up.
    pub max_attempts: usize,
}

impl Default for NameOptions {
    fn default() -> Self {
        NameOptions {
            min_len: 3,
            max_len: 12,
            reject_training_names: true,
            starts_with: None,
            temperature: 1.0,
            max_attempts: 200,
        }
    }
}

/// A character-level Markov name generator.
#[derive(Clone, Debug)]
pub struct NameGenerator {
    chain: MarkovChain<char>,
    training: HashSet<String>,
}

impl NameGenerator {
    /// Trains on a list of example names. `order` 2 or 3 works well for names.
    pub fn train<S: AsRef<str>>(names: &[S], order: usize) -> Self {
        let mut chain = MarkovChain::new(order);
        let mut training = HashSet::new();
        for n in names {
            let n = n.as_ref().trim();
            if n.is_empty() {
                continue;
            }
            let chars: Vec<char> = n.chars().collect();
            chain.train(&chars);
            training.insert(n.to_string());
        }
        NameGenerator { chain, training }
    }

    /// Generates a new name with default options.
    pub fn generate(&self, rng: &mut Rng) -> Option<String> {
        self.generate_with(rng, &NameOptions::default())
    }

    /// Generates a name meeting the given constraints, or `None` if none was
    /// found within `max_attempts`.
    pub fn generate_with(&self, rng: &mut Rng, opts: &NameOptions) -> Option<String> {
        for _ in 0..opts.max_attempts.max(1) {
            let chars = self.chain.generate(rng, opts.max_len + 1, opts.temperature);
            let len = chars.len();
            if len < opts.min_len || len > opts.max_len {
                continue;
            }
            let name: String = chars.into_iter().collect();
            if opts.reject_training_names && self.training.contains(&name) {
                continue;
            }
            if let Some(p) = &opts.starts_with {
                if !name.starts_with(p.as_str()) {
                    continue;
                }
            }
            return Some(name);
        }
        None
    }

    /// Generates up to `count` distinct names.
    pub fn generate_unique(&self, rng: &mut Rng, count: usize, opts: &NameOptions) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut misses = 0;
        while out.len() < count && misses < opts.max_attempts.max(1) {
            match self.generate_with(rng, opts) {
                Some(n) if seen.insert(n.clone()) => out.push(n),
                _ => misses += 1,
            }
        }
        out
    }
}

/// Capitalises the first letter of a word ("eldermoor" -> "Eldermoor").
pub fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_seed() {
        let g = NameGenerator::train(&["anna", "annabel", "bella", "isabel", "mabel", "belinda"], 2);
        let a: Vec<_> = (0..5).map(|i| g.generate(&mut Rng::new(i))).collect();
        let b: Vec<_> = (0..5).map(|i| g.generate(&mut Rng::new(i))).collect();
        assert_eq!(a, b);
    }

    #[test]
    fn respects_constraints() {
        let names = ["thornwick", "thistledown", "thornbury", "ashford", "ashbury", "whitford", "blackwick"];
        let g = NameGenerator::train(&names, 2);
        let mut rng = Rng::new(3);
        let opts = NameOptions { min_len: 5, max_len: 10, ..Default::default() };
        for n in g.generate_unique(&mut rng, 10, &opts) {
            assert!((5..=10).contains(&n.chars().count()), "{n}");
            assert!(!names.contains(&n.as_str()), "{n} was in training data");
        }
    }

    #[test]
    fn only_produces_seen_transitions() {
        let mut chain = MarkovChain::new(1);
        chain.train(&[1, 2, 3]);
        let mut rng = Rng::new(0);
        for _ in 0..20 {
            assert_eq!(chain.generate(&mut rng, 10, 1.0), vec![1, 2, 3]);
        }
    }

    #[test]
    fn generic_tokens() {
        #[derive(Clone, PartialEq, Eq, Hash, Debug)]
        enum Room {
            Start,
            Hall,
            Treasure,
            Boss,
        }
        let mut chain = MarkovChain::new(1);
        chain.train(&[Room::Start, Room::Hall, Room::Hall, Room::Treasure, Room::Boss]);
        chain.train(&[Room::Start, Room::Hall, Room::Boss]);
        let mut rng = Rng::new(5);
        let seq = chain.generate(&mut rng, 20, 1.0);
        assert_eq!(seq.first(), Some(&Room::Start));
        assert_eq!(seq.last(), Some(&Room::Boss));
    }

    #[test]
    fn capitalize_works() {
        assert_eq!(capitalize("eldermoor"), "Eldermoor");
        assert_eq!(capitalize(""), "");
    }
}
