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
//!
//! A chain counts what came after each short run of tokens in the training data,
//! then builds new sequences by picking each next token from those counts.

use crate::rng::Rng;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// Context (the last few tokens) -> what came next and how often. `None` marks the
/// start of a sequence in a context, and the end of one as a next token.
///
/// The options are in first-seen order, not hash order, so that the same seed always
/// gives the same sequence.
type Transitions<T> = HashMap<Vec<Option<T>>, Vec<(Option<T>, u32)>>;

// ##################################
// Markov Chain
// ##################################

/// A Markov chain over tokens of type `T`, with a fixed context length (`order`).
///
/// Sequences are padded with a start and an end marker, so generated sequences begin
/// and end the way the training sequences did.
///
/// Rep invariant:
/// - `order >= 1`
/// - every context in the table has `order` entries
/// - every context has at least one option, and every count is above 0
#[derive(Clone, Debug)]
pub struct MarkovChain<T: Clone + Eq + Hash> {
    /// How many previous tokens are used to predict the next one.
    order: usize,
    // The learned counts.
    table: Transitions<T>,
}

impl<T: Clone + Eq + Hash> MarkovChain<T> {
    /// Create an untrained chain.
    ///
    /// Parameters:
    /// - order: how many previous tokens predict the next one. A higher order stays
    ///   closer to the training data, and a lower one mixes more freely.
    ///
    /// Returns:
    /// - The empty chain.
    ///
    /// Preconditions:
    /// - `order >= 1`.
    ///
    /// Error Conditions:
    /// - Panics if order is 0.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn new(order: usize) -> Self {
        assert!(order >= 1, "MarkovChain order must be at least 1");
        MarkovChain { order, table: HashMap::new() }
    }

    /// Get the context length.
    ///
    /// Returns:
    /// - How many previous tokens predict the next one.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn order(&self) -> usize {
        self.order
    }

    /// Check whether the chain still needs training.
    ///
    /// Returns:
    /// - `true` if nothing has been trained yet.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Learn from one sequence. Call it once for each training sequence.
    ///
    /// Parameters:
    /// - sequence: the tokens, in order.
    ///
    /// Notes:
    /// - An empty sequence counts too: it teaches the chain that a sequence may end
    ///   right away.
    ///
    /// Postconditions:
    /// - Every step of the sequence has been counted once more.
    ///
    /// Side Effects:
    /// - Adds to the learned counts.
    ///
    /// Complexity:
    /// - Time: O(length * (order + options per context)).
    pub fn train(&mut self, sequence: &[T]) {
        // Pad with start markers and one end marker, so that the first tokens have a
        // full context and the end is learned like any other step.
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

    /// Generate one sequence.
    ///
    /// Parameters:
    /// - rng: random number generator.
    /// - max_len: most tokens to generate.
    /// - temperature: 1 follows the training data, lower values favor the most common
    ///   steps, and higher values favor rare ones.
    ///
    /// Returns:
    /// - The sequence, with at most max_len tokens. It is empty if the chain has not
    ///   been trained.
    ///
    /// Notes:
    /// - A sequence that reaches max_len is cut off there, so it may not end the way the
    ///   training sequences do.
    /// - A temperature below 0.001 is treated as 0.001, which nearly always picks the
    ///   most common step. Steps that are equally common stay equally likely.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(max_len * (order + options per context)).
    pub fn generate(&self, rng: &mut Rng, max_len: usize, temperature: f32) -> Vec<T> {
        let mut context: Vec<Option<T>> = vec![None; self.order];
        let mut out = Vec::new();
        while out.len() < max_len {
            let Some(options) = self.table.get(&context) else { break };
            let most = options.iter().map(|(_, c)| *c).max().unwrap_or(1) as f32;
            let weights: Vec<f32> = options
                .iter()
                .map(|(_, c)| {
                    let c = *c as f32;
                    if (temperature - 1.0).abs() < 1e-6 {
                        c
                    } else {
                        // The same odds as c^(1 / temperature), but compared with the most
                        // common step, so the largest weight is 1 and nothing overflows.
                        ((c.ln() - most.ln()) / temperature.max(1e-3)).exp()
                    }
                })
                .collect();
            let Some(i) = rng.weighted_index(&weights) else { break };
            match &options[i].0 {
                // The end marker was picked.
                None => break,
                Some(tok) => {
                    out.push(tok.clone());
                    // Slide the context along by one token.
                    context.remove(0);
                    context.push(Some(tok.clone()));
                }
            }
        }
        out
    }
}

// ##################################
// Name Generator
// ##################################

/// Settings for [`NameGenerator::generate_with`].
///
/// The default is 3 to 12 letters, no names from the training data, any first letter,
/// a temperature of 1 and up to 200 attempts.
#[derive(Clone, Debug, PartialEq)]
pub struct NameOptions {
    /// Fewest characters in a name.
    pub min_len: usize,
    /// Most characters in a name.
    pub max_len: usize,
    /// Reject names that appear in the training data. Upper and lower case count as
    /// different.
    pub reject_training_names: bool,
    /// Required start of the name, if any. Must match the training data's upper and lower
    /// case. Names that don't match are thrown away, so a rare start needs more attempts.
    pub starts_with: Option<String>,
    /// How adventurous the names are. See [`MarkovChain::generate`].
    pub temperature: f32,
    /// How many candidates to try before giving up. 0 is treated as 1.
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

/// A name generator: a Markov chain of letters.
///
/// Rep invariant:
/// - `training` holds every name the chain was trained on
#[derive(Clone, Debug)]
pub struct NameGenerator {
    chain: MarkovChain<char>,
    training: HashSet<String>,
}

impl NameGenerator {
    /// Create a generator from a list of example names.
    ///
    /// Parameters:
    /// - names: the examples. A few dozen in the same style work best. Spaces around a
    ///   name are removed, and blank names are skipped.
    /// - order: how many letters predict the next one. 2 or 3 works well for names.
    ///
    /// Returns:
    /// - The trained generator.
    ///
    /// Preconditions:
    /// - `order >= 1`.
    ///
    /// Error Conditions:
    /// - Panics if order is 0.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(total letters * (order + options per context)).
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

    /// Generate a new name with the default options.
    ///
    /// Parameters:
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The name, or `None` if no attempt gave a suitable one.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: the same as [`NameGenerator::generate_with`].
    pub fn generate(&self, rng: &mut Rng) -> Option<String> {
        self.generate_with(rng, &NameOptions::default())
    }

    /// Generate a name that meets the given requirements.
    ///
    /// Generates candidates until one meets them all.
    ///
    /// Parameters:
    /// - rng: random number generator.
    /// - opts: the requirements. See [`NameOptions`].
    ///
    /// Returns:
    /// - The name.
    /// - `None` if no suitable name was found in `max_attempts` tries, e.g. because there
    ///   are few training names or the requirements are too strict.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(max_attempts * max_len * (order + options per context)).
    pub fn generate_with(&self, rng: &mut Rng, opts: &NameOptions) -> Option<String> {
        for _ in 0..opts.max_attempts.max(1) {
            // Ask for one letter too many: a name that uses it is too long and gets
            // rejected, instead of being cut off in the middle.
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

    /// Generate a list of different names.
    ///
    /// Parameters:
    /// - rng: random number generator.
    /// - count: number of names wanted.
    /// - opts: the requirements. See [`NameOptions`].
    ///
    /// Returns:
    /// - The names, all different. There can be fewer than count if the generator runs
    ///   out of new ones.
    ///
    /// Notes:
    /// - Gives up after `max_attempts` failures (a repeat, or no suitable name) in total.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O((count + max_attempts) * the cost of one
    ///   [`NameGenerator::generate_with`]).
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

// ##################################
// Helpers
// ##################################

/// Capitalize the first letter of a word ("eldermoor" -> "Eldermoor").
///
/// Parameters:
/// - s: the word.
///
/// Returns:
/// - A copy with the first letter in upper case and the rest unchanged. An empty
///   string stays empty.
///
/// Side Effects:
/// - None.
///
/// Complexity:
/// - Time: O(s.len()).
pub fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        // One letter can become several in upper case, e.g. the German sharp s.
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
    fn low_temperature_picks_the_most_common() {
        let mut chain = MarkovChain::new(1);
        for _ in 0..99 {
            chain.train(&['a']);
        }
        chain.train(&['b']);
        let mut rng = Rng::new(1);
        // 99 to the power 1 / temperature doesn't fit in an f32 at any of these
        for temperature in [0.05, 0.01, 0.0] {
            for _ in 0..100 {
                assert_eq!(chain.generate(&mut rng, 5, temperature), vec!['a'], "temperature {temperature}");
            }
        }
    }

    #[test]
    fn capitalize_works() {
        assert_eq!(capitalize("eldermoor"), "Eldermoor");
        assert_eq!(capitalize(""), "");
    }
}
