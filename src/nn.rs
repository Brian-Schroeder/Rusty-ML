//! Small feed-forward neural networks (multi-layer perceptrons).
//!
//! Typical procgen uses: learn a designer's hand-labelled examples (biome from
//! height and moisture, loot tier from depth and difficulty), then evaluate the
//! network over a noise field; or train a next-token classifier and sample
//! from it with a temperature.
//!
//! ```
//! use rusty_ml::{Activation, Loss, Matrix, Mlp, Optimizer, Rng, TrainConfig};
//!
//! let mut rng = Rng::new(1);
//! // XOR
//! let x = Matrix::from_rows(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]);
//! let y = Matrix::from_rows(&[[0.0], [1.0], [1.0], [0.0]]);
//! let mut net = Mlp::new(&[2, 8, 1], Activation::Tanh, Activation::Sigmoid, &mut rng);
//! let cfg = TrainConfig { epochs: 2000, batch_size: 4, loss: Loss::CrossEntropy,
//!                         optimizer: Optimizer::adam(0.05) };
//! net.fit(&x, &y, &cfg, &mut rng);
//! assert!(net.predict_one(&[1.0, 0.0])[0] > 0.5);
//! assert!(net.predict_one(&[1.0, 1.0])[0] < 0.5);
//! ```

use crate::matrix::Matrix;
use crate::rng::Rng;
use std::fmt;

/// Activation function applied after a dense layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
    LeakyRelu,
    Sigmoid,
    Tanh,
    /// Row-wise softmax. Only valid as the output layer with [`Loss::CrossEntropy`].
    Softmax,
}

impl Activation {
    fn apply(self, m: &mut Matrix) {
        match self {
            Activation::Identity => {}
            Activation::Relu => m.data.iter_mut().for_each(|x| *x = x.max(0.0)),
            Activation::LeakyRelu => m.data.iter_mut().for_each(|x| {
                if *x < 0.0 {
                    *x *= 0.01
                }
            }),
            Activation::Sigmoid => m.data.iter_mut().for_each(|x| *x = sigmoid(*x)),
            Activation::Tanh => m.data.iter_mut().for_each(|x| *x = x.tanh()),
            Activation::Softmax => {
                for r in 0..m.rows {
                    softmax_in_place(m.row_mut(r));
                }
            }
        }
    }

    /// Derivative expressed in terms of the activation's *output* `y`.
    fn derivative_from_output(self, y: f32) -> f32 {
        match self {
            Activation::Identity | Activation::Softmax => 1.0,
            Activation::Relu => {
                if y > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::LeakyRelu => {
                if y > 0.0 {
                    1.0
                } else {
                    0.01
                }
            }
            Activation::Sigmoid => y * (1.0 - y),
            Activation::Tanh => 1.0 - y * y,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Activation::Identity => "identity",
            Activation::Relu => "relu",
            Activation::LeakyRelu => "leaky_relu",
            Activation::Sigmoid => "sigmoid",
            Activation::Tanh => "tanh",
            Activation::Softmax => "softmax",
        }
    }

    fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "identity" => Activation::Identity,
            "relu" => Activation::Relu,
            "leaky_relu" => Activation::LeakyRelu,
            "sigmoid" => Activation::Sigmoid,
            "tanh" => Activation::Tanh,
            "softmax" => Activation::Softmax,
            _ => return None,
        })
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable softmax over a slice, in place.
pub fn softmax_in_place(xs: &mut [f32]) {
    let max = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        xs.iter_mut().for_each(|x| *x /= sum);
    }
}

/// Training loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Mean squared error, for regression.
    Mse,
    /// Cross-entropy. Use with a `Softmax` output (one-hot targets) or a
    /// `Sigmoid` output (independent 0/1 targets).
    CrossEntropy,
}

/// Gradient-descent optimiser.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Optimizer {
    Sgd { lr: f32 },
    Adam { lr: f32, beta1: f32, beta2: f32, eps: f32 },
}

impl Optimizer {
    /// Adam with the usual defaults and the given learning rate.
    pub fn adam(lr: f32) -> Self {
        Optimizer::Adam { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }

    /// Plain stochastic gradient descent.
    pub fn sgd(lr: f32) -> Self {
        Optimizer::Sgd { lr }
    }
}

/// Settings for [`Mlp::fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub loss: Loss,
    pub optimizer: Optimizer,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { epochs: 100, batch_size: 32, loss: Loss::Mse, optimizer: Optimizer::adam(0.01) }
    }
}

/// A fully connected layer: `y = activation(x * W + b)`.
#[derive(Clone, Debug)]
pub struct Dense {
    /// Shape `inputs x outputs`.
    pub weights: Matrix,
    pub bias: Vec<f32>,
    pub activation: Activation,
    // Adam moments.
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl Dense {
    /// A layer with He (ReLU-family) or Xavier (others) initialisation.
    pub fn new(inputs: usize, outputs: usize, activation: Activation, rng: &mut Rng) -> Self {
        let std = match activation {
            Activation::Relu | Activation::LeakyRelu => (2.0 / inputs as f32).sqrt(),
            _ => (2.0 / (inputs + outputs) as f32).sqrt(),
        };
        Self::from_parts(Matrix::random_normal(inputs, outputs, std, rng), vec![0.0; outputs], activation)
    }

    fn from_parts(weights: Matrix, bias: Vec<f32>, activation: Activation) -> Self {
        let n = weights.data.len();
        let o = bias.len();
        Dense { weights, bias, activation, m_w: vec![0.0; n], v_w: vec![0.0; n], m_b: vec![0.0; o], v_b: vec![0.0; o] }
    }

    pub fn inputs(&self) -> usize {
        self.weights.rows
    }

    pub fn outputs(&self) -> usize {
        self.weights.cols
    }

    pub fn forward(&self, x: &Matrix) -> Matrix {
        let mut z = x.matmul(&self.weights);
        z.add_row_vector(&self.bias);
        self.activation.apply(&mut z);
        z
    }

    fn apply_gradients(&mut self, gw: &Matrix, gb: &[f32], opt: &Optimizer, step: u64) {
        match *opt {
            Optimizer::Sgd { lr } => {
                for (w, g) in self.weights.data.iter_mut().zip(&gw.data) {
                    *w -= lr * g;
                }
                for (b, g) in self.bias.iter_mut().zip(gb) {
                    *b -= lr * g;
                }
            }
            Optimizer::Adam { lr, beta1, beta2, eps } => {
                let c1 = 1.0 - beta1.powi(step as i32);
                let c2 = 1.0 - beta2.powi(step as i32);
                let update = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    *p -= lr * (*m / c1) / ((*v / c2).sqrt() + eps);
                };
                for i in 0..self.weights.data.len() {
                    update(&mut self.weights.data[i], gw.data[i], &mut self.m_w[i], &mut self.v_w[i]);
                }
                for (i, &g) in gb.iter().enumerate() {
                    update(&mut self.bias[i], g, &mut self.m_b[i], &mut self.v_b[i]);
                }
            }
        }
    }
}

/// Error returned when loading a saved network fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseModelError(pub String);

impl fmt::Display for ParseModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "could not parse model: {}", self.0)
    }
}

impl std::error::Error for ParseModelError {}

/// A multi-layer perceptron.
#[derive(Clone, Debug)]
pub struct Mlp {
    pub layers: Vec<Dense>,
    step: u64,
}

impl Mlp {
    /// Builds a network. `sizes` lists the width of every layer including the
    /// input, e.g. `&[2, 16, 16, 4]`.
    pub fn new(sizes: &[usize], hidden: Activation, output: Activation, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "Mlp::new needs at least an input and an output size");
        let n = sizes.len() - 1;
        let layers = (0..n)
            .map(|i| {
                let act = if i == n - 1 { output } else { hidden };
                Dense::new(sizes[i], sizes[i + 1], act, rng)
            })
            .collect();
        Mlp { layers, step: 0 }
    }

    pub fn input_size(&self) -> usize {
        self.layers[0].inputs()
    }

    pub fn output_size(&self) -> usize {
        self.layers.last().unwrap().outputs()
    }

    /// Runs a batch (one sample per row) through the network.
    pub fn predict(&self, x: &Matrix) -> Matrix {
        let mut a = self.layers[0].forward(x);
        for layer in &self.layers[1..] {
            a = layer.forward(&a);
        }
        a
    }

    /// Runs a single sample through the network.
    pub fn predict_one(&self, x: &[f32]) -> Vec<f32> {
        self.predict(&Matrix::from_vec(1, x.len(), x.to_vec())).data
    }

    /// Index of the highest output for one sample.
    pub fn classify(&self, x: &[f32]) -> usize {
        crate::matrix::argmax(&self.predict_one(x))
    }

    /// Samples a class index from the network's outputs, treated as
    /// probabilities, sharpened or flattened by `temperature`.
    ///
    /// `temperature` near 0 approaches argmax; 1 samples the distribution as
    /// learned; above 1 gives more surprising picks. This is the main knob for
    /// "same rules, more variety" in procedural content.
    pub fn sample(&self, x: &[f32], temperature: f32, rng: &mut Rng) -> usize {
        let probs = self.predict_one(x);
        sample_with_temperature(&probs, temperature, rng)
    }

    /// One gradient step on a batch. Returns the loss before the update.
    pub fn train_batch(&mut self, x: &Matrix, y: &Matrix, loss: Loss, opt: &Optimizer) -> f32 {
        let out_act = self.layers.last().unwrap().activation;
        match loss {
            Loss::CrossEntropy => assert!(
                matches!(out_act, Activation::Softmax | Activation::Sigmoid),
                "CrossEntropy loss needs a Softmax or Sigmoid output layer"
            ),
            Loss::Mse => assert!(out_act != Activation::Softmax, "use CrossEntropy loss with a Softmax output"),
        }
        assert_eq!(x.rows, y.rows, "inputs and targets have different numbers of rows");
        assert_eq!(y.cols, self.output_size(), "target width does not match the output layer");

        // Forward, keeping every activation.
        let mut acts = Vec::with_capacity(self.layers.len() + 1);
        acts.push(x.clone());
        for layer in &self.layers {
            let next = layer.forward(acts.last().unwrap());
            acts.push(next);
        }
        let out = acts.last().unwrap();
        let batch = x.rows as f32;

        let (loss_value, mut delta) = match loss {
            Loss::Mse => {
                let diff = out.sub(y);
                let n = diff.data.len() as f32;
                let value = diff.data.iter().map(|d| d * d).sum::<f32>() / n;
                let mut delta = diff.map(|d| 2.0 * d / n);
                for (d, &o) in delta.data.iter_mut().zip(&out.data) {
                    *d *= out_act.derivative_from_output(o);
                }
                (value, delta)
            }
            Loss::CrossEntropy => {
                const EPS: f32 = 1e-7;
                let value = if out_act == Activation::Softmax {
                    -out.data.iter().zip(&y.data).map(|(&p, &t)| t * (p.max(EPS)).ln()).sum::<f32>() / batch
                } else {
                    -out.data
                        .iter()
                        .zip(&y.data)
                        .map(|(&p, &t)| t * p.max(EPS).ln() + (1.0 - t) * (1.0 - p).max(EPS).ln())
                        .sum::<f32>()
                        / batch
                };
                // Softmax+CE and Sigmoid+BCE share this simple gradient.
                (value, out.sub(y).map(|d| d / batch))
            }
        };

        self.step += 1;
        for i in (0..self.layers.len()).rev() {
            let input = &acts[i];
            let gw = input.t_matmul(&delta);
            let gb = delta.column_sums();
            let next_delta = if i > 0 {
                let mut back = delta.matmul_t(&self.layers[i].weights);
                let prev_act = self.layers[i - 1].activation;
                for (d, &a) in back.data.iter_mut().zip(&acts[i].data) {
                    *d *= prev_act.derivative_from_output(a);
                }
                Some(back)
            } else {
                None
            };
            self.layers[i].apply_gradients(&gw, &gb, opt, self.step);
            if let Some(d) = next_delta {
                delta = d;
            }
        }
        loss_value
    }

    /// Trains on a whole dataset with shuffled mini-batches.
    /// Returns the mean loss of each epoch.
    pub fn fit(&mut self, x: &Matrix, y: &Matrix, cfg: &TrainConfig, rng: &mut Rng) -> Vec<f32> {
        assert!(x.rows > 0, "cannot train on an empty dataset");
        let batch_size = cfg.batch_size.max(1);
        let mut order: Vec<usize> = (0..x.rows).collect();
        let mut history = Vec::with_capacity(cfg.epochs);
        for _ in 0..cfg.epochs {
            rng.shuffle(&mut order);
            let mut total = 0.0;
            let mut batches = 0;
            for chunk in order.chunks(batch_size) {
                let bx = x.select_rows(chunk);
                let by = y.select_rows(chunk);
                total += self.train_batch(&bx, &by, cfg.loss, &cfg.optimizer);
                batches += 1;
            }
            history.push(total / batches as f32);
        }
        history
    }

    /// Serialises the weights to a plain-text format. Optimiser state is not saved.
    ///
    /// Train offline, ship the string as an asset, and load it at runtime with
    /// [`Mlp::from_text`].
    pub fn to_text(&self) -> String {
        let mut s = String::from("rusty-ml-mlp 1\n");
        s.push_str(&format!("{}\n", self.layers.len()));
        for l in &self.layers {
            s.push_str(&format!("{} {} {}\n", l.inputs(), l.outputs(), l.activation.name()));
            let w: Vec<String> = l.weights.data.iter().map(|v| v.to_string()).collect();
            s.push_str(&w.join(" "));
            s.push('\n');
            let b: Vec<String> = l.bias.iter().map(|v| v.to_string()).collect();
            s.push_str(&b.join(" "));
            s.push('\n');
        }
        s
    }

    /// Loads a network written by [`Mlp::to_text`].
    pub fn from_text(text: &str) -> Result<Self, ParseModelError> {
        let err = |m: &str| ParseModelError(m.to_string());
        let mut lines = text.lines();
        if lines.next().map(str::trim) != Some("rusty-ml-mlp 1") {
            return Err(err("missing or unsupported header"));
        }
        let count: usize = lines.next().and_then(|l| l.trim().parse().ok()).ok_or_else(|| err("bad layer count"))?;
        if count == 0 {
            return Err(err("model has no layers"));
        }
        let parse_floats = |line: Option<&str>, n: usize, what: &str| -> Result<Vec<f32>, ParseModelError> {
            let line = line.ok_or_else(|| err(&format!("missing {what}")))?;
            let v: Result<Vec<f32>, _> = line.split_whitespace().map(str::parse).collect();
            let v = v.map_err(|_| err(&format!("bad number in {what}")))?;
            if v.len() != n {
                return Err(err(&format!("{what} has {} values, expected {n}", v.len())));
            }
            Ok(v)
        };
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let header = lines.next().ok_or_else(|| err("missing layer header"))?;
            let parts: Vec<&str> = header.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(err("bad layer header"));
            }
            let inputs: usize = parts[0].parse().map_err(|_| err("bad input size"))?;
            let outputs: usize = parts[1].parse().map_err(|_| err("bad output size"))?;
            let act = Activation::from_name(parts[2]).ok_or_else(|| err("unknown activation"))?;
            if let Some(prev) = layers.last() {
                let prev: &Dense = prev;
                if prev.outputs() != inputs {
                    return Err(err(&format!("layer {i} input size does not match previous layer")));
                }
            }
            let w = parse_floats(lines.next(), inputs * outputs, "weights")?;
            let b = parse_floats(lines.next(), outputs, "bias")?;
            layers.push(Dense::from_parts(Matrix::from_vec(inputs, outputs, w), b, act));
        }
        Ok(Mlp { layers, step: 0 })
    }
}

/// Samples an index from a probability vector reshaped by `temperature`.
pub fn sample_with_temperature(probs: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    if temperature <= 1e-6 {
        return crate::matrix::argmax(probs);
    }
    let mut logits: Vec<f32> = probs.iter().map(|&p| p.max(1e-12).ln() / temperature).collect();
    softmax_in_place(&mut logits);
    rng.weighted_index(&logits).unwrap_or_else(|| crate::matrix::argmax(probs))
}

/// Turns class labels into one-hot rows.
pub fn one_hot(labels: &[usize], classes: usize) -> Matrix {
    let mut m = Matrix::zeros(labels.len(), classes);
    for (r, &l) in labels.iter().enumerate() {
        assert!(l < classes, "label {l} out of range for {classes} classes");
        m.set(r, l, 1.0);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xor() -> (Matrix, Matrix) {
        (
            Matrix::from_rows(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
            Matrix::from_rows(&[[0.0], [1.0], [1.0], [0.0]]),
        )
    }

    #[test]
    fn learns_xor_with_mse() {
        let mut rng = Rng::new(11);
        let (x, y) = xor();
        let mut net = Mlp::new(&[2, 8, 1], Activation::Tanh, Activation::Sigmoid, &mut rng);
        let cfg = TrainConfig { epochs: 3000, batch_size: 4, loss: Loss::Mse, optimizer: Optimizer::adam(0.02) };
        let hist = net.fit(&x, &y, &cfg, &mut rng);
        assert!(hist.last().unwrap() < &0.01, "final loss {}", hist.last().unwrap());
    }

    #[test]
    fn learns_classes_with_softmax() {
        let mut rng = Rng::new(2);
        // Three clusters on a line.
        let mut xs = Vec::new();
        let mut labels = Vec::new();
        for i in 0..90 {
            let c = i % 3;
            xs.push([c as f32 * 2.0 - 2.0 + rng.range_f32(-0.4, 0.4)]);
            labels.push(c);
        }
        let x = Matrix::from_rows(&xs);
        let y = one_hot(&labels, 3);
        let mut net = Mlp::new(&[1, 16, 3], Activation::Relu, Activation::Softmax, &mut rng);
        let cfg =
            TrainConfig { epochs: 300, batch_size: 16, loss: Loss::CrossEntropy, optimizer: Optimizer::adam(0.02) };
        net.fit(&x, &y, &cfg, &mut rng);
        assert_eq!(net.classify(&[-2.0]), 0);
        assert_eq!(net.classify(&[0.0]), 1);
        assert_eq!(net.classify(&[2.0]), 2);
    }

    #[test]
    fn sgd_reduces_loss() {
        let mut rng = Rng::new(4);
        let x = Matrix::from_rows(&[[0.0], [0.5], [1.0]]);
        let y = Matrix::from_rows(&[[1.0], [2.0], [3.0]]);
        let mut net = Mlp::new(&[1, 1], Activation::Identity, Activation::Identity, &mut rng);
        let cfg = TrainConfig { epochs: 500, batch_size: 3, loss: Loss::Mse, optimizer: Optimizer::sgd(0.3) };
        let hist = net.fit(&x, &y, &cfg, &mut rng);
        assert!(hist.last().unwrap() < &1e-4);
    }

    #[test]
    fn text_round_trip_is_exact() {
        let mut rng = Rng::new(8);
        let net = Mlp::new(&[3, 5, 2], Activation::LeakyRelu, Activation::Softmax, &mut rng);
        let loaded = Mlp::from_text(&net.to_text()).unwrap();
        let input = [0.3, -1.2, 0.7];
        assert_eq!(net.predict_one(&input), loaded.predict_one(&input));
    }

    #[test]
    fn from_text_rejects_garbage() {
        assert!(Mlp::from_text("hello").is_err());
        assert!(Mlp::from_text("rusty-ml-mlp 1\n1\n2 1 relu\n1 2 3\n0\n").is_err());
    }

    #[test]
    fn temperature_zero_is_argmax() {
        let mut rng = Rng::new(0);
        for _ in 0..50 {
            assert_eq!(sample_with_temperature(&[0.1, 0.7, 0.2], 0.0, &mut rng), 1);
        }
    }
}
