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
//!
//! Samples are the rows of a matrix: a batch of m samples with n features is an
//! (m x n) matrix, and the network turns it into an (m x outputs) matrix.

use crate::matrix::Matrix;
use crate::rng::Rng;
use std::fmt;

// ##################################
// Activation Functions
// ##################################

/// Activation function applied after a dense layer.
///
/// Without one, any number of layers could only learn a straight-line relationship.
/// ReLU is a good first choice for hidden layers. The output layer depends on the
/// task: `Identity` for any number, `Sigmoid` for a yes/no answer, `Softmax` for
/// picking one of several classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// f(x) = x
    Identity,
    /// f(x) = max(0, x)
    Relu,
    /// f(x) = x if x >= 0, otherwise 0.01 * x
    LeakyRelu,
    /// f(x) = 1 / (1 + e^(-x)), from 0 to 1
    Sigmoid,
    /// f(x) = tanh(x), from -1 to 1
    Tanh,
    /// f(x) = e^x / sum(e^x) over each row, which gives probabilities that add up to 1.
    /// Only valid as the output layer with [`Loss::CrossEntropy`].
    Softmax,
}

impl Activation {
    /// Apply the function to every element of m, in place. Softmax works on whole rows.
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

    /// Derivative of the function, worked out from its *output* y. The outputs are kept
    /// from the forward pass, so the inputs don't have to be.
    ///
    /// Softmax returns 1 because it is only used with cross-entropy, where
    /// `train_batch` works out the combined derivative itself.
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

    /// Name used in saved models. Changing one breaks every model saved with it.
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

    /// The opposite of `name`. Returns `None` if the name is unknown.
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

/// Sigmoid function: squeezes any number into the range from 0 to 1.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Turn a list of scores into probabilities, in place: `x = e^x / sum(e^x)`.
///
/// Parameters:
/// - xs: the scores. Higher means more likely.
///
/// Preconditions:
/// - Every score is finite. This is not checked.
///
/// Postconditions:
/// - Every value is from 0 to 1 and they add up to 1, apart from rounding.
/// - The order from smallest to largest has not changed.
///
/// Side Effects:
/// - Overwrites xs.
///
/// Complexity:
/// - Time: O(xs.len()).
pub fn softmax_in_place(xs: &mut [f32]) {
    // Subtracting the largest score first keeps exp() from overflowing and
    // doesn't change the result.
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

// ##################################
// Training Settings
// ##################################

/// Loss function: measures how wrong the network's outputs are. Training makes it
/// smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Mean squared error, for predicting numbers. Can't be used with a `Softmax`
    /// output.
    Mse,
    /// Cross-entropy, for predicting classes. Use with a `Softmax` output (one-hot
    /// targets) or a `Sigmoid` output (independent 0/1 targets).
    CrossEntropy,
}

/// Optimizer: how the gradients are used to update the weights.
///
/// Adam is the better default. It adapts the step size of every weight, so the
/// learning rate needs less tuning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Optimizer {
    /// Gradient descent: weight -= lr * gradient.
    Sgd { lr: f32 },
    /// Adam: uses running averages of the gradient (beta1) and of its square (beta2).
    /// eps prevents division by 0.
    Adam { lr: f32, beta1: f32, beta2: f32, eps: f32 },
}

impl Optimizer {
    /// Create an Adam optimizer with the usual settings: beta1 = 0.9, beta2 = 0.999
    /// and eps = 1e-8.
    ///
    /// Parameters:
    /// - lr: learning rate (step size), e.g. 0.01.
    ///
    /// Returns:
    /// - The optimizer.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn adam(lr: f32) -> Self {
        Optimizer::Adam { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }

    /// Create a plain stochastic gradient descent optimizer.
    ///
    /// Parameters:
    /// - lr: learning rate (step size), e.g. 0.1.
    ///
    /// Returns:
    /// - The optimizer.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn sgd(lr: f32) -> Self {
        Optimizer::Sgd { lr }
    }
}

/// Settings for [`Mlp::fit`].
///
/// The default is 100 epochs, batches of 32, mean squared error, and Adam with a
/// learning rate of 0.01.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    /// Number of passes over the whole dataset.
    pub epochs: usize,
    /// Number of samples used for each update. 0 is treated as 1.
    pub batch_size: usize,
    /// What to minimize. Must suit the output layer. See [`Loss`].
    pub loss: Loss,
    /// How to update the weights.
    pub optimizer: Optimizer,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { epochs: 100, batch_size: 32, loss: Loss::Mse, optimizer: Optimizer::adam(0.01) }
    }
}

// ##################################
// Dense Layer
// ##################################

/// A fully connected layer: `y = activation(x * W + b)`.
///
/// Rep invariant:
/// - `weights` is (inputs x outputs)
/// - `bias` has one entry per output
/// - the Adam averages have the same lengths as the weights and the bias
#[derive(Clone, Debug)]
pub struct Dense {
    /// Weight matrix W (inputs x outputs). Column j belongs to output neuron j.
    pub weights: Matrix,
    /// Bias b (length `outputs`), added to every row.
    pub bias: Vec<f32>,
    /// Function applied to the result.
    pub activation: Activation,
    /// Adam's running averages, for the weights (w) and the bias (b): m follows the
    /// gradient and v follows its square. Plain gradient descent doesn't use them.
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl Dense {
    /// Create a layer with random starting weights. The bias starts at 0.
    ///
    /// Parameters:
    /// - inputs: number of inputs.
    /// - outputs: number of outputs (neurons).
    /// - activation: function applied to the result.
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The new layer.
    ///
    /// Preconditions:
    /// - `inputs > 0`.
    /// - `outputs > 0`.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(inputs * outputs).
    pub fn new(inputs: usize, outputs: usize, activation: Activation, rng: &mut Rng) -> Self {
        // He initialization for the ReLU family and Xavier for the rest. Both keep
        // the values about the same size from one layer to the next.
        let std = match activation {
            Activation::Relu | Activation::LeakyRelu => (2.0 / inputs as f32).sqrt(),
            _ => (2.0 / (inputs + outputs) as f32).sqrt(),
        };
        Self::from_parts(Matrix::random_normal(inputs, outputs, std, rng), vec![0.0; outputs], activation)
    }

    /// Build a layer from existing weights, with the optimizer's averages at 0.
    fn from_parts(weights: Matrix, bias: Vec<f32>, activation: Activation) -> Self {
        let n = weights.data.len();
        let o = bias.len();
        Dense { weights, bias, activation, m_w: vec![0.0; n], v_w: vec![0.0; n], m_b: vec![0.0; o], v_b: vec![0.0; o] }
    }

    /// Number of inputs.
    ///
    /// Returns:
    /// - The number of values the layer takes for each sample.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn inputs(&self) -> usize {
        self.weights.rows
    }

    /// Number of outputs.
    ///
    /// Returns:
    /// - The number of values the layer produces for each sample.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn outputs(&self) -> usize {
        self.weights.cols
    }

    /// Run a batch through the layer.
    ///
    /// Parameters:
    /// - x: one sample per row (m x inputs).
    ///
    /// Returns:
    /// - The outputs, one row per sample (m x outputs).
    ///
    /// Preconditions:
    /// - `x.cols == inputs`.
    ///
    /// Error Conditions:
    /// - Panics if the number of inputs does not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(m * inputs * outputs).
    pub fn forward(&self, x: &Matrix) -> Matrix {
        let mut z = x.matmul(&self.weights);
        z.add_row_vector(&self.bias);
        self.activation.apply(&mut z);
        z
    }

    /// Update the weights and the bias from their gradients. step counts the updates so
    /// far and starts at 1.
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
                // The averages start at 0, so they are too small at first. Dividing by
                // these corrects that.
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

// ##################################
// Multi-Layer Perceptron
// ##################################

/// Error returned by [`Mlp::from_text`]. Holds a description of what was wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseModelError(pub String);

impl fmt::Display for ParseModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "could not parse model: {}", self.0)
    }
}

impl std::error::Error for ParseModelError {}

/// A multi-layer perceptron: dense layers that each feed into the next one.
///
/// Rep invariant:
/// - there is at least one layer
/// - each layer has as many inputs as the layer before it has outputs
#[derive(Clone, Debug)]
pub struct Mlp {
    /// The layers, from the first hidden layer to the output layer.
    pub layers: Vec<Dense>,
    /// Number of updates so far. Adam needs it.
    step: u64,
}

impl Mlp {
    /// Create a network with random starting weights.
    ///
    /// Parameters:
    /// - sizes: width of every layer, including the input. `&[2, 16, 16, 4]` has 2
    ///   inputs, two hidden layers of 16 neurons and 4 outputs.
    /// - hidden: activation function of the hidden layers.
    /// - output: activation function of the last layer. See [`Activation`].
    /// - rng: random number generator. The same seed gives the same network.
    ///
    /// Returns:
    /// - The untrained network.
    ///
    /// Preconditions:
    /// - `sizes.len() >= 2`.
    /// - Every size is above 0.
    ///
    /// Error Conditions:
    /// - Panics if there are fewer than 2 sizes.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(number of weights).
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

    /// Number of inputs.
    ///
    /// Returns:
    /// - The number of features each sample must have.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn input_size(&self) -> usize {
        self.layers[0].inputs()
    }

    /// Number of outputs.
    ///
    /// Returns:
    /// - The number of values predicted for each sample.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn output_size(&self) -> usize {
        self.layers.last().unwrap().outputs()
    }

    /// Run a batch of samples through the network.
    ///
    /// Parameters:
    /// - x: one sample per row (m x inputs).
    ///
    /// Returns:
    /// - The predictions, one row per sample (m x outputs).
    ///
    /// Preconditions:
    /// - `x.cols == input_size()`.
    ///
    /// Error Conditions:
    /// - Panics if the number of features does not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(m * number of weights).
    pub fn predict(&self, x: &Matrix) -> Matrix {
        let mut a = self.layers[0].forward(x);
        for layer in &self.layers[1..] {
            a = layer.forward(&a);
        }
        a
    }

    /// Run a single sample through the network.
    ///
    /// Parameters:
    /// - x: features of the sample (length `input_size()`).
    ///
    /// Returns:
    /// - The prediction (length `output_size()`).
    ///
    /// Preconditions:
    /// - `x.len() == input_size()`.
    ///
    /// Error Conditions:
    /// - Panics if the number of features does not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(number of weights).
    pub fn predict_one(&self, x: &[f32]) -> Vec<f32> {
        self.predict(&Matrix::from_vec(1, x.len(), x.to_vec())).data
    }

    /// Predict the class of a single sample.
    ///
    /// Parameters:
    /// - x: features of the sample (length `input_size()`).
    ///
    /// Returns:
    /// - The index of the highest output. The first one wins a tie.
    ///
    /// Preconditions:
    /// - `x.len() == input_size()`.
    ///
    /// Error Conditions:
    /// - Panics if the number of features does not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(number of weights).
    pub fn classify(&self, x: &[f32]) -> usize {
        crate::matrix::argmax(&self.predict_one(x))
    }

    /// Pick a class at random, using the network's outputs as the probabilities.
    ///
    /// This is the main knob for "same rules, more variety" in procedural content.
    ///
    /// Parameters:
    /// - x: features of the sample (length `input_size()`).
    /// - temperature: near 0 always picks the most likely class, 1 follows the
    ///   probabilities as learned, and above 1 gives more surprising picks.
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - The index of the chosen class.
    ///
    /// Preconditions:
    /// - `x.len() == input_size()`.
    /// - The outputs are probabilities, as they are with a `Softmax` output layer.
    ///
    /// Error Conditions:
    /// - Panics if the number of features does not match.
    ///
    /// Side Effects:
    /// - Advances `rng`, unless temperature is (almost) 0.
    ///
    /// Complexity:
    /// - Time: O(number of weights).
    pub fn sample(&self, x: &[f32], temperature: f32, rng: &mut Rng) -> usize {
        let probs = self.predict_one(x);
        sample_with_temperature(&probs, temperature, rng)
    }

    /// Update the weights once, using one batch. [`Mlp::fit`] calls this for you.
    ///
    /// Parameters:
    /// - x: one sample per row (m x inputs).
    /// - y: the correct outputs, one row per sample (m x outputs).
    /// - loss: what to minimize.
    /// - opt: how to update the weights.
    ///
    /// Returns:
    /// - The loss of this batch before the update.
    ///
    /// Notes:
    /// - Mean squared error is averaged over every output. Cross-entropy is averaged
    ///   over the samples.
    ///
    /// Preconditions:
    /// - `m > 0`.
    /// - `x.rows == y.rows`.
    /// - `x.cols == input_size()` and `y.cols == output_size()`.
    /// - The loss suits the output layer. See [`Loss`].
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    /// - Panics if cross-entropy is used without a `Softmax` or `Sigmoid` output, or
    ///   mean squared error with a `Softmax` output.
    ///
    /// Side Effects:
    /// - Changes the weights, the bias and the optimizer's averages.
    ///
    /// Complexity:
    /// - Time: O(m * number of weights).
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

        // Forward pass. Keep the output of every layer, because the backward pass
        // needs them: `acts[i]` is the input of layer i.
        let mut acts = Vec::with_capacity(self.layers.len() + 1);
        acts.push(x.clone());
        for layer in &self.layers {
            let next = layer.forward(acts.last().unwrap());
            acts.push(next);
        }
        let out = acts.last().unwrap();
        let batch = x.rows as f32;

        // delta is the error of every output neuron: how much the loss changes when
        // the neuron's sum (its value before the activation) changes.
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
                // Keeps the log away from 0, where it would be infinite.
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
                // Softmax and sigmoid both have the same simple error with
                // cross-entropy: probability - target.
                (value, out.sub(y).map(|d| d / batch))
            }
        };

        // Backward pass (backpropagation): work from the last layer to the first.
        self.step += 1;
        for i in (0..self.layers.len()).rev() {
            let input = &acts[i];
            let gw = input.t_matmul(&delta);
            let gb = delta.column_sums();
            // Pass the error back to the layer before this one. This has to happen
            // before the update, while the weights are still the ones that were used.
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

    /// Train on a whole dataset with mini-batch gradient descent.
    ///
    /// Parameters:
    /// - x: one sample per row (m x inputs). Scale the features to similar ranges
    ///   first, e.g. 0 to 1.
    /// - y: the correct outputs, one row per sample (m x outputs). See [`one_hot`] for
    ///   classes.
    /// - cfg: number of epochs, batch size, loss and optimizer.
    /// - rng: random number generator, used to shuffle the samples.
    ///
    /// Returns:
    /// - The mean loss of every epoch (length `epochs`). It should go down. If it rises
    ///   or turns into NaN, lower the learning rate.
    ///
    /// Notes:
    /// - Calling this again continues the training from where it stopped.
    ///
    /// Preconditions:
    /// - `m > 0`.
    /// - `x.rows == y.rows`.
    /// - `x.cols == input_size()` and `y.cols == output_size()`.
    /// - The loss suits the output layer. See [`Loss`].
    ///
    /// Error Conditions:
    /// - Panics if the dataset is empty.
    /// - Panics if y has fewer rows than x. Extra rows in y are ignored.
    /// - Panics in the same cases as [`Mlp::train_batch`].
    ///
    /// Side Effects:
    /// - Changes the weights, the bias and the optimizer's averages.
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(epochs * m * number of weights).
    pub fn fit(&mut self, x: &Matrix, y: &Matrix, cfg: &TrainConfig, rng: &mut Rng) -> Vec<f32> {
        assert!(x.rows > 0, "cannot train on an empty dataset");
        let batch_size = cfg.batch_size.max(1);
        let mut order: Vec<usize> = (0..x.rows).collect();
        let mut history = Vec::with_capacity(cfg.epochs);
        for _ in 0..cfg.epochs {
            // A new order every epoch, so that the batches are different each time.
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

    // ##################################
    // Saving and Loading
    // ##################################

    /// Save the network as plain text.
    ///
    /// Train offline, ship the text as an asset, and load it in the game with
    /// [`Mlp::from_text`].
    ///
    /// Returns:
    /// - The text. Loading it gives exactly the same weights.
    ///
    /// Notes:
    /// - The optimizer's averages are not saved, so training after loading starts them
    ///   again from 0.
    /// - Format: a header line and the number of layers, then 3 lines per layer: its
    ///   sizes and activation, its weights, and its bias.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(number of weights).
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

    /// Load a network saved by [`Mlp::to_text`].
    ///
    /// Parameters:
    /// - text: the saved network.
    ///
    /// Returns:
    /// - The network, ready to use.
    ///
    /// Error Conditions:
    /// - Returns [`ParseModelError`] if the header, a size, an activation or a number
    ///   can't be read, if a line has the wrong number of values, if a layer is too
    ///   large, or if the sizes of two layers don't fit together.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(text.len()).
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
        // Read one line of exactly n numbers. `what` names them in the error message.
        let parse_floats = |line: Option<&str>, n: usize, what: &str| -> Result<Vec<f32>, ParseModelError> {
            let line = line.ok_or_else(|| err(&format!("missing {what}")))?;
            let v: Result<Vec<f32>, _> = line.split_whitespace().map(str::parse).collect();
            let v = v.map_err(|_| err(&format!("bad number in {what}")))?;
            if v.len() != n {
                return Err(err(&format!("{what} has {} values, expected {n}", v.len())));
            }
            Ok(v)
        };
        // count may be wrong in a damaged file, so don't reserve memory for it.
        let mut layers = Vec::new();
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
            let size = inputs.checked_mul(outputs).ok_or_else(|| err(&format!("layer {i} is too large")))?;
            let w = parse_floats(lines.next(), size, "weights")?;
            let b = parse_floats(lines.next(), outputs, "bias")?;
            layers.push(Dense::from_parts(Matrix::from_vec(inputs, outputs, w), b, act));
        }
        Ok(Mlp { layers, step: 0 })
    }
}

// ##################################
// Helpers
// ##################################

/// Pick an index at random from a list of probabilities.
///
/// Parameters:
/// - probs: probability of each index.
/// - temperature: near 0 always picks the most likely index, 1 follows the
///   probabilities, and above 1 makes unlikely picks more common.
/// - rng: random number generator.
///
/// Returns:
/// - The chosen index, or 0 if probs is empty.
///
/// Side Effects:
/// - Advances `rng`, unless temperature is (almost) 0 or probs is empty.
///
/// Complexity:
/// - Time: O(probs.len()).
pub fn sample_with_temperature(probs: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    if temperature <= 1e-6 {
        return crate::matrix::argmax(probs);
    }
    // Dividing the logs by the temperature is the same as raising each
    // probability to the power 1 / temperature, but it can't underflow.
    let mut logits: Vec<f32> = probs.iter().map(|&p| p.max(1e-12).ln() / temperature).collect();
    softmax_in_place(&mut logits);
    rng.weighted_index(&logits).unwrap_or_else(|| crate::matrix::argmax(probs))
}

/// Turn class labels into targets for a `Softmax` output: 1 for the correct class
/// and 0 for the others.
///
/// Parameters:
/// - labels: class of each sample, from 0 to classes - 1.
/// - classes: number of classes.
///
/// Returns:
/// - A (`labels.len()` x classes) matrix.
///
/// Preconditions:
/// - Every label is less than classes.
///
/// Error Conditions:
/// - Panics if a label is out of range.
///
/// Side Effects:
/// - None.
///
/// Complexity:
/// - Time: O(labels.len() * classes).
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
    fn from_text_rejects_huge_sizes() {
        // more layers than could ever fit in memory
        assert!(Mlp::from_text("rusty-ml-mlp 1\n999999999999999999\n").is_err());
        // inputs * outputs is too large for a usize, and would wrap around to 0
        let half = 1usize << (usize::BITS / 2);
        let text = format!("rusty-ml-mlp 1\n1\n{half} {half} relu\n\n0\n");
        assert_eq!(Mlp::from_text(&text).unwrap_err().0, "layer 0 is too large");
    }

    #[test]
    fn low_temperature_sampling_is_stable() {
        let mut rng = Rng::new(6);
        for temperature in [0.05, 0.001, 0.00001] {
            for _ in 0..100 {
                assert_eq!(sample_with_temperature(&[0.01, 0.99, 0.0], temperature, &mut rng), 1);
            }
        }
    }

    #[test]
    fn temperature_zero_is_argmax() {
        let mut rng = Rng::new(0);
        for _ in 0..50 {
            assert_eq!(sample_with_temperature(&[0.1, 0.7, 0.2], 0.0, &mut rng), 1);
        }
    }
}
