//! K-means clustering.
//!
//! Handy for procgen chores like reducing a reference image to a palette,
//! grouping enemy stat blocks into archetypes, or placing region capitals by
//! clustering candidate points.
//!
//! Every sample is one row of a matrix (m x n): m samples with n features each.

use crate::matrix::Matrix;
use crate::rng::Rng;

/// A fitted k-means model: k centroids, each the center of one cluster.
///
/// Rep invariant:
/// - `centroids` is (k x n) with k > 0
#[derive(Clone, Debug, PartialEq)]
pub struct KMeans {
    /// The centroids, one per row (k x n).
    pub centroids: Matrix,
}

/// Squared distance between two points. Comparing squared distances gives the same
/// nearest centroid as comparing real ones, without the square root.
fn dist2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

impl KMeans {
    /// Find k clusters with Lloyd's algorithm.
    ///
    /// Repeats two steps until nothing changes: put every sample in the cluster with
    /// the nearest centroid, then move every centroid to the mean of its samples.
    ///
    /// Parameters:
    /// - data: samples in row-major order (m x n).
    /// - k: number of clusters.
    /// - max_iters: most times to repeat the steps, e.g. 50. With 0, the starting
    ///   centroids are returned as they are.
    /// - rng: random number generator, used to pick the starting centroids.
    ///
    /// Returns:
    /// - The fitted model, with k centroids.
    ///
    /// Notes:
    /// - The result depends on the random starting points, and can be a poor one. Run
    ///   it a few times and keep the model with the lowest [`KMeans::inertia`].
    /// - Features with large values count for more. Scale the features to similar
    ///   ranges first.
    ///
    /// Preconditions:
    /// - `k > 0`.
    /// - `data.rows >= k`.
    /// - data contains no NaN or infinity. This is not checked.
    ///
    /// Error Conditions:
    /// - Panics if k is 0.
    /// - Panics if there are fewer samples than clusters.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(max_iters * m * n * k).
    pub fn fit(data: &Matrix, k: usize, max_iters: usize, rng: &mut Rng) -> Self {
        assert!(k > 0, "k must be positive");
        assert!(data.rows >= k, "need at least k data points");
        let dims = data.cols;

        // Pick the starting centroids with k-means++. The first is a random sample.
        // The chance of picking each sample after that is proportional to its squared
        // distance from the nearest centroid so far, which spreads them out.
        let mut centroids = Matrix::zeros(k, dims);
        let first = rng.below(data.rows);
        centroids.row_mut(0).copy_from_slice(data.row(first));
        let mut nearest: Vec<f32> = (0..data.rows).map(|i| dist2(data.row(i), centroids.row(0))).collect();
        for c in 1..k {
            // Every distance is 0 if all the samples are on a centroid already, and then
            // any sample will do.
            let pick = rng.weighted_index(&nearest).unwrap_or_else(|| rng.below(data.rows));
            centroids.row_mut(c).copy_from_slice(data.row(pick));
            for (i, n) in nearest.iter_mut().enumerate() {
                *n = n.min(dist2(data.row(i), centroids.row(c)));
            }
        }

        // Lloyd's algorithm. usize::MAX is not a real cluster, so every sample counts as
        // changed in the first round.
        let mut model = KMeans { centroids };
        let mut assignment = vec![usize::MAX; data.rows];
        for _ in 0..max_iters {
            let mut changed = false;
            // Step 1: put every sample in the cluster with the nearest centroid.
            for (i, a) in assignment.iter_mut().enumerate() {
                let c = model.predict(data.row(i));
                if c != *a {
                    *a = c;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            // Step 2: move every centroid to the mean of its samples.
            let mut sums = Matrix::zeros(k, dims);
            let mut counts = vec![0usize; k];
            for (i, &c) in assignment.iter().enumerate() {
                counts[c] += 1;
                for (s, &x) in sums.row_mut(c).iter_mut().zip(data.row(i)) {
                    *s += x;
                }
            }
            for (c, &count) in counts.iter().enumerate() {
                if count == 0 {
                    // No samples to average, so restart this cluster on a random sample.
                    let p = rng.below(data.rows);
                    model.centroids.row_mut(c).copy_from_slice(data.row(p));
                } else {
                    let n = count as f32;
                    for (dst, &s) in model.centroids.row_mut(c).iter_mut().zip(sums.row(c)) {
                        *dst = s / n;
                    }
                }
            }
        }
        model
    }

    /// Number of clusters.
    ///
    /// Returns:
    /// - The number of centroids, k.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn k(&self) -> usize {
        self.centroids.rows
    }

    /// Find the cluster that a point belongs to.
    ///
    /// Parameters:
    /// - point: features of one sample (length n).
    ///
    /// Returns:
    /// - The index of the nearest centroid, from 0 to k - 1. The first one wins a tie.
    ///
    /// Preconditions:
    /// - `point.len() == centroids.cols`. This is not checked: with a different
    ///   length, only the features that both have are compared.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(k * n).
    pub fn predict(&self, point: &[f32]) -> usize {
        let mut best = 0;
        let mut best_d = f32::INFINITY;
        for c in 0..self.centroids.rows {
            let d = dist2(point, self.centroids.row(c));
            if d < best_d {
                best_d = d;
                best = c;
            }
        }
        best
    }

    /// Measure how tight the clusters are. Lower is better.
    ///
    /// Useful for comparing runs with the same k. Adding clusters almost always lowers
    /// it, so it can't pick k by itself.
    ///
    /// Parameters:
    /// - data: samples in row-major order (m x n).
    ///
    /// Returns:
    /// - The sum of the squared distances from each sample to its nearest centroid.
    ///
    /// Preconditions:
    /// - `data.cols == centroids.cols`. This is not checked.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(m * k * n).
    pub fn inertia(&self, data: &Matrix) -> f32 {
        (0..data.rows).map(|i| dist2(data.row(i), self.centroids.row(self.predict(data.row(i))))).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_obvious_clusters() {
        let mut rng = Rng::new(10);
        let centers = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]];
        let mut rows = Vec::new();
        for i in 0..150 {
            let c = centers[i % 3];
            rows.push([c[0] + rng.normal() * 0.5, c[1] + rng.normal() * 0.5]);
        }
        let data = Matrix::from_rows(&rows);
        let km = KMeans::fit(&data, 3, 50, &mut rng);
        let labels: Vec<usize> = centers.iter().map(|c| km.predict(c)).collect();
        assert_ne!(labels[0], labels[1]);
        assert_ne!(labels[1], labels[2]);
        assert_ne!(labels[0], labels[2]);
        assert!(km.inertia(&data) / 150.0 < 1.0);
    }
}
