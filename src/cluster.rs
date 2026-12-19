//! K-means clustering.
//!
//! Handy for procgen chores like reducing a reference image to a palette,
//! grouping enemy stat blocks into archetypes, or placing region capitals by
//! clustering candidate points.

use crate::matrix::Matrix;
use crate::rng::Rng;

/// A fitted k-means model.
#[derive(Clone, Debug, PartialEq)]
pub struct KMeans {
    /// One centroid per row.
    pub centroids: Matrix,
}

fn dist2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

impl KMeans {
    /// Clusters the rows of `data` into `k` groups using k-means++
    /// initialisation and up to `max_iters` Lloyd iterations.
    pub fn fit(data: &Matrix, k: usize, max_iters: usize, rng: &mut Rng) -> Self {
        assert!(k > 0, "k must be positive");
        assert!(data.rows >= k, "need at least k data points");
        let dims = data.cols;

        // k-means++ seeding.
        let mut centroids = Matrix::zeros(k, dims);
        let first = rng.below(data.rows);
        centroids.row_mut(0).copy_from_slice(data.row(first));
        let mut nearest: Vec<f32> = (0..data.rows).map(|i| dist2(data.row(i), centroids.row(0))).collect();
        for c in 1..k {
            let pick = rng.weighted_index(&nearest).unwrap_or_else(|| rng.below(data.rows));
            centroids.row_mut(c).copy_from_slice(data.row(pick));
            for (i, n) in nearest.iter_mut().enumerate() {
                *n = n.min(dist2(data.row(i), centroids.row(c)));
            }
        }

        let mut model = KMeans { centroids };
        let mut assignment = vec![usize::MAX; data.rows];
        for _ in 0..max_iters {
            let mut changed = false;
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
                    // Re-seed an empty cluster on a random point.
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

    pub fn k(&self) -> usize {
        self.centroids.rows
    }

    /// Index of the nearest centroid.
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

    /// Sum of squared distances from each point to its centroid (lower is tighter).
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
