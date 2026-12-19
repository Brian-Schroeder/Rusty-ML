//! A minimal row-major `f32` matrix, enough to drive the neural network and
//! clustering code without pulling in a linear algebra crate.
//!
//! The element at row r, column c is `data[r * cols + c]`. Shapes are written as
//! (rows x cols) in the comments below.

use crate::rng::Rng;
use std::fmt;

/// A dense, row-major matrix of `f32`.
///
/// Rep invariant:
/// - `data.len() == rows * cols`
/// - rows and cols may be 0, which makes an empty matrix
///
/// The fields are public, so code that changes them must keep this true.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// The elements, one row after another.
    pub data: Vec<f32>,
}

impl Matrix {
    // ##################################
    // Creating Matrices
    // ##################################

    /// Create a matrix filled with zeros.
    ///
    /// Parameters:
    /// - rows: number of rows.
    /// - cols: number of columns.
    ///
    /// Returns:
    /// - A (rows x cols) matrix where every element is 0.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// Wrap an existing vector as a matrix, without copying it.
    ///
    /// Parameters:
    /// - rows: number of rows.
    /// - cols: number of columns.
    /// - data: the elements in row-major order (length `rows * cols`).
    ///
    /// Returns:
    /// - A (rows x cols) matrix that owns `data`.
    ///
    /// Preconditions:
    /// - `data.len() == rows * cols`.
    ///
    /// Error Conditions:
    /// - Panics if the length of `data` does not match the shape.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "Matrix::from_vec: data length does not match shape");
        Matrix { rows, cols, data }
    }

    /// Build a matrix from a list of rows.
    ///
    /// Parameters:
    /// - rows: the rows, each of the same length. Arrays, slices and vectors all work.
    ///
    /// Returns:
    /// - A matrix with one row per entry of `rows`. An empty list gives a (0 x 0)
    ///   matrix.
    ///
    /// Preconditions:
    /// - Every row has the same length as the first one.
    ///
    /// Error Conditions:
    /// - Panics if the rows have different lengths.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn from_rows<R: AsRef<[f32]>>(rows: &[R]) -> Self {
        let cols = rows.first().map(|r| r.as_ref().len()).unwrap_or(0);
        let mut data = Vec::with_capacity(rows.len() * cols);
        for r in rows {
            let r = r.as_ref();
            assert_eq!(r.len(), cols, "Matrix::from_rows: rows have different lengths");
            data.extend_from_slice(r);
        }
        Matrix { rows: rows.len(), cols, data }
    }

    /// Create a matrix of random numbers from a normal distribution with mean 0.
    ///
    /// Used for the starting weights of a neural network.
    ///
    /// Parameters:
    /// - rows: number of rows.
    /// - cols: number of columns.
    /// - std: standard deviation of the numbers.
    /// - rng: random number generator.
    ///
    /// Returns:
    /// - A (rows x cols) matrix with entries drawn from `N(0, std^2)`.
    ///
    /// Side Effects:
    /// - Advances `rng`.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn random_normal(rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Self {
        let data = (0..rows * cols).map(|_| rng.normal() * std).collect();
        Matrix { rows, cols, data }
    }

    // ##################################
    // Reading and Writing Elements
    // ##################################

    /// Read one element.
    ///
    /// Parameters:
    /// - r: row index.
    /// - c: column index.
    ///
    /// Returns:
    /// - The element at row r, column c.
    ///
    /// Preconditions:
    /// - `r < rows`.
    /// - `c < cols`.
    ///
    /// Error Conditions:
    /// - Panics if the position is past the end of `data`.
    /// - A column that is too large is not always caught: it can read an element of a
    ///   later row instead.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    /// Write one element.
    ///
    /// Parameters:
    /// - r: row index.
    /// - c: column index.
    /// - v: new value.
    ///
    /// Preconditions:
    /// - `r < rows`.
    /// - `c < cols`.
    ///
    /// Postconditions:
    /// - `get(r, c) == v`, unless v is NaN.
    ///
    /// Error Conditions:
    /// - Panics if the position is past the end of `data`.
    /// - A column that is too large is not always caught: it can write to a later row
    ///   instead.
    ///
    /// Side Effects:
    /// - Changes one element of the matrix.
    ///
    /// Complexity:
    /// - Time: O(1).
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    /// Borrow one row.
    ///
    /// Parameters:
    /// - r: row index.
    ///
    /// Returns:
    /// - The elements of row r (length `cols`).
    ///
    /// Preconditions:
    /// - `r < rows`.
    ///
    /// Error Conditions:
    /// - Panics if the row is past the end of `data`.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Borrow one row so that it can be changed.
    ///
    /// Parameters:
    /// - r: row index.
    ///
    /// Returns:
    /// - The elements of row r (length `cols`), writable.
    ///
    /// Preconditions:
    /// - `r < rows`.
    ///
    /// Error Conditions:
    /// - Panics if the row is past the end of `data`.
    ///
    /// Side Effects:
    /// - None by itself, but writing to the result changes the matrix.
    ///
    /// Complexity:
    /// - Time: O(1).
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Copy the chosen rows into a new matrix. Used to build mini-batches.
    ///
    /// Parameters:
    /// - indices: which rows to copy, in order. An index may appear more than once.
    ///
    /// Returns:
    /// - A (`indices.len()` x cols) matrix.
    ///
    /// Preconditions:
    /// - Every index is less than `rows`.
    ///
    /// Postconditions:
    /// - Row i of the result equals row `indices[i]` of this matrix.
    ///
    /// Error Conditions:
    /// - Panics if an index is out of range.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(indices.len() * cols).
    pub fn select_rows(&self, indices: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for &i in indices {
            data.extend_from_slice(self.row(i));
        }
        Matrix { rows: indices.len(), cols: self.cols, data }
    }

    // ##################################
    // Matrix Products
    // ##################################

    /// Matrix product: result = self * other.
    ///
    /// Parameters:
    /// - other: right-hand matrix (cols x p).
    ///
    /// Returns:
    /// - A (rows x p) matrix.
    ///
    /// Preconditions:
    /// - `self.cols == other.rows`.
    ///
    /// Postconditions:
    /// - Element (i, j) is the dot product of row i of `self` and column j of `other`.
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols * p).
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.cols, other.rows, "Matrix::matmul: shape mismatch");
        let mut out = Matrix::zeros(self.rows, other.cols);
        // The loops go i, k, j instead of i, j, k so that both matrices are read
        // along their rows, which is much easier on the CPU cache.
        for i in 0..self.rows {
            let out_row = &mut out.data[i * other.cols..(i + 1) * other.cols];
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                // Multiplying by 0 adds nothing. ReLU layers output many zeros.
                if a == 0.0 {
                    continue;
                }
                let b_row = &other.data[k * other.cols..(k + 1) * other.cols];
                for (o, &b) in out_row.iter_mut().zip(b_row) {
                    *o += a * b;
                }
            }
        }
        out
    }

    /// Matrix product with the left side transposed: result = self^T * other.
    ///
    /// Gives the same result as `self.transpose().matmul(other)` without building the
    /// transpose. Backpropagation uses it to get the gradient of the weights.
    ///
    /// Parameters:
    /// - other: right-hand matrix (rows x p).
    ///
    /// Returns:
    /// - A (cols x p) matrix.
    ///
    /// Preconditions:
    /// - `self.rows == other.rows`.
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols * p).
    pub fn t_matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.rows, other.rows, "Matrix::t_matmul: shape mismatch");
        let mut out = Matrix::zeros(self.cols, other.cols);
        // Add up the outer product of each pair of rows, so that both matrices are
        // still read along their rows.
        for k in 0..self.rows {
            let a_row = self.row(k);
            let b_row = other.row(k);
            for (i, &a) in a_row.iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                let out_row = &mut out.data[i * other.cols..(i + 1) * other.cols];
                for (o, &b) in out_row.iter_mut().zip(b_row) {
                    *o += a * b;
                }
            }
        }
        out
    }

    /// Matrix product with the right side transposed: result = self * other^T.
    ///
    /// Gives the same result as `self.matmul(&other.transpose())` without building the
    /// transpose. Backpropagation uses it to pass the error back through a layer.
    ///
    /// Parameters:
    /// - other: right-hand matrix, before transposing (p x cols).
    ///
    /// Returns:
    /// - A (rows x p) matrix.
    ///
    /// Preconditions:
    /// - `self.cols == other.cols`.
    ///
    /// Postconditions:
    /// - Element (i, j) is the dot product of row i of `self` and row j of `other`.
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols * p).
    pub fn matmul_t(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.cols, other.cols, "Matrix::matmul_t: shape mismatch");
        let mut out = Matrix::zeros(self.rows, other.rows);
        for i in 0..self.rows {
            let a_row = self.row(i);
            for j in 0..other.rows {
                let b_row = other.row(j);
                out.data[i * other.rows + j] = a_row.iter().zip(b_row).map(|(a, b)| a * b).sum();
            }
        }
        out
    }

    /// Transpose the matrix: rows become columns.
    ///
    /// Returns:
    /// - A (cols x rows) matrix where element (c, r) equals element (r, c) of this one.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }

    // ##################################
    // Element-Wise Operations
    // ##################################

    /// Add a vector to every row, in place. Used to add a layer's bias.
    ///
    /// Parameters:
    /// - v: vector to add (length `cols`).
    ///
    /// Preconditions:
    /// - `v.len() == cols`.
    ///
    /// Postconditions:
    /// - Every element (r, c) has grown by `v[c]`.
    ///
    /// Error Conditions:
    /// - Panics if the length of v does not match.
    ///
    /// Side Effects:
    /// - Changes the matrix.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn add_row_vector(&mut self, v: &[f32]) {
        assert_eq!(v.len(), self.cols, "Matrix::add_row_vector: length mismatch");
        for r in 0..self.rows {
            for (x, &b) in self.row_mut(r).iter_mut().zip(v) {
                *x += b;
            }
        }
    }

    /// Add up each column.
    ///
    /// Returns:
    /// - The sum of every column (length `cols`).
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn column_sums(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.cols];
        for r in 0..self.rows {
            for (o, &x) in out.iter_mut().zip(self.row(r)) {
                *o += x;
            }
        }
        out
    }

    /// Apply a function to every element.
    ///
    /// Parameters:
    /// - f: function from the old value to the new one.
    ///
    /// Returns:
    /// - A new matrix of the same shape.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Matrix {
        Matrix { rows: self.rows, cols: self.cols, data: self.data.iter().map(|&x| f(x)).collect() }
    }

    /// Element-wise product of two matrices: result = self * other.
    ///
    /// Parameters:
    /// - other: matrix of the same shape (rows x cols).
    ///
    /// Returns:
    /// - A (rows x cols) matrix.
    ///
    /// Preconditions:
    /// - Both matrices have the same shape.
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn hadamard(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols), "Matrix::hadamard: shape mismatch");
        let data = self.data.iter().zip(&other.data).map(|(a, b)| a * b).collect();
        Matrix { rows: self.rows, cols: self.cols, data }
    }

    /// Element-wise difference of two matrices: result = self - other.
    ///
    /// Parameters:
    /// - other: matrix of the same shape (rows x cols).
    ///
    /// Returns:
    /// - A (rows x cols) matrix.
    ///
    /// Preconditions:
    /// - Both matrices have the same shape.
    ///
    /// Error Conditions:
    /// - Panics if the shapes do not match.
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn sub(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols), "Matrix::sub: shape mismatch");
        let data = self.data.iter().zip(&other.data).map(|(a, b)| a - b).collect();
        Matrix { rows: self.rows, cols: self.cols, data }
    }

    /// Find the largest value in each row. For a matrix of class probabilities this is
    /// the predicted class of every sample.
    ///
    /// Returns:
    /// - The column index of the largest value in each row (length `rows`).
    ///
    /// Notes:
    /// - Ties and NaN behave as in [`argmax`].
    ///
    /// Side Effects:
    /// - None.
    ///
    /// Complexity:
    /// - Time: O(rows * cols).
    pub fn argmax_rows(&self) -> Vec<usize> {
        (0..self.rows).map(|r| argmax(self.row(r))).collect()
    }
}

/// Find the largest value in a slice.
///
/// Parameters:
/// - xs: values to search.
///
/// Returns:
/// - The index of the largest value, or the first one if there is a tie.
/// - 0 if the slice is empty.
///
/// Notes:
/// - NaN values are skipped, except that a NaN in the first place always wins.
///
/// Side Effects:
/// - None.
///
/// Complexity:
/// - Time: O(xs.len()).
pub fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}

// Prints one row per line, with 4 decimal places.
impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..self.rows {
            let cells: Vec<String> = self.row(r).iter().map(|x| format!("{x:8.4}")).collect();
            writeln!(f, "[{}]", cells.join(", "))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_and_transposed_variants_agree() {
        let mut rng = Rng::new(5);
        let a = Matrix::random_normal(3, 4, 1.0, &mut rng);
        let b = Matrix::random_normal(4, 2, 1.0, &mut rng);
        let c = Matrix::random_normal(3, 2, 1.0, &mut rng);
        let ab = a.matmul(&b);
        assert_eq!((ab.rows, ab.cols), (3, 2));

        let at_c = a.t_matmul(&c);
        let reference = a.transpose().matmul(&c);
        for (x, y) in at_c.data.iter().zip(&reference.data) {
            assert!((x - y).abs() < 1e-5);
        }

        let c_bt = c.matmul_t(&b);
        let reference = c.matmul(&b.transpose());
        for (x, y) in c_bt.data.iter().zip(&reference.data) {
            assert!((x - y).abs() < 1e-5);
        }
    }

    #[test]
    fn known_product() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]);
        let b = Matrix::from_rows(&[[5.0, 6.0], [7.0, 8.0]]);
        assert_eq!(a.matmul(&b).data, vec![19.0, 22.0, 43.0, 50.0]);
    }
}
