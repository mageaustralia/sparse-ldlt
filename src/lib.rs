//! Sparse symmetric `A = L D Lᵀ` factorization with signed pivots, in pure Rust.
//!
//! `L` is unit lower triangular and `D` is diagonal. `D` keeps its signs, so the number of
//! negative entries in it is the number of negative eigenvalues of `A` (Sylvester's law of
//! inertia). No pivoting is done; a pivot that is zero or has been destroyed by cancellation is
//! reported as an error.
//!
//! The factorization is a left-looking supernodal one:
//!
//! * the symbolic step works out, once per matrix, which rows every column of `L` occupies and
//!   groups neighbouring columns with the same structure into dense *panels*;
//! * each panel is then assembled from `A`, updated by the earlier panels that reach into it,
//!   and factored as a small dense matrix.

// Index loops over several parallel arrays read better than zipped iterator chains here.
#![allow(clippy::needless_range_loop)]
#![forbid(unsafe_code)]

mod input;
mod layout;
mod ordering;
mod panels;

pub use ordering::amd;

use input::{Checked, LowerMatrix};
use layout::Layout;
use panels::{Factored, Policy};

/// A pivot with `|D[k]| < NEAR_ZERO_PIVOT_REL * scale` is treated as collapsed, where `scale`
/// is the largest absolute diagonal entry of the matrix.
pub const NEAR_ZERO_PIVOT_REL: f64 = 1e-13;

/// Growth of the shift between two attempts of the `*_shifted` entry points.
const SHIFT_GROWTH: f64 = 8.0;
/// Number of shifted attempts before giving up.
const SHIFT_ATTEMPTS: usize = 8;

/// Everything that can go wrong. Columns are numbered in elimination order.
#[derive(Debug, Clone, PartialEq)]
pub enum LdltError {
    /// The pivot of this column is exactly zero.
    ZeroPivot(usize),
    /// The pivot of this column is so small that its sign is rounding noise.
    NearZeroPivot {
        /// Column, in elimination order.
        column: usize,
        /// The offending pivot.
        pivot: f64,
        /// Largest absolute diagonal entry of the matrix.
        scale: f64,
        /// A diagonal shift that is large enough to be worth trying.
        suggested_shift: f64,
    },
    /// The arrays do not describe a finite CSC matrix, or the ordering is not a permutation.
    InvalidInput(&'static str),
    /// A right-hand side does not match the order of the matrix.
    SizeMismatch {
        /// Order of the factored matrix.
        expected: usize,
        /// Length that was supplied.
        got: usize,
    },
}

/// A computed factorization.
#[derive(Debug, Clone)]
pub struct SparseLdlt {
    layout: Layout,
    factored: Factored,
    /// `order[k]` is the input index eliminated at step `k`; `None` means natural order.
    order: Option<Vec<usize>>,
    shift: f64,
}

/// A validated matrix together with its symbolic analysis: all that numeric factorization
/// needs, and reusable across shifts.
struct Prepared {
    matrix: LowerMatrix,
    layout: Layout,
}

impl Prepared {
    fn new(input: &Checked<'_>, order: Option<&[usize]>) -> Self {
        let matrix = LowerMatrix::assemble(input, order);
        let layout = Layout::analyse(&matrix);
        Prepared { matrix, layout }
    }

    fn run(&self, shift: f64, policy: Policy) -> Result<(Factored, Vec<usize>), LdltError> {
        panels::factorize(&self.matrix, &self.layout, shift, policy)
    }

    /// Unshifted first; after a pivot breakdown, retry with a growing diagonal shift.
    fn run_shifted(&self) -> Result<(Factored, f64), LdltError> {
        let mut failure = match self.run(0.0, Policy::Refuse) {
            Ok((factored, _)) => return Ok((factored, 0.0)),
            Err(e) => e,
        };
        // The same value as `NearZeroPivot::suggested_shift`.
        let mut shift = panels::suggested_shift(self.matrix.scale(0.0));
        // An all-zero diagonal gives no scale to build a shift from.
        if shift == 0.0 {
            return Err(failure);
        }
        for _ in 0..SHIFT_ATTEMPTS {
            match self.run(shift, Policy::Refuse) {
                Ok((factored, _)) => return Ok((factored, shift)),
                Err(e) => failure = e,
            }
            shift *= SHIFT_GROWTH;
        }
        Err(failure)
    }
}

impl SparseLdlt {
    /// Factor the symmetric matrix of order `n` whose upper triangle (`row <= column`) is given
    /// in compressed sparse column form. Entries below the diagonal are ignored, duplicates are
    /// summed and rows may be in any order.
    pub fn factor(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<Self, LdltError> {
        let input = Checked::new(n, col_ptr, row_idx, values)?;
        let prepared = Prepared::new(&input, None);
        let (factored, _) = prepared.run(0.0, Policy::Refuse)?;
        Ok(Self::finish(prepared.layout, factored, None, 0.0))
    }

    /// Like [`factor`](Self::factor), but never stops at a collapsed pivot. Returns the factor
    /// and every column whose pivot is zero or near zero, in elimination order.
    ///
    /// A collapsed column keeps its computed pivot in [`d`](Self::d) and is otherwise dropped
    /// from the elimination (its column of `L` is zero). With a non-empty list, the result is a
    /// diagnosis of the matrix and not a factorization of it; do not solve with it.
    pub fn factor_reporting_collapse(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<(Self, Vec<usize>), LdltError> {
        let input = Checked::new(n, col_ptr, row_idx, values)?;
        let prepared = Prepared::new(&input, None);
        let (factored, collapsed) = prepared.run(0.0, Policy::Record)?;
        Ok((
            Self::finish(prepared.layout, factored, None, 0.0),
            collapsed,
        ))
    }

    /// Factor `A` symmetrically permuted so that step `k` eliminates index `order[k]`.
    /// [`solve`](Self::solve) still takes and returns vectors in the original numbering;
    /// [`d`](Self::d) is in elimination order.
    pub fn factor_perm(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        order: &[usize],
    ) -> Result<Self, LdltError> {
        input::check_order(n, order)?;
        let input = Checked::new(n, col_ptr, row_idx, values)?;
        let prepared = Prepared::new(&input, Some(order));
        let (factored, _) = prepared.run(0.0, Policy::Refuse)?;
        Ok(Self::finish(
            prepared.layout,
            factored,
            Some(order.to_vec()),
            0.0,
        ))
    }

    /// [`factor`](Self::factor), falling back to `A + shift·I` on a pivot breakdown. Check
    /// [`shift`](Self::shift) on the result.
    pub fn factor_shifted(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<Self, LdltError> {
        let input = Checked::new(n, col_ptr, row_idx, values)?;
        let prepared = Prepared::new(&input, None);
        let (factored, shift) = prepared.run_shifted()?;
        Ok(Self::finish(prepared.layout, factored, None, shift))
    }

    /// [`factor_perm`](Self::factor_perm) with the fallback of
    /// [`factor_shifted`](Self::factor_shifted).
    pub fn factor_perm_shifted(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        order: &[usize],
    ) -> Result<Self, LdltError> {
        input::check_order(n, order)?;
        let input = Checked::new(n, col_ptr, row_idx, values)?;
        let prepared = Prepared::new(&input, Some(order));
        let (factored, shift) = prepared.run_shifted()?;
        Ok(Self::finish(
            prepared.layout,
            factored,
            Some(order.to_vec()),
            shift,
        ))
    }

    fn finish(layout: Layout, factored: Factored, order: Option<Vec<usize>>, shift: f64) -> Self {
        SparseLdlt {
            layout,
            factored,
            order,
            shift,
        }
    }

    /// The diagonal shift that was added before factoring; `0.0` means `A` itself was factored.
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// Order of the matrix.
    pub fn dim(&self) -> usize {
        self.layout.order_of_matrix()
    }

    /// The diagonal of `D`, in elimination order.
    pub fn d(&self) -> &[f64] {
        &self.factored.d
    }

    /// Number of structural entries of `L` below the diagonal.
    pub fn nnz(&self) -> usize {
        self.layout.below_diagonal
    }

    /// Operation estimate of the numeric factorization: the sum of `c (c + 3)` over the columns,
    /// where `c` is the number of entries of that column of `L` below the diagonal.
    pub fn flops(&self) -> u64 {
        self.layout.flops
    }

    /// Solve `A x = b` (or `(A + shift·I) x = b` after a shifted factorization).
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, LdltError> {
        let n = self.dim();
        if b.len() != n {
            return Err(LdltError::SizeMismatch {
                expected: n,
                got: b.len(),
            });
        }
        let mut y = match &self.order {
            Some(order) => order.iter().map(|&i| b[i]).collect(),
            None => b.to_vec(),
        };
        panels::substitute(&self.layout, &self.factored, &mut y);
        Ok(match &self.order {
            Some(order) => {
                let mut x = vec![0.0; n];
                for (&i, &v) in order.iter().zip(&y) {
                    x[i] = v;
                }
                x
            }
            None => y,
        })
    }
}
