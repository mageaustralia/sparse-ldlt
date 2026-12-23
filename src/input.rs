//! Validation of the caller's arrays and assembly of the permuted lower triangle.

use crate::LdltError;

/// CSC arrays that have passed validation.
pub(crate) struct Checked<'a> {
    n: usize,
    col_ptr: &'a [usize],
    row_idx: &'a [usize],
    values: &'a [f64],
}

impl<'a> Checked<'a> {
    pub(crate) fn new(
        n: usize,
        col_ptr: &'a [usize],
        row_idx: &'a [usize],
        values: &'a [f64],
    ) -> Result<Self, LdltError> {
        let bad = |why| Err(LdltError::InvalidInput(why));
        if col_ptr.len().checked_sub(1) != Some(n) {
            return bad("col_ptr length must be n + 1");
        }
        if row_idx.len() != values.len() {
            return bad("row_idx and values length mismatch");
        }
        if col_ptr[n] != row_idx.len() {
            return bad("col_ptr[n] must equal the nonzero count");
        }
        if col_ptr.windows(2).any(|w| w[0] > w[1]) {
            return bad("col_ptr must be non-decreasing");
        }
        if row_idx.iter().any(|&i| i >= n) {
            return bad("row index out of range");
        }
        if values.iter().any(|v| !v.is_finite()) {
            return bad("values contain a non-finite entry (NaN or infinity)");
        }
        Ok(Checked {
            n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Call `f(row, column, value)` for the entries with `row <= column`.
    #[inline]
    fn for_each_upper(&self, mut f: impl FnMut(usize, usize, f64)) {
        for j in 0..self.n {
            let range = self.col_ptr[j]..self.col_ptr[j + 1];
            for (&i, &v) in self.row_idx[range.clone()].iter().zip(&self.values[range]) {
                if i <= j {
                    f(i, j, v);
                }
            }
        }
    }
}

/// Reject anything that is not a permutation of `0..n`.
pub(crate) fn check_order(n: usize, order: &[usize]) -> Result<(), LdltError> {
    if order.len() != n {
        return Err(LdltError::InvalidInput("order length must be n"));
    }
    let mut seen = vec![false; n];
    for &i in order {
        if i >= n || std::mem::replace(&mut seen[i], true) {
            return Err(LdltError::InvalidInput(
                "order must be a permutation of 0..n",
            ));
        }
    }
    Ok(())
}

/// The lower triangle (`row >= column`) of the permuted matrix, column by column. Duplicates
/// are kept; numeric assembly adds them up.
pub(crate) struct LowerMatrix {
    pub(crate) n: usize,
    pub(crate) start: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    pub(crate) vals: Vec<f64>,
    /// Summed diagonal.
    diagonal: Vec<f64>,
}

impl LowerMatrix {
    pub(crate) fn assemble(input: &Checked<'_>, order: Option<&[usize]>) -> Self {
        let n = input.n;
        let mut start = vec![0usize; n + 1];
        let mut diagonal = vec![0.0; n];
        let (rows, vals);
        match order {
            // In natural order an upper entry (i, j) is the lower entry (j, i), so the lower
            // columns are the rows of the input: count them, then deal the entries out.
            None => {
                input.for_each_upper(|i, _, _| start[i + 1] += 1);
                (rows, vals) = deal(&mut start, |put| {
                    input.for_each_upper(|i, j, v| {
                        if i == j {
                            diagonal[i] += v;
                        }
                        put(i, j, v)
                    })
                });
            }
            // Permuted, an entry may land on either side of the diagonal; by symmetry it is
            // stored with the larger new index as its row.
            Some(order) => {
                // place[i] = elimination step of input index i.
                let mut place = vec![0; n];
                for (k, &i) in order.iter().enumerate() {
                    place[i] = k;
                }
                input.for_each_upper(|i, j, _| start[place[i].min(place[j]) + 1] += 1);
                (rows, vals) = deal(&mut start, |put| {
                    input.for_each_upper(|i, j, v| {
                        let (a, b) = (place[i], place[j]);
                        if a == b {
                            diagonal[a] += v;
                        }
                        put(a.min(b), a.max(b), v)
                    })
                });
            }
        }
        LowerMatrix {
            n,
            start,
            rows,
            vals,
            diagonal,
        }
    }

    /// Largest absolute diagonal entry of `A + shift·I`.
    pub(crate) fn scale(&self, shift: f64) -> f64 {
        self.diagonal
            .iter()
            .fold(0.0, |m, &v| f64::max(m, (v + shift).abs()))
    }
}

/// Bucket entries by column. `start[c + 1]` holds the size of column `c` on entry; on return
/// `start[c]..start[c + 1]` is its range. `source` must hand `(column, row, value)` to the sink.
fn deal(
    start: &mut [usize],
    source: impl FnOnce(&mut dyn FnMut(usize, usize, f64)),
) -> (Vec<usize>, Vec<f64>) {
    let n = start.len() - 1;
    for c in 0..n {
        start[c + 1] += start[c];
    }
    let mut rows = vec![0; start[n]];
    let mut vals = vec![0.0; start[n]];
    // start[c] serves as the fill position of column c and ends up at its end.
    source(&mut |col, row, v| {
        let p = start[col];
        rows[p] = row;
        vals[p] = v;
        start[col] = p + 1;
    });
    start.copy_within(0..n, 1);
    start[0] = 0;
    (rows, vals)
}
