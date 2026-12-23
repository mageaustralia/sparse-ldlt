//! Symbolic analysis: the sparsity of `L`, organised as panels.
//!
//! Write `S(j)` for the rows below the diagonal in column `j` of `L`, and call `min S(j)` the
//! parent of `j`. Eliminating column `c` updates the trailing matrix on `S(c) × S(c)`, so
//!
//! ```text
//! S(j) = { i > j : A[i][j] stored }  ∪  ⋃ over columns c with parent j of  S(c) \ {j}
//! ```
//!
//! A *panel* is a run of consecutive columns `first..first + width` in which each column is the
//! parent of the one before and `S(j + 1) = S(j) \ {j + 1}`. All its columns then share one row
//! list, `first..first + width` followed by the rows under the panel, and are held as one dense
//! block. Since `S(j) \ {j + 1}` is always contained in `S(j + 1)`, the second condition is just
//! `|S(j + 1)| = |S(j)| - 1`.

use crate::input::LowerMatrix;

/// Widest panel. Wider runs are cut so that a panel's working set stays cache sized.
pub(crate) const MAX_WIDTH: usize = 48;

const NONE: usize = usize::MAX;

#[derive(Debug, Clone)]
pub(crate) struct Layout {
    /// Panel `s` owns columns `first[s]..first[s + 1]`.
    pub(crate) first: Vec<usize>,
    /// Panel `s` has the rows `rows[row_start[s]..row_start[s + 1]]`, ascending.
    pub(crate) row_start: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    /// Panel `s` is stored column-major from `value_start[s]`, one column per `height` values.
    pub(crate) value_start: Vec<usize>,
    /// Which panel holds each column.
    pub(crate) panel_of: Vec<usize>,
    pub(crate) below_diagonal: usize,
    pub(crate) flops: u64,
}

impl Layout {
    pub(crate) fn order_of_matrix(&self) -> usize {
        self.panel_of.len()
    }

    pub(crate) fn panel_count(&self) -> usize {
        self.first.len() - 1
    }

    pub(crate) fn width(&self, s: usize) -> usize {
        self.first[s + 1] - self.first[s]
    }

    pub(crate) fn rows_of(&self, s: usize) -> &[usize] {
        &self.rows[self.row_start[s]..self.row_start[s + 1]]
    }

    pub(crate) fn analyse(a: &LowerMatrix) -> Layout {
        let n = a.n;
        let mut l = Layout {
            first: Vec::with_capacity(n + 1),
            row_start: Vec::with_capacity(n + 1),
            rows: Vec::with_capacity(a.rows.len() + n),
            value_start: Vec::with_capacity(n + 1),
            panel_of: vec![0; n],
            below_diagonal: 0,
            flops: 0,
        };
        l.first.push(0);
        l.row_start.push(0);
        l.value_start.push(0);
        // Closed panels waiting for the parent column of their last column, as linked lists:
        // waiting[j] is a panel, sibling[s] the next one with the same parent.
        let mut waiting = vec![NONE; n];
        let mut sibling: Vec<usize> = Vec::with_capacity(n);
        // seen[i] == j once row i has been collected for column j.
        let mut seen = vec![NONE; n];
        let mut gathered: Vec<usize> = Vec::new();
        // The panel still growing: its first column and its width so far. Its rows are the
        // last `open_len` entries of `l.rows`.
        let mut open: Option<(usize, usize)> = None;

        for j in 0..n {
            gathered.clear();
            seen[j] = j;
            let mut take = |i: usize, out: &mut Vec<usize>| {
                if seen[i] != j {
                    seen[i] = j;
                    out.push(i);
                }
            };

            // Rows handed down by the open panel, if column j - 1 has j as its parent.
            let mut inherited = 0;
            if let Some((_, width)) = open {
                let start = l.row_start[l.row_start.len() - 1] + width;
                if l.rows.get(start) == Some(&j) {
                    for &i in &l.rows[start + 1..] {
                        take(i, &mut gathered);
                    }
                    inherited = gathered.len();
                }
            }
            let continues = open.is_some_and(|(_, width)| {
                let start = l.row_start[l.row_start.len() - 1] + width;
                width < MAX_WIDTH && l.rows.get(start) == Some(&j)
            });

            for &i in &a.rows[a.start[j]..a.start[j + 1]] {
                if i > j {
                    take(i, &mut gathered);
                }
            }
            let mut c = waiting[j];
            while c != NONE {
                // The child's parent is j itself, the first row under its panel.
                let under = l.row_start[c] + (l.first[c + 1] - l.first[c]);
                for &i in &l.rows[under + 1..l.row_start[c + 1]] {
                    take(i, &mut gathered);
                }
                c = sibling[c];
            }

            let count = gathered.len();
            l.below_diagonal += count;
            l.flops += count as u64 * (count as u64 + 3);

            if continues && count == inherited {
                if let Some((_, width)) = &mut open {
                    *width += 1;
                }
                continue;
            }
            if let Some((first, width)) = open.take() {
                l.close(first, width, &mut waiting, &mut sibling);
            }
            if gathered.len() > 1 {
                gathered.sort_unstable();
            }
            l.rows.push(j);
            l.rows.extend_from_slice(&gathered);
            open = Some((j, 1));
        }
        if let Some((first, width)) = open.take() {
            l.close(first, width, &mut waiting, &mut sibling);
        }
        l
    }

    /// Record a finished panel and queue it under the parent of its last column.
    fn close(
        &mut self,
        first: usize,
        width: usize,
        waiting: &mut [usize],
        sibling: &mut Vec<usize>,
    ) {
        // Panels are contiguous, so this one begins where the last one ended.
        let s = self.first.len() - 1;
        debug_assert_eq!(self.first[s], first);
        let start = self.row_start[s];
        let height = self.rows.len() - start;
        self.first.push(first + width);
        self.row_start.push(self.rows.len());
        self.value_start.push(self.value_start[s] + height * width);
        for p in &mut self.panel_of[first..first + width] {
            *p = s;
        }
        sibling.push(NONE);
        if height > width {
            let parent = self.rows[start + width];
            sibling[s] = waiting[parent];
            waiting[parent] = s;
        }
    }
}
