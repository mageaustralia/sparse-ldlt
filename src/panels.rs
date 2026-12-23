//! Numeric factorization and substitution on the panels of a [`Layout`].
//!
//! Left-looking: a panel is touched only when its turn comes. It is filled from `A`, receives
//! `-L(i, K) D(K) L(j, K)ᵀ` from every earlier panel `K` with rows among its columns, and is then
//! factored in place. Each finished panel remembers how far down its row list it has been
//! consumed and waits in the queue of the panel that owns its next row.

use crate::input::LowerMatrix;
use crate::layout::Layout;
use crate::{LdltError, NEAR_ZERO_PIVOT_REL};

const NONE: usize = usize::MAX;

/// What to do with a zero or near-zero pivot.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    /// Stop with an error.
    Refuse,
    /// Note the column, zero its part of `L` and carry on.
    Record,
}

#[derive(Debug, Clone)]
pub(crate) struct Factored {
    /// Panel blocks of `L`, column-major. The unit diagonal and the space above it are unused.
    values: Vec<f64>,
    pub(crate) d: Vec<f64>,
}

pub(crate) fn suggested_shift(scale: f64) -> f64 {
    scale * NEAR_ZERO_PIVOT_REL.sqrt()
}

/// `y += c[0] x[0] + c[1] x[1] + c[2] x[2] + c[3] x[3]`
#[inline]
fn add4(y: &mut [f64], c: [f64; 4], x: [&[f64]; 4]) {
    let n = y.len();
    let [a, b, e, f] = x.map(|v| &v[..n]);
    for i in 0..n {
        y[i] += c[0] * a[i] + c[1] * b[i] + c[2] * e[i] + c[3] * f[i];
    }
}

/// `y += c x`
#[inline]
fn add1(y: &mut [f64], c: f64, x: &[f64]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += c * x;
    }
}

/// `y += sign * Σ_t L[from.., t] * d[t] * L[row, t]` over the `d.len()` columns of a block of
/// height `height`.
fn accumulate(
    y: &mut [f64],
    block: &[f64],
    height: usize,
    d: &[f64],
    row: usize,
    from: usize,
    sign: f64,
) {
    let len = y.len();
    let column = |t: usize| &block[t * height + from..t * height + from + len];
    let coefficient = |t: usize| sign * d[t] * block[t * height + row];
    let mut t = 0;
    while t + 4 <= d.len() {
        add4(
            y,
            [0, 1, 2, 3].map(|k| coefficient(t + k)),
            [0, 1, 2, 3].map(|k| column(t + k)),
        );
        t += 4;
    }
    while t < d.len() {
        add1(y, coefficient(t), column(t));
        t += 1;
    }
}

pub(crate) fn factorize(
    a: &LowerMatrix,
    layout: &Layout,
    shift: f64,
    policy: Policy,
) -> Result<(Factored, Vec<usize>), LdltError> {
    let n = a.n;
    let panels = layout.panel_count();
    let scale = a.scale(shift);
    let limits = Limits {
        scale,
        threshold: NEAR_ZERO_PIVOT_REL * scale,
        policy,
    };

    let mut values = vec![0.0f64; layout.value_start[panels]];
    let mut d = vec![0.0f64; n];
    let mut collapsed = Vec::new();

    // queue[s]: first finished panel that next updates panel s; link[k]: the one after k.
    let mut queue = vec![NONE; panels];
    let mut link = vec![NONE; panels];
    // used[k]: rows of panel k already applied.
    let mut used = vec![0usize; panels];
    // local[i]: position of global row i in the current panel.
    let mut local = vec![0usize; n];
    let mut scratch: Vec<f64> = Vec::new();

    for s in 0..panels {
        let first = layout.first[s];
        let width = layout.width(s);
        let rows = layout.rows_of(s);
        let height = rows.len();
        let (done, rest) = values.split_at_mut(layout.value_start[s]);
        let panel = &mut rest[..height * width];

        for (k, &i) in rows.iter().enumerate() {
            local[i] = k;
        }
        for c in 0..width {
            let j = first + c;
            for p in a.start[j]..a.start[j + 1] {
                panel[c * height + local[a.rows[p]]] += a.vals[p];
            }
            panel[c * height + c] += shift;
        }

        // A lone column has a single target in every earlier panel and no inner factorization,
        // which is the common case on very sparse matrices and worth its own short path.
        if width == 1 {
            let mut k = queue[s];
            while k != NONE {
                let next = link[k];
                let k_width = layout.width(k);
                let k_rows = layout.rows_of(k);
                let height_k = k_rows.len();
                let block = &done[layout.value_start[k]..][..height_k * k_width];
                let k_d = &d[layout.first[k]..][..k_width];
                let from = used[k];
                let below = &k_rows[from..];
                if k_width == 1 {
                    let c = -k_d[0] * block[from];
                    for (&i, &v) in below.iter().zip(&block[from..]) {
                        panel[local[i]] += c * v;
                    }
                } else {
                    scratch.clear();
                    scratch.resize(below.len(), 0.0);
                    accumulate(&mut scratch, block, height_k, k_d, from, from, -1.0);
                    for (&i, &v) in below.iter().zip(&scratch) {
                        panel[local[i]] += v;
                    }
                }
                used[k] = from + 1;
                if from + 1 < height_k {
                    let owner = layout.panel_of[k_rows[from + 1]];
                    link[k] = queue[owner];
                    queue[owner] = k;
                }
                k = next;
            }
            d[first] = panel[0];
            settle(&mut panel[1..], first, d[first], &limits, &mut collapsed)?;
            if height > 1 {
                used[s] = 1;
                let owner = layout.panel_of[rows[1]];
                link[s] = queue[owner];
                queue[owner] = s;
            }
            continue;
        }

        // Updates from earlier panels.
        let mut k = queue[s];
        while k != NONE {
            let next = link[k];
            let k_first = layout.first[k];
            let k_width = layout.width(k);
            let k_rows = layout.rows_of(k);
            let k_height = k_rows.len();
            let block = &done[layout.value_start[k]..layout.value_start[k] + k_height * k_width];
            let k_d = &d[k_first..k_first + k_width];

            // k_rows[from..to] are columns of this panel; everything from `from` down is updated.
            let from = used[k];
            let mut to = from + 1;
            while to < k_height && k_rows[to] < first + width {
                to += 1;
            }
            for r in from..to {
                let target_col = k_rows[r] - first;
                let target = &mut panel[target_col * height..(target_col + 1) * height];
                let len = k_height - r;
                let top = local[k_rows[r]];
                let bottom = local[k_rows[k_height - 1]];
                if k_width == 1 {
                    // One source column: nothing to gain from a work vector.
                    let c = -k_d[0] * block[r];
                    for (&i, &v) in k_rows[r..].iter().zip(&block[r..]) {
                        target[local[i]] += c * v;
                    }
                } else if bottom - top == len - 1 {
                    // The rows are contiguous here: write straight into the panel.
                    accumulate(&mut target[top..=bottom], block, k_height, k_d, r, r, -1.0);
                } else {
                    scratch.clear();
                    scratch.resize(len, 0.0);
                    accumulate(&mut scratch, block, k_height, k_d, r, r, -1.0);
                    for (&i, &v) in k_rows[r..].iter().zip(&scratch) {
                        target[local[i]] += v;
                    }
                }
            }
            used[k] = to;
            if to < k_height {
                let owner = layout.panel_of[k_rows[to]];
                link[k] = queue[owner];
                queue[owner] = k;
            }
            k = next;
        }

        // Dense factorization of the panel, again left-looking.
        for c in 0..width {
            let (left, right) = panel.split_at_mut(c * height);
            let column = &mut right[..height];
            if c > 0 {
                accumulate(
                    &mut column[c..],
                    left,
                    height,
                    &d[first..first + c],
                    c,
                    c,
                    -1.0,
                );
            }
            let j = first + c;
            d[j] = column[c];
            settle(&mut column[c + 1..], j, d[j], &limits, &mut collapsed)?;
        }

        if height > width {
            used[s] = width;
            let owner = layout.panel_of[rows[width]];
            link[s] = queue[owner];
            queue[owner] = s;
        }
    }

    Ok((Factored { values, d }, collapsed))
}

/// When a pivot counts as collapsed, and what happens then.
struct Limits {
    scale: f64,
    threshold: f64,
    policy: Policy,
}

/// Turn the updated entries under pivot `j` into the column of `L`.
#[inline]
fn settle(
    below: &mut [f64],
    j: usize,
    pivot: f64,
    limits: &Limits,
    collapsed: &mut Vec<usize>,
) -> Result<(), LdltError> {
    let collapsed_pivot = pivot == 0.0 || pivot.abs() < limits.threshold;
    if !collapsed_pivot {
        for v in below {
            *v /= pivot;
        }
        return Ok(());
    }
    match limits.policy {
        Policy::Refuse if pivot == 0.0 => Err(LdltError::ZeroPivot(j)),
        Policy::Refuse => Err(LdltError::NearZeroPivot {
            column: j,
            pivot,
            scale: limits.scale,
            suggested_shift: suggested_shift(limits.scale),
        }),
        Policy::Record => {
            collapsed.push(j);
            below.fill(0.0);
            Ok(())
        }
    }
}

/// Overwrite `y` with the solution of `L D Lᵀ x = y`.
pub(crate) fn substitute(layout: &Layout, f: &Factored, y: &mut [f64]) {
    let panels = layout.panel_count();
    // L z = y
    for s in 0..panels {
        let first = layout.first[s];
        let rows = layout.rows_of(s);
        let height = rows.len();
        for c in 0..layout.width(s) {
            let base = layout.value_start[s] + c * height;
            let v = y[first + c];
            for (&i, &l) in rows[c + 1..]
                .iter()
                .zip(&f.values[base + c + 1..base + height])
            {
                y[i] -= l * v;
            }
        }
    }
    // D w = z
    for (v, &d) in y.iter_mut().zip(&f.d) {
        *v /= d;
    }
    // Lᵀ x = w
    for s in (0..panels).rev() {
        let first = layout.first[s];
        let rows = layout.rows_of(s);
        let height = rows.len();
        for c in (0..layout.width(s)).rev() {
            let base = layout.value_start[s] + c * height;
            let mut v = y[first + c];
            for (&i, &l) in rows[c + 1..]
                .iter()
                .zip(&f.values[base + c + 1..base + height])
            {
                v -= l * y[i];
            }
            y[first + c] = v;
        }
    }
}
