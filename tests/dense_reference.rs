//! Compare the sparse factorization with a textbook dense `L D Lᵀ` on random matrices.
//!
//! Without pivoting the factorization of a matrix in a given order is unique, so `D`, the pivot
//! where it breaks down, the collapsed columns and the solutions must all agree. The dense code
//! also yields the structure of `L` (with random values nothing cancels), which checks `nnz` and
//! `flops`.

#![allow(clippy::needless_range_loop)]

use sparse_ldlt::{amd, LdltError, SparseLdlt, NEAR_ZERO_PIVOT_REL};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

type Dense = Vec<Vec<f64>>;

struct DenseLdlt {
    l: Dense,
    d: Vec<f64>,
    collapsed: Vec<usize>,
}

/// Column-by-column dense factorization; collapsed columns are zeroed and recorded.
fn dense_ldlt(a: &Dense) -> DenseLdlt {
    let n = a.len();
    let scale = (0..n).fold(0.0f64, |m, i| m.max(a[i][i].abs()));
    let mut l = vec![vec![0.0; n]; n];
    let mut d = vec![0.0; n];
    let mut collapsed = Vec::new();
    for j in 0..n {
        d[j] = a[j][j] - (0..j).map(|k| l[j][k] * l[j][k] * d[k]).sum::<f64>();
        l[j][j] = 1.0;
        let dead = d[j] == 0.0 || d[j].abs() < NEAR_ZERO_PIVOT_REL * scale;
        if dead {
            collapsed.push(j);
            continue;
        }
        for i in j + 1..n {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k] * d[k]).sum();
            l[i][j] = (a[i][j] - s) / d[j];
        }
    }
    DenseLdlt { l, d, collapsed }
}

fn upper_csc(a: &Dense) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = a.len();
    let (mut cp, mut ri, mut v) = (vec![0], Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..=j {
            if a[i][j] != 0.0 {
                ri.push(i);
                v.push(a[i][j]);
            }
        }
        cp.push(ri.len());
    }
    (cp, ri, v)
}

/// Sparse random matrix, optionally with blocks of identical structure (several unknowns per
/// node, as in finite elements), which is what produces wide panels.
fn random_matrix(rng: &mut Rng, nodes: usize, block: usize, density: f64, diagonal: f64) -> Dense {
    let n = nodes * block;
    let mut a = vec![vec![0.0; n]; n];
    for p in 0..nodes {
        for q in p..nodes {
            if p != q && rng.unit() >= density {
                continue;
            }
            for i in p * block..(p + 1) * block {
                for j in q * block..(q + 1) * block {
                    if i <= j {
                        a[i][j] = rng.signed();
                        a[j][i] = a[i][j];
                    }
                }
            }
        }
    }
    for i in 0..n {
        let sign = if rng.below(3) == 0 { -1.0 } else { 1.0 };
        a[i][i] += sign * diagonal;
    }
    a
}

fn permuted(a: &Dense, order: &[usize]) -> Dense {
    order
        .iter()
        .map(|&i| order.iter().map(|&j| a[i][j]).collect())
        .collect()
}

fn close(a: f64, b: f64, size: f64) -> bool {
    (a - b).abs() <= 1e-8 * (size + a.abs().max(b.abs()))
}

/// Check one matrix in one elimination order against the dense factorization.
fn compare(label: &str, a: &Dense, order: &[usize], rng: &mut Rng) {
    let n = a.len();
    let (cp, ri, v) = upper_csc(a);
    let reference = dense_ldlt(&permuted(a, order));
    assert!(reference.collapsed.is_empty(), "{label}: unlucky matrix");
    let f = SparseLdlt::factor_perm(n, &cp, &ri, &v, order)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    for k in 0..n {
        assert!(
            close(f.d()[k], reference.d[k], 1.0),
            "{label}: d[{k}] {} vs {}",
            f.d()[k],
            reference.d[k]
        );
    }

    let counts: Vec<usize> = (0..n)
        .map(|j| (j + 1..n).filter(|&i| reference.l[i][j] != 0.0).count())
        .collect();
    assert_eq!(f.nnz(), counts.iter().sum::<usize>(), "{label}: nnz");
    let flops: u64 = counts.iter().map(|&c| (c * (c + 3)) as u64).sum();
    assert_eq!(f.flops(), flops, "{label}: flops");

    let truth: Vec<f64> = (0..n).map(|_| rng.signed()).collect();
    let b: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| a[i][j] * truth[j]).sum())
        .collect();
    let x = f.solve(&b).unwrap();
    for i in 0..n {
        assert!(
            (x[i] - truth[i]).abs() < 1e-6,
            "{label}: x[{i}] {} vs {}",
            x[i],
            truth[i]
        );
    }
}

fn shuffled(rng: &mut Rng, n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    for k in (1..n).rev() {
        order.swap(k, rng.below(k + 1));
    }
    order
}

#[test]
fn random_matrices_match_dense_in_natural_amd_and_random_order() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for case in 0..400 {
        let block = [1, 1, 2, 3, 6][case % 5];
        let nodes = 1 + rng.below(96 / block);
        let density = [0.0, 0.02, 0.1, 0.3, 1.0][rng.below(5)];
        // A heavy diagonal of either sign keeps every pivot well away from zero.
        let n = nodes * block;
        let a = random_matrix(&mut rng, nodes, block, density, 2.0 * n as f64 + 1.0);
        let natural: Vec<usize> = (0..n).collect();
        let (cp, ri, _) = upper_csc(&a);
        let fill_reducing = amd(n, &cp, &ri);
        let random = shuffled(&mut rng, n);
        for (name, order) in [
            ("natural", &natural),
            ("amd", &fill_reducing),
            ("random", &random),
        ] {
            compare(&format!("case {case} n {n} {name}"), &a, order, &mut rng);
        }
    }
}

/// Larger than one panel, with every update path: dense tails, banded parts, arrows.
#[test]
fn matrices_wider_than_a_panel_match_dense() {
    let mut rng = Rng(77);
    for &n in &[47, 48, 49, 96, 97, 200] {
        let natural: Vec<usize> = (0..n).collect();
        let dense = random_matrix(&mut rng, n, 1, 1.0, 2.0 * n as f64);
        compare(&format!("dense {n}"), &dense, &natural, &mut rng);

        let mut banded_arrow = vec![vec![0.0; n]; n];
        for i in 0..n {
            banded_arrow[i][i] = if i % 4 == 0 { -40.0 } else { 40.0 };
            for j in i + 1..n {
                if j - i <= 5 || j >= n - 3 || i == 0 && j % 7 == 0 {
                    banded_arrow[i][j] = rng.signed();
                    banded_arrow[j][i] = banded_arrow[i][j];
                }
            }
        }
        compare(&format!("arrow {n}"), &banded_arrow, &natural, &mut rng);
        let order = shuffled(&mut rng, n);
        compare(
            &format!("arrow shuffled {n}"),
            &banded_arrow,
            &order,
            &mut rng,
        );
    }
}

/// Small integer matrices cancel exactly, so zero pivots are common and unambiguous.
#[test]
fn collapsed_columns_match_dense() {
    let mut rng = Rng(5);
    let (mut broke, mut sound) = (0, 0);
    for case in 0..3000 {
        let n = 1 + rng.below(9);
        // L D Lᵀ with entries in {-1, 0, 1} and some zero pivots: exact in floating point.
        let mut l = vec![vec![0.0; n]; n];
        let d: Vec<f64> = (0..n)
            .map(|_| [-2.0, -1.0, 0.0, 1.0, 1.0, 2.0][rng.below(6)])
            .collect();
        for i in 0..n {
            l[i][i] = 1.0;
            for j in 0..i {
                if rng.below(3) == 0 {
                    l[i][j] = if rng.below(2) == 0 { 1.0 } else { -1.0 };
                }
            }
        }
        let a: Dense = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| (0..n).map(|k| l[i][k] * d[k] * l[j][k]).sum())
                    .collect()
            })
            .collect();
        let reference = dense_ldlt(&a);
        let (cp, ri, v) = upper_csc(&a);
        let (f, collapsed) = SparseLdlt::factor_reporting_collapse(n, &cp, &ri, &v).unwrap();
        assert_eq!(collapsed, reference.collapsed, "case {case}");
        for k in 0..n {
            assert!(close(f.d()[k], reference.d[k], 1.0), "case {case}: d[{k}]");
        }
        match (
            reference.collapsed.first(),
            SparseLdlt::factor(n, &cp, &ri, &v),
        ) {
            (None, Ok(_)) => sound += 1,
            (Some(&k), Err(LdltError::ZeroPivot(c))) if reference.d[k] == 0.0 => {
                assert_eq!(c, k, "case {case}");
                broke += 1;
            }
            (Some(&k), Err(LdltError::NearZeroPivot { column, .. })) if reference.d[k] != 0.0 => {
                assert_eq!(column, k, "case {case}");
                broke += 1;
            }
            (first, other) => panic!("case {case}: dense {first:?}, sparse {:?}", other.err()),
        }
    }
    assert!(broke > 100 && sound > 100, "{broke} broken, {sound} sound");
}

#[test]
fn shift_retries_grow_by_eight_and_give_up_after_eight() {
    let base = NEAR_ZERO_PIVOT_REL.sqrt();
    // A zero pivot, then diagonal entries that each cancel one of the successive shifts.
    let diagonal = |cancelled: usize| {
        let mut d = vec![0.0, 1.0];
        d.extend((0..cancelled).map(|k| -base * 8f64.powi(k as i32)));
        d
    };
    let run = |d: &[f64]| {
        let n = d.len();
        let cp: Vec<usize> = (0..=n).collect();
        let ri: Vec<usize> = (0..n).collect();
        SparseLdlt::factor_shifted(n, &cp, &ri, d)
    };
    for cancelled in 0..8 {
        let shift = run(&diagonal(cancelled)).unwrap().shift();
        assert!(close(shift / base, 8f64.powi(cancelled as i32), 0.0));
    }
    assert_eq!(run(&diagonal(8)).err(), Some(LdltError::ZeroPivot(9)));
    // With an all-zero diagonal there is no scale, so no shift is attempted.
    assert_eq!(run(&[0.0, 0.0]).err(), Some(LdltError::ZeroPivot(0)));
}

#[test]
fn error_values() {
    let f = SparseLdlt::factor(1, &[0, 1], &[0], &[2.0]).unwrap();
    assert_eq!(
        f.solve(&[1.0, 2.0]),
        Err(LdltError::SizeMismatch {
            expected: 1,
            got: 2
        })
    );
    assert_eq!(
        SparseLdlt::factor(2, &[0, 3, 2], &[0, 0], &[1.0, 1.0]).err(),
        Some(LdltError::InvalidInput("col_ptr must be non-decreasing"))
    );
    assert_eq!(
        SparseLdlt::factor(2, &[0, 1, 2], &[0, 1], &[1.0, -1e-20]).err(),
        Some(LdltError::NearZeroPivot {
            column: 1,
            pivot: -1e-20,
            scale: 1.0,
            suggested_shift: NEAR_ZERO_PIVOT_REL.sqrt(),
        })
    );
}

#[test]
fn amd_tolerates_malformed_arrays() {
    for (n, cp, ri) in [
        (3, vec![0, 1], vec![7]),
        (2, vec![0, 1, 9], vec![0]),
        (2, vec![5, 0, 1], vec![1]),
        (3, vec![], vec![]),
    ] {
        let mut order = amd(n, &cp, &ri);
        order.sort_unstable();
        assert_eq!(order, (0..n).collect::<Vec<_>>());
    }
}
