//! Approximate minimum degree ordering (Amestoy, Davis and Duff, 1996), written from the idea.
//!
//! Elimination is followed on a *quotient graph*. Eliminating a vertex `p` turns it into an
//! *element*: a clique over its neighbours, stored as a member list instead of as edges. A live
//! variable therefore has some plain neighbours and some elements. Three things keep it small:
//!
//! * an element touching `p` is covered by the new element and is *absorbed* into it;
//! * variables with identical neighbourhoods are merged into one weighted *supervariable*;
//! * degrees are not recomputed exactly but bounded from above, using for each element `e` near
//!   the pivot the weight it has outside the new element.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

struct Graph {
    /// Plain (not yet covered by an element) neighbours of a variable.
    near: Vec<Vec<usize>>,
    /// Elements a variable belongs to.
    elements: Vec<Vec<usize>>,
    /// Member variables of an element, indexed by the pivot that created it.
    members: Vec<Vec<usize>>,
    /// Number of original vertices a variable stands for; 0 once it is eliminated or merged.
    weight: Vec<usize>,
    /// Total weight of the live members of an element.
    element_weight: Vec<usize>,
    element_alive: Vec<bool>,
    degree: Vec<usize>,
    /// Original vertices merged into a variable, itself first.
    merged: Vec<Vec<usize>>,
    /// Elements absorbed by an element: its children in the assembly tree.
    absorbed: Vec<Vec<usize>>,
    absorbed_already: Vec<bool>,
}

impl Graph {
    fn new(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Graph {
        let mut near = vec![Vec::new(); n];
        for j in 0..n {
            // Malformed input is skipped here; factorization is where it gets reported.
            let end = col_ptr.get(j + 1).copied().unwrap_or(0).min(row_idx.len());
            let start = col_ptr.get(j).copied().unwrap_or(0).min(end);
            for &i in &row_idx[start..end] {
                if i < n && i != j {
                    near[i].push(j);
                    near[j].push(i);
                }
            }
        }
        for list in &mut near {
            list.sort_unstable();
            list.dedup();
        }
        let degree = near.iter().map(Vec::len).collect();
        Graph {
            near,
            elements: vec![Vec::new(); n],
            members: vec![Vec::new(); n],
            weight: vec![1; n],
            element_weight: vec![0; n],
            element_alive: vec![false; n],
            degree,
            merged: (0..n).map(|i| vec![i]).collect(),
            absorbed: vec![Vec::new(); n],
            absorbed_already: vec![false; n],
        }
    }

    fn absorb(&mut self, child: usize, parent: usize) {
        self.element_alive[child] = false;
        self.absorbed_already[child] = true;
        self.members[child] = Vec::new();
        self.absorbed[parent].push(child);
    }

    /// Turn pivot `p` into an element and return the variables in it.
    fn form_element(&mut self, p: usize, in_new: &mut [usize]) -> Vec<usize> {
        self.weight[p] = 0;
        let mut new = Vec::new();
        let plain = std::mem::take(&mut self.near[p]);
        let old = std::mem::take(&mut self.elements[p]);
        let mut add = |v: usize, weight: &[usize]| {
            if weight[v] > 0 && in_new[v] != p {
                in_new[v] = p;
                new.push(v);
            }
        };
        for v in plain {
            add(v, &self.weight);
        }
        for e in old {
            if self.element_alive[e] {
                for &v in &self.members[e] {
                    add(v, &self.weight);
                }
                self.absorb(e, p);
            }
        }
        self.element_alive[p] = true;
        new
    }

    /// Merge variables of the new element that now have the same neighbourhood.
    fn merge_alike(&mut self, vars: &[usize]) {
        let mut keyed: Vec<(usize, usize)> = Vec::with_capacity(vars.len());
        for &i in vars {
            self.near[i].sort_unstable();
            self.elements[i].sort_unstable();
            let key = self.near[i]
                .iter()
                .chain(&self.elements[i])
                .fold(0usize, |h, &x| h.wrapping_add(x));
            keyed.push((key, i));
        }
        keyed.sort_unstable();
        for a in 0..keyed.len() {
            let (key, i) = keyed[a];
            if self.weight[i] == 0 {
                continue;
            }
            for &(other, j) in &keyed[a + 1..] {
                if other != key {
                    break;
                }
                if self.weight[j] > 0
                    && self.near[i] == self.near[j]
                    && self.elements[i] == self.elements[j]
                {
                    self.degree[i] = self.degree[i].saturating_sub(self.weight[j]);
                    self.weight[i] += self.weight[j];
                    self.weight[j] = 0;
                    let tail = std::mem::take(&mut self.merged[j]);
                    self.merged[i].extend(tail);
                    self.near[j] = Vec::new();
                    self.elements[j] = Vec::new();
                }
            }
        }
    }

    /// Emit the pivots so that every element follows the elements it absorbed. That keeps the
    /// fill and puts related columns next to each other, which gives wider panels.
    fn tree_order(&mut self, pivots: &[usize]) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.near.len());
        let mut stack = Vec::new();
        for &root in pivots {
            if self.absorbed_already[root] {
                continue;
            }
            stack.push(root);
            while let Some(&e) = stack.last() {
                if let Some(child) = self.absorbed[e].pop() {
                    stack.push(child);
                } else {
                    order.extend_from_slice(&self.merged[e]);
                    stack.pop();
                }
            }
        }
        order
    }
}

/// A fill-reducing elimination order for the symmetric pattern given in CSC form (either
/// triangle or both). The result lists input indices in the order to eliminate them, ready for
/// [`factor_perm`](crate::SparseLdlt::factor_perm).
pub fn amd(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    let mut g = Graph::new(n, col_ptr, row_idx);
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|i| Reverse((g.degree[i], i))).collect();
    let mut pivots = Vec::new();
    // Stamps naming the pivot step they belong to.
    let mut in_new = vec![usize::MAX; n];
    let mut measured = vec![usize::MAX; n];
    // For an element touched by this step: its weight outside the new element.
    let mut outside = vec![0usize; n];
    let mut remaining = n;

    while let Some(Reverse((degree, p))) = heap.pop() {
        // Stale heap entries are dropped here.
        if g.weight[p] == 0 || g.degree[p] != degree {
            continue;
        }
        pivots.push(p);
        remaining -= g.weight[p];
        let new = g.form_element(p, &mut in_new);
        let new_weight: usize = new.iter().map(|&i| g.weight[i]).sum();

        for &i in &new {
            let alive = &g.element_alive;
            g.elements[i].retain(|&e| alive[e]);
            for &e in &g.elements[i] {
                if measured[e] != p {
                    measured[e] = p;
                    outside[e] = g.element_weight[e];
                }
                outside[e] = outside[e].saturating_sub(g.weight[i]);
            }
        }

        for &i in &new {
            let weight = &g.weight;
            // Edges inside the new element are now represented by it.
            g.near[i].retain(|&v| weight[v] > 0 && in_new[v] != p);
            let mut external: usize = g.near[i].iter().map(|&v| g.weight[v]).sum();
            let mut list = std::mem::take(&mut g.elements[i]);
            list.retain(|&e| {
                if !g.element_alive[e] {
                    false
                } else if outside[e] == 0 {
                    // Entirely inside the new element.
                    g.absorb(e, p);
                    false
                } else {
                    external += outside[e];
                    true
                }
            });
            list.push(p);
            g.elements[i] = list;
            let clique = new_weight - g.weight[i];
            g.degree[i] = (external + clique)
                .min(g.degree[i] + clique)
                .min(remaining.saturating_sub(g.weight[i]));
        }

        g.element_weight[p] = new_weight;
        g.merge_alike(&new);
        for &i in &new {
            if g.weight[i] > 0 {
                heap.push(Reverse((g.degree[i], i)));
            }
        }
        g.members[p] = new;
    }

    g.tree_order(&pivots)
}
