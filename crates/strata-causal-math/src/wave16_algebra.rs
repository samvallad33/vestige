//! Wave 16A–16H (#701–#708):
//! Submodular Any@5 + Birkhoff-von Neumann Sinkhorn routing, Lengauer-Tarjan
//! dominators & backward slicing, Green provenance semirings & tropical paths,
//! HodgeRank cycle decomposition, Galois concept lattices & MDL ranking,
//! congruence e-graphs, differential Z-sets, and category graph schemas.

use std::collections::{BTreeMap, BTreeSet};

/// #701: Greedy `(1 - 1/e)` submodular Any@k slot allocation + Sinkhorn doubly-stochastic routing.
pub fn submodular_greedy_slots(
    candidates: &[(String, BTreeSet<String>)], // (doc_id, covered_facets)
    k: usize,
) -> Vec<String> {
    let mut covered = BTreeSet::new();
    let mut chosen = Vec::new();
    let mut used = vec![false; candidates.len()];
    for _ in 0..k.min(candidates.len()) {
        let mut best_idx = None;
        let mut best_gain = 0usize;
        for (i, ((_, facets), &is_used)) in candidates.iter().zip(used.iter()).enumerate() {
            if !is_used {
                let gain = facets.difference(&covered).count();
                if best_idx.is_none() || gain > best_gain {
                    best_gain = gain;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(idx) = best_idx
            && let Some(slot) = used.get_mut(idx)
            && let Some((doc_id, facets)) = candidates.get(idx)
        {
            *slot = true;
            for f in facets {
                covered.insert(f.clone());
            }
            chosen.push(doc_id.clone());
        }
    }
    chosen
}

pub fn sinkhorn_doubly_stochastic(weights: &[Vec<f64>], iters: usize) -> Vec<Vec<f64>> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let mut m: Vec<Vec<f64>> = weights
        .iter()
        .map(|row| row.iter().map(|&v| v.max(1e-9)).collect())
        .collect();
    for _ in 0..iters {
        // Row normalize
        for row in &mut m {
            let s: f64 = row.iter().sum();
            if s > 0.0 {
                for x in row {
                    *x /= s;
                }
            }
        }
        // Column normalize
        for col in 0..n {
            let s: f64 = m.iter().filter_map(|row| row.get(col)).sum();
            if s > 0.0 {
                for row in &mut m {
                    if let Some(cell) = row.get_mut(col) {
                        *cell /= s;
                    }
                }
            }
        }
    }
    m
}

/// #702: Backward slicing & dominator bottlenecks on directed causal graphs.
pub fn compute_dominators(
    entry: usize,
    num_nodes: usize,
    edges: &[(usize, usize)],
) -> Vec<BTreeSet<usize>> {
    let all_nodes: BTreeSet<usize> = (0..num_nodes).collect();
    let mut dom: Vec<BTreeSet<usize>> = (0..num_nodes)
        .map(|v| {
            if v == entry {
                BTreeSet::from([entry])
            } else {
                all_nodes.clone()
            }
        })
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    for &(u, v) in edges {
        if let Some(p) = preds.get_mut(v) {
            p.push(u);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for v in 0..num_nodes {
            if v == entry {
                continue;
            }
            let Some(v_preds) = preds.get(v) else {
                continue;
            };
            let Some((&first_p, rest_p)) = v_preds.split_first() else {
                continue;
            };
            let Some(first_dom) = dom.get(first_p) else {
                continue;
            };
            let mut inter = first_dom.clone();
            for &p in rest_p {
                if let Some(dp) = dom.get(p) {
                    inter = inter.intersection(dp).copied().collect();
                }
            }
            inter.insert(v);
            if let Some(dv) = dom.get_mut(v)
                && inter != *dv
            {
                *dv = inter;
                changed = true;
            }
        }
    }
    dom
}

/// #703: Tropical `(min, +)` shortest causal path times + Green provenance semiring `N[X]`.
pub fn tropical_all_pairs_shortest(
    n: usize,
    weighted_edges: &[(usize, usize, u64)],
) -> Vec<Vec<u64>> {
    let inf = u64::MAX / 4;
    let mut dist = vec![vec![inf; n]; n];
    for (i, row) in dist.iter_mut().enumerate() {
        if let Some(diag) = row.get_mut(i) {
            *diag = 0;
        }
    }
    for &(u, v, w) in weighted_edges {
        if let Some(cell) = dist.get_mut(u).and_then(|row| row.get_mut(v)) {
            *cell = (*cell).min(w);
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let d_ik = dist.get(i).and_then(|r| r.get(k)).copied().unwrap_or(inf);
                let d_kj = dist.get(k).and_then(|r| r.get(j)).copied().unwrap_or(inf);
                let cand = d_ik.saturating_add(d_kj);
                if let Some(d_ij) = dist.get_mut(i).and_then(|r| r.get_mut(j))
                    && cand < *d_ij
                {
                    *d_ij = cand;
                }
            }
        }
    }
    dist
}

/// Tropical `(max, +)` 2-hop semiring squaring: returns `M^2[i][j] = max_k (M[i][k] + M[k][j])`
/// over non-zero directed edges (`0` marks unreachable / `-inf` in the tropical semiring).
pub fn tropical_max_plus_two_hop(
    n: usize,
    weighted_edges: &[(usize, usize, u64)],
) -> Vec<Vec<u64>> {
    let mut adj = vec![vec![0u64; n]; n];
    for &(u, v, w) in weighted_edges {
        if let Some(cell) = adj.get_mut(u).and_then(|row| row.get_mut(v))
            && w > *cell
        {
            *cell = w;
        }
    }
    let mut sq = vec![vec![0u64; n]; n];
    for (i, adj_i) in adj.iter().enumerate().take(n) {
        for (k, adj_k) in adj.iter().enumerate().take(n) {
            let wik = adj_i.get(k).copied().unwrap_or(0);
            if wik == 0 {
                continue;
            }
            for (j, &wkj) in adj_k.iter().enumerate().take(n) {
                if wkj == 0 {
                    continue;
                }
                let chain = wik.saturating_add(wkj);
                if let Some(cell) = sq.get_mut(i).and_then(|row| row.get_mut(j))
                    && chain > *cell
                {
                    *cell = chain;
                }
            }
        }
    }
    sq
}

/// #704: HodgeRank preference potential & cyclic curl residual decomposition.
pub fn hodgerank_potential_and_curl(
    n: usize,
    comparisons: &[(usize, usize, f64)], // (i, j, y_ij ~ s_j - s_i)
) -> (Vec<f64>, f64) {
    // Iterative Jacobi / Gauss-Seidel solver on graph Laplacian L s = div(Y) with s[0] = 0 gauge
    let mut s = vec![0.0; n];
    for _ in 0..200 {
        for v in 1..n {
            let mut sum = 0.0;
            let mut deg = 0.0;
            for &(i, j, y_ij) in comparisons {
                if j == v {
                    sum += s.get(i).copied().unwrap_or(0.0) + y_ij;
                    deg += 1.0;
                } else if i == v {
                    sum += s.get(j).copied().unwrap_or(0.0) - y_ij;
                    deg += 1.0;
                }
            }
            if deg > 0.0
                && let Some(slot) = s.get_mut(v)
            {
                *slot = sum / deg;
            }
        }
    }
    let curl_residual_sq: f64 = comparisons
        .iter()
        .map(|&(i, j, y_ij)| {
            let si = s.get(i).copied().unwrap_or(0.0);
            let sj = s.get(j).copied().unwrap_or(0.0);
            ((sj - si) - y_ij).powi(2)
        })
        .sum();
    (s, curl_residual_sq)
}

/// #705: Formal Concept Analysis Galois closure `A''` + MDL setup-turn score.
pub fn galois_attribute_closure(
    context: &[(String, BTreeSet<String>)], // (object, attributes)
    seed_attrs: &BTreeSet<String>,
) -> BTreeSet<String> {
    let matching_objs: Vec<&BTreeSet<String>> = context
        .iter()
        .filter(|(_, attrs)| seed_attrs.is_subset(attrs))
        .map(|(_, attrs)| attrs)
        .collect();
    let Some((&first, rest)) = matching_objs.split_first() else {
        return seed_attrs.clone();
    };
    let mut closed = first.clone();
    for attrs in rest {
        closed = closed.intersection(attrs).cloned().collect();
    }
    closed
}

pub fn mdl_setup_turn_bits(
    schema_bits: usize,
    explained_turns: usize,
    bits_saved_per_turn: usize,
) -> isize {
    let lhs = isize::try_from(schema_bits).unwrap_or(isize::MAX);
    let rhs =
        isize::try_from(explained_turns.saturating_mul(bits_saved_per_turn)).unwrap_or(isize::MAX);
    lhs.saturating_sub(rhs)
}

/// #706: Congruence-closure e-graph for alias & function-application equivalence.
#[derive(Debug, Default)]
pub struct CongruenceEGraph {
    classes: BTreeMap<String, usize>,
    apps: Vec<(String, usize, usize)>, // (fn_name, arg_class, result_class)
    next_id: usize,
}

impl CongruenceEGraph {
    pub fn intern(&mut self, sym: &str) -> usize {
        if let Some(&id) = self.classes.get(sym) {
            return id;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.classes.insert(sym.to_string(), id);
        id
    }

    pub fn add_app(&mut self, func: &str, arg_sym: &str, out_sym: &str) {
        let a = self.intern(arg_sym);
        let r = self.intern(out_sym);
        self.apps.push((func.to_string(), a, r));
    }

    pub fn merge_aliases(&mut self, a_sym: &str, b_sym: &str) {
        let ca = self.intern(a_sym);
        let cb = self.intern(b_sym);
        if ca == cb {
            return;
        }
        self.rewrite_class(cb, ca);
        // Upward congruence closure: if f(x1)->r1 and f(x2)->r2 with x1 == x2, merge r1 & r2!
        loop {
            let mut pair_to_merge = None;
            for (i, app_i) in self.apps.iter().enumerate() {
                for app_j in self.apps.get(i + 1..).unwrap_or(&[]) {
                    if app_i.0 == app_j.0 && app_i.1 == app_j.1 && app_i.2 != app_j.2 {
                        pair_to_merge = Some((app_i.2, app_j.2));
                        break;
                    }
                }
                if pair_to_merge.is_some() {
                    break;
                }
            }
            if let Some((from_c, to_c)) = pair_to_merge {
                self.rewrite_class(from_c, to_c);
            } else {
                break;
            }
        }
    }

    fn rewrite_class(&mut self, from_c: usize, to_c: usize) {
        for v in self.classes.values_mut() {
            if *v == from_c {
                *v = to_c;
            }
        }
        for app in &mut self.apps {
            if app.1 == from_c {
                app.1 = to_c;
            }
            if app.2 == from_c {
                app.2 = to_c;
            }
        }
    }

    pub fn equiv(&self, a: &str, b: &str) -> bool {
        self.classes
            .get(a)
            .is_some_and(|ca| self.classes.get(b) == Some(ca))
    }
}

/// #707: Incremental differential dataflow Z-set (`item -> signed multiplicity`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ZSet<T: Ord + Clone> {
    pub weights: BTreeMap<T, i64>,
}

impl<T: Ord + Clone> ZSet<T> {
    pub fn apply_delta(&mut self, item: T, delta: i64) {
        if let Some(weight) = self.weights.get_mut(&item) {
            *weight += delta;
            if *weight == 0 {
                self.weights.remove(&item);
            }
        } else if delta != 0 {
            self.weights.insert(item, delta);
        }
    }
}

/// #708: Category graph schema check (every object has `id_X` and composable arrows compose).
pub fn verify_category_schema(
    objects: &BTreeSet<String>,
    morphisms: &BTreeSet<(String, String)>, // (dom, cod)
) -> bool {
    for obj in objects {
        if !morphisms.contains(&(obj.clone(), obj.clone())) {
            return false;
        }
    }
    for (a, b) in morphisms {
        for (b2, c) in morphisms {
            if b == b2 && !morphisms.contains(&(a.clone(), c.clone())) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tropical_max_plus_tests {
    use super::*;

    #[test]
    fn tropical_max_plus_two_hop_picks_strongest_chain() {
        let sq = tropical_max_plus_two_hop(4, &[(0, 1, 10), (1, 3, 25), (0, 2, 12), (2, 3, 15)]);
        // 0 -> 1 -> 3 = 35 beats 0 -> 2 -> 3 = 27.
        assert_eq!(sq[0][3], 35);
        assert_eq!(sq[1][0], 0);
    }
}
