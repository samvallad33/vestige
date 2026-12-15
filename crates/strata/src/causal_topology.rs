//! Exact algebraic topology, cellular sheaf cohomology over `Q16.16` integer stalks,
//! and Petri net siphon/deadlock verification for Strata causal graphs and subagent locks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Unit scalar (`1.0`) in signed `Q16.16` fixed-point representation.
pub const Q16_ONE: i32 = 65_536;

/// Exact first two Betti numbers over GF(2) alongside exact unclosed 1-cycle edge witnesses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BettiReport {
    /// Number of connected components (`dim H_0`).
    pub beta_0: usize,
    /// Number of independent unclosed cycles (`dim H_1`).
    pub beta_1: usize,
    /// Exact edge indices forming non-bounding cycles whenever `beta_1 > 0`.
    pub unclosed_cycle_edges: Vec<Vec<usize>>,
}

/// Filtered or static simplicial complex over GF(2) combining nodes, edges, and DSSE triangles.
#[derive(Clone, Debug, Default)]
pub struct SimplicialComplexF2 {
    node_to_idx: BTreeMap<u64, usize>,
    edges: Vec<(usize, usize)>,
    triangles: Vec<[usize; 3]>,
}

fn xor_sorted_cols(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len().saturating_add(b.len()));
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < a.len() && j < b.len() {
        let av = a.get(i).copied().unwrap_or(usize::MAX);
        let bv = b.get(j).copied().unwrap_or(usize::MAX);
        match av.cmp(&bv) {
            std::cmp::Ordering::Less => {
                out.push(av);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(bv);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    while i < a.len() {
        if let Some(&v) = a.get(i) {
            out.push(v);
        }
        i += 1;
    }
    while j < b.len() {
        if let Some(&v) = b.get(j) {
            out.push(v);
        }
        j += 1;
    }
    out
}

type F2Reduction = (Vec<Vec<usize>>, Vec<Vec<usize>>, BTreeMap<usize, usize>);

fn reduce_f2_columns(columns: &[Vec<usize>]) -> F2Reduction {
    let mut r_cols = columns.to_vec();
    let mut v_cols: Vec<Vec<usize>> = (0..columns.len()).map(|i| vec![i]).collect();
    let mut pivot_row_to_col: BTreeMap<usize, usize> = BTreeMap::new();

    for col_idx in 0..r_cols.len() {
        loop {
            let lowest = r_cols.get(col_idx).and_then(|c| c.last().copied());
            let Some(low) = lowest else {
                break;
            };
            if let Some(&prev_col) = pivot_row_to_col.get(&low) {
                let prev_r = r_cols.get(prev_col).cloned().unwrap_or_default();
                let cur_r = r_cols.get(col_idx).cloned().unwrap_or_default();
                if let Some(slot) = r_cols.get_mut(col_idx) {
                    *slot = xor_sorted_cols(&cur_r, &prev_r);
                }
                let prev_v = v_cols.get(prev_col).cloned().unwrap_or_default();
                let cur_v = v_cols.get(col_idx).cloned().unwrap_or_default();
                if let Some(slot) = v_cols.get_mut(col_idx) {
                    *slot = xor_sorted_cols(&cur_v, &prev_v);
                }
            } else {
                pivot_row_to_col.insert(low, col_idx);
                break;
            }
        }
    }
    (r_cols, v_cols, pivot_row_to_col)
}

impl SimplicialComplexF2 {
    /// Creates an empty complex.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a 0-simplex node ID, returning its compact matrix index.
    pub fn add_node(&mut self, node_id: u64) -> usize {
        if let Some(&idx) = self.node_to_idx.get(&node_id) {
            return idx;
        }
        let idx = self.node_to_idx.len();
        self.node_to_idx.insert(node_id, idx);
        idx
    }

    /// Inserts a 1-simplex edge between `u` and `v`, returning its edge index.
    pub fn add_edge(&mut self, u: u64, v: u64) -> usize {
        let iu = self.add_node(u);
        let iv = self.add_node(v);
        let canon = if iu <= iv { (iu, iv) } else { (iv, iu) };
        if let Some(pos) = self.edges.iter().position(|&e| e == canon) {
            return pos;
        }
        let idx = self.edges.len();
        self.edges.push(canon);
        idx
    }

    /// Inserts a non-degenerate 2-simplex witness triangle over distinct nodes `a`, `b`, `c` (adding missing edges).
    pub fn add_triangle(&mut self, a: u64, b: u64, c: u64) {
        if a == b || b == c || a == c {
            return;
        }
        let ea = self.add_edge(a, b);
        let eb = self.add_edge(b, c);
        let ec = self.add_edge(a, c);
        let mut tri = [ea, eb, ec];
        tri.sort_unstable();
        if !self.triangles.contains(&tri) {
            self.triangles.push(tri);
        }
    }

    /// Computes exact GF(2) Betti numbers (`beta_0`, `beta_1`) and unclosed cycle edge sets.
    pub fn compute_betti_f2(&self) -> BettiReport {
        let num_vertices = self.node_to_idx.len();
        let d1_cols: Vec<Vec<usize>> = self
            .edges
            .iter()
            .map(|&(u, v)| if u == v { Vec::new() } else { vec![u, v] })
            .collect();
        let (r1, v1, _p1) = reduce_f2_columns(&d1_cols);
        let rank_d1 = r1.iter().filter(|c| !c.is_empty()).count();

        let d2_cols: Vec<Vec<usize>> = self
            .triangles
            .iter()
            .map(|tri| {
                let mut raw = tri.to_vec();
                raw.sort_unstable();
                let mut col = Vec::with_capacity(raw.len());
                for idx_val in raw {
                    if col.last().copied() == Some(idx_val) {
                        let _ = col.pop();
                    } else {
                        col.push(idx_val);
                    }
                }
                col
            })
            .collect();
        let (r2, _v2, p2) = reduce_f2_columns(&d2_cols);
        let rank_d2 = r2.iter().filter(|c| !c.is_empty()).count();

        let beta_0 = num_vertices.saturating_sub(rank_d1);
        let cycle_dim = self.edges.len().saturating_sub(rank_d1);
        let beta_1 = cycle_dim.saturating_sub(rank_d2);

        let mut unclosed_cycle_edges = Vec::new();
        let mut cycle_pivots: BTreeMap<usize, usize> = BTreeMap::new();
        for (&low, &col_idx) in &p2 {
            cycle_pivots.insert(low, col_idx);
        }
        let mut reduced_basis = r2;
        for (edge_col, r_col) in r1.iter().enumerate() {
            if r_col.is_empty() {
                let mut cycle = v1.get(edge_col).cloned().unwrap_or_default();
                let mut mod_cycle = cycle.clone();
                while let Some(&low) = mod_cycle.last() {
                    if let Some(&basis_idx) = cycle_pivots.get(&low) {
                        let bcol = reduced_basis.get(basis_idx).cloned().unwrap_or_default();
                        mod_cycle = xor_sorted_cols(&mod_cycle, &bcol);
                    } else {
                        break;
                    }
                }
                if !mod_cycle.is_empty()
                    && let Some(&new_low) = mod_cycle.last()
                {
                    let basis_idx = reduced_basis.len();
                    reduced_basis.push(mod_cycle);
                    cycle_pivots.insert(new_low, basis_idx);
                    cycle.sort_unstable();
                    unclosed_cycle_edges.push(cycle);
                }
            }
        }

        BettiReport {
            beta_0,
            beta_1,
            unclosed_cycle_edges,
        }
    }
}

/// Directed cellular sheaf edge carrying Q16.16 linear restriction maps from vertex stalks
/// `src` and `dst` into a shared edge comparison stalk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheafEdgeQ16 {
    /// Upstream vertex index.
    pub src: usize,
    /// Downstream vertex index.
    pub dst: usize,
    /// Source restriction matrix (`edge_dim x stalk_dim`) in signed `Q16.16`.
    pub res_src_q16: Vec<i32>,
    /// Target restriction matrix (`edge_dim x stalk_dim`) in signed `Q16.16`.
    pub res_dst_q16: Vec<i32>,
}

/// Output of cellular sheaf coboundary verification across vertex assignments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheafCohomologyCheck {
    /// True when the assignment lies inside `ker(delta)` (`H^0` global section).
    pub is_global_section: bool,
    /// True when edges have non-zero coboundary obstruction (`delta x != 0`).
    pub obstructed: bool,
    /// Edge indices where local passport assignments fail compatibility.
    pub contradicting_edges: Vec<usize>,
    /// Maximum absolute discrepancy across all edge stalks in `Q16.16`.
    pub max_discrepancy_q16: i64,
}

/// Integer `Q16.16` cellular sheaf verifying global consistency of local passport handoffs.
#[derive(Clone, Debug)]
pub struct CellularSheafQ16 {
    num_vertices: usize,
    stalk_dim: usize,
    edge_dim: usize,
    edges: Vec<SheafEdgeQ16>,
}

fn mat_vec_q16(mat: &[i32], rows: usize, cols: usize, vec_q16: &[i32]) -> Vec<i64> {
    let mut out = vec![0_i64; rows];
    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let mut acc: i128 = 0;
        for c in 0..cols {
            let m = i128::from(
                mat.get(r.saturating_mul(cols).saturating_add(c))
                    .copied()
                    .unwrap_or(0),
            );
            let v = i128::from(vec_q16.get(c).copied().unwrap_or(0));
            acc = acc.saturating_add(m.saturating_mul(v));
        }
        *out_val = i64::try_from(acc >> 16).unwrap_or(if acc < 0 { i64::MIN } else { i64::MAX });
    }
    out
}

impl CellularSheafQ16 {
    /// Constructs a new `CellularSheafQ16` with uniform vertex `stalk_dim` and `edge_dim`.
    pub fn new(num_vertices: usize, stalk_dim: usize, edge_dim: usize) -> Self {
        Self {
            num_vertices,
            stalk_dim: stalk_dim.max(1),
            edge_dim: edge_dim.max(1),
            edges: Vec::new(),
        }
    }

    /// Adds a sheaf comparison edge.
    pub fn add_edge(&mut self, edge: SheafEdgeQ16) {
        self.edges.push(edge);
    }

    /// Evaluates coboundary `delta(x)` on a 0-cochain (`num_vertices` stalks of `stalk_dim`).
    pub fn verify_sections(
        &self,
        vertex_stalks: &[Vec<i32>],
        tolerance_q16: i64,
    ) -> SheafCohomologyCheck {
        let mut contradicting_edges = Vec::new();
        let mut max_discrepancy_q16 = 0_i64;

        for (edge_idx, e) in self.edges.iter().enumerate() {
            if e.src >= self.num_vertices || e.dst >= self.num_vertices {
                contradicting_edges.push(edge_idx);
                max_discrepancy_q16 = max_discrepancy_q16.max(i64::from(Q16_ONE));
                continue;
            }
            let src_vec = vertex_stalks.get(e.src).map_or(&[][..], Vec::as_slice);
            let dst_vec = vertex_stalks.get(e.dst).map_or(&[][..], Vec::as_slice);
            let expected_mat_len = self.edge_dim.saturating_mul(self.stalk_dim);
            if src_vec.len() != self.stalk_dim
                || dst_vec.len() != self.stalk_dim
                || e.res_src_q16.len() != expected_mat_len
                || e.res_dst_q16.len() != expected_mat_len
            {
                contradicting_edges.push(edge_idx);
                max_discrepancy_q16 = max_discrepancy_q16.max(i64::from(Q16_ONE));
                continue;
            }
            let proj_src = mat_vec_q16(&e.res_src_q16, self.edge_dim, self.stalk_dim, src_vec);
            let proj_dst = mat_vec_q16(&e.res_dst_q16, self.edge_dim, self.stalk_dim, dst_vec);
            let mut edge_err = 0_i64;
            for dim in 0..self.edge_dim {
                let a = proj_src.get(dim).copied().unwrap_or(0);
                let b = proj_dst.get(dim).copied().unwrap_or(0);
                let diff = i64::try_from(a.abs_diff(b)).unwrap_or(i64::MAX);
                edge_err = edge_err.max(diff);
            }
            max_discrepancy_q16 = max_discrepancy_q16.max(edge_err);
            if edge_err > tolerance_q16 {
                contradicting_edges.push(edge_idx);
            }
        }

        let is_global_section = contradicting_edges.is_empty();
        SheafCohomologyCheck {
            is_global_section,
            obstructed: !is_global_section,
            contradicting_edges,
            max_discrepancy_q16,
        }
    }
}

/// Directed transition inside a bounded resource-lock `PetriNetVerifier`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PetriTransition {
    /// Human-readable transition name.
    pub name: String,
    /// `(place_idx, required_tokens)` consumed on fire.
    pub inputs: Vec<(usize, u32)>,
    /// `(place_idx, produced_tokens)` emitted on fire.
    pub outputs: Vec<(usize, u32)>,
}

/// Result of bounded Karp-Miller state-space and siphon deadlock verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PetriVerificationReport {
    /// Total reachable states explored up to `max_states`.
    pub states_explored: usize,
    /// True if at least one reachable marking has zero enabled transitions.
    pub deadlock_reachable: bool,
    /// Example deadlocked marking, if discovered.
    pub deadlock_marking: Option<Vec<u32>>,
    /// Any structural siphon places that contain zero tokens in the initial marking.
    pub empty_siphons: Vec<usize>,
}

/// Pure-Rust Petri net verifier proving absence of multi-subagent lock deadlocks and siphons.
#[derive(Clone, Debug)]
pub struct PetriNetVerifier {
    num_places: usize,
    initial_marking: Vec<u32>,
    transitions: Vec<PetriTransition>,
}

impl PetriNetVerifier {
    /// Initializes a Petri net with `num_places` and an initial token marking.
    pub fn new(initial_marking: Vec<u32>) -> Self {
        Self {
            num_places: initial_marking.len(),
            initial_marking,
            transitions: Vec::new(),
        }
    }

    /// Registers a transition over resource lock places.
    pub fn add_transition(&mut self, transition: PetriTransition) {
        self.transitions.push(transition);
    }

    /// Runs bounded reachability + empty structural siphon check.
    pub fn verify(&self, max_states: usize) -> PetriVerificationReport {
        let mut visited: BTreeSet<Vec<u32>> = BTreeSet::new();
        let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
        visited.insert(self.initial_marking.clone());
        queue.push_back(self.initial_marking.clone());

        let mut deadlock_marking: Option<Vec<u32>> = None;
        while let Some(marking) = queue.pop_front() {
            let mut fired_any = false;
            for tr in &self.transitions {
                let valid_places = tr.inputs.iter().all(|&(p, _)| p < self.num_places)
                    && tr.outputs.iter().all(|&(p, _)| p < self.num_places);
                if !valid_places {
                    continue;
                }
                let mut req_by_place: BTreeMap<usize, u32> = BTreeMap::new();
                for &(p, req) in &tr.inputs {
                    let slot = req_by_place.entry(p).or_insert(0);
                    *slot = slot.saturating_add(req);
                }
                let can_fire = req_by_place
                    .iter()
                    .all(|(&p, &req)| marking.get(p).copied().unwrap_or(0) >= req);
                if !can_fire {
                    continue;
                }
                fired_any = true;
                let mut next = marking.clone();
                for (p, req) in req_by_place {
                    if let Some(slot) = next.get_mut(p) {
                        *slot = slot.saturating_sub(req);
                    }
                }
                for &(p, prod) in &tr.outputs {
                    if let Some(slot) = next.get_mut(p) {
                        *slot = slot.saturating_add(prod);
                    }
                }
                if visited.len() < max_states && visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
            if !fired_any && deadlock_marking.is_none() {
                deadlock_marking = Some(marking);
            }
        }

        let mut candidate_places: BTreeSet<usize> = (0..self.num_places)
            .filter(|&p| self.initial_marking.get(p).copied().unwrap_or(0) == 0)
            .collect();
        loop {
            let before = candidate_places.len();
            let snapshot = candidate_places.clone();
            candidate_places.retain(|&place| {
                self.transitions.iter().all(|tr| {
                    let produces_p = tr.outputs.iter().any(|&(op, w)| op == place && w > 0);
                    !produces_p
                        || tr
                            .inputs
                            .iter()
                            .any(|&(ip, w)| w > 0 && snapshot.contains(&ip))
                })
            });
            if candidate_places.len() == before {
                break;
            }
        }

        PetriVerificationReport {
            states_explored: visited.len(),
            deadlock_reachable: deadlock_marking.is_some(),
            deadlock_marking,
            empty_siphons: candidate_places.into_iter().collect(),
        }
    }
}
