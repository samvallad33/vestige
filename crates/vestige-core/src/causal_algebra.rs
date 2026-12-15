//! Deterministic algebraic blame over Strata lineage using `PosBool[X]` provenance
//! `m`-semirings, integer Dinic max-flow / min-cut capacity bounds, and Chockler-Halpern
//! `Q16.16` responsibility degrees (`floor(65_536 / (1 + |Gamma_min|))`).

use std::collections::VecDeque;

/// Unit responsibility scalar (`65_536`) in `Q16.16` fixed-point representation.
pub const Q16_ONE: u64 = 65_536;

/// Stable node/event identifier inside provenance semiring polynomials.
pub type EventId = u64;

/// Canonical positive Boolean provenance polynomial (`PosBool[X]`) in reduced antichain form.
///
/// Each element of `terms` is a strictly sorted, duplicate-free conjunction of `EventId` literals;
/// outer terms are reduced by absorption so no term is a superset of another.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ProvenancePoly {
    /// Minimal conjunctive witness sets whose disjunction equals the derivation provenance.
    pub terms: Vec<Vec<EventId>>,
}

fn is_subset_sorted(sub: &[EventId], sup: &[EventId]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < sub.len() && j < sup.len() {
        let a = sub.get(i).copied().unwrap_or(0);
        let b = sup.get(j).copied().unwrap_or(0);
        match a.cmp(&b) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Less => return false,
        }
    }
    i == sub.len()
}

fn normalize_terms(raw: Vec<Vec<EventId>>) -> Vec<Vec<EventId>> {
    let mut cleaned: Vec<Vec<EventId>> = Vec::with_capacity(raw.len());
    for mut term in raw {
        term.sort_unstable();
        term.dedup();
        cleaned.push(term);
    }
    cleaned.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    cleaned.dedup();

    let mut minimal: Vec<Vec<EventId>> = Vec::with_capacity(cleaned.len());
    for candidate in cleaned {
        let absorbed = minimal
            .iter()
            .any(|existing| is_subset_sorted(existing, &candidate));
        if !absorbed {
            minimal.push(candidate);
        }
    }
    minimal.sort();
    minimal
}

impl ProvenancePoly {
    /// Multiplicative annihilator / false provenance (`0` in `PosBool[X]`).
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Multiplicative unit / tautological provenance (`1` in `PosBool[X]`).
    pub fn one() -> Self {
        Self {
            terms: vec![Vec::new()],
        }
    }

    /// Atomic singleton event provenance.
    pub fn atom(id: EventId) -> Self {
        Self {
            terms: vec![vec![id]],
        }
    }

    /// Alternative causal path disjunction (`a + b`) with subset absorption.
    pub fn add(&self, other: &Self) -> Self {
        let mut combined = Vec::with_capacity(self.terms.len() + other.terms.len());
        combined.extend(self.terms.iter().cloned());
        combined.extend(other.terms.iter().cloned());
        Self {
            terms: normalize_terms(combined),
        }
    }

    /// Conjunctive derivation product (`a * b`) with subset absorption.
    pub fn mul(&self, other: &Self) -> Self {
        if self.terms.is_empty() || other.terms.is_empty() {
            return Self::zero();
        }
        let mut product = Vec::with_capacity(self.terms.len().saturating_mul(other.terms.len()));
        for t1 in &self.terms {
            for t2 in &other.terms {
                let mut merged = Vec::with_capacity(t1.len() + t2.len());
                merged.extend_from_slice(t1);
                merged.extend_from_slice(t2);
                product.push(merged);
            }
        }
        Self {
            terms: normalize_terms(product),
        }
    }

    /// Provenance `m`-semiring monus (`a \ominus b`), dropping witnesses subsumed by tombstones.
    pub fn monus(&self, tombstone: &Self) -> Self {
        if tombstone.terms.is_empty() {
            return self.clone();
        }
        let surviving = self
            .terms
            .iter()
            .filter(|term| {
                !tombstone
                    .terms
                    .iter()
                    .any(|dead| is_subset_sorted(dead, term))
            })
            .cloned()
            .collect();
        Self {
            terms: normalize_terms(surviving),
        }
    }

    /// Evaluates counterfactual survival after deleting all `deleted` events (`h(x_k) = 0`).
    pub fn eval_without(&self, deleted: &[EventId]) -> bool {
        self.terms
            .iter()
            .any(|term| !term.iter().any(|ev| deleted.contains(ev)))
    }

    /// Returns minimal antichain witness sets derived from normalized provenance.
    pub fn minimal_witness_sets(&self) -> Vec<Vec<EventId>> {
        self.terms.clone()
    }
}

/// Deterministic integer Dinic max-flow / min-cut graph for Meliou et al. cut analysis.
struct DinicEdge {
    to: usize,
    rev: usize,
    cap: u64,
}

/// Integer Dinic flow solver computing exact `s-t` min-cut capacity across witness vertices.
pub struct IntegerDinicFlow {
    adj: Vec<Vec<DinicEdge>>,
}

impl IntegerDinicFlow {
    /// Creates an empty flow network with `n` vertices.
    pub fn new(n: usize) -> Self {
        Self {
            adj: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    /// Adds a directed integer capacity edge from `u` to `v`.
    pub fn add_edge(&mut self, u: usize, v: usize, cap: u64) {
        let rev_u = self.adj.get(v).map_or(0, Vec::len);
        let rev_v = self.adj.get(u).map_or(0, Vec::len);
        if let Some(list_u) = self.adj.get_mut(u) {
            list_u.push(DinicEdge {
                to: v,
                rev: rev_u,
                cap,
            });
        }
        if let Some(list_v) = self.adj.get_mut(v) {
            list_v.push(DinicEdge {
                to: u,
                rev: rev_v,
                cap: 0,
            });
        }
    }

    fn bfs_levels(&self, source: usize, sink: usize) -> Option<Vec<i32>> {
        let mut level = vec![-1_i32; self.adj.len()];
        if let Some(slot) = level.get_mut(source) {
            *slot = 0;
        }
        let mut q = VecDeque::new();
        q.push_back(source);
        while let Some(u) = q.pop_front() {
            let u_lvl = level.get(u).copied().unwrap_or(-1);
            if let Some(edges) = self.adj.get(u) {
                for edge in edges {
                    if edge.cap > 0 && level.get(edge.to).copied().unwrap_or(-1) < 0 {
                        if let Some(slot) = level.get_mut(edge.to) {
                            *slot = u_lvl + 1;
                        }
                        q.push_back(edge.to);
                    }
                }
            }
        }
        if level.get(sink).copied().unwrap_or(-1) >= 0 {
            Some(level)
        } else {
            None
        }
    }

    fn dfs_push(
        &mut self,
        u: usize,
        sink: usize,
        pushed: u64,
        level: &[i32],
        ptr: &mut [usize],
    ) -> u64 {
        if pushed == 0 || u == sink {
            return pushed;
        }
        let edge_len = self.adj.get(u).map_or(0, Vec::len);
        let u_lvl = level.get(u).copied().unwrap_or(-1);
        loop {
            let idx = ptr.get(u).copied().unwrap_or(edge_len);
            if idx >= edge_len {
                break;
            }
            let (to, rev, cap) = match self.adj.get(u).and_then(|es| es.get(idx)) {
                Some(e) => (e.to, e.rev, e.cap),
                None => break,
            };
            if cap == 0 || level.get(to).copied().unwrap_or(-1) != u_lvl + 1 {
                if let Some(slot) = ptr.get_mut(u) {
                    *slot = idx + 1;
                }
                continue;
            }
            let tr = self.dfs_push(to, sink, pushed.min(cap), level, ptr);
            if tr == 0 {
                if let Some(slot) = ptr.get_mut(u) {
                    *slot = idx + 1;
                }
                continue;
            }
            let mut exhausted = false;
            if let Some(edge) = self.adj.get_mut(u).and_then(|es| es.get_mut(idx)) {
                edge.cap = edge.cap.saturating_sub(tr);
                exhausted = edge.cap == 0;
            }
            if exhausted && let Some(slot) = ptr.get_mut(u) {
                *slot = idx + 1;
            }
            if let Some(rev_edge) = self.adj.get_mut(to).and_then(|es| es.get_mut(rev)) {
                rev_edge.cap = rev_edge.cap.saturating_add(tr);
            }
            return tr;
        }
        0
    }

    /// Computes exact maximum `s-t` flow equal to minimal bottleneck cut size.
    pub fn max_flow(&mut self, source: usize, sink: usize) -> u64 {
        let mut total_flow = 0_u64;
        let n = self.adj.len();
        while let Some(level) = self.bfs_levels(source, sink) {
            let mut ptr = vec![0_usize; n];
            loop {
                let pushed = self.dfs_push(source, sink, u64::MAX / 4, &level, &mut ptr);
                if pushed == 0 {
                    break;
                }
                total_flow = total_flow.saturating_add(pushed);
            }
        }
        total_flow
    }
}

/// Complete deterministic algebraic blame analysis result for a trace target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicBlameReport {
    /// Target symptom or guard identifier.
    pub target: EventId,
    /// `(candidate_event, responsibility_q16)` descending by blame weight.
    pub responsibility_q16: Vec<(EventId, u64)>,
    /// Minimal contingency set size `|Gamma_min|` for each candidate.
    pub minimal_contingency_size: Vec<(EventId, usize)>,
    /// Minimal set of missing events when a required guard fails to trigger.
    pub why_no_missing: Vec<EventId>,
}

fn disjoint_witness_lower_bound(
    other_witnesses: &[Vec<EventId>],
    allowed_events: &[EventId],
) -> usize {
    // Sound hitting-set lower bound: a greedy packing of pairwise-disjoint witnesses projected
    // onto allowed_events requires at least one hit per disjoint subset.
    let mut covered: Vec<EventId> = Vec::new();
    let mut disjoint_count = 0_usize;
    for witness in other_witnesses {
        let overlaps = witness.iter().any(|ev| {
            allowed_events.binary_search(ev).is_ok() && covered.binary_search(ev).is_ok()
        });
        if !overlaps {
            let mut added = false;
            for &ev in witness {
                if allowed_events.binary_search(&ev).is_ok() {
                    covered.push(ev);
                    added = true;
                }
            }
            if added {
                covered.sort_unstable();
                covered.dedup();
                disjoint_count += 1;
            }
        }
    }
    disjoint_count
}

fn search_min_hitting_set(
    remaining_witnesses: &[Vec<EventId>],
    allowed_events: &[EventId],
    chosen: &mut Vec<EventId>,
    best_size: &mut Option<usize>,
) {
    if let Some(best) = *best_size
        && chosen.len() >= best
    {
        return;
    }
    let uncovered_idx = remaining_witnesses
        .iter()
        .position(|w| !w.iter().any(|ev| chosen.contains(ev)));
    let Some(idx) = uncovered_idx else {
        *best_size = Some(chosen.len());
        return;
    };
    let Some(target_w) = remaining_witnesses.get(idx) else {
        return;
    };
    for &ev in target_w {
        if allowed_events.binary_search(&ev).is_ok() {
            chosen.push(ev);
            search_min_hitting_set(remaining_witnesses, allowed_events, chosen, best_size);
            chosen.pop();
        }
    }
}

/// Computes exact deterministic Chockler-Halpern responsibility scores in `Q16.16`:
/// `floor(65_536 / (1 + |Gamma_min|))` per candidate (`65_536` sole cause, `32_768` 2-way, `21_845` 3-way).
pub fn compute_chockler_halpern_responsibility_q16(
    poly: &ProvenancePoly,
    candidates: &[EventId],
) -> Vec<(EventId, u64)> {
    compute_responsibility_and_min_k(poly, candidates)
        .into_iter()
        .map(|(ev, score, _)| (ev, score))
        .collect()
}

fn compute_responsibility_and_min_k(
    poly: &ProvenancePoly,
    candidates: &[EventId],
) -> Vec<(EventId, u64, Option<usize>)> {
    if !poly.eval_without(&[]) {
        return candidates.iter().map(|&c| (c, 0, None)).collect();
    }

    let mut out = Vec::with_capacity(candidates.len());
    for &cand in candidates {
        let mut witnesses_with_cand = Vec::new();
        let mut witnesses_without_cand = Vec::new();
        for term in &poly.terms {
            if term.contains(&cand) {
                witnesses_with_cand.push(term.clone());
            } else {
                witnesses_without_cand.push(term.clone());
            }
        }

        let mut min_gamma: Option<usize> = None;
        for anchor in witnesses_with_cand {
            let mut allowed_events = Vec::new();
            for w in &witnesses_without_cand {
                for &ev in w {
                    if ev != cand && !anchor.contains(&ev) {
                        allowed_events.push(ev);
                    }
                }
            }
            allowed_events.sort_unstable();
            allowed_events.dedup();

            // Must be able to hit every alternative witness using only allowed_events.
            let can_break_all = witnesses_without_cand
                .iter()
                .all(|w| w.iter().any(|ev| allowed_events.binary_search(ev).is_ok()));
            if !can_break_all {
                continue;
            }
            if witnesses_without_cand.is_empty() {
                min_gamma = Some(0);
                break;
            }

            let lb = disjoint_witness_lower_bound(&witnesses_without_cand, &allowed_events);
            if min_gamma.is_some_and(|best| lb >= best) {
                continue;
            }
            let mut chosen = Vec::new();
            search_min_hitting_set(
                &witnesses_without_cand,
                &allowed_events,
                &mut chosen,
                &mut min_gamma,
            );
        }

        let score = match min_gamma {
            Some(k) => Q16_ONE / (1_u64.saturating_add(u64::try_from(k).unwrap_or(0))),
            None => 0,
        };
        out.push((cand, score, min_gamma));
    }

    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Identifies the smallest sorted missing prerequisite set among disjunctive `required_conjunctions`
/// given the currently satisfied `present` events.
pub fn why_no_minimal_missing(
    required_conjunctions: &[Vec<EventId>],
    present: &[EventId],
) -> Vec<EventId> {
    let mut best: Option<Vec<EventId>> = None;
    for clause in required_conjunctions {
        let mut missing: Vec<EventId> = clause
            .iter()
            .copied()
            .filter(|ev| !present.contains(ev))
            .collect();
        missing.sort_unstable();
        missing.dedup();
        if missing.is_empty() {
            return Vec::new();
        }
        let replace = match &best {
            None => true,
            Some(prev) => {
                missing.len() < prev.len() || (missing.len() == prev.len() && missing < *prev)
            }
        };
        if replace {
            best = Some(missing);
        }
    }
    best.unwrap_or_default()
}

/// Runs full counterfactual and why-not analysis returning an `AlgebraicBlameReport`.
pub fn build_algebraic_blame_report(
    target: EventId,
    poly: &ProvenancePoly,
    candidates: &[EventId],
    required_conjunctions: &[Vec<EventId>],
    present: &[EventId],
) -> AlgebraicBlameReport {
    let ranked = compute_responsibility_and_min_k(poly, candidates);
    let responsibility_q16 = ranked.iter().map(|&(ev, score, _)| (ev, score)).collect();
    let minimal_contingency_size = ranked
        .iter()
        .map(|&(ev, _, min_k)| (ev, min_k.unwrap_or(usize::MAX)))
        .collect();
    let why_no_missing = why_no_minimal_missing(required_conjunctions, present);
    AlgebraicBlameReport {
        target,
        responsibility_q16,
        minimal_contingency_size,
        why_no_missing,
    }
}
