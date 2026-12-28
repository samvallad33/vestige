//! BFS witness paths, connected components, and bridge-lens ranking for [`GhostSnapshot`].

use std::collections::{BinaryHeap, HashMap, HashSet};

use super::rank::{CappedTop, Scratch, find, select_with_fill, union};
use super::snapshot::GhostSnapshot;
use super::types::{
    BRIDGE_MAX_HOPS, BridgeCandidate, BridgeReport, Kept, NO_PARENT, PathStep, W_CLOSED_BY,
    W_DERIVED_FROM, W_TOUCHED_ARTIFACT, W_TOUCHED_ASSOCIATION,
};

impl GhostSnapshot<'_> {
    pub(super) fn bfs(
        &self,
        scratch: &mut Scratch,
        from: u32,
        radius: u32,
        edge_ok: &dyn Fn(u16) -> bool,
        target: Option<u32>,
    ) -> Option<u32> {
        scratch.reset();
        scratch.visit(from, 0, (NO_PARENT, 0, true));
        let mut frontier = vec![from];
        for depth in 1..=radius {
            let mut next = Vec::new();
            for &node in &frontier {
                for edge in self.edges_of(node) {
                    if !edge_ok(edge.kind) || scratch.seen(edge.to) {
                        continue;
                    }
                    scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                    if Some(edge.to) == target {
                        return Some(depth);
                    }
                    next.push(edge.to);
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable();
            frontier = next;
        }
        None
    }

    pub(super) fn path_from(&self, scratch: &Scratch, from: u32, to: u32) -> Vec<PathStep> {
        let mut steps = Vec::new();
        let mut node = to;
        while node != from {
            let Some(&(parent, kind, forward)) = scratch.parent.get(node as usize) else {
                break;
            };
            if parent == NO_PARENT {
                break;
            }
            steps.push(PathStep {
                from: self
                    .ids
                    .get(parent as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                kind: self
                    .kinds
                    .get(kind as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                to: self
                    .ids
                    .get(node as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                reversed: !forward,
            });
            node = parent;
        }
        steps.reverse();
        steps
    }

    fn components(&self) -> std::cell::Ref<'_, Option<(Vec<u32>, Vec<u32>)>> {
        if self.components.borrow().is_none() {
            let n = u32::try_from(self.ids.len()).unwrap_or(u32::MAX);
            let mut all: Vec<u32> = (0..n).collect();
            let mut typed: Vec<u32> = (0..n).collect();
            for (at, list) in self.adj.iter().enumerate() {
                let Ok(at_u32) = u32::try_from(at) else {
                    continue;
                };
                for edge in list {
                    if edge.to as usize > at {
                        union(&mut all, at_u32, edge.to);
                        if self.is_typed(edge.kind) {
                            union(&mut typed, at_u32, edge.to);
                        }
                    }
                }
            }
            for node in 0..n {
                let ra = find(&mut all, node);
                if let Some(slot) = all.get_mut(node as usize) {
                    *slot = ra;
                }
                let rt = find(&mut typed, node);
                if let Some(slot) = typed.get_mut(node as usize) {
                    *slot = rt;
                }
            }
            *self.components.borrow_mut() = Some((all, typed));
        }
        self.components.borrow()
    }

    pub(super) fn distance(
        &self,
        a: u32,
        b: u32,
        radius: u32,
        typed_only: bool,
    ) -> Option<(u32, Vec<PathStep>)> {
        {
            let comps = self.components();
            let (all, typed) = comps.as_ref()?;
            let comp = if typed_only { typed } else { all };
            if comp.get(a as usize) != comp.get(b as usize) {
                return None;
            }
        }
        let mut scratch = self.scratch.borrow_mut();
        let edge_ok = |kind: u16| !typed_only || self.is_typed(kind);
        let depth = self.bfs(&mut scratch, a, radius, &edge_ok, Some(b))?;
        Some((depth, self.path_from(&scratch, a, b)))
    }

    /// Shortest path over admitting edges within [`BRIDGE_MAX_HOPS`].
    pub fn admitting_path(&self, from: &str, to: &str) -> Option<Vec<PathStep>> {
        let (&a, &b) = (self.index.get(from)?, self.index.get(to)?);
        if a == b {
            return None;
        }
        let mut scratch = self.scratch.borrow_mut();
        self.bfs(
            &mut scratch,
            a,
            BRIDGE_MAX_HOPS,
            &|k| self.is_admitting(k),
            Some(b),
        )?;
        Some(self.path_from(&scratch, a, b))
    }

    /// Shortest recorded path over vocabulary edges within `max_hops`.
    pub fn recorded_path(&self, from: &str, to: &str, max_hops: u32) -> Option<Vec<PathStep>> {
        let (&a, &b) = (self.index.get(from)?, self.index.get(to)?);
        if a == b {
            return Some(Vec::new());
        }
        self.distance(a, b, max_hops, true).map(|(_, path)| path)
    }

    /// Intermediate nodes on shortest vocabulary paths between `from` and `to`.
    pub fn recorded_bridges(&self, from: &str, to: &str, max_hops: u32) -> Vec<(String, u32)> {
        let (Some(&a), Some(&b)) = (self.index.get(from), self.index.get(to)) else {
            return Vec::new();
        };
        if a == b {
            return Vec::new();
        }
        let edge_ok = |k: u16| self.is_typed(k);
        let mut scratch = self.scratch.borrow_mut();
        self.bfs(&mut scratch, a, max_hops, &edge_ok, None);
        let Some(total) = scratch.distance(b) else {
            return Vec::new();
        };
        let n_u32 = u32::try_from(self.ids.len()).unwrap_or(u32::MAX);
        let from_a: HashMap<u32, u32> = (0..n_u32)
            .filter_map(|node| scratch.distance(node).map(|dist| (node, dist)))
            .collect();
        self.bfs(&mut scratch, b, max_hops, &edge_ok, None);
        let mut out: Vec<(String, u32)> = from_a
            .into_iter()
            .filter(|&(node, _)| node != a && node != b)
            .filter_map(|(node, da)| {
                let db = scratch.distance(node)?;
                (da + db == total)
                    .then(|| {
                        self.ids
                            .get(node as usize)
                            .map(|id| ((*id).to_string(), da))
                    })
                    .flatten()
            })
            .collect();
        out.sort_by(|x, y| x.1.cmp(&y.1).then_with(|| x.0.cmp(&y.0)));
        out
    }

    fn record_admitting_touching(&self, a: u32, touching: &mut HashSet<(u32, u32, u16, bool)>) {
        for edge in self.edges_of(a) {
            if self.is_admitting(edge.kind) {
                touching.insert(if edge.forward {
                    (a, edge.to, edge.kind, true)
                } else {
                    (edge.to, a, edge.kind, true)
                });
            }
        }
    }

    fn build_bridge_report(
        &self,
        kept: Vec<Kept>,
        with_edges: usize,
        touching_len: usize,
        woven_pairs_excluded: usize,
        use_evidence_walk: bool,
    ) -> BridgeReport {
        let mut targets: HashMap<u32, Vec<u32>> = HashMap::new();
        for pair in &kept {
            targets.entry(pair.a).or_default().push(pair.b);
        }
        let mut paths: HashMap<(u32, u32), Vec<PathStep>> = HashMap::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            let edge_ok = |k: u16| self.is_admitting(k);
            for (a, bs) in targets {
                if use_evidence_walk {
                    self.evidence_walk(&mut scratch, a);
                } else {
                    self.bfs(&mut scratch, a, BRIDGE_MAX_HOPS, &edge_ok, None);
                }
                for b in bs {
                    paths.insert((a, b), self.path_from(&scratch, a, b));
                }
            }
        }
        let candidates = kept
            .into_iter()
            .filter_map(|pair| {
                Some(BridgeCandidate {
                    first_id: (*self.ids.get(pair.a as usize)?).to_string(),
                    second_id: (*self.ids.get(pair.b as usize)?).to_string(),
                    hops: pair.hops,
                    path: paths.remove(&(pair.a, pair.b)).unwrap_or_default(),
                })
            })
            .collect();
        BridgeReport {
            head_seq: self.head_seq,
            pool_size: self.pool.len(),
            pool_nodes_with_admitting_edges: with_edges,
            admitting_edges_touching_pool: touching_len,
            woven_pairs_excluded,
            candidates,
        }
    }

    /// Every unwoven pool pair within [`BRIDGE_MAX_HOPS`] admitting-edge hops.
    pub fn bridge(&self) -> BridgeReport {
        self.bridge_top(usize::MAX, |_, _, _| 0.0).0
    }

    /// Top `k` bridge pairs scored by `score(first_id, second_id, hops)`, plus total admitted count.
    pub fn bridge_top(
        &self,
        k: usize,
        mut score: impl FnMut(&str, &str, u32) -> f64,
    ) -> (BridgeReport, usize) {
        let mut kept: BinaryHeap<Kept> = BinaryHeap::new();
        let (mut admitted, mut woven_pairs_excluded, mut with_edges) = (0usize, 0usize, 0usize);
        let mut touching: HashSet<(u32, u32, u16, bool)> = HashSet::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            for &a in &self.pool {
                if !self.has_typed_profile(a) {
                    continue;
                }
                with_edges += 1;
                self.record_admitting_touching(a, &mut touching);
                scratch.reset();
                scratch.visit(a, 0, (NO_PARENT, 0, true));
                let mut frontier = vec![a];
                for depth in 1..=BRIDGE_MAX_HOPS {
                    let mut next = Vec::new();
                    for &node in &frontier {
                        for edge in self.edges_of(node) {
                            if !self.is_admitting(edge.kind) || scratch.seen(edge.to) {
                                continue;
                            }
                            scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                            next.push(edge.to);
                        }
                    }
                    if next.is_empty() {
                        break;
                    }
                    next.sort_unstable();
                    for &b in &next {
                        if b <= a || !self.node_in_pool(b) {
                            continue;
                        }
                        if self.woven_idx(a, b) {
                            woven_pairs_excluded += 1;
                            continue;
                        }
                        admitted += 1;
                        if k > 0
                            && let (Some(&a_id), Some(&b_id)) =
                                (self.ids.get(a as usize), self.ids.get(b as usize))
                        {
                            kept.push(Kept {
                                score: score(a_id, b_id, depth),
                                a,
                                b,
                                hops: depth,
                            });
                            if kept.len() > k {
                                kept.pop();
                            }
                        }
                    }
                    frontier = next;
                }
            }
        }
        (
            self.build_bridge_report(
                kept.into_sorted_vec(),
                with_edges,
                touching.len(),
                woven_pairs_excluded,
                false,
            ),
            admitted,
        )
    }

    fn step_weight(&self, from: u32, to: u32, kind: u16) -> f64 {
        match self.kind_class.get(kind as usize).copied().unwrap_or(0) {
            1 => W_CLOSED_BY,
            2 => W_DERIVED_FROM,
            3 if self.is_memory.get(from as usize).copied().unwrap_or(false)
                && self.is_memory.get(to as usize).copied().unwrap_or(false) =>
            {
                W_TOUCHED_ASSOCIATION
            }
            3 => W_TOUCHED_ARTIFACT,
            _ => 0.0,
        }
    }

    fn hub_damp(&self, node: u32, own: u32) -> f64 {
        let extra = self
            .admit_degree
            .get(node as usize)
            .copied()
            .unwrap_or(0)
            .saturating_sub(own);
        1.0 / (2.0 + f64::from(extra)).log2()
    }

    fn end_damp(&self, a: u32, b: u32) -> f64 {
        (self.hub_damp(a, 1) * self.hub_damp(b, 1)).sqrt()
    }

    /// Proof strength of a bridge witness path.
    pub fn path_evidence(&self, path: &[PathStep]) -> f64 {
        let (Some(first), Some(last)) = (path.first(), path.last()) else {
            return 0.0;
        };
        let at = |id: &str| self.index.get(id).copied();
        let (Some(a), Some(b)) = (at(&first.from), at(&last.to)) else {
            return 0.0;
        };
        let mut strength = 1.0;
        for (step_at, step) in path.iter().enumerate() {
            let (Some(from), Some(to)) = (at(&step.from), at(&step.to)) else {
                return 0.0;
            };
            let Some(kind) = self
                .kinds
                .iter()
                .position(|k| *k == step.kind)
                .and_then(|k| u16::try_from(k).ok())
            else {
                return 0.0;
            };
            if !self.is_admitting(kind) {
                return 0.0;
            }
            if step_at > 0 {
                strength *= self.hub_damp(from, 2);
            }
            strength *= self.step_weight(from, to, kind);
        }
        strength * self.end_damp(a, b) / f64::from(u32::try_from(path.len()).unwrap_or(u32::MAX))
    }

    fn evidence_walk(&self, scratch: &mut Scratch, from: u32) -> Vec<(u32, u32)> {
        scratch.reset();
        scratch.visit(from, 0, (NO_PARENT, 0, true));
        if let Some(slot) = scratch.best.get_mut(from as usize) {
            *slot = 1.0;
        }
        let mut reached = Vec::new();
        let mut frontier = vec![from];
        for depth in 1..=BRIDGE_MAX_HOPS {
            let mut next = Vec::new();
            for &node in &frontier {
                let carry = if node == from {
                    1.0
                } else {
                    scratch.best.get(node as usize).copied().unwrap_or(0.0) * self.hub_damp(node, 2)
                };
                for edge in self.edges_of(node) {
                    if !self.is_admitting(edge.kind) {
                        continue;
                    }
                    let gain = carry * self.step_weight(node, edge.to, edge.kind);
                    let to = edge.to as usize;
                    if !scratch.seen(edge.to) {
                        scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                        if let Some(slot) = scratch.best.get_mut(to) {
                            *slot = gain;
                        }
                        next.push(edge.to);
                    } else if scratch.dist.get(to).copied() == Some(depth)
                        && scratch.best.get(to).is_some_and(|&best| gain > best)
                    {
                        if let Some(slot) = scratch.best.get_mut(to) {
                            *slot = gain;
                        }
                        if let Some(slot) = scratch.parent.get_mut(to) {
                            *slot = (node, edge.kind, edge.forward);
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable();
            reached.extend(next.iter().map(|&node| (node, depth)));
            frontier = next;
        }
        reached
    }

    /// Top `k` bridge pairs scored by `(first_id, second_id, hops, strength)` with per-memory cap.
    pub fn bridge_ranked(
        &self,
        k: usize,
        per_member: usize,
        mut score: impl FnMut(&str, &str, u32, f64) -> f64,
    ) -> (BridgeReport, usize) {
        let mut top: CappedTop<Kept> = CappedTop::new(k, per_member);
        let (mut admitted, mut woven_pairs_excluded, mut with_edges) = (0usize, 0usize, 0usize);
        let mut touching: HashSet<(u32, u32, u16, bool)> = HashSet::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            for &a in &self.pool {
                if !self.has_typed_profile(a) {
                    continue;
                }
                with_edges += 1;
                self.record_admitting_touching(a, &mut touching);
                for (b, hops) in self.evidence_walk(&mut scratch, a) {
                    if b <= a || !self.node_in_pool(b) {
                        continue;
                    }
                    if self.woven_idx(a, b) {
                        woven_pairs_excluded += 1;
                        continue;
                    }
                    admitted += 1;
                    if k > 0
                        && let (Some(&a_id), Some(&b_id)) =
                            (self.ids.get(a as usize), self.ids.get(b as usize))
                    {
                        let strength = scratch.best.get(b as usize).copied().unwrap_or(0.0)
                            * self.end_damp(a, b)
                            / f64::from(hops);
                        top.offer(Kept {
                            score: score(a_id, b_id, hops, strength),
                            a,
                            b,
                            hops,
                        });
                    }
                }
            }
        }
        let kept = if per_member == usize::MAX {
            top.candidates().into_iter().take(k).collect()
        } else {
            select_with_fill(top.candidates(), k, per_member)
        };
        (
            self.build_bridge_report(kept, with_edges, touching.len(), woven_pairs_excluded, true),
            admitted,
        )
    }
}
