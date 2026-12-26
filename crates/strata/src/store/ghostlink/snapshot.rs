//! Read-only GhostLink graph snapshot construction, pool selection, and outcome conductance reads.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::store::store::StrataStore;
use crate::store::types::{EdgeKind, NodeRecord};

use super::rank::{Adj, Scratch};
use super::types::{
    ADMITTING_KINDS, CompositionRecord, LEGACY_INFERRED, LENS_TAG_PREFIX, MEASURED_MEMBER_CAP,
    OUTCOME_TAG_PREFIX, OutcomeConductanceEdge, PoolFilter, composition_pair, hypothesis_record,
    outcome_conductance_multiplier_q16, series_resistance_from_conductance_q16,
};

/// Read-only view of the recorded graph for a GhostLink query.
pub struct GhostSnapshot<'s> {
    pub(super) store: &'s StrataStore,
    pub(super) filter: PoolFilter,
    pub(super) head_seq: u64,
    pub(super) head_clock_ms: i64,
    pub(super) ids: Vec<&'s str>,
    pub(super) index: HashMap<&'s str, u32>,
    pub(super) kinds: Vec<&'s str>,
    pub(super) kind_admitting: Vec<bool>,
    pub(super) kind_typed: Vec<bool>,
    pub(super) kind_legacy: Vec<bool>,
    pub(super) kind_class: Vec<u8>,
    pub(super) adj: Vec<Vec<Adj>>,
    pub(super) typed_profile: Vec<bool>,
    pub(super) is_memory: Vec<bool>,
    pub(super) admit_degree: Vec<u32>,
    pub(super) records: Vec<CompositionRecord>,
    pub(super) record_nodes: HashSet<u32>,
    pub(super) woven: HashSet<(u32, u32)>,
    pub(super) weave_degree: HashMap<u32, usize>,
    pub(super) outcomes: HashMap<u32, BTreeSet<String>>,
    pub(super) pool: Vec<u32>,
    pub(super) measured_window: Vec<bool>,
    pub(super) measured_cap: usize,
    pub(super) rotating: bool,
    pub(super) blocks: Vec<Vec<u32>>,
    pub(super) windows: Vec<(usize, usize)>,
    pub(super) in_pool: Vec<bool>,
    pub(super) scratch: RefCell<Scratch>,
    pub(super) components: RefCell<Option<(Vec<u32>, Vec<u32>)>>,
}

impl<'s> GhostSnapshot<'s> {
    #[inline]
    pub(super) fn is_admitting(&self, kind: u16) -> bool {
        self.kind_admitting
            .get(kind as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(super) fn is_typed(&self, kind: u16) -> bool {
        self.kind_typed.get(kind as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn is_legacy(&self, kind: u16) -> bool {
        self.kind_legacy
            .get(kind as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(super) fn node_in_pool(&self, at: u32) -> bool {
        self.in_pool.get(at as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn has_typed_profile(&self, at: u32) -> bool {
        self.typed_profile
            .get(at as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(super) fn edges_of(&self, at: u32) -> &[Adj] {
        self.adj
            .get(at as usize)
            .map_or([].as_slice(), Vec::as_slice)
    }

    /// Snapshot the recorded graph and select the pool matching `filter`.
    pub fn new(store: &'s StrataStore, filter: PoolFilter) -> Self {
        let nodes = store.node_map();
        let edges = store.edge_list();
        let hidden = |id: &str| {
            nodes.get(id).is_some_and(|record| {
                !record.is_live()
                    || filter
                        .scope
                        .as_deref()
                        .is_some_and(|scope| record.scope != scope)
            })
        };

        let mut all: BTreeSet<&'s str> = nodes.keys().map(String::as_str).collect();
        let mut kind_names: BTreeSet<&'s str> = BTreeSet::new();
        for edge in edges {
            all.insert(edge.source_id.as_str());
            all.insert(edge.target_id.as_str());
            kind_names.insert(edge.link_type.as_str());
        }
        let ids: Vec<&'s str> = all.into_iter().collect();
        let index: HashMap<&'s str, u32> = ids
            .iter()
            .enumerate()
            .filter_map(|(at, id)| u32::try_from(at).ok().map(|idx| (*id, idx)))
            .collect();
        let kinds: Vec<&'s str> = kind_names.into_iter().collect();
        let kind_index: HashMap<&'s str, u16> = kinds
            .iter()
            .enumerate()
            .filter_map(|(at, kind)| u16::try_from(at).ok().map(|idx| (*kind, idx)))
            .collect();
        let kind_admitting = kinds
            .iter()
            .map(|kind| ADMITTING_KINDS.iter().any(|admit| admit.as_str() == *kind))
            .collect();
        let kind_typed = kinds
            .iter()
            .map(|kind| EdgeKind::parse(kind).is_some())
            .collect();
        let kind_legacy = kinds.iter().map(|kind| *kind == LEGACY_INFERRED).collect();
        let kind_class = kinds
            .iter()
            .map(|kind| match EdgeKind::parse(kind) {
                Some(EdgeKind::ClosedBy) => 1,
                Some(EdgeKind::DerivedFrom) => 2,
                Some(EdgeKind::Touched) => 3,
                _ => 0,
            })
            .collect();
        let is_memory = ids.iter().map(|id| nodes.contains_key(*id)).collect();

        let mut adj: Vec<Vec<Adj>> = vec![Vec::new(); ids.len()];
        for edge in edges {
            if edge.source_id == edge.target_id
                || hidden(&edge.source_id)
                || hidden(&edge.target_id)
            {
                continue;
            }
            let (Some(&source), Some(&target), Some(&kind)) = (
                index.get(edge.source_id.as_str()),
                index.get(edge.target_id.as_str()),
                kind_index.get(edge.link_type.as_str()),
            ) else {
                continue;
            };
            if let Some(list) = adj.get_mut(source as usize) {
                list.push(Adj {
                    to: target,
                    kind,
                    forward: true,
                });
            }
            if let Some(list) = adj.get_mut(target as usize) {
                list.push(Adj {
                    to: source,
                    kind,
                    forward: false,
                });
            }
        }
        for list in &mut adj {
            list.sort_unstable_by_key(|edge| (edge.to, edge.kind, !edge.forward));
            list.dedup_by_key(|edge| (edge.to, edge.kind, edge.forward));
        }

        let n = ids.len();
        let mut snapshot = Self {
            store,
            filter,
            head_seq: store.log().head().last_acked_seq,
            head_clock_ms: store.head_clock_ms(),
            typed_profile: vec![false; n],
            admit_degree: vec![0; n],
            in_pool: vec![false; n],
            scratch: RefCell::new(Scratch::new(n)),
            ids,
            index,
            kinds,
            kind_admitting,
            kind_typed,
            kind_legacy,
            kind_class,
            is_memory,
            adj,
            records: Vec::new(),
            record_nodes: HashSet::new(),
            woven: HashSet::new(),
            weave_degree: HashMap::new(),
            outcomes: HashMap::new(),
            pool: Vec::new(),
            measured_window: Vec::new(),
            measured_cap: MEASURED_MEMBER_CAP,
            rotating: false,
            blocks: Vec::new(),
            windows: Vec::new(),
            components: RefCell::new(None),
        };
        for at in 0..n {
            let Ok(at_u32) = u32::try_from(at) else {
                continue;
            };
            let has_admit = snapshot
                .edges_of(at_u32)
                .iter()
                .any(|edge| snapshot.is_admitting(edge.kind));
            if let Some(slot) = snapshot.typed_profile.get_mut(at) {
                *slot = has_admit;
            }
            let admit_len = snapshot.typed_set(at_u32).len();
            if let Some(slot) = snapshot.admit_degree.get_mut(at) {
                *slot = u32::try_from(admit_len).unwrap_or(u32::MAX);
            }
        }
        snapshot.load_records(nodes);
        snapshot.select_pool(nodes);
        snapshot.fill_measured_window();
        snapshot
    }

    fn fill_measured_window(&mut self) {
        self.measured_window = vec![false; self.ids.len()];
        let typed: Vec<u32> = self
            .pool
            .iter()
            .copied()
            .filter(|&at| self.has_typed_profile(at))
            .collect();
        let cap = self.measured_cap.max(1);
        if !self.rotating || typed.len() <= cap {
            let window: Vec<u32> = typed.into_iter().take(cap).collect();
            for &at in &window {
                if let Some(slot) = self.measured_window.get_mut(at as usize) {
                    *slot = true;
                }
            }
            self.blocks = vec![window];
            self.windows = vec![(0, 0)];
            return;
        }
        for &at in &typed {
            if let Some(slot) = self.measured_window.get_mut(at as usize) {
                *slot = true;
            }
        }
        let seed = self.head_seq.to_le_bytes();
        let mut keyed: Vec<([u8; 32], u32)> = typed
            .iter()
            .map(|&at| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(&seed);
                if let Some(id) = self.ids.get(at as usize) {
                    hasher.update(id.as_bytes());
                }
                (*hasher.finalize().as_bytes(), at)
            })
            .collect();
        keyed.sort_unstable();
        let half = (cap / 2).max(1);
        self.blocks = keyed
            .chunks(half)
            .map(|chunk| {
                let mut block: Vec<u32> = chunk.iter().map(|(_, at)| *at).collect();
                block.sort_unstable();
                block
            })
            .collect();
        let count = self.blocks.len();
        self.windows = (0..count)
            .flat_map(|gap| (0..count - gap).map(move |i| (i, i + gap)))
            .collect();
    }

    /// Enable rotating measured windows across head-seeded blocks (`gl2` cursors).
    pub fn with_rotating_window(mut self) -> Self {
        self.rotating = true;
        self.fill_measured_window();
        self
    }

    fn load_records(&mut self, nodes: &BTreeMap<String, NodeRecord>) {
        let derived = self
            .kinds
            .iter()
            .position(|kind| *kind == EdgeKind::DerivedFrom.as_str());
        for (id, record) in nodes {
            if !record.is_live() {
                continue;
            }
            let Some((first, second)) = composition_pair(record) else {
                continue;
            };
            let Some(&at) = self.index.get(id.as_str()) else {
                continue;
            };
            self.record_nodes.insert(at);
            let member_edge = |member: &str| -> bool {
                let (Some(kind), Some(&target)) = (derived, self.index.get(member)) else {
                    return false;
                };
                self.edges_of(at)
                    .iter()
                    .any(|edge| edge.to == target && edge.forward && edge.kind as usize == kind)
            };
            let member_edges = usize::from(member_edge(&first)) + usize::from(member_edge(&second));
            let live = |member: &str| nodes.get(member).is_some_and(NodeRecord::is_live);
            let complete = member_edges == 2 && live(&first) && live(&second);
            let tag_value = |prefix: &str| {
                record
                    .tags
                    .iter()
                    .find_map(|tag| tag.strip_prefix(prefix))
                    .map(str::to_string)
            };
            let outcome_type = tag_value(OUTCOME_TAG_PREFIX);
            if complete
                && let (Some(&a), Some(&b)) = (
                    self.index.get(first.as_str()),
                    self.index.get(second.as_str()),
                )
            {
                self.woven.insert((a.min(b), a.max(b)));
                for member in [a, b] {
                    *self.weave_degree.entry(member).or_default() += 1;
                    if let Some(outcome) = &outcome_type {
                        self.outcomes
                            .entry(member)
                            .or_default()
                            .insert(outcome.clone());
                    }
                }
            }
            self.records.push(CompositionRecord {
                id: id.clone(),
                first_id: first,
                second_id: second,
                outcome_type,
                lens: tag_value(LENS_TAG_PREFIX),
                scope: record.scope.clone(),
                created_at_ms: record.created_at_ms,
                origin_seq: self.store.origin_seq(id),
                member_edges,
                complete,
            });
        }
    }

    fn select_pool(&mut self, nodes: &BTreeMap<String, NodeRecord>) {
        for (id, record) in nodes {
            if !record.is_live()
                || composition_pair(record).is_some()
                || hypothesis_record(record)
                || record.valid_from_ms > self.head_clock_ms
                || record.valid_until_ms <= self.head_clock_ms
                || self
                    .filter
                    .scope
                    .as_deref()
                    .is_some_and(|scope| record.scope != scope)
                || (!self.filter.tags.is_empty()
                    && !record.tags.iter().any(|tag| self.filter.tags.contains(tag)))
            {
                continue;
            }
            if let Some(&at) = self.index.get(id.as_str()) {
                if let Some(slot) = self.in_pool.get_mut(at as usize) {
                    *slot = true;
                }
                self.pool.push(at);
            }
        }
    }

    /// Log head (`last_acked_seq`) this snapshot was taken at.
    pub fn head_seq(&self) -> u64 {
        self.head_seq
    }

    /// Selected pool member ids in id order.
    pub fn pool_ids(&self) -> Vec<&'s str> {
        self.pool
            .iter()
            .filter_map(|&at| self.ids.get(at as usize).copied())
            .collect()
    }

    /// True when `id` is a pool member.
    pub fn in_pool(&self, id: &str) -> bool {
        self.index.get(id).is_some_and(|&at| self.node_in_pool(at))
    }

    /// Live composition records in record-id order.
    pub fn records(&self) -> &[CompositionRecord] {
        &self.records
    }

    /// True when `id` is a live composition record.
    pub fn is_record(&self, id: &str) -> bool {
        self.index
            .get(id)
            .is_some_and(|at| self.record_nodes.contains(at))
    }

    /// Count of complete live composition records `id` belongs to.
    pub fn weave_degree(&self, id: &str) -> usize {
        self.index
            .get(id)
            .and_then(|at| self.weave_degree.get(at))
            .copied()
            .unwrap_or(0)
    }

    /// True when a complete live composition record wove `(first, second)`.
    pub fn is_woven(&self, first: &str, second: &str) -> bool {
        match (self.index.get(first), self.index.get(second)) {
            (Some(&a), Some(&b)) => self.woven_idx(a, b),
            _ => false,
        }
    }

    /// Sorted, deduplicated outcome types of every complete live record either member belongs to.
    pub fn prior_outcomes(&self, first: &str, second: &str) -> Vec<String> {
        let mut out = BTreeSet::new();
        for id in [first, second] {
            if let Some(set) = self.index.get(id).and_then(|at| self.outcomes.get(at)) {
                out.extend(set.iter().cloned());
            }
        }
        out.into_iter().collect()
    }

    /// Deterministic `Q16.16` outcome conductance multiplier `M_outcome(first, second)`.
    pub fn outcome_conductance_q16(&self, first: &str, second: &str) -> u64 {
        outcome_conductance_multiplier_q16(&self.prior_outcomes(first, second))
    }

    /// Full proof-carrying outcome conductance reading for unordered pair `(first, second)`.
    pub fn outcome_conductance_for_pair(
        &self,
        first: &str,
        second: &str,
    ) -> OutcomeConductanceEdge {
        let (a, b) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        let outcomes = self.prior_outcomes(a, b);
        let multiplier_q16 = outcome_conductance_multiplier_q16(&outcomes);
        let relative_resistance_q16 = series_resistance_from_conductance_q16(multiplier_q16);
        let receipt_ids = self
            .records
            .iter()
            .filter(|rec| {
                rec.complete
                    && rec.outcome_type.is_some()
                    && (rec.first_id == a
                        || rec.second_id == a
                        || rec.first_id == b
                        || rec.second_id == b)
            })
            .map(|rec| rec.id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        OutcomeConductanceEdge {
            first_id: a.to_string(),
            second_id: b.to_string(),
            multiplier_q16,
            relative_resistance_q16,
            outcomes,
            receipt_ids,
            head_seq: self.head_seq,
        }
    }

    /// Every plasticized unordered pair in this snapshot sorted by `(first_id, second_id)`.
    pub fn outcome_conductance_edges(&self) -> Vec<OutcomeConductanceEdge> {
        let mut pairs: BTreeSet<(&str, &str)> = self
            .records
            .iter()
            .filter(|rec| rec.complete && rec.outcome_type.is_some())
            .map(|rec| (rec.first_id.as_str(), rec.second_id.as_str()))
            .collect();
        for (a_idx, edges) in self.adj.iter().enumerate() {
            let Ok(a_u32) = u32::try_from(a_idx) else {
                continue;
            };
            let a_has = self.outcomes.contains_key(&a_u32);
            for edge in edges {
                if self.is_legacy(edge.kind) || a_u32 >= edge.to {
                    continue;
                }
                if (a_has || self.outcomes.contains_key(&edge.to))
                    && let (Some(&a_id), Some(&b_id)) =
                        (self.ids.get(a_idx), self.ids.get(edge.to as usize))
                {
                    pairs.insert(if a_id <= b_id {
                        (a_id, b_id)
                    } else {
                        (b_id, a_id)
                    });
                }
            }
        }
        pairs
            .into_iter()
            .map(|(a, b)| self.outcome_conductance_for_pair(a, b))
            .filter(|e| !e.outcomes.is_empty())
            .collect()
    }

    /// True when a visible recorded edge of any kind joins `first` and `second`.
    pub fn linked(&self, first: &str, second: &str) -> bool {
        match (self.index.get(first), self.index.get(second)) {
            (Some(&a), Some(&b)) => self.linked_idx(a, b),
            _ => false,
        }
    }

    pub(super) fn linked_idx(&self, a: u32, b: u32) -> bool {
        self.edges_of(a)
            .binary_search_by_key(&b, |edge| edge.to)
            .is_ok()
    }

    pub(super) fn woven_idx(&self, a: u32, b: u32) -> bool {
        self.woven.contains(&(a.min(b), a.max(b)))
    }

    pub(super) fn typed_set(&self, at: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .edges_of(at)
            .iter()
            .filter(|edge| self.is_admitting(edge.kind))
            .map(|edge| edge.to)
            .collect();
        out.dedup();
        out
    }

    /// Visible recorded neighbors `(neighbor, link_type, forward)` of `id`.
    pub fn recorded_neighbors(
        &self,
        id: &str,
        include_legacy: bool,
    ) -> Vec<(String, String, bool)> {
        let Some(&at) = self.index.get(id) else {
            return Vec::new();
        };
        self.edges_of(at)
            .iter()
            .filter(|edge| include_legacy || !self.is_legacy(edge.kind))
            .filter_map(|edge| {
                Some((
                    (*self.ids.get(edge.to as usize)?).to_string(),
                    (*self.kinds.get(edge.kind as usize)?).to_string(),
                    edge.forward,
                ))
            })
            .collect()
    }

    /// Strongest recorded milli-strength per `(other_endpoint, link_type)` touching `id`.
    pub fn recorded_strengths(&self, id: &str) -> HashMap<(String, String), i64> {
        let mut out: HashMap<(String, String), i64> = HashMap::new();
        for edge in self.store.edge_list() {
            let other = if edge.source_id == id {
                &edge.target_id
            } else if edge.target_id == id {
                &edge.source_id
            } else {
                continue;
            };
            let slot = out
                .entry((other.clone(), edge.link_type.clone()))
                .or_insert(edge.strength_milli);
            *slot = (*slot).max(edge.strength_milli);
        }
        out
    }
}
