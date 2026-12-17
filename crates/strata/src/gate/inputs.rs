//! `GateInputs` — the signed gate context, computed purely from the event-log
//! prefix by [`compute_inputs`]. Deterministic: same prefix, same inputs,
//! bit-for-bit. Digests are blake3 over borsh of the respective id sets —
//! exact equality, no similarity.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use borsh::{BorshDeserialize, BorshSerialize};

use crate::gate::log::{EventLog, hash32};
use crate::gate::record::{ActionKindCode, AlertRecord, GateError, GateEvent, Propose, RecordKind};

/// Lessons with milli-retrievability (`0..=1000`, where `700 == 0.70`) below
/// this floor count as forgotten and enter `GateInputs.forgotten_lessons`.
pub const FORGET_FLOOR_MILLI: i64 = 700;

/// Blast radius of a proposal, derived from the prefix's context hypergraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct BlastRadius {
    /// Size of the transitive closure over referenced ids.
    pub closure_size: u32,
    /// Fixpoint expansion rounds until the closure stopped growing.
    pub tiers: u16,
}

/// The signed gate context. Every field is a pure function of the log prefix
/// strictly before the PROPOSE (and the proposal's referenced causal lineage).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct GateInputs {
    /// blake3(borsh(sorted Vec<u64> of live fact ids)).
    pub live_facts_digest: [u8; 32],
    /// blake3(borsh(sorted Vec<u64> of retired fact ids)).
    pub retired_facts_digest: [u8; 32],
    pub blast_radius: BlastRadius,
    /// (lesson_id, retention_milli) for lessons with retention <
    /// [`FORGET_FLOOR_MILLI`], sorted by lesson_id, latest alarm wins.
    pub forgotten_lessons: Vec<(u64, i64)>,
    /// Number of unacknowledged canary alerts in the causal lineage of this proposal.
    pub canary_hits: u32,
}

/// Incremental O(1)-amortized tracker of prefix gate state for `compute_inputs`,
/// `sweep`, and `rederive_verdicts`.
pub(crate) struct PrefixTracker {
    proposes: HashMap<u64, Propose>,
    propose_contexts: Vec<(u64, Vec<u64>)>,
    propose_effects: HashMap<u64, Vec<u64>>,
    live: BTreeSet<u64>,
    retired: BTreeSet<u64>,
    lessons: BTreeMap<u64, i64>,
    planted_canaries: HashSet<u64>,
    active_alerts: Vec<(u64, AlertRecord)>,
    live_dirty: bool,
    live_digest: [u8; 32],
    retired_dirty: bool,
    retired_digest: [u8; 32],
    edges: Vec<Vec<u64>>,
    adj: HashMap<u64, Vec<usize>>,
}

impl PrefixTracker {
    pub(crate) fn new() -> Self {
        let empty_digest = digest_ids(&[]);
        Self {
            proposes: HashMap::new(),
            propose_contexts: Vec::new(),
            propose_effects: HashMap::new(),
            live: BTreeSet::new(),
            retired: BTreeSet::new(),
            lessons: BTreeMap::new(),
            planted_canaries: HashSet::new(),
            active_alerts: Vec::new(),
            live_dirty: false,
            live_digest: empty_digest,
            retired_dirty: false,
            retired_digest: empty_digest,
            edges: Vec::new(),
            adj: HashMap::new(),
        }
    }

    pub(crate) fn observe(&mut self, ev: &GateEvent) {
        match ev.kind {
            RecordKind::Propose => {
                if let Some(p) = ev.propose() {
                    if !p.context.is_empty() {
                        let eidx = self.edges.len();
                        for &id in &p.context {
                            self.adj.entry(id).or_default().push(eidx);
                        }
                        self.edges.push(p.context.clone());
                        self.propose_contexts.push((ev.seq, p.context.clone()));
                    }
                    self.proposes.insert(ev.seq, p);
                }
            }
            RecordKind::Effect => {
                if let Some(effect) = ev.effect()
                    && let Some(propose) = self.proposes.get(&effect.propose_seq)
                {
                    self.propose_effects
                        .entry(effect.propose_seq)
                        .or_default()
                        .push(ev.seq);
                    match propose.action_kind {
                        ActionKindCode::WRITE => {
                            if self.live.insert(ev.seq) {
                                self.live_dirty = true;
                            }
                        }
                        ActionKindCode::RETIRE => {
                            for id in &propose.context {
                                if self.live.remove(id) {
                                    self.live_dirty = true;
                                    if self.retired.insert(*id) {
                                        self.retired_dirty = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            RecordKind::LessonAlarm => {
                if let Some(a) = ev.lesson_alarm() {
                    if a.retention_milli < FORGET_FLOOR_MILLI {
                        self.lessons.insert(a.lesson_id, a.retention_milli);
                    } else {
                        self.lessons.remove(&a.lesson_id);
                    }
                }
            }
            RecordKind::Canary => {
                if let Some(c) = ev.canary() {
                    self.planted_canaries.insert(c.canary_id);
                }
            }
            RecordKind::Alert => {
                if let Some(alert) = ev.alert() {
                    self.active_alerts.push((ev.seq, alert));
                }
            }
            RecordKind::AlertAck => {
                if let Some(ack) = ev.alert_ack() {
                    self.active_alerts.retain(|(aseq, alert)| {
                        !(*aseq <= ack.up_to_seq
                            && ack.canary_id.is_none_or(|cid| cid == alert.canary_id))
                    });
                }
            }
            RecordKind::Gate | RecordKind::Gap => {}
        }
    }

    fn lineage_canary_hits(&self, seed_context: &[u64]) -> u32 {
        if seed_context.is_empty() {
            return 0;
        }
        let mut hits: u32 = 0;
        let mut direct_canaries: HashSet<u64> = HashSet::new();
        for &id in seed_context {
            if self.planted_canaries.contains(&id) && direct_canaries.insert(id) {
                hits = hits.saturating_add(1);
            }
        }
        if self.active_alerts.is_empty() {
            return hits;
        }
        for (_, alert) in &self.active_alerts {
            let mut tainted: HashSet<u64> = HashSet::new();
            tainted.insert(alert.reader_seq);
            if !direct_canaries.contains(&alert.canary_id) {
                tainted.insert(alert.canary_id);
            }
            if let Some(effs) = self.propose_effects.get(&alert.reader_seq) {
                for &eff_seq in effs {
                    tainted.insert(eff_seq);
                }
            }
            for (p_seq, p_ctx) in &self.propose_contexts {
                if *p_seq >= alert.reader_seq && p_ctx.iter().any(|id| tainted.contains(id)) {
                    tainted.insert(*p_seq);
                    if let Some(effs) = self.propose_effects.get(p_seq) {
                        for &eff_seq in effs {
                            tainted.insert(eff_seq);
                        }
                    }
                }
            }
            if seed_context.iter().any(|id| tainted.contains(id)) {
                hits = hits.saturating_add(1);
            }
        }
        hits
    }

    pub(crate) fn snapshot_inputs(&mut self, seed_context: &[u64]) -> GateInputs {
        if self.live_dirty {
            let live_ids: Vec<u64> = self.live.iter().copied().collect();
            self.live_digest = digest_ids(&live_ids);
            self.live_dirty = false;
        }
        if self.retired_dirty {
            let retired_ids: Vec<u64> = self.retired.iter().copied().collect();
            self.retired_digest = digest_ids(&retired_ids);
            self.retired_dirty = false;
        }
        let (closure_size, tiers) = closure_over(&self.edges, &self.adj, seed_context);
        let canary_hits = self.lineage_canary_hits(seed_context);
        GateInputs {
            live_facts_digest: self.live_digest,
            retired_facts_digest: self.retired_digest,
            blast_radius: BlastRadius {
                closure_size,
                tiers,
            },
            forgotten_lessons: self.lessons.iter().map(|(&k, &v)| (k, v)).collect(),
            canary_hits,
        }
    }
}

/// Compute the gate inputs for the PROPOSE at `propose_seq`, strictly over the
/// prefix `seq < propose_seq`.
pub fn compute_inputs(log: &dyn EventLog, propose_seq: u64) -> Result<GateInputs, GateError> {
    let propose_ev = log
        .event_at(propose_seq)
        .filter(|e| e.kind == RecordKind::Propose)
        .ok_or(GateError::UnknownProposal { seq: propose_seq })?;
    let propose: Propose = propose_ev.decode()?;

    let mut tracker = PrefixTracker::new();
    log.visit_events_before(propose_seq, &mut |ev| {
        tracker.observe(ev);
        true
    });
    Ok(tracker.snapshot_inputs(&propose.context))
}

/// blake3 over borsh of the id set (ids must already be sorted).
fn digest_ids(ids: &[u64]) -> [u8; 32] {
    #[allow(
        clippy::expect_used,
        reason = "borsh serialization of &[u64] to Vec<u8> is infallible"
    )]
    let bytes = borsh::to_vec(ids).expect("borsh Vec<u64> is infallible");
    hash32(&bytes)
}

/// Transitive closure of `seed` over the prefix proposals' context hyperedges
/// using O(|closure|) indexed hyperedge BFS instead of O(tiers * |edges|).
fn closure_over(edges: &[Vec<u64>], adj: &HashMap<u64, Vec<usize>>, seed: &[u64]) -> (u32, u16) {
    let mut set: HashSet<u64> = seed.iter().copied().collect();
    if set.is_empty() {
        return (0, 0);
    }
    if edges.is_empty() {
        return (u32::try_from(set.len()).unwrap_or(u32::MAX), 0);
    }
    let mut visited_edge = vec![false; edges.len()];
    let mut frontier: Vec<u64> = set.iter().copied().collect();
    let mut next_frontier = Vec::new();
    let mut round_edges = Vec::new();
    let mut tiers: u16 = 0;

    while !frontier.is_empty() {
        round_edges.clear();
        for id in &frontier {
            if let Some(list) = adj.get(id) {
                for &eidx in list {
                    if let Some(seen) = visited_edge.get_mut(eidx)
                        && !*seen
                    {
                        *seen = true;
                        round_edges.push(eidx);
                    }
                }
            }
        }
        next_frontier.clear();
        for &eidx in &round_edges {
            if let Some(edge) = edges.get(eidx) {
                for &id in edge {
                    if set.insert(id) {
                        next_frontier.push(id);
                    }
                }
            }
        }
        if next_frontier.is_empty() || tiers == u16::MAX {
            break;
        }
        tiers += 1;
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
    (u32::try_from(set.len()).unwrap_or(u32::MAX), tiers)
}
