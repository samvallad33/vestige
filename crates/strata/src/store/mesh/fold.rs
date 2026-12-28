//! Deterministic linearization, merge fold, FSRS review replay, and conflict detection.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::ALGO_V4;
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;

use crate::store::canonical::canonical_hash;
use crate::store::card::CardEvent;
use crate::store::op::{ClaimRef, StoreOp, is_mesh_receipt};
use crate::store::store::{INGEST_RATING, handle_of, hash32};

use super::peer::{borsh_bytes, owned_included};
use super::types::{
    ChainIn, EffectIn, MeshProjection, OpenConflict, ProjectionBytes, Reinforcement,
    canonical_handle,
};

struct Ready {
    frame: [u8; 32],
    writer: String,
    seq: u64,
    index: usize,
}

impl PartialEq for Ready {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ready {}
impl PartialOrd for Ready {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ready {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .frame
            .cmp(&self.frame)
            .then(other.writer.cmp(&self.writer))
            .then(other.seq.cmp(&self.seq))
            .then(other.index.cmp(&self.index))
    }
}

pub(super) fn fold_chains(chains: &[ChainIn]) -> MeshProjection {
    let mut effects = Vec::new();
    let mut frontier = BTreeMap::new();
    for chain in chains {
        let included = owned_included(chain);
        if let Some(last) = included.last() {
            frontier.insert(chain.writer.clone(), last.data_seq);
        } else if chain.admitted_to == u64::MAX {
            frontier.insert(chain.writer.clone(), 0);
        }
        effects.extend(included);
    }
    let (order, forward) = linearize(&effects);
    let mut nodes: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut live: HashMap<String, bool> = HashMap::new();
    let mut by_content: HashMap<(String, [u8; 32]), (String, [u8; 32])> = HashMap::new();
    let mut cards: HashMap<(String, u64), String> = HashMap::new();
    let mut reinforcements = Vec::new();
    let mut edges = Vec::new();
    let mut intentions = BTreeMap::new();
    let mut anchors = BTreeMap::new();
    let mut claims = Vec::new();
    let mut edge_items = Vec::new();
    let mut fsrs = State::default();
    let mut reviewed_at: HashMap<u64, i64> = HashMap::new();
    let mut review_counts: HashMap<u64, u32> = HashMap::new();
    let mut ordinal = 0u64;

    for &index in &order {
        let Some(effect) = effects.get(index) else {
            continue;
        };
        if is_mesh_receipt(&effect.op) {
            continue;
        }
        ordinal += 1;
        match &effect.op {
            StoreOp::UpsertNode { record } => {
                let qualified = canonical_handle(&effect.writer, &record.id);
                let chash = canonical_hash(&record.content);
                if nodes.contains_key(&qualified) {
                    nodes.insert(qualified.clone(), chash);
                    live.insert(qualified, record.is_live());
                } else if let Some((kept, earlier)) = by_content
                    .get(&(record.scope.clone(), chash))
                    .filter(|(kept, _)| live.get(kept).copied().unwrap_or(false))
                    .cloned()
                {
                    reinforcements.push(Reinforcement {
                        kept: kept.clone(),
                        later_writer: effect.writer.clone(),
                        later_seq: effect.data_seq,
                        earlier_frame: earlier,
                        later_frame: effect.frame_hash,
                    });
                    cards.insert((effect.writer.clone(), handle_of(&record.id)), kept.clone());
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle_of(&kept),
                        INGEST_RATING,
                        ordinal,
                        record.kernel_id,
                    );
                } else {
                    nodes.insert(qualified.clone(), chash);
                    live.insert(qualified.clone(), record.is_live());
                    by_content.insert(
                        (record.scope.clone(), chash),
                        (qualified.clone(), effect.frame_hash),
                    );
                    cards.insert(
                        (effect.writer.clone(), handle_of(&record.id)),
                        qualified.clone(),
                    );
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle_of(&qualified),
                        INGEST_RATING,
                        ordinal,
                        record.kernel_id,
                    );
                }
            }
            StoreOp::ReviewNode {
                card_id,
                rating,
                reviewed_at_ms,
            } => {
                if let Some(kept) = cards.get(&(effect.writer.clone(), *card_id)) {
                    let handle = handle_of(kept);
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle,
                        *rating,
                        ordinal,
                        ALGO_V4,
                    );
                    if let Some(ms) = reviewed_at_ms {
                        reviewed_at.insert(handle, *ms);
                    }
                }
            }
            StoreOp::SaveEdge { edge } => {
                let source = qualify(&effect.writer, &edge.source_id, &cards);
                let target = qualify(&effect.writer, &edge.target_id, &cards);
                edges.push((source, target, edge.link_type.clone()));
                edge_items.push((
                    index,
                    edge.link_type.clone(),
                    edge.source_id.clone(),
                    edge.target_id.clone(),
                ));
            }
            StoreOp::SaveEdges { edges: batch } => {
                for edge in batch {
                    let source = qualify(&effect.writer, &edge.source_id, &cards);
                    let target = qualify(&effect.writer, &edge.target_id, &cards);
                    edges.push((source, target, edge.link_type.clone()));
                    edge_items.push((
                        index,
                        edge.link_type.clone(),
                        edge.source_id.clone(),
                        edge.target_id.clone(),
                    ));
                }
            }
            StoreOp::AssertClaim {
                subject_id,
                field_id,
                value,
                valid_from_ms,
                valid_until_ms,
            } => claims.push(ClaimAt {
                index,
                writer: effect.writer.clone(),
                seq: effect.data_seq,
                frame: effect.frame_hash,
                subject: subject_id.clone(),
                field: field_id.clone(),
                value: value.clone(),
                from: *valid_from_ms,
                until: *valid_until_ms,
            }),
            StoreOp::UpsertIntentions { records } => {
                for record in records {
                    intentions.insert(
                        canonical_handle(&effect.writer, &record.id),
                        hash32(&borsh_bytes(record)),
                    );
                }
            }
            StoreOp::RecordAnchors { anchors: rows }
            | StoreOp::ReplaceAnchors { anchors: rows, .. } => {
                for anchor in rows {
                    anchors.insert(
                        canonical_handle(&effect.writer, &anchor.id),
                        hash32(&borsh_bytes(anchor)),
                    );
                }
            }
            StoreOp::SupersedeNode { id, .. } => {
                live.insert(canonical_handle(&effect.writer, id), false);
            }
            StoreOp::PurgeTombstone { memory_id } => {
                let qualified = canonical_handle(&effect.writer, memory_id);
                nodes.remove(&qualified);
                live.insert(qualified, false);
            }
            _ => {}
        }
    }

    let conflicts = open_conflicts(&claims, &edge_items, &forward);
    reinforcements.sort_by(|a, b| {
        a.kept
            .cmp(&b.kept)
            .then(a.later_frame.cmp(&b.later_frame))
            .then(a.earlier_frame.cmp(&b.earlier_frame))
    });
    let mut reviewed_vec: Vec<(u64, i64)> = reviewed_at.into_iter().collect();
    reviewed_vec.sort_unstable_by_key(|&(k, _)| k);
    let projection = ProjectionBytes {
        nodes: nodes
            .iter()
            .filter(|(id, _)| live.get(*id).copied().unwrap_or(true))
            .map(|(id, hash)| (id.as_str(), *hash))
            .collect(),
        edges: &edges,
        fsrs_root: strata::kernel::checkpoint::state_root(&fsrs),
        reviewed_at: reviewed_vec,
        intentions: intentions.into_iter().collect(),
        anchors: anchors.into_iter().collect(),
        conflicts: conflicts
            .iter()
            .map(|c| (c.left.frame_hash, c.right.frame_hash))
            .collect(),
        reinforcements: reinforcements
            .iter()
            .map(|item| (item.kept.clone(), item.earlier_frame, item.later_frame))
            .collect(),
    };
    let digest = hash32(&borsh_bytes(&projection));
    MeshProjection {
        digest,
        frontier,
        nodes,
        reinforcements,
        conflicts,
        review_counts,
    }
}

struct ClaimAt {
    index: usize,
    writer: String,
    seq: u64,
    frame: [u8; 32],
    subject: String,
    field: String,
    value: Vec<u8>,
    from: i64,
    until: i64,
}

fn qualify(writer: &str, id: &str, cards: &HashMap<(String, u64), String>) -> String {
    if let Some(kept) = cards.get(&(writer.to_string(), handle_of(id))) {
        return kept.clone();
    }
    if id.contains('/') {
        id.to_string()
    } else {
        canonical_handle(writer, id)
    }
}

fn fold_mesh_review(
    state: &mut State,
    counts: &mut HashMap<u64, u32>,
    card: u64,
    rating: u8,
    ordinal: u64,
    algo_version: u32,
) {
    let event = CardEvent::Review(ReviewEvent {
        card_id: card,
        rating,
        event_seq: ordinal,
    });
    let ver = if strata::kernel::fsrs::is_known_algo_version(algo_version) {
        algo_version
    } else {
        ALGO_V4
    };
    if let Ok(kernel) = Kernel::<CardEvent>::for_version(ver) {
        kernel.apply(state, &event);
        *counts.entry(card).or_default() += 1;
    }
}

fn open_conflicts(
    claims: &[ClaimAt],
    edges: &[(usize, String, String, String)],
    forward: &[Vec<usize>],
) -> Vec<OpenConflict> {
    let mut out = Vec::new();
    let mut by_key: HashMap<(&str, &str), Vec<&ClaimAt>> = HashMap::new();
    for c in claims {
        by_key
            .entry((c.subject.as_str(), c.field.as_str()))
            .or_default()
            .push(c);
    }
    let closing_by_idx: Vec<&(usize, String, String, String)> = edges
        .iter()
        .filter(|(_, kind, _, _)| kind == "corrects" || kind == "supersedes")
        .collect();

    for ((subject, _), group) in by_key {
        if group.len() < 2 {
            continue;
        }
        let subject_edges: Vec<usize> = closing_by_idx
            .iter()
            .filter(|(_, _, source, target)| mentions(subject, source) || mentions(subject, target))
            .map(|(index, _, _, _)| *index)
            .collect();
        for (i, &left) in group.iter().enumerate() {
            for &right in group.iter().skip(i + 1) {
                if left.value == right.value
                    || !(left.from <= right.until && right.from <= left.until)
                    || reaches(left.index, right.index, forward)
                    || reaches(right.index, left.index, forward)
                    || subject_edges.iter().any(|&idx| {
                        reaches(left.index, idx, forward) && reaches(right.index, idx, forward)
                    })
                {
                    continue;
                }
                let (first, second) = if left.frame <= right.frame {
                    (left, right)
                } else {
                    (right, left)
                };
                out.push(OpenConflict {
                    subject_id: left.subject.clone(),
                    field_id: left.field.clone(),
                    left: ClaimRef {
                        writer_did: first.writer.clone(),
                        seq: first.seq,
                        frame_hash: first.frame,
                    },
                    right: ClaimRef {
                        writer_did: second.writer.clone(),
                        seq: second.seq,
                        frame_hash: second.frame,
                    },
                });
            }
        }
    }
    out.sort_by(|a, b| {
        a.left
            .frame_hash
            .cmp(&b.left.frame_hash)
            .then(a.right.frame_hash.cmp(&b.right.frame_hash))
    });
    out
}

fn mentions(subject: &str, endpoint: &str) -> bool {
    endpoint == subject
        || endpoint
            .strip_suffix(subject)
            .is_some_and(|prefix| prefix.ends_with('/'))
}

fn reaches(from: usize, to: usize, forward: &[Vec<usize>]) -> bool {
    let mut seen = vec![false; forward.len()];
    let mut stack = vec![from];
    while let Some(node) = stack.pop() {
        if node == to {
            return true;
        }
        if seen.get(node).copied().unwrap_or(true) {
            continue;
        }
        if let Some(slot) = seen.get_mut(node) {
            *slot = true;
        }
        if let Some(next) = forward.get(node) {
            stack.extend(next);
        }
    }
    false
}

fn linearize(effects: &[EffectIn]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut forward = vec![Vec::new(); effects.len()];
    let mut indegree = vec![0usize; effects.len()];
    let mut last_of: HashMap<&str, usize> = HashMap::new();
    let mut by_writer: HashMap<&str, Vec<(u64, usize)>> = HashMap::new();
    for (index, effect) in effects.iter().enumerate() {
        let writer = effect.writer.as_str();
        if let Some(prev) = last_of.insert(writer, index) {
            if let Some(adj) = forward.get_mut(prev) {
                adj.push(index);
            }
            if let Some(deg) = indegree.get_mut(index) {
                *deg += 1;
            }
        }
        by_writer
            .entry(writer)
            .or_default()
            .push((effect.data_seq, index));
    }
    for (index, effect) in effects.iter().enumerate() {
        if let StoreOp::MergeChain {
            writer_did,
            from_seq,
            to_seq,
            ..
        } = &effect.op
            && let Some(list) = by_writer.get(writer_did.as_str())
        {
            for &(data_seq, other) in list {
                if data_seq >= *from_seq && data_seq <= *to_seq && other != index {
                    if let Some(adj) = forward.get_mut(other) {
                        adj.push(index);
                    }
                    if let Some(deg) = indegree.get_mut(index) {
                        *deg += 1;
                    }
                }
            }
        }
    }
    let mut heap = BinaryHeap::new();
    for (index, effect) in effects.iter().enumerate() {
        if indegree.get(index).copied() == Some(0) {
            heap.push(Ready {
                frame: effect.frame_hash,
                writer: effect.writer.clone(),
                seq: effect.data_seq,
                index,
            });
        }
    }
    let mut order = Vec::with_capacity(effects.len());
    while let Some(ready) = heap.pop() {
        order.push(ready.index);
        for &next in forward
            .get(ready.index)
            .map_or([].as_slice(), Vec::as_slice)
        {
            if let Some(deg) = indegree.get_mut(next) {
                *deg = deg.saturating_sub(1);
                if *deg == 0
                    && let Some(effect) = effects.get(next)
                {
                    heap.push(Ready {
                        frame: effect.frame_hash,
                        writer: effect.writer.clone(),
                        seq: effect.data_seq,
                        index: next,
                    });
                }
            }
        }
    }
    if order.len() != effects.len() {
        let mut seen = vec![false; effects.len()];
        for &idx in &order {
            if let Some(slot) = seen.get_mut(idx) {
                *slot = true;
            }
        }
        order
            .extend((0..effects.len()).filter(|&index| !seen.get(index).copied().unwrap_or(false)));
    }
    (order, forward)
}
