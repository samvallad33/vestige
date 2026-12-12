//! Unified Incremental Strata GhostCurrent Circuit Index.
//!
//! Single retrieval spine powering `recall(mode="lookup")`, `recall(mode="reason")`,
//! and Reflex's live `memory_packet` hook — eliminating the 3-way split-brain and
//! per-query `O(N)` full-store rebuilds.
//!
//! Pure deterministic math, zero vectors, zero LLMs:
//! - Incremental `ZSet` view deltas (`strata::causal_math::wave16_algebra::ZSet`)
//! - Hardware-accelerated integer posting scoring & sorted intersection (`strata_simd`)
//! - Absorbing Kirchhoff GhostCurrent conductance solver with GhostLink hub damping
//! - AC Temporal Phase & Belnap Polarity interference (`#853`, `strata_episodic`)
//! - Self-Plasticizing Hebbian Retroactive Edge Plasticity (`#854`) from signed receipts
//! - Open-Circuit Back-EMF epistemic abstention & missing-premise proof (`#855`, `strata_causal_math`)
//! - Rissanen MDL marginal bit-gain packet sizing (`mdl_setup_turn_bits`)

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use chrono::{DateTime, Utc};
use rapidhash::HashMapExt;
use rapidhash::fast::RapidHashMap as HashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strata::causal_math::wave15_ceiling::prove_premise_coverage;
use strata::causal_math::wave16_algebra::{ZSet, mdl_setup_turn_bits};
use strata::episodic::wave8_physics::{PacketAdmission, destructive_interference_admit};
use strata::simd::{active_simd_isa, dot_i32_postings, intersect_sorted_u32};
use vestige_core::{KnowledgeNode, Storage};

const Q16_ONE: i64 = 65_536;
const Q16_ONE_U32: u32 = 65_536;

#[allow(
    clippy::cast_possible_truncation,
    reason = "clamped finite f64 in non-negative i32 range rounds safely to i64"
)]
fn round_clamped_i64(val: f64, lo: f64, hi: f64) -> i64 {
    if !val.is_finite() {
        return lo as i64;
    }
    val.clamp(lo, hi).round() as i64
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "how"
            | "why"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "been"
            | "will"
            | "would"
            | "could"
            | "should"
            | "can"
            | "did"
            | "does"
            | "not"
            | "but"
            | "into"
            | "about"
            | "over"
            | "under"
            | "after"
            | "before"
            | "between"
            | "our"
            | "your"
            | "their"
            | "its"
            | "all"
            | "any"
            | "some"
            | "each"
            | "more"
            | "most"
            | "other"
            | "than"
            | "then"
            | "also"
            | "just"
            | "only"
            | "very"
            | "now"
            | "here"
    )
}

/// Proof receipt attached to every hit returned by the unified circuit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitProof {
    pub current_q16: i64,
    pub voltage_q16: i64,
    pub hebbian_boost_q16: i64,
    pub mdl_gain_bits: i64,
    pub polarity_phase: String,
    pub path_witness: Vec<String>,
    pub labile_drifted: bool,
}

/// One ranked node returned by the GhostCurrent circuit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitHit {
    pub id: String,
    pub score: f32,
    pub proof: CircuitProof,
}

/// Explicit Belnap opposing-polarity conflict surfaced by AC interference (`#853`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitConflict {
    pub source_id: String,
    pub target_id: String,
    pub kind: String,
}

/// Epistemic boundary diagnostic emitted by Open-Circuit Back-EMF (`#855`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpistemicDiagnostic {
    pub status: String,
    pub back_emf_q16: i64,
    pub covered_premises: Vec<String>,
    pub missing_premises: Vec<String>,
    pub simd_isa: String,
}

/// Full result of querying the unified Strata GhostCurrent circuit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitResponse {
    pub hits: Vec<CircuitHit>,
    pub conflicts: Vec<CircuitConflict>,
    pub epistemic: EpistemicDiagnostic,
    pub total_indexed_nodes: usize,
    pub zset_delta_count: usize,
    pub engine: String,
}

#[derive(Clone)]
struct IndexedNode {
    id: String,
    idx: u32,
    node: KnowledgeNode,
    tokens: HashMap<String, i32>,
    retired: bool,
    labile: bool,
    hebbian_delta_q: i64,
}

#[derive(Clone)]
struct CircuitEdge {
    to: u32,
    kind: String,
    conductance_q16: i64,
    opposing_polarity: bool,
}

#[derive(Default)]
struct StoreCircuitCache {
    fast_fp: (usize, u64, u64, u64, u64),
    fingerprint: (usize, usize, usize, usize, u64),
    head_seq: Option<u64>,
    last_labile_hash: u64,
    last_delta_seq: u64,
    delta_seq: u64,
    nodes: Vec<IndexedNode>,
    id_to_idx: HashMap<String, u32>,
    postings: HashMap<String, Vec<u32>>,
    adj: Vec<Vec<CircuitEdge>>,
    scope_ids: HashMap<String, HashSet<String>>,
    receipts: Vec<Value>,
    scores: HashMap<String, i128>,
    links_by_id: std::collections::HashMap<String, Vec<vestige_core::retrieval::TurnLink>>,
    zset: ZSet<String>,
    generation: u64,
}

fn cache_registry() -> &'static Mutex<HashMap<PathBuf, StoreCircuitCache>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, StoreCircuitCache>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Fast O(1) structural fingerprint of `storage` without cloning any nodes/edges/receipts.
pub(crate) fn fast_store_stamp(storage: &Storage) -> (usize, u64, u64) {
    if let Some((node_count, seq, edge_count)) = crate::strata_memory::read_store(storage, |s| {
        (
            s.total_node_count(),
            s.log().head().last_acked_seq,
            s.edge_count() as u64,
        )
    }) {
        return (node_count, seq, edge_count);
    }
    let path = storage.db_path();
    let (mut files, mut bytes) = (0u64, 0u64);
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.is_file() {
            files = 1;
            bytes = meta.len();
        } else if let Ok(rd) = std::fs::read_dir(path) {
            for entry in rd.flatten() {
                if let Ok(m) = entry.metadata()
                    && m.is_file()
                {
                    files = files.saturating_add(1);
                    bytes = bytes.saturating_add(m.len());
                }
            }
        }
    }
    (0, files, bytes)
}

/// Notify the incremental `ZSet` cache that a node or edge changed so the next
/// query folds the delta immediately without waiting for count drift.
pub fn mark_zset_delta(storage: &Storage, key: &str, weight: i64) {
    let dir = storage.data_dir().to_path_buf();
    if let Ok(mut reg) = cache_registry().lock() {
        let entry = reg.entry(dir).or_default();
        entry.zset.apply_delta(key.to_string(), weight);
        // Bump generation salt to trigger exact sync on next read.
        entry.delta_seq = entry.delta_seq.wrapping_add(1);
        entry.generation = entry.generation.wrapping_add(1);
        entry.fingerprint.4 = entry.fingerprint.4.wrapping_add(1);
        entry.fast_fp.4 = entry.generation;
    }
}

/// Deterministic tokenizer shared across ingest, slots, and circuit postings.
pub fn tokenize_query_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':') {
        let tok = raw
            .trim_matches(|c: char| c == '-' || c == ':')
            .to_ascii_lowercase();
        if tok.len() < 2 || is_stopword(&tok) {
            continue;
        }
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

fn tokenize_counts(node: &KnowledgeNode) -> HashMap<String, i32> {
    let mut counts: HashMap<String, i32> = HashMap::new();
    for segment in
        std::iter::once(node.content.as_str()).chain(node.tags.iter().map(String::as_str))
    {
        for raw in segment.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':')
        {
            let tok = raw
                .trim_matches(|c: char| c == '-' || c == ':')
                .to_ascii_lowercase();
            if tok.len() < 2 || is_stopword(&tok) {
                continue;
            }
            // Also index typed tag leaf (e.g. `file:src/auth.rs` -> `src/auth.rs`, `auth.rs`)
            if let Some((_, leaf)) = tok.split_once(':')
                && leaf.len() >= 2
            {
                let leaf_entry = counts.entry(leaf.to_string()).or_insert(0);
                *leaf_entry = leaf_entry.saturating_add(2);
            }
            let entry = counts.entry(tok).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
    counts
}

fn edge_base_conductance(kind: &str) -> (i64, bool) {
    match kind {
        "supersedes" => (Q16_ONE * 3 / 2, false),
        "closes" | "closed_by" => (Q16_ONE * 5 / 4, false),
        "derived_from" | "evidence_of" => (Q16_ONE, false),
        "synaptic_capture" => (Q16_ONE * 7 / 8, false),
        "backfill" => (Q16_ONE * 6 / 5, false),
        "corrects" | "contradicts" => (Q16_ONE * 3 / 4, true),
        "slot" | "tag" | "calls" | "touched" => (Q16_ONE * 3 / 5, false),
        _ => (Q16_ONE / 2, false),
    }
}

fn scope_ids_fast(storage: &Storage, scope: &str) -> HashSet<String> {
    crate::strata_memory::read_store(storage, |store| {
        store
            .node_map()
            .values()
            .filter(|rec| rec.is_live() && rec.superseded_by.is_none() && rec.scope == scope)
            .map(|rec| rec.id.clone())
            .collect()
    })
    .unwrap_or_else(|| {
        storage
            .get_all_nodes_in_scope(scope, i32::MAX, 0)
            .unwrap_or_default()
            .into_iter()
            .map(|n| n.id)
            .collect()
    })
}

fn sync_cache<'a>(
    cache: &'a mut StoreCircuitCache,
    storage: &Storage,
    labile_ids: &HashSet<String>,
    scope: Option<&str>,
) -> &'a StoreCircuitCache {
    let mut labile_hash: u64 = labile_ids.len() as u64;
    for id in labile_ids {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in id.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        labile_hash ^= h.rotate_left((h & 63) as u32);
    }
    let live_head = crate::strata_memory::head_seq(storage);
    let (fast_nodes, fast_files, fast_bytes) = fast_store_stamp(storage);
    let fast_fp = (
        fast_nodes,
        fast_files,
        fast_bytes,
        labile_hash ^ (cache.zset.weights.len() as u64),
        cache.generation,
    );
    if ((live_head.is_some()
        && cache.head_seq == live_head
        && cache.last_labile_hash == labile_hash
        && cache.last_delta_seq == cache.delta_seq)
        || (fast_nodes > 0 && cache.fast_fp == fast_fp))
        && !cache.nodes.is_empty()
    {
        if let Some(sc) = scope
            && !cache.scope_ids.contains_key(sc)
        {
            cache
                .scope_ids
                .insert(sc.to_string(), scope_ids_fast(storage, sc));
        }
        return cache;
    }

    let all_nodes = storage.get_all_nodes(i32::MAX, 0).unwrap_or_default();
    let all_edges = storage.get_all_connections().unwrap_or_default();
    let receipts = storage.salience_receipts().unwrap_or_default();
    let retired = storage.superseded_node_ids().unwrap_or_default();

    let fp = (
        all_nodes.len(),
        all_edges.len(),
        receipts.len(),
        retired.len(),
        labile_hash ^ cache.delta_seq,
    );
    if cache.fingerprint == fp && !cache.nodes.is_empty() {
        cache.head_seq = live_head;
        cache.last_labile_hash = labile_hash;
        cache.last_delta_seq = cache.delta_seq;
        cache.fast_fp = fast_fp;
        if let Some(sc) = scope
            && !cache.scope_ids.contains_key(sc)
        {
            cache
                .scope_ids
                .insert(sc.to_string(), scope_ids_fast(storage, sc));
        }
        return cache;
    }
    cache.fast_fp = fast_fp;

    // Recompute incremental ZSet view state and build sorted postings + conductance graph.
    cache.nodes.clear();
    cache.id_to_idx.clear();
    cache.postings.clear();
    cache.scope_ids.clear();
    cache.links_by_id.clear();
    cache.zset.weights.clear();
    cache.scores = crate::tools::memory_packet::scores_from_receipts(&receipts);

    // Hebbian retroactive edge/node plasticity (#854) from signed salience receipts.
    let mut hebbian_node_q: HashMap<String, i64> = HashMap::new();
    let mut hebbian_pair_q: HashMap<String, HashMap<String, i64>> = HashMap::new();
    let undone: HashSet<String> = receipts
        .iter()
        .filter_map(|r| {
            r.get("undo_of")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .collect();
    for r in &receipts {
        if r.get("undo_of").is_some_and(|v| !v.is_null()) {
            continue;
        }
        if r.get("receipt_id")
            .and_then(Value::as_str)
            .is_some_and(|id| undone.contains(id))
        {
            continue;
        }
        let mem = r.get("memory_id").and_then(Value::as_str).unwrap_or("");
        let trig = r.get("trigger_id").and_then(Value::as_str).unwrap_or("");
        let delta = match (
            r.get("new_stability_q").and_then(Value::as_i64),
            r.get("old_stability_q").and_then(Value::as_i64),
        ) {
            (Some(n), Some(o)) => n - o,
            _ => 0,
        };
        if !mem.is_empty() {
            *hebbian_node_q.entry(mem.to_string()).or_default() += delta;
            if !trig.is_empty() && trig != mem {
                *hebbian_pair_q
                    .entry(trig.to_string())
                    .or_default()
                    .entry(mem.to_string())
                    .or_default() += delta;
            }
        }
    }

    let mut sorted_nodes = all_nodes;
    sorted_nodes.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut tag_groups: HashMap<String, Vec<u32>> = HashMap::new();
    for (i, node) in sorted_nodes.into_iter().enumerate() {
        let Ok(idx) = u32::try_from(i) else {
            break;
        };
        let tokens = tokenize_counts(&node);
        for tok in tokens.keys() {
            cache.postings.entry(tok.clone()).or_default().push(idx);
        }
        for tag in &node.tags {
            if tag.contains(':') {
                tag_groups.entry(tag.clone()).or_default().push(idx);
            }
        }
        let is_retired = retired.contains(&node.id);
        let is_labile = labile_ids.contains(&node.id);
        let heb = hebbian_node_q.get(&node.id).copied().unwrap_or(0);
        cache.zset.apply_delta(node.id.clone(), 1);
        cache.id_to_idx.insert(node.id.clone(), idx);
        cache.nodes.push(IndexedNode {
            id: node.id.clone(),
            idx,
            node,
            tokens,
            retired: is_retired,
            labile: is_labile,
            hebbian_delta_q: heb,
        });
    }

    let n = cache.nodes.len();
    cache.adj = vec![Vec::new(); n];

    // Build raw adjacency first so we can apply GhostLink hub-degree damping 1/sqrt(deg(u)*deg(v)).
    let mut raw_edges: Vec<(u32, u32, String, i64, bool)> = Vec::new();
    for e in &all_edges {
        if !e.source_id.is_empty() && !e.target_id.is_empty() && e.source_id != e.target_id {
            cache
                .links_by_id
                .entry(e.source_id.clone())
                .or_default()
                .push(vestige_core::retrieval::TurnLink {
                    kind: e.link_type.clone(),
                    to: e.target_id.clone(),
                    degree: 2,
                });
            cache
                .links_by_id
                .entry(e.target_id.clone())
                .or_default()
                .push(vestige_core::retrieval::TurnLink {
                    kind: e.link_type.clone(),
                    to: e.source_id.clone(),
                    degree: 2,
                });
        }
        let (Some(&u), Some(&v)) = (
            cache.id_to_idx.get(&e.source_id),
            cache.id_to_idx.get(&e.target_id),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let (base_g, opposing) = edge_base_conductance(&e.link_type);
        let strength_q = round_clamped_i64(
            e.strength.clamp(0.1, 2.0) * f64::from(Q16_ONE_U32),
            0.0,
            f64::from(i32::MAX),
        );
        let heb_pair = hebbian_pair_q
            .get(e.source_id.as_str())
            .and_then(|m| m.get(e.target_id.as_str()))
            .or_else(|| {
                hebbian_pair_q
                    .get(e.target_id.as_str())
                    .and_then(|m| m.get(e.source_id.as_str()))
            })
            .copied()
            .unwrap_or(0);
        // Positive Hebbian reinforcement widens wire conductance; negative pinches it.
        let heb_mult = (Q16_ONE + (heb_pair.clamp(-Q16_ONE / 2, Q16_ONE) / 2)).max(Q16_ONE / 4);
        let g = (base_g * strength_q / Q16_ONE) * heb_mult / Q16_ONE;
        raw_edges.push((u, v, e.link_type.clone(), g.max(1024), opposing));
    }
    for (trig, mems) in &hebbian_pair_q {
        let Some(&u) = cache.id_to_idx.get(trig.as_str()) else {
            continue;
        };
        for (mem, delta) in mems {
            if let Some(&v) = cache.id_to_idx.get(mem.as_str())
                && u != v
            {
                let boost = (Q16_ONE + (*delta).clamp(-Q16_ONE / 2, Q16_ONE)).max(Q16_ONE / 4);
                raw_edges.push((u, v, "backfill".to_string(), boost, false));
            }
        }
    }
    for (tag, members) in tag_groups {
        if members.len() < 2 || members.len() > 32 {
            continue;
        }
        let kind = if tag.starts_with("slot:") {
            "slot"
        } else {
            "tag"
        };
        let (base_g, _) = edge_base_conductance(kind);
        let Some(&hub) = members.first() else {
            continue;
        };
        for &m in members.iter().skip(1) {
            raw_edges.push((hub, m, kind.to_string(), base_g, false));
        }
    }

    let mut degree = vec![1usize; n];
    for &(u, v, _, _, _) in &raw_edges {
        if let Some(d) = degree.get_mut(u as usize) {
            *d += 1;
        }
        if let Some(d) = degree.get_mut(v as usize) {
            *d += 1;
        }
    }
    for (u, v, kind, g, opposing) in raw_edges {
        let du = degree.get(u as usize).copied().unwrap_or(1);
        let dv = degree.get(v as usize).copied().unwrap_or(1);
        let deg_prod = f64::from(u32::try_from(du.saturating_mul(dv)).unwrap_or(u32::MAX))
            .sqrt()
            .max(1.0);
        let damped_g = round_clamped_i64(
            f64::from(i32::try_from(g).unwrap_or(i32::MAX)) / deg_prod,
            512.0,
            f64::from(i32::MAX),
        );
        if let Some(adj_u) = cache.adj.get_mut(u as usize) {
            adj_u.push(CircuitEdge {
                to: v,
                kind: kind.clone(),
                conductance_q16: damped_g,
                opposing_polarity: opposing,
            });
        }
        if let Some(adj_v) = cache.adj.get_mut(v as usize) {
            adj_v.push(CircuitEdge {
                to: u,
                kind,
                conductance_q16: damped_g,
                opposing_polarity: opposing,
            });
        }
    }

    cache.fingerprint = fp;
    cache.head_seq = live_head;
    cache.last_labile_hash = labile_hash;
    cache.last_delta_seq = cache.delta_seq;
    cache.receipts = receipts;
    if let Some(sc) = scope {
        cache
            .scope_ids
            .insert(sc.to_string(), scope_ids_fast(storage, sc));
    }
    cache
}

/// Prewarm the cached GhostCurrent circuit and store snapshot on daemon startup.
pub fn prewarm(storage: &Storage, scope: &str) {
    let dir = storage.data_dir().to_path_buf();
    let empty_labile = HashSet::new();
    let mut reg = cache_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cache = reg.entry(dir).or_default();
    let _ = sync_cache(cache, storage, &empty_labile, Some(scope));
}

/// Query options for the unified GhostCurrent circuit.
pub struct CircuitQuery<'a> {
    pub query: &'a str,
    pub scope: Option<&'a str>,
    pub include_superseded: bool,
    pub valid_at: Option<DateTime<Utc>>,
    pub top_k: usize,
    pub labile_ids: &'a HashSet<String>,
}

/// Execute the ONE unified Strata GhostCurrent + GhostLink + Stara retrieval circuit.
pub fn query_circuit(storage: &Storage, req: &CircuitQuery<'_>) -> CircuitResponse {
    let terms = tokenize_query_terms(req.query);
    let simd = active_simd_isa().to_string();
    if req.query.trim().is_empty() {
        return CircuitResponse {
            hits: Vec::new(),
            conflicts: Vec::new(),
            epistemic: EpistemicDiagnostic {
                status: "empty_query".to_string(),
                back_emf_q16: Q16_ONE,
                covered_premises: Vec::new(),
                missing_premises: Vec::new(),
                simd_isa: simd,
            },
            total_indexed_nodes: 0,
            zset_delta_count: 0,
            engine: "vestige-ghostcurrent-circuit-v1".to_string(),
        };
    }

    let dir = storage.data_dir().to_path_buf();
    let mut reg = cache_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cache = reg.entry(dir).or_default();
    let cache = sync_cache(cache, storage, req.labile_ids, req.scope);
    let n = cache.nodes.len();
    if n == 0 {
        return CircuitResponse {
            hits: Vec::new(),
            conflicts: Vec::new(),
            epistemic: EpistemicDiagnostic {
                status: "abstain_empty_store".to_string(),
                back_emf_q16: Q16_ONE,
                covered_premises: Vec::new(),
                missing_premises: terms,
                simd_isa: simd,
            },
            total_indexed_nodes: 0,
            zset_delta_count: cache.zset.weights.len(),
            engine: "vestige-ghostcurrent-circuit-v1".to_string(),
        };
    }

    // Step 1: Scope & temporal admissibility mask (O(1) cached scope membership lookup).
    let now = req.valid_at.unwrap_or_else(Utc::now);
    let scope_set = req.scope.and_then(|sc| cache.scope_ids.get(sc));
    let mut allowed = vec![false; n];
    for node in &cache.nodes {
        let in_scope = match scope_set {
            Some(set) => set.contains(&node.id),
            None => true,
        };
        if !in_scope {
            continue;
        }
        if !req.include_superseded && node.retired {
            continue;
        }
        if let Some(check_ts) = req.valid_at
            && (node.node.valid_from.is_some_and(|t| t > check_ts)
                || node.node.valid_until.is_some_and(|t| t <= check_ts))
        {
            continue;
        }
        if let Some(slot) = allowed.get_mut(node.idx as usize) {
            *slot = true;
        }
    }

    // Step 2: Hardware-accelerated SIMD posting scoring (`strata::simd::dot_i32_postings`
    // + `intersect_sorted_u32`) to inject current sources J_src into matching nodes.
    let mut idf_weights: Vec<i32> = Vec::with_capacity(terms.len());
    let mut term_postings: Vec<&[u32]> = Vec::with_capacity(terms.len());
    let mut matched_terms_global: BTreeSet<String> = BTreeSet::new();
    let mut in_candidate = vec![false; n];
    let mut candidates: Vec<u32> = Vec::new();

    let n_f64 = f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    for t in &terms {
        if let Some(list) = cache.postings.get(t) {
            let df = f64::from(u32::try_from(list.len().max(1)).unwrap_or(u32::MAX));
            let idf = (((n_f64 + 1.0) / df).ln() + 1.0) * 1024.0;
            idf_weights
                .push(i32::try_from(round_clamped_i64(idf, 256.0, 16_384.0)).unwrap_or(16_384));
            term_postings.push(list.as_slice());
            if list
                .iter()
                .any(|&idx| allowed.get(idx as usize).copied().unwrap_or(false))
            {
                matched_terms_global.insert(t.clone());
            }
            for &idx in list {
                let u = idx as usize;
                if let Some(slot) = in_candidate.get_mut(u)
                    && !*slot
                {
                    *slot = true;
                    candidates.push(idx);
                }
            }
        } else {
            idf_weights.push(1024);
            term_postings.push(&[]);
        }
    }

    // Fast SIMD sorted intersection bonus when 2+ rare query terms co-occur in the same node.
    let mut conjunctive_bonus = vec![0i64; n];
    if term_postings.len() >= 2 {
        let mut non_empty: Vec<&[u32]> = term_postings
            .iter()
            .copied()
            .filter(|p| !p.is_empty())
            .collect();
        non_empty.sort_by_key(|p| p.len());
        if let (Some(p0), Some(p1)) = (non_empty.first(), non_empty.get(1)) {
            let inter = intersect_sorted_u32(p0, p1);
            for idx in inter {
                if let Some(slot) = conjunctive_bonus.get_mut(idx as usize) {
                    *slot = Q16_ONE / 2;
                }
            }
        }
    }

    let mut source_current = vec![0i64; n];
    let mut tf_vec = vec![0i32; terms.len()];
    for &idx in &candidates {
        let Some(node) = cache.nodes.get(idx as usize) else {
            continue;
        };
        for (ti, t) in terms.iter().enumerate() {
            if let Some(slot) = tf_vec.get_mut(ti) {
                *slot = node.tokens.get(t).copied().unwrap_or(0).min(8);
            }
        }
        let dot = dot_i32_postings(&idf_weights, &tf_vec);
        let boost = conjunctive_bonus.get(idx as usize).copied().unwrap_or(0);
        if let Some(slot) = source_current.get_mut(idx as usize) {
            *slot = (dot * 8).saturating_add(boost);
        }
    }

    // Step 3: Blend with Stara (`vestige_core::retrieval::rank`) lexical/temporal anchors
    // over a bounded top candidate neighborhood (full set when small, top candidates +
    // 1-hop neighbors when store > 250 nodes) so latency stays sub-10ms on 10K+ stores.
    let stara_pool: Vec<KnowledgeNode> = if n <= 250 {
        cache
            .nodes
            .iter()
            .filter(|nd| allowed.get(nd.idx as usize).copied().unwrap_or(false))
            .map(|nd| nd.node.clone())
            .collect()
    } else {
        let mut ranked_cands: Vec<(usize, i64)> = candidates
            .iter()
            .filter(|&&idx| allowed.get(idx as usize).copied().unwrap_or(false))
            .map(|&idx| {
                (
                    idx as usize,
                    source_current.get(idx as usize).copied().unwrap_or(0),
                )
            })
            .collect();
        let cand_cmp =
            |a: &(usize, i64), b: &(usize, i64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if ranked_cands.len() > 96 {
            ranked_cands.select_nth_unstable_by(96, cand_cmp);
            if let Some(head) = ranked_cands.get_mut(..96) {
                head.sort_by(cand_cmp);
            }
            ranked_cands.truncate(96);
        } else {
            ranked_cands.sort_by(cand_cmp);
        }
        let mut pool_seen = vec![false; n];
        let mut pool_idx: Vec<usize> = Vec::with_capacity(160);
        for &(i, _) in &ranked_cands {
            if let Some(seen) = pool_seen.get_mut(i)
                && !*seen
            {
                *seen = true;
                pool_idx.push(i);
                if pool_idx.len() >= 160 {
                    break;
                }
            }
            if let Some(adj_i) = cache.adj.get(i) {
                for e in adj_i.iter().take(4) {
                    let nbr = e.to as usize;
                    if allowed.get(nbr).copied().unwrap_or(false)
                        && let Some(seen) = pool_seen.get_mut(nbr)
                        && !*seen
                    {
                        *seen = true;
                        pool_idx.push(nbr);
                        if pool_idx.len() >= 160 {
                            break;
                        }
                    }
                }
            }
            if pool_idx.len() >= 160 {
                break;
            }
        }
        pool_idx.sort_unstable();
        pool_idx
            .into_iter()
            .filter_map(|i| cache.nodes.get(i).map(|nd| nd.node.clone()))
            .collect()
    };
    if !stara_pool.is_empty() {
        let stara_hits = crate::tools::recall::rank_loaded_nodes_preloaded(
            &stara_pool,
            Some(&cache.links_by_id),
            &cache.receipts,
            None,
            req.query,
            req.top_k.saturating_mul(4).max(24),
        );
        for (rk, (id, sc)) in stara_hits.into_iter().enumerate() {
            if let Some(&idx) = cache.id_to_idx.get(&id) {
                let rank_i64 = i64::try_from(rk).unwrap_or(i64::MAX - 1);
                let rank_q = ((Q16_ONE * 2) / (1 + rank_i64)).max(4_096);
                let sc_q = round_clamped_i64(
                    f64::from(sc.clamp(0.0, 4.0)) * f64::from(Q16_ONE_U32) * 0.25,
                    0.0,
                    f64::from(i32::MAX),
                );
                if let Some(slot) = source_current.get_mut(idx as usize) {
                    *slot = slot.saturating_add(rank_q).saturating_add(sc_q);
                }
            }
        }
    }

    // Step 4: Absorbing Kirchhoff GhostCurrent Solver (`(L + diag(g_sink)) v = J_src`).
    // Retired/superseded/labile nodes have shunted sink admittance (`g_sink` low/zero) so
    // electrical current passes *through* historical ancestors into their live successors!
    let mut voltage = vec![0i64; n];
    let mut sink_admittance = vec![0i64; n];
    let mut parent_witness: Vec<Option<(u32, usize)>> = vec![None; n];

    for node in &cache.nodes {
        let i = node.idx as usize;
        let currently_valid = node.node.valid_from.is_none_or(|t| t <= now)
            && node.node.valid_until.is_none_or(|t| t > now);
        if !allowed.get(i).copied().unwrap_or(false) || node.retired || !currently_valid {
            // Historical relay node: zero sink absorption (passes current forward to live leaf!).
            if let Some(slot) = sink_admittance.get_mut(i) {
                *slot = 0;
            }
        } else if node.labile {
            // Anchor Watch marked this memory drifted/labile: heavy shunt until re-verified!
            if let Some(slot) = sink_admittance.get_mut(i) {
                *slot = Q16_ONE / 8;
            }
        } else {
            let stab_q = round_clamped_i64(
                node.node.retention_strength.clamp(0.25, 1.0) * f64::from(Q16_ONE_U32),
                0.0,
                f64::from(i32::MAX),
            );
            let heb_q = (node.hebbian_delta_q.clamp(-Q16_ONE / 4, Q16_ONE / 2)) / 2;
            if let Some(slot) = sink_admittance.get_mut(i) {
                *slot = (stab_q + heb_q).max(Q16_ONE / 4);
            }
        }
    }

    // 10 Gauss-Seidel relaxation sweeps (provably converges on strictly diagonally dominant M-matrix).
    for _sweep in 0..10 {
        for i in 0..n {
            let mut num = source_current.get(i).copied().unwrap_or(0);
            let mut diag = sink_admittance
                .get(i)
                .copied()
                .unwrap_or(0)
                .max(Q16_ONE / 16);
            let mut best_edge_flow = 0i64;
            let mut best_edge: Option<(u32, usize)> = None;

            if let Some(adj_i) = cache.adj.get(i) {
                for (edge_idx, e) in adj_i.iter().enumerate() {
                    let nbr_v = voltage.get(e.to as usize).copied().unwrap_or(0);
                    let flow = (e.conductance_q16 * nbr_v) / Q16_ONE;
                    if flow > best_edge_flow {
                        best_edge_flow = flow;
                        best_edge = Some((e.to, edge_idx));
                    }
                    num = num.saturating_add(flow);
                    diag = diag.saturating_add(e.conductance_q16);
                }
            }
            let next_v = if diag > 0 {
                (num.saturating_mul(Q16_ONE)) / diag
            } else {
                0
            };
            if let Some(slot) = voltage.get_mut(i) {
                *slot = next_v.max(0);
            }
            if best_edge_flow > 0
                && let Some(slot) = parent_witness.get_mut(i)
                && slot.is_none()
            {
                *slot = best_edge;
            }
        }
    }

    // Step 5: Compute absorbed sink current J_sink(i) = g_sink(i) * V(i) + AC Conflict Detection (#853).
    let mut scored: Vec<(usize, i64)> = Vec::new();
    for i in 0..n {
        let is_allowed = allowed.get(i).copied().unwrap_or(false);
        let g_sink = sink_admittance.get(i).copied().unwrap_or(0);
        let v_i = voltage.get(i).copied().unwrap_or(0);
        if !is_allowed || g_sink <= 0 || v_i <= 0 {
            continue;
        }
        let j_sink = (g_sink.saturating_mul(v_i)) / Q16_ONE;
        if j_sink > 0 {
            scored.push((i, j_sink));
        }
    }
    scored.sort_by(|a, b| {
        b.1.cmp(&a.1).then_with(|| {
            let id_a = cache.nodes.get(a.0).map_or("", |nd| nd.id.as_str());
            let id_b = cache.nodes.get(b.0).map_or("", |nd| nd.id.as_str());
            id_a.cmp(id_b)
        })
    });

    // Belnap destructive interference check (#853) over top candidate neighborhood.
    let top_indices: HashSet<usize> = scored.iter().take(req.top_k * 2).map(|&(i, _)| i).collect();
    let mut conflicts = Vec::new();
    let mut seen_conflicts: HashSet<(String, String)> = HashSet::new();
    let mut polarity_claims: Vec<(String, bool)> = Vec::new();
    for &i in &top_indices {
        let Some(src_node) = cache.nodes.get(i) else {
            continue;
        };
        let src = &src_node.id;
        polarity_claims.push((src.clone(), true));
        if let Some(adj_i) = cache.adj.get(i) {
            for e in adj_i {
                if e.opposing_polarity
                    && top_indices.contains(&(e.to as usize))
                    && let Some(dst_node) = cache.nodes.get(e.to as usize)
                {
                    let dst = &dst_node.id;
                    let pair = if src < dst {
                        (src.clone(), dst.clone())
                    } else {
                        (dst.clone(), src.clone())
                    };
                    if seen_conflicts.insert(pair.clone()) {
                        conflicts.push(CircuitConflict {
                            source_id: pair.0,
                            target_id: pair.1,
                            kind: e.kind.clone(),
                        });
                        polarity_claims.push((dst.clone(), false));
                    }
                }
            }
        }
    }
    let has_destructive_conflict = matches!(
        destructive_interference_admit(&polarity_claims),
        Some(PacketAdmission::HoldConflict { .. })
    );

    // Step 6: Rissanen MDL packet sizing + Open-Circuit Back-EMF Epistemic Diagnostic (#855).
    let max_j = scored.first().map_or(0, |&(_, j)| j).max(1);
    let mut hits = Vec::new();
    for (rank, (i, j_sink)) in scored.into_iter().take(req.top_k).enumerate() {
        let Some(node) = cache.nodes.get(i) else {
            continue;
        };
        let mut witness = vec![node.id.clone()];
        if let Some(Some((nbr, edge_idx))) = parent_witness.get(i)
            && let Some(edge) = cache.adj.get(i).and_then(|edges| edges.get(*edge_idx))
            && let Some(nbr_node) = cache.nodes.get(*nbr as usize)
        {
            witness.push(format!("{}:{}", edge.kind, nbr_node.id));
        }
        // Marginal MDL bit gain using `mdl_setup_turn_bits` (smaller/negative = higher compression gain).
        let raw_overlap = terms
            .iter()
            .filter(|t| node.tokens.contains_key(*t))
            .count();
        // Stop admitting pure noise tails once current drops below 2% of peak after slot 3.
        if rank >= 3 && j_sink * 50 < max_j && raw_overlap == 0 {
            break;
        }
        let overlap_terms = raw_overlap.max(1);
        let mdl_bits = -mdl_setup_turn_bits(
            node.tokens.len().max(4),
            overlap_terms.saturating_mul(2),
            12,
        ) as i64;
        let phase = if conflicts
            .iter()
            .any(|c| c.source_id == node.id || c.target_id == node.id)
        {
            "ac_conflict_held"
        } else if node.labile {
            "labile_drifted_shunt"
        } else {
            "coherent_live_leaf"
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "normalized circuit score ratio j_sink/max_j only requires f32 precision"
        )]
        let norm_score = (j_sink as f32) / (max_j as f32);
        let voltage_q16 = voltage.get(i).copied().unwrap_or(0);
        hits.push(CircuitHit {
            id: node.id.clone(),
            score: norm_score,
            proof: CircuitProof {
                current_q16: j_sink,
                voltage_q16,
                hebbian_boost_q16: node.hebbian_delta_q,
                mdl_gain_bits: mdl_bits,
                polarity_phase: phase.to_string(),
                path_witness: witness,
                labile_drifted: node.labile,
            },
        });
    }

    let premise_proof = prove_premise_coverage(&terms, &matched_terms_global);
    let back_emf_q16 = if terms.is_empty() {
        0
    } else {
        let missing_len = i64::try_from(premise_proof.missing_premises.len()).unwrap_or(i64::MAX);
        let terms_len = i64::try_from(terms.len()).unwrap_or(i64::MAX).max(1);
        let missing_ratio = missing_len.saturating_mul(Q16_ONE) / terms_len;
        if hits.is_empty() {
            Q16_ONE
        } else {
            missing_ratio
        }
    };
    let status = if hits.is_empty() {
        "abstain_open_circuit"
    } else if has_destructive_conflict {
        "conflict_detected_hold"
    } else if !premise_proof.all_covered {
        "partial_open_circuit"
    } else {
        "grounded"
    };

    CircuitResponse {
        hits,
        conflicts,
        epistemic: EpistemicDiagnostic {
            status: status.to_string(),
            back_emf_q16,
            covered_premises: matched_terms_global.into_iter().collect(),
            missing_premises: premise_proof.missing_premises,
            simd_isa: simd,
        },
        total_indexed_nodes: n,
        zset_delta_count: cache.zset.weights.len(),
        engine: "vestige-ghostcurrent-circuit-v1".to_string(),
    }
}

/// Convert a [`CircuitResponse`] diagnostic block into structured JSON for MCP responses.
pub fn epistemic_json(resp: &CircuitResponse) -> Value {
    json!({
        "engine": resp.engine,
        "status": resp.epistemic.status,
        "backEmfQ16": resp.epistemic.back_emf_q16,
        "coveredPremises": resp.epistemic.covered_premises,
        "missingPremises": resp.epistemic.missing_premises,
        "conflicts": resp.conflicts,
        "indexedNodes": resp.total_indexed_nodes,
        "zsetDeltas": resp.zset_delta_count,
        "simdIsa": resp.epistemic.simd_isa,
    })
}
