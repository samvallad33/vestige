//! Unified Incremental Strata GhostCurrent Circuit Index.

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, PoisonError};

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

#[path = "circuit_index/query.rs"]
mod query;
#[path = "circuit_index/sync.rs"]
mod sync;
pub use query::*;
use sync::sync_cache;

const Q16_ONE: i64 = 65_536;
const Q16_ONE_U32: u32 = 65_536;
const ENGINE_ID: &str = "vestige-ghostcurrent-circuit-v1";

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitHit {
    pub id: String,
    pub score: f32,
    pub proof: CircuitProof,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitConflict {
    pub source_id: String,
    pub target_id: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpistemicDiagnostic {
    pub status: String,
    pub back_emf_q16: i64,
    pub covered_premises: Vec<String>,
    pub missing_premises: Vec<String>,
    pub simd_isa: String,
}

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

pub(crate) fn fast_store_stamp(storage: &Storage) -> (usize, u64, u64) {
    if let Some((node_count, seq, edge_count)) = crate::strata_memory::read_store(storage, |s| {
        (
            s.total_node_count(),
            s.log().head().last_acked_seq,
            u64::try_from(s.edge_count()).unwrap_or(u64::MAX),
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

pub fn mark_zset_delta(storage: &Storage, key: &str, weight: i64) {
    let dir = storage.data_dir().to_path_buf();
    if let Ok(mut reg) = cache_registry().lock() {
        let entry = reg.entry(dir).or_default();
        entry.zset.apply_delta(key.to_string(), weight);
        entry.delta_seq = entry.delta_seq.wrapping_add(1);
        entry.generation = entry.generation.wrapping_add(1);
        entry.fingerprint.4 = entry.fingerprint.4.wrapping_add(1);
        entry.fast_fp.4 = entry.generation;
    }
}

fn for_each_clean_token(text: &str, mut on_tok: impl FnMut(String)) {
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':') {
        let tok = raw
            .trim_matches(|c: char| c == '-' || c == ':')
            .to_ascii_lowercase();
        if tok.len() >= 2 && !is_stopword(&tok) {
            on_tok(tok);
        }
    }
}

pub fn tokenize_query_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for_each_clean_token(text, |tok| {
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    });
    out
}

fn tokenize_counts(node: &KnowledgeNode) -> HashMap<String, i32> {
    let mut counts: HashMap<String, i32> = HashMap::new();
    for segment in
        std::iter::once(node.content.as_str()).chain(node.tags.iter().map(String::as_str))
    {
        for_each_clean_token(segment, |tok| {
            if let Some((_, leaf)) = tok.split_once(':')
                && leaf.len() >= 2
            {
                let leaf_entry = counts.entry(leaf.to_string()).or_insert(0);
                *leaf_entry = leaf_entry.saturating_add(2);
            }
            let entry = counts.entry(tok).or_insert(0);
            *entry = entry.saturating_add(1);
        });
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

fn ensure_scope_cached(cache: &mut StoreCircuitCache, storage: &Storage, scope: Option<&str>) {
    let Some(sc) = scope else {
        return;
    };
    if cache.scope_ids.contains_key(sc) {
        return;
    }
    let ids = crate::strata_memory::read_store(storage, |store| {
        store
            .node_map()
            .values()
            .filter(|rec| rec.is_live() && rec.superseded_by.is_none() && rec.scope == sc)
            .map(|rec| rec.id.clone())
            .collect()
    })
    .unwrap_or_else(|| {
        storage
            .get_all_nodes_in_scope(sc, i32::MAX, 0)
            .unwrap_or_default()
            .into_iter()
            .map(|n| n.id)
            .collect()
    });
    cache.scope_ids.insert(sc.to_string(), ids);
}

pub fn prewarm(storage: &Storage, scope: &str) {
    let dir = storage.data_dir().to_path_buf();
    let empty_labile = HashSet::new();
    let mut reg = cache_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let cache = reg.entry(dir).or_default();
    let _ = sync_cache(cache, storage, &empty_labile, Some(scope));
}

pub struct CircuitQuery<'a> {
    pub query: &'a str,
    pub scope: Option<&'a str>,
    pub include_superseded: bool,
    pub valid_at: Option<DateTime<Utc>>,
    pub top_k: usize,
    pub labile_ids: &'a HashSet<String>,
}

fn empty_circuit_response(
    status: &str,
    missing_premises: Vec<String>,
    simd_isa: String,
    zset_delta_count: usize,
) -> CircuitResponse {
    CircuitResponse {
        hits: Vec::new(),
        conflicts: Vec::new(),
        epistemic: EpistemicDiagnostic {
            status: status.to_string(),
            back_emf_q16: Q16_ONE,
            covered_premises: Vec::new(),
            missing_premises,
            simd_isa,
        },
        total_indexed_nodes: 0,
        zset_delta_count,
        engine: ENGINE_ID.to_string(),
    }
}
