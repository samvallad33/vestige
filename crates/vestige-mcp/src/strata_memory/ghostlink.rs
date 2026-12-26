//! GhostLink on a Strata log: the causal proof engine surface.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use strata::store::{
    BridgeCandidate, BridgeReport, COMPOSITION_NODE_TYPE, CompositionRecord, ConnectionRecord,
    DivergentEval, EdgeKind, GHOSTLINK_TAG, GhostSnapshot, HYPOTHESIS_NODE_TYPE,
    HYPOTHESIS_SOURCE_PREFIX, HYPOTHESIS_TAG, LEGACY_INFERRED, LENS_TAG_PREFIX, Lane,
    MEASURED_MEMBER_CAP, NodeRecord, OUTCOME_TAG_PREFIX, PathStep, PoolFilter, SourceKey,
    StrataStore, W_CLOSED_BY, W_DERIVED_FROM, W_TOUCHED_ARTIFACT, W_TOUCHED_ASSOCIATION, WEAVE_TAG,
    composition_pair, hypothesis_record, weave_source,
};
use vestige_core::Storage;
use vestige_core::composition::{
    OUTCOME_TYPES, composition_novelty, composition_trust, outcome_score_adjustment, outcome_signal,
};
use vestige_core::storage::NeverComposedCandidate;

use super::{
    StrataMemory, blocking_secrets_in, i64_to_f64, live_memory, map_store, receipt_id_for,
    retrievability_at_of, retrievability_of, retrievable, similarity,
};

#[path = "ghostlink/bridges.rs"]
mod bridges;
#[path = "ghostlink/harden.rs"]
mod harden;
#[path = "ghostlink/inspect.rs"]
mod inspect;
#[path = "ghostlink/propose.rs"]
mod propose;
#[path = "ghostlink/weave.rs"]
mod weave;
pub(in crate::strata_memory) use bridges::*;
pub use harden::*;
pub use inspect::*;
pub use propose::*;
pub use weave::*;

pub const NEVER_USES: &[&str] = &[
    "embeddings",
    "text-vector cosine",
    "BM25/FTS",
    "keyword or shared-term overlap",
    "tag-name overlap",
    "free-text retrieval",
];
pub const HARDEN_SOURCE_PREFIX: &str = "ghostlink-harden:";
pub const MAX_WEAVE_EVIDENCE: usize = 8;
pub const EVIDENCE_TAG_PREFIX: &str = "evidence:";
pub const SPAN_TAG_PREFIX: &str = "span:";

const PREVIEW_CHARS: usize = 160;
const EXPLORE_MAX_HOPS: u32 = 6;
const CARD_MAX_CHARS: usize = 400;
const STRENGTH_WEIGHT: f64 = 3.0;
const CLAIM_BOUNDARY: &str = "Pairs have no recorded joint composition in this log. A bridge pair is connected by recorded typed edges; a divergent pair is joined by no recorded edge at all. Neither is proof of causality, correctness or worldwide novelty: weave the outcome once tested.";
const JUXTAPOSITION_NOTE: &str = "Juxtaposition pairs are forced, not found: no recorded relation joins them and at least one member has no typed profile, so nothing measured their divergence. Treat each as an experiment to run, then weave the outcome; weaving gives both members a typed profile.";

type PartnerTally = (usize, Vec<String>, String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lens {
    Bridge,
    Divergent,
}

impl Lens {
    pub fn parse(value: Option<&str>) -> Result<Lens, String> {
        match value.map(str::trim) {
            None | Some("bridge") => Ok(Lens::Bridge),
            Some("divergent") => Ok(Lens::Divergent),
            Some(other) => Err(format!(
                "unknown lens '{other}'; use 'bridge' or 'divergent'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Lens::Bridge => "bridge",
            Lens::Divergent => "divergent",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposeRequest {
    pub lens: Lens,
    pub scope: Option<String>,
    pub tags: Vec<String>,
    pub limit: usize,
    pub cursor: Option<String>,
    pub per_memory: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardenSeed {
    pub law_id: String,
    pub name: String,
    pub content: String,
    pub tags: Vec<String>,
}

fn memory(storage: &Storage) -> Result<Arc<StrataMemory>, String> {
    live_memory(storage)
        .ok_or_else(|| "ghostlink: the Strata log is not open in this process".to_string())
}

pub fn short_id(id: &str) -> String {
    if let Some(rest) = id.strip_prefix("mem-") {
        let count = rest.chars().count();
        if count > 8 {
            return rest.chars().skip(count - 8).collect();
        }
    }
    id.chars().take(8).collect()
}

fn preview(content: &str) -> String {
    content
        .replace('\n', " ")
        .chars()
        .take(PREVIEW_CHARS)
        .collect()
}

fn node_type_of(store: &StrataStore, id: &str) -> String {
    store
        .node_record(id)
        .map_or_else(|| "artifact".to_string(), |r| r.node_type.clone())
}

fn path_json(path: &[PathStep]) -> Vec<Value> {
    path.iter()
        .map(|s| json!({ "from": s.from, "kind": s.kind, "to": s.to, "reversed": s.reversed }))
        .collect()
}

fn kinds_arrow(path: &[PathStep]) -> String {
    path.iter()
        .map(|s| s.kind.as_str())
        .collect::<Vec<_>>()
        .join(" -> ")
}

fn plural(count: u32, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

fn record_json(store: &StrataStore, r: &CompositionRecord) -> Value {
    json!({
        "id": r.id,
        "firstId": r.first_id,
        "secondId": r.second_id,
        "outcomeType": r.outcome_type,
        "lens": r.lens,
        "scope": r.scope,
        "createdAtMs": r.created_at_ms,
        "receiptId": r.origin_seq.map(receipt_id_for),
        "memberEdges": r.member_edges,
        "complete": r.complete,
        "firstNodeType": node_type_of(store, &r.first_id),
        "secondNodeType": node_type_of(store, &r.second_id),
    })
}

fn newest_first(records: &mut [&CompositionRecord]) {
    records.sort_by(|a, b| {
        b.origin_seq
            .cmp(&a.origin_seq)
            .then_with(|| b.id.cmp(&a.id))
    });
}

fn filter_of(request: &ProposeRequest) -> PoolFilter {
    PoolFilter {
        scope: request.scope.clone(),
        tags: request.tags.clone(),
    }
}

pub fn strata_bridge_score(strength: f64, novelty: f64, trust: f64, adjustment: f64) -> f64 {
    1.5 + STRENGTH_WEIGHT * strength + 1.5 * novelty + trust + adjustment
}

struct ScoredBridge {
    candidate: BridgeCandidate,
    score: f64,
    strength: f64,
    novelty: f64,
    trust: f64,
    adjustment: f64,
    prior_outcomes: Vec<String>,
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    reason = "unit tests assert store setup and reflex_line guarantees directly"
)]
mod tests {
    use chrono::Utc;
    use tempfile::tempdir;
    use vestige_core::{ConnectionRecord, IngestInput};

    use super::{Lens, ProposeRequest, propose, reflex_line};

    #[test]
    fn reflex_line_never_emits_compose_prompts_on_preinvocation_or_session_start() {
        let dir = tempdir().expect("tempdir");
        let storage = crate::strata_memory::open(dir.path()).expect("open strata");
        let first = storage
            .ingest(IngestInput {
                content: "First causal invariant on settlement epoch verification.".to_string(),
                node_type: "decision".to_string(),
                tags: vec!["settlement-a".to_string()],
                ..Default::default()
            })
            .expect("ingest first")
            .id;
        let second = storage
            .ingest(IngestInput {
                content: "Second causal invariant linking retry closure back to epoch check."
                    .to_string(),
                node_type: "decision".to_string(),
                tags: vec!["settlement-b".to_string()],
                ..Default::default()
            })
            .expect("ingest second")
            .id;
        let now = Utc::now();
        storage
            .save_connection(&ConnectionRecord {
                source_id: first,
                target_id: second,
                strength: 0.9,
                link_type: "closed_by".to_string(),
                created_at: now,
                last_activated: now,
                activation_count: 1,
            })
            .expect("save closed_by edge");

        let proposed = propose(
            storage.as_ref(),
            &ProposeRequest {
                lens: Lens::Bridge,
                scope: Some(vestige_core::DEFAULT_MEMORY_SCOPE.to_string()),
                tags: Vec::new(),
                limit: 1,
                cursor: None,
                per_memory: 1,
            },
        )
        .expect("bridge propose");
        assert!(
            !proposed["candidates"]
                .as_array()
                .expect("candidates array")
                .is_empty(),
            "expected bridgeable pair so UserPromptSubmit/SessionStart suppression is non-vacuous: {proposed}"
        );

        assert!(
            reflex_line(storage.as_ref(), "UserPromptSubmit").is_none(),
            "UserPromptSubmit must not emit GhostLink: compose spam"
        );
        assert!(
            reflex_line(storage.as_ref(), "SessionStart").is_none(),
            "SessionStart must not emit GhostLink: compose spam"
        );
    }
}
