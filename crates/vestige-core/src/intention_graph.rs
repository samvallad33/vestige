//! Pure, deterministic intention evidence lifecycle evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use sha2::{Digest, Sha256};

#[path = "intention_graph/apply.rs"]
mod apply;
#[path = "intention_graph/evaluate.rs"]
mod evaluate;
#[path = "intention_graph/maintain.rs"]
mod maintain;
#[path = "intention_graph/model.rs"]
mod model;
#[path = "intention_graph/mutate.rs"]
mod mutate;
#[path = "intention_graph/respond.rs"]
mod respond;
#[path = "intention_graph/state.rs"]
mod state;
#[path = "intention_graph/tool_schema.rs"]
mod tool_schema;
#[path = "intention_graph/validate.rs"]
mod validate;
pub use model::*;
pub use state::*;
pub use tool_schema::*;
use validate::{
    event_coverage_complete, event_occurrence_applies, normalized_unique, requirement_evaluation,
    requirement_signature, stable_digest, update_latest, validate_bounded_nonempty,
    validate_completion_basis, validate_description, validate_event_list, validate_evidence_value,
    validate_id, validate_plan_fields, validate_source_key, validate_window,
};

pub const INTENTION_GRAPH_SCHEMA_VERSION: u32 = 1;
pub const INTENTION_GRAPH_ALGORITHM_VERSION: &str = "intention-evidence-v1";

const MAX_PLANS: usize = 1_024;
const MAX_REQUIREMENTS_PER_PLAN: usize = 128;
const MAX_VERSIONS_PER_PLAN: usize = 1_024;
const MAX_SOURCES: usize = 4_096;
const MAX_EVENT_RECEIPTS: usize = 16_384;
const MAX_EVALUATIONS: usize = 16_384;
const MAX_ATTENTION_EVENTS: usize = 16_384;
/// 75% high-watermark (`12_288`) triggers deterministic cold-tier spillover compaction
/// so long-lived intention graphs never brick permanently at `16_384` entries.
const COMPACTION_HIGH_WATERMARK: usize = 12_288;
/// Target entry count after cold-tier spillover compaction (`8_192` = 50% of cap).
const COMPACTION_LOW_WATERMARK: usize = 8_192;
const MAX_EVENTS_PER_OBSERVATION: usize = 256;
const MAX_CONFLICT_KEYS: usize = 64;
const MAX_ID_BYTES: usize = 160;
const MAX_SOURCE_KEY_BYTES: usize = 512;
const MAX_DESCRIPTION_BYTES: usize = 8_192;
const MAX_TEXT_BYTES: usize = 4_096;
const MAX_ATTENTION_INTERVAL_SECONDS: u64 = 365 * 24 * 60 * 60;
const MAX_RECEIPT_RESPONSE_BYTES: usize = 256 * 1_024;

const fn default_attention_interval_seconds() -> u64 {
    60 * 60
}
const fn default_schema_version() -> u32 {
    INTENTION_GRAPH_SCHEMA_VERSION
}
fn default_algorithm_version() -> String {
    INTENTION_GRAPH_ALGORITHM_VERSION.to_owned()
}

/// Deterministic serializable intention graph state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentionGraph {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default = "default_algorithm_version")]
    pub algorithm_version: String,
    pub plans: BTreeMap<String, Plan>,
    pub sources: BTreeMap<String, EvidenceSource>,
    pub observation_receipts: BTreeMap<String, ObservationReceipt>,
    pub evaluations: BTreeMap<String, EvaluationRecord>,
    pub attention_queue: BTreeMap<String, AttentionEvent>,
    #[serde(default)]
    pub attention_sequence_by_plan: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_mutation_at: Option<DateTime<Utc>>,
    /// Count of oldest observation receipts spilled to cold archive during 75% watermark compaction.
    #[serde(default)]
    pub archived_receipts_count: u64,
    /// Count of oldest evaluations spilled to cold archive during 75% watermark compaction.
    #[serde(default)]
    pub archived_evaluations_count: u64,
    /// Count of oldest acknowledged/superseded attention events compacted during 75% watermark compaction.
    #[serde(default)]
    pub archived_attention_count: u64,
    /// True once `validate_state()` has verified this in-memory instance (always `false` after serde deserialize).
    #[serde(skip)]
    validated_in_memory: bool,
}

impl Default for IntentionGraph {
    fn default() -> Self {
        Self {
            schema_version: INTENTION_GRAPH_SCHEMA_VERSION,
            algorithm_version: INTENTION_GRAPH_ALGORITHM_VERSION.to_owned(),
            plans: BTreeMap::new(),
            sources: BTreeMap::new(),
            observation_receipts: BTreeMap::new(),
            evaluations: BTreeMap::new(),
            attention_queue: BTreeMap::new(),
            attention_sequence_by_plan: BTreeMap::new(),
            last_mutation_at: None,
            archived_receipts_count: 0,
            archived_evaluations_count: 0,
            archived_attention_count: 0,
            validated_in_memory: true,
        }
    }
}

impl IntentionGraph {}

/// Deterministically reconstruct a graph from a caller-owned journal.
pub fn replay(entries: &[TimedCommand]) -> Result<IntentionGraph, String> {
    let mut graph = IntentionGraph::default();
    for (index, entry) in entries.iter().enumerate() {
        graph
            .apply(entry.command.clone(), entry.now)
            .map_err(|error| format!("replay entry {index} failed: {error}"))?;
    }
    Ok(graph)
}
