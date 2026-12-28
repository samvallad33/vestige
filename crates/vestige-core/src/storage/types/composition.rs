use super::{DateTime, Deserialize, KnowledgeNode, Receipt, Serialize, Utc};

/// Composition event envelope for ComposedGraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompositionEventRecord {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub tool: String,
    pub mode: String,
    pub query: Option<String>,
    pub query_hash: Option<String>,
    pub confidence: Option<f64>,
    pub status: Option<String>,
    pub output_preview: Option<String>,
    pub metadata: serde_json::Value,
}

/// Memory participating in a composition event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompositionMemberRecord {
    pub event_id: String,
    pub memory_id: String,
    pub role: String,
    pub rank: i32,
    pub trust: Option<f64>,
    pub score: Option<f64>,
    pub preview: Option<String>,
    pub metadata: serde_json::Value,
}

/// Outcome label attached to a composition event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompositionOutcomeRecord {
    pub id: String,
    pub event_id: String,
    pub outcome_type: String,
    pub labeled_at: DateTime<Utc>,
    pub label_source: String,
    pub confidence_delta: Option<f64>,
    pub notes: Option<String>,
    pub metadata: serde_json::Value,
}

/// Memory most often composed with another memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompositionNeighborRecord {
    pub memory_id: String,
    pub composed_count: i64,
    pub latest_event_at: DateTime<Utc>,
}

/// Candidate memory pair that shares useful shape but has never been composed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NeverComposedCandidate {
    pub first_id: String,
    pub second_id: String,
    pub score: f64,
    pub novelty_score: f64,
    pub bridge_score: f64,
    pub trust_score: f64,
    pub outcome_score_adjustment: f64,
    pub shared_tags: Vec<String>,
    pub boundary_tags: Vec<String>,
    pub shared_terms: Vec<String>,
    pub prior_outcomes: Vec<String>,
    pub outcome_signal: String,
    pub first_node_type: String,
    pub second_node_type: String,
    pub first_preview: String,
    pub second_preview: String,
    pub reason: String,
    pub composition_question: String,
}

/// Recorded actor endorsement bound to the exact content revision it supported.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EndorsementEventRecord {
    pub event_id: String,
    pub memory_id: String,
    pub actor_did: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claimed_role: Option<String>,
    pub effective_role: String,
    pub resolved_weight: f64,
    pub resolution_disposition: String,
    pub policy_version: u64,
    pub endorsement_kind: String,
    pub revision_digest: String,
    pub independent_prior: f64,
    pub tool: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receipt_id: Option<String>,
    pub created_at: String,
}

/// Outcome of one actor-attributed mutation.
#[derive(Debug, Clone)]
pub struct ActorMutationOutcome {
    pub before: KnowledgeNode,
    pub node: KnowledgeNode,
    pub receipt: Receipt,
    pub endorsement: EndorsementEventRecord,
    pub already_recorded: bool,
}

/// Action taken by `upsert_by_source` for one external record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceUpsertOutcome {
    Created,
    Updated,
    Unchanged,
}

/// Result of one `upsert_by_source` call.
#[derive(Debug, Clone)]
pub struct SourceUpsertResult {
    pub outcome: SourceUpsertOutcome,
    pub node_id: String,
}

/// Incremental-sync checkpoint for one `(source_system, scope)`.
#[derive(Debug, Clone, Default)]
pub struct ConnectorCursor {
    pub source_system: String,
    pub scope: String,
    pub cursor_updated_at: Option<DateTime<Utc>>,
    pub last_synced_at: Option<DateTime<Utc>>,
    pub last_full_reconcile_at: Option<DateTime<Utc>>,
    pub records_seen: i64,
}

/// Outcome of a tombstone reconciliation pass.
#[derive(Debug, Clone, Default)]
pub struct ReconcileReport {
    pub tombstoned: Vec<String>,
    pub considered: usize,
}

/// One record inside a blast report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlastAffected {
    pub id: String,
    pub via: String,
    pub depth: u32,
}

/// Exact downstream reach of one root memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastReport {
    pub root_id: String,
    pub affected: Vec<BlastAffected>,
    pub total: usize,
}

/// Per-id outcome of a non-destructive retire pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetireOutcome {
    pub id: String,
    pub suppressed: bool,
    pub suppression_count: i32,
    pub error: Option<String>,
}

/// Hard cap on ambiguous-prefix candidates reported per resolution.
pub const MAX_CANDIDATES: usize = 20;

/// Canonical detail string for the `handle_required` error payload.
pub const HANDLE_REQUIRED_DETAIL: &str = "recall is handle-based: pass a memory id, commit sha, file, symbol, test, run, or tool-call id";

/// Kind of handle a query resolved as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleKind {
    Memory,
    Commit,
    File,
    Symbol,
    Test,
    Run,
    ToolCall,
    Tag,
    Unknown,
}

impl HandleKind {
    /// Stable lowercase name matching serde serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Commit => "commit",
            Self::File => "file",
            Self::Symbol => "symbol",
            Self::Test => "test",
            Self::Run => "run",
            Self::ToolCall => "tool_call",
            Self::Tag => "tag",
            Self::Unknown => "unknown",
        }
    }
}

/// Outcome of resolving one handle query against the store.
#[derive(Debug, Clone, Serialize)]
pub struct HandleResolution {
    pub kind: HandleKind,
    pub ids: Vec<String>,
    pub exact: bool,
    pub candidates: Vec<(String, HandleKind)>,
    pub handle_required: Option<String>,
}

/// One failure-like memory whose recorded files intersect the changed set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OpenFailureTouching {
    pub id: String,
    pub content_preview: String,
    pub anchor: Option<String>,
}

/// One failed tool call (`mcp.call` payload with `success: false`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FailedToolCall {
    pub run_id: String,
    pub tool: String,
    pub at: i64,
    pub error_excerpt: String,
}

/// One closed external-issue node keyed by its source issue number.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClosedIssueNode {
    pub node_id: String,
    pub issue_number: String,
}

/// One locally ingested git-commit record (tag `git-commit`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GitCommitNode {
    pub node_id: String,
    pub content: String,
}

/// Deterministic handle returned when a walk receipt is saved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkReceiptHandle {
    pub receipt_id: String,
    pub digest: String,
    pub reused_existing: bool,
}
