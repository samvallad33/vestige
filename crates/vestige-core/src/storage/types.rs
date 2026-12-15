//! Shared storage type definitions available in every build mode.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::memory::KnowledgeNode;
use crate::neuroscience::{DecayFunction, SynapticTag};
pub use crate::storage::receipt_attestation::{ChainEntry, DsseEnvelope, TrustedSigningKey};
use crate::storage::receipt_attestation::{
    DisclosureMapping, ReceiptAttestationV1, SignedReceiptAttestation, VerificationReport,
};
use crate::trace::{MemoryPr, Receipt};

/// Storage error type.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("Database error: {0}")]
    Database(String),
    #[error("Node not found: {0}")]
    NotFound(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid timestamp: {0}")]
    InvalidTimestamp(String),
    #[error("Initialization error: {0}")]
    Init(String),
    #[error("{0}")]
    Refused(String),
    #[error(
        "Refused to store probable credential(s): {kinds:?}. Secret bytes were not stored, logged, or returned. Redact the value or use an explicit allow-secrets override only when intentional."
    )]
    SecretDetected { kinds: Vec<String> },
    #[error("Invalid memory scope: {0}")]
    InvalidScope(String),
    #[error("Invalid typed edge: {0}")]
    InvalidEdge(String),
    #[error("Invalid embedding profile: {0}")]
    InvalidEmbeddingProfile(String),
    #[error(
        "v3 SQLite store at {path} (schema version {schema_version}) cannot be opened by 4.0. hint: {hint}"
    )]
    V3StoreNeedsMigration {
        path: String,
        schema_version: u32,
        hint: String,
    },
}

/// Storage result type.
pub type Result<T> = std::result::Result<T, StorageError>;

/// Content-bounded row used to compute full-store hygiene statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HygieneNodeSummary {
    pub id: String,
    pub node_type: String,
    pub created_at: DateTime<Utc>,
    pub retention_strength: f64,
    pub tags: Vec<String>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub superseded: bool,
    pub content_bytes: usize,
    pub content_preview: String,
    pub never_accessed: bool,
    pub access_unknown: bool,
}

/// Full hygiene population plus row-corruption findings.
#[derive(Debug, Clone)]
pub struct HygieneSnapshot {
    pub nodes: Vec<HygieneNodeSummary>,
    pub malformed_tag_rows: usize,
    pub malformed_tag_row_ids: Vec<String>,
    pub malformed_tag_row_ids_truncated: bool,
    pub defaulted_retention_rows: usize,
}

/// Exact tag vocabulary for one scope plus skipped overlong tag count.
#[derive(Debug, Clone)]
pub struct TagVocabulary {
    pub tags: Vec<String>,
    pub skipped_overlong: usize,
}

/// WAL checkpoint mode exposed for explicit lifecycle operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalCheckpointMode {
    Passive,
    Truncate,
}

/// Raw `wal_checkpoint` counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WalCheckpointStatus {
    pub busy: i64,
    pub log_frames: i64,
    pub checkpointed_frames: i64,
}

/// Result of smart ingest with prediction error gating.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SmartIngestResult {
    pub decision: String,
    pub node: KnowledgeNode,
    pub superseded_id: Option<String>,
    pub similarity: Option<f32>,
    pub prediction_error: Option<f32>,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_closed_until: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconsolidation_plan_id: Option<String>,
}

/// Summary of a pull-merge-push sync operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableSyncReport {
    pub backend: String,
    pub pulled: bool,
    pub pull: Option<PortableImportReport>,
    pub pushed_tables: usize,
    pub pushed_rows: usize,
    pub archive_format: String,
}

/// Report returned by an irreversible content purge.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PurgeReport {
    pub memory_id: String,
    pub deleted: bool,
    pub deleted_at: DateTime<Utc>,
    pub edges_pruned: i64,
    pub insights_rewritten: i64,
    pub insights_deleted: i64,
    pub children_orphaned: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_id: Option<String>,
}

/// Summary of one post-retrieval failure feedback pass.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FailureFeedbackReport {
    pub failure_id: String,
    pub window_minutes: i64,
    pub receipts_considered: usize,
    pub memories_demoted: usize,
    pub total_delta: f64,
}

/// Intention data for persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentionRecord {
    pub id: String,
    pub content: String,
    pub trigger_type: String,
    pub trigger_data: String,
    pub priority: i32,
    pub status: String,
    pub created_at: DateTime<Utc>,
    pub deadline: Option<DateTime<Utc>>,
    pub fulfilled_at: Option<DateTime<Utc>>,
    pub reminder_count: i32,
    pub last_reminded_at: Option<DateTime<Utc>>,
    pub notes: Option<String>,
    pub tags: Vec<String>,
    pub related_memories: Vec<String>,
    pub snoozed_until: Option<DateTime<Utc>>,
    pub source_type: String,
    pub source_data: Option<String>,
    pub scope: Option<String>,
}

impl IntentionRecord {
    /// Normalized namespace: blank or `None` resolves to `"user"`.
    pub fn effective_scope(&self) -> &str {
        match self.scope.as_deref().map(str::trim) {
            Some(scope) if !scope.is_empty() => scope,
            _ => "user",
        }
    }
}

/// Insight data for persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsightRecord {
    pub id: String,
    pub insight: String,
    pub source_memories: Vec<String>,
    pub confidence: f64,
    pub novelty_score: f64,
    pub insight_type: String,
    pub generated_at: DateTime<Utc>,
    pub tags: Vec<String>,
    pub feedback: Option<String>,
    pub applied_count: i32,
}

/// Memory connection for activation network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectionRecord {
    pub source_id: String,
    pub target_id: String,
    pub strength: f64,
    pub link_type: String,
    pub created_at: DateTime<Utc>,
    pub last_activated: DateTime<Utc>,
    pub activation_count: i32,
}

/// State transition record for audit trail.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateTransitionRecord {
    pub id: i64,
    pub memory_id: String,
    pub from_state: String,
    pub to_state: String,
    pub reason_type: String,
    pub reason_data: Option<String>,
    pub timestamp: DateTime<Utc>,
}

/// Consolidation history record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationHistoryRecord {
    pub id: i64,
    pub completed_at: DateTime<Utc>,
    pub duration_ms: i64,
    pub memories_replayed: i32,
    pub connections_found: i32,
    pub connections_strengthened: i32,
    pub connections_pruned: i32,
    pub insights_generated: i32,
}

/// Dream history record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamHistoryRecord {
    pub dreamed_at: DateTime<Utc>,
    pub duration_ms: i64,
    pub memories_replayed: i32,
    pub connections_found: i32,
    pub insights_generated: i32,
    pub memories_strengthened: i32,
    pub memories_compressed: i32,
    pub phase_nrem1_ms: Option<i64>,
    pub phase_nrem3_ms: Option<i64>,
    pub phase_rem_ms: Option<i64>,
    pub phase_integration_ms: Option<i64>,
    pub summaries_generated: Option<i32>,
    pub emotional_memories_processed: Option<i32>,
    pub creative_connections_found: Option<i32>,
}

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

/// Persisted walk receipt row.
#[derive(Debug, Clone)]
pub struct StoredWalkReceipt {
    pub receipt_id: String,
    pub digest: String,
    pub canonical_json: String,
    pub params: serde_json::Value,
    pub engine_version: String,
    pub created_at: String,
}

/// Store-wide coverage aggregates for `memory_status(view="coverage")`.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageSnapshot {
    pub total_nodes: u64,
    pub anchored_nodes: u64,
    pub anchor_coverage_pct: f64,
    pub edge_counts_by_type: Vec<(String, u64)>,
    pub newest_git_commit_record: Option<String>,
    pub newest_git_commit_record_age_days: Option<i64>,
    pub newest_agent_trace_at: Option<i64>,
    pub newest_agent_trace_age_hours: Option<f64>,
}

/// Privacy state of a frozen capsule or replay record.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayPrivacyState {
    Active,
    Redacted,
    Purged,
}

/// Coarse decay signal frozen with one evidence item.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ReplayDecayRisk {
    Low,
    Medium,
    High,
}

/// One item in the exact evidence pack supplied by the retrieval boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalReplayItemDraft {
    pub evidence_slot: String,
    pub memory_id: String,
    pub private_digest: String,
    pub token_estimate: u64,
    pub trust_score: f64,
    pub decay_risk: ReplayDecayRisk,
}

/// Draft frozen alongside one retrieval receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalReplayCapsuleDraft {
    pub source_receipt_id: String,
    pub policy_digest: String,
    pub items: Vec<RetrievalReplayItemDraft>,
    pub created_at: DateTime<Utc>,
}

impl RetrievalReplayCapsuleDraft {
    pub fn new(
        source_receipt_id: impl Into<String>,
        policy_digest: impl Into<String>,
        items: Vec<RetrievalReplayItemDraft>,
    ) -> Self {
        Self {
            source_receipt_id: source_receipt_id.into(),
            policy_digest: policy_digest.into(),
            items,
            created_at: Utc::now(),
        }
    }
}

/// Public capsule projection (omits stable memory IDs and private item digests).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RetrievalReplayCapsuleSummary {
    pub capsule_id: String,
    pub source_receipt_id: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    pub selection_boundary: String,
    pub redaction_generation: u64,
    pub privacy_state: ReplayPrivacyState,
    pub replayable: bool,
    pub policy_digest: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_evidence_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_merkle_root: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub item_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_floor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decay_risk: Option<ReplayDecayRisk>,
    pub items: Vec<ReplayEvidenceItemSummary>,
    pub created_at: DateTime<Utc>,
}

/// Result of durable capsule creation.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableRetrievalReplayCapsule {
    pub capsule: RetrievalReplayCapsuleSummary,
    pub reused_existing: bool,
}

/// Summary of one item in an ordered evidence set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayEvidenceItemSummary {
    pub evidence_slot: String,
    pub rank: u32,
    pub token_estimate: u64,
    pub trust_score: f64,
    pub decay_risk: ReplayDecayRisk,
}

/// Exact aggregate of one ordered evidence set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayEvidenceSetSummary {
    pub items: Vec<ReplayEvidenceItemSummary>,
    pub ordered_slots: Vec<String>,
    pub item_count: u64,
    pub token_estimate: u64,
    pub trust_floor: f64,
    pub decay_risk: ReplayDecayRisk,
    pub ordered_evidence_digest: String,
    pub merkle_root: String,
}

/// Measured structural difference between baseline and ablated context.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayInfluence {
    pub removed_item_count: u64,
    pub removed_token_estimate: u64,
    pub trust_floor_delta: f64,
    pub decay_risk_changed: bool,
    pub ordered_evidence_digest_changed: bool,
    pub merkle_root_changed: bool,
}

/// Privacy-safe evidence payload for one controlled replay.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CounterfactualReplayResult {
    pub source_receipt_id: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    pub selection_boundary: String,
    pub policy_digest: String,
    pub redaction_generation: u64,
    pub withheld_slots: Vec<String>,
    pub baseline: ReplayEvidenceSetSummary,
    pub counterfactual: ReplayEvidenceSetSummary,
    pub replay_influence: ReplayInfluence,
    pub memory_state_was_read_only: bool,
    pub claim_boundary: String,
}

/// Stored counterfactual replay record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoredCounterfactualReplay {
    pub replay_id: String,
    pub idempotency_key: String,
    pub capsule_id: String,
    pub source_receipt_id: String,
    pub receipt_id: Option<String>,
    pub algorithm_version: String,
    pub redaction_generation: u64,
    pub withheld_slots: Vec<String>,
    pub privacy_state: ReplayPrivacyState,
    pub result: Option<CounterfactualReplayResult>,
    pub created_at: DateTime<Utc>,
}

/// Result of replay creation or idempotent retry.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableCounterfactualReplay {
    pub replay: StoredCounterfactualReplay,
    pub reused_existing: bool,
}

/// Attestation status of a stored receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptAttestationStatus {
    LegacyUnsigned,
    SignedV1,
}

/// One atomic signed-receipt write request.
pub struct SignedReceiptWrite<'a> {
    pub receipt: &'a Receipt,
    pub attestation: &'a ReceiptAttestationV1,
    pub signed: &'a SignedReceiptAttestation,
    pub disclosures: &'a [DisclosureMapping],
    pub run_id: Option<&'a str>,
    pub tool: Option<&'a str>,
    pub query: Option<&'a str>,
}

/// Durable identifiers returned after a signed receipt commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableSignedReceipt {
    pub receipt_id: String,
    pub chain_id: String,
    pub sequence: u64,
    pub payload_digest: String,
    pub entry_digest: String,
    pub signing_key_id: String,
    pub signer_key_fingerprint: String,
}

/// Commit result for a signed retrieval receipt and its frozen replay capsule.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableSignedRetrievalReceipt {
    pub receipt: DurableSignedReceipt,
    pub replay_capsule: DurableRetrievalReplayCapsule,
}

/// Locally re-verified stored receipt attestation state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredReceiptAttestationVerification {
    pub report: VerificationReport,
    pub receipt_binding_valid: bool,
}

impl StoredReceiptAttestationVerification {
    pub fn is_valid(&self) -> bool {
        self.report.is_valid() && self.receipt_binding_valid
    }
}

/// Frozen scoring policy supplied by the cognitive engine.
#[derive(Debug, Clone)]
pub struct SynapticCapturePolicy {
    pub backward_hours: f64,
    pub forward_hours: f64,
    pub tag_lifetime_hours: f64,
    pub minimum_tag_strength: f64,
    pub maximum_captures: usize,
    pub decay_function: DecayFunction,
}

/// Durable importance-event evaluation request.
#[derive(Debug, Clone)]
pub struct SynapticCaptureRequest {
    pub trigger_memory_id: String,
    pub event_type: String,
    pub occurred_at: DateTime<Utc>,
    pub strength: f64,
    pub policy: SynapticCapturePolicy,
}

/// Observable result of a committed capture transaction.
#[derive(Debug, Clone)]
pub struct DurableSynapticCapture {
    pub event_id: String,
    pub receipt: Receipt,
    pub captured_count: usize,
    pub reused_existing: bool,
}

/// Privacy-safe numeric snapshot of an importance signal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynapticSignalSnapshot {
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
    pub composite: f64,
}

/// Frozen V2 importance event supplied with the tag produced by one ingest.
#[derive(Debug, Clone)]
pub struct SynapticImportanceEvent {
    pub event_type: String,
    pub occurred_at: DateTime<Utc>,
    pub strength: f64,
    pub policy: SynapticCapturePolicy,
    pub signal_snapshot: SynapticSignalSnapshot,
}

/// Atomic event + tag request used by `smart_ingest` V2.
#[derive(Debug, Clone)]
pub struct SynapticIngestRequest {
    pub memory_id: String,
    pub tag: Option<SynapticTag>,
    pub event: Option<SynapticImportanceEvent>,
}

/// Immutable V2 forward pair receipt.
#[derive(Debug, Clone)]
pub struct DurableSynapticPairReceipt {
    pub event_id: String,
    pub receipt: Receipt,
    pub disposition: crate::trace::SynapticCaptureDisposition,
    pub reused_existing: bool,
}

/// Observable result of one committed V2 ingest transaction.
#[derive(Debug, Clone)]
pub struct SynapticIngestOutcome {
    pub event: Option<DurableSynapticCapture>,
    pub tag_id: Option<String>,
    pub tag_persisted: bool,
    pub tag_active: bool,
    pub forward_receipts: Vec<DurableSynapticPairReceipt>,
}

/// Full exact portable archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableArchive {
    pub archive_format: String,
    pub vestige_version: String,
    pub schema_version: u32,
    pub exported_at: DateTime<Utc>,
    pub mode: String,
    pub tables: Vec<PortableTable>,
}

impl PortableArchive {
    /// Count all rows across all tables.
    pub fn total_rows(&self) -> usize {
        self.tables.iter().map(|table| table.rows.len()).sum()
    }
}

/// One table in a portable archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableTable {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<PortableValue>>,
}

/// Portable scalar value encoded in JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "camelCase")]
pub enum PortableValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(String),
}

/// Import behavior for duplicate primary keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortableImportMode {
    EmptyOnly,
    Merge,
}

/// Summary of an exact portable import.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableImportReport {
    pub tables_imported: usize,
    pub rows_imported: usize,
    pub tables_skipped: usize,
    pub fts_rebuilt: bool,
    #[serde(default)]
    pub rows_inserted: usize,
    #[serde(default)]
    pub rows_updated: usize,
    #[serde(default)]
    pub rows_skipped: usize,
    #[serde(default)]
    pub rows_deleted: usize,
    #[serde(default)]
    pub conflicts_kept_local: usize,
}

/// Side effect applied while atomically deciding a pre-execution mutation PR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingMemoryMutationEffect {
    Kept,
    Purged,
    Suppressed,
}

/// Result of deciding a PR created before a destructive mutation.
#[derive(Debug, Clone)]
pub struct PendingMemoryMutationDecision {
    pub pr: MemoryPr,
    pub effect: PendingMemoryMutationEffect,
}

/// Roll-up summary of one agent run for the Black Box run list.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentRunSummary {
    pub run_id: String,
    pub first_tool: Option<String>,
    pub event_count: i64,
    pub retrieved_count: i64,
    pub suppressed_count: i64,
    pub write_count: i64,
    pub veto_count: i64,
    pub started_at: i64,
    pub last_at: i64,
}
