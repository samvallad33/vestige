//! Backend-agnostic memory store trait and dynamic dispatch adapter.

#![allow(
    clippy::used_underscore_binding,
    reason = "trait default method stubs intentionally accept underscore-prefixed backend parameters"
)]

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use super::types::{
    ActorMutationOutcome, AgentRunSummary, BlastReport, ChainEntry, ClosedIssueNode,
    CompositionEventRecord, CompositionMemberRecord, CompositionNeighborRecord,
    CompositionOutcomeRecord, ConnectionRecord, ConnectorCursor, ConsolidationHistoryRecord,
    CoverageSnapshot, DreamHistoryRecord, DsseEnvelope, DurableCounterfactualReplay,
    DurableRetrievalReplayCapsule, DurableSignedRetrievalReceipt, DurableSynapticCapture,
    EndorsementEventRecord, FailedToolCall, FailureFeedbackReport, GitCommitNode, HandleResolution,
    HygieneSnapshot, InsightRecord, IntentionRecord, NeverComposedCandidate, OpenFailureTouching,
    PendingMemoryMutationDecision, PortableArchive, PortableImportMode, PortableImportReport,
    PortableSyncReport, PurgeReport, ReceiptAttestationStatus, ReconcileReport,
    Result as StoreResult, RetireOutcome, RetrievalReplayCapsuleDraft,
    RetrievalReplayCapsuleSummary, SignedReceiptWrite, SmartIngestResult, SourceUpsertResult,
    StateTransitionRecord, StorageError, StoredCounterfactualReplay,
    StoredReceiptAttestationVerification, StoredWalkReceipt, SynapticCaptureRequest,
    SynapticIngestOutcome, SynapticIngestRequest, TagVocabulary, TrustedSigningKey,
    WalCheckpointMode, WalCheckpointStatus, WalkReceiptHandle,
};
use crate::SchemaIntrospection;
use crate::actor::{ActorPolicySnapshot, RoleResolution};
use crate::advanced::reconsolidation::LabileCandidate;
use crate::advanced::{MergeCandidate, MergeOperation, MergePlan, MergePolicy};
use crate::codebase::anchor::{AnchorStatus, CodeAnchor};
use crate::fsrs::Rating;
use crate::intention_graph::Command;
use crate::memory::{ConsolidationResult, IngestInput, KnowledgeNode, MemoryStats, RecallInput};
use crate::neuroscience::SynapticTag;
use crate::security::SecretPolicy;
use crate::trace::{MemoryPr, MemoryPrAction, MemoryPrStatus, MemoryTraceEvent, Receipt};

#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum MemoryStoreError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error(
        "embedding model mismatch: store registered {registered_name} (dim {registered_dim},          hash {registered_hash}), embedder is {actual_name} (dim {actual_dim}, hash {actual_hash})"
    )]
    ModelMismatch {
        registered_name: String,
        registered_dim: usize,
        registered_hash: String,
        actual_name: String,
        actual_dim: usize,
        actual_hash: String,
    },
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("initialization error: {0}")]
    Init(String),
    #[error("{0}")]
    Refused(String),
    #[error("probable credential rejected: {0}")]
    SecretDetected(String),
}

impl From<StorageError> for MemoryStoreError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::NotFound(s) => Self::NotFound(s),
            StorageError::Database(s) => Self::Backend(s),
            StorageError::Io(err) => Self::Backend(err.to_string()),
            StorageError::InvalidTimestamp(s) => Self::Backend(format!("invalid timestamp: {s}")),
            StorageError::InvalidScope(s) => Self::InvalidInput(s),
            StorageError::InvalidEdge(s) => Self::InvalidInput(format!("invalid typed edge: {s}")),
            StorageError::InvalidEmbeddingProfile(s) => {
                Self::InvalidInput(format!("invalid embedding profile: {s}"))
            }
            StorageError::Init(s) => Self::Init(s),
            StorageError::Refused(s) => Self::Refused(s),
            StorageError::V3StoreNeedsMigration {
                path,
                schema_version,
                hint,
            } => Self::Init(format!(
                "v3 SQLite store at {path} (schema version {schema_version}) needs migration: {hint}"
            )),
            StorageError::SecretDetected { kinds } => Self::SecretDetected(kinds.join(", ")),
        }
    }
}

pub type MemoryStoreResult<T> = std::result::Result<T, MemoryStoreError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: Uuid,
    pub domains: Vec<String>,
    pub domain_scores: HashMap<String, f64>,
    pub content: String,
    pub node_type: String,
    pub tags: Vec<String>,
    pub embedding: Option<Vec<f32>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulingState {
    pub memory_id: Uuid,
    pub stability: f64,
    pub difficulty: f64,
    pub retrievability: f64,
    pub last_review: Option<DateTime<Utc>>,
    pub next_review: Option<DateTime<Utc>>,
    pub reps: u32,
    pub lapses: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    pub domains: Option<Vec<String>>,
    pub text: Option<String>,
    pub embedding: Option<Vec<f32>>,
    pub tags: Option<Vec<String>>,
    pub node_types: Option<Vec<String>>,
    pub limit: usize,
    pub min_retrievability: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub record: MemoryRecord,
    pub score: f64,
    pub fts_score: Option<f64>,
    pub vector_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEdge {
    pub source_id: Uuid,
    pub target_id: Uuid,
    pub edge_type: String,
    pub weight: f64,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Domain {
    pub id: String,
    pub label: String,
    pub centroid: Vec<f32>,
    pub top_terms: Vec<String>,
    pub memory_count: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct ClassificationResult {
    pub scores: HashMap<String, f64>,
    pub domains: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StoreStats {
    pub total_memories: usize,
    pub memories_with_embeddings: usize,
    pub total_edges: usize,
    pub total_domains: usize,
    pub registered_model_name: Option<String>,
    pub registered_model_dim: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HealthStatus {
    Healthy,
    Degraded { reason: String },
    Unavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSignature {
    pub name: String,
    pub dimension: usize,
    pub hash: String,
}

#[inline]
fn unimpl<T>(name: &str) -> StoreResult<T> {
    Err(StorageError::Init(format!(
        "{name} is not implemented by this backend"
    )))
}

#[inline]
fn unimpl_str<T>(name: &str) -> Result<T, String> {
    Err(format!("{name} is not implemented by this backend"))
}

#[trait_variant::make(MemoryStoreSend: Send)]
pub trait LocalMemoryStore: Sync + 'static {
    async fn init(&self) -> MemoryStoreResult<()>;
    async fn health_check(&self) -> MemoryStoreResult<HealthStatus>;
    async fn registered_model(&self) -> MemoryStoreResult<Option<ModelSignature>>;
    async fn register_model(&self, sig: &ModelSignature) -> MemoryStoreResult<()>;
    async fn insert(&self, record: &MemoryRecord) -> MemoryStoreResult<Uuid>;
    async fn get(&self, id: Uuid) -> MemoryStoreResult<Option<MemoryRecord>>;
    async fn update(&self, record: &MemoryRecord) -> MemoryStoreResult<()>;
    async fn delete(&self, id: Uuid) -> MemoryStoreResult<()>;
    async fn search_records(&self, query: &SearchQuery) -> MemoryStoreResult<Vec<SearchResult>>;
    async fn fts_search(&self, text: &str, limit: usize) -> MemoryStoreResult<Vec<SearchResult>>;
    async fn vector_search(
        &self,
        embedding: &[f32],
        limit: usize,
    ) -> MemoryStoreResult<Vec<SearchResult>>;
    async fn get_scheduling(&self, memory_id: Uuid) -> MemoryStoreResult<Option<SchedulingState>>;
    async fn update_scheduling(&self, state: &SchedulingState) -> MemoryStoreResult<()>;
    async fn get_due_memories(
        &self,
        before: DateTime<Utc>,
        limit: usize,
    ) -> MemoryStoreResult<Vec<(MemoryRecord, SchedulingState)>>;
    async fn add_edge(&self, edge: &MemoryEdge) -> MemoryStoreResult<()>;
    async fn get_edges(
        &self,
        node_id: Uuid,
        edge_type: Option<&str>,
    ) -> MemoryStoreResult<Vec<MemoryEdge>>;
    async fn remove_edge(&self, source: Uuid, target: Uuid) -> MemoryStoreResult<()>;
    async fn get_neighbors(
        &self,
        node_id: Uuid,
        depth: usize,
    ) -> MemoryStoreResult<Vec<(MemoryRecord, f64)>>;
    async fn list_domains(&self) -> MemoryStoreResult<Vec<Domain>>;
    async fn get_domain(&self, id: &str) -> MemoryStoreResult<Option<Domain>>;
    async fn upsert_domain(&self, domain: &Domain) -> MemoryStoreResult<()>;
    async fn delete_domain(&self, id: &str) -> MemoryStoreResult<()>;
    async fn classify(&self, embedding: &[f32]) -> MemoryStoreResult<Vec<(String, f64)>>;
    async fn count(&self) -> MemoryStoreResult<usize>;
    async fn get_store_stats(&self) -> MemoryStoreResult<StoreStats>;
    async fn vacuum(&self) -> MemoryStoreResult<()>;

    fn admit_projection(
        &self,
        _memory_ids: &[String],
        _target: &str,
        _region: &[u8],
    ) -> StoreResult<(String, String)> {
        unimpl("admit_projection")
    }
    fn actor_policy_snapshot(&self) -> StoreResult<ActorPolicySnapshot> {
        unimpl("actor_policy_snapshot")
    }
    fn append_mcp_call_outcome(
        &self,
        _run_id: &str,
        _tool: &str,
        _success: bool,
        _error: Option<&str>,
        _at_ms: i64,
    ) -> StoreResult<()> {
        unimpl("append_mcp_call_outcome")
    }
    fn append_trace_event(&self, _event: &MemoryTraceEvent) -> StoreResult<i64> {
        unimpl("append_trace_event")
    }
    fn apply_failure_feedback(
        &self,
        _failure_id: &str,
        _window: Duration,
    ) -> StoreResult<FailureFeedbackReport> {
        unimpl("apply_failure_feedback")
    }
    fn apply_intention_graph(
        &self,
        _scope: &str,
        _command: Command,
        _now: DateTime<Utc>,
    ) -> Result<Value, String> {
        unimpl_str("apply_intention_graph")
    }
    fn apply_tag_mutation(
        &self,
        _source_tags: &[String],
        _target_tag: &str,
        _scope: Option<&str>,
        _preview_token: &str,
        _op_type: &str,
        _reason: &str,
    ) -> StoreResult<MergeOperation> {
        unimpl("apply_tag_mutation")
    }
    fn backup_to(&self, _path: &Path) -> StoreResult<()> {
        unimpl("backup_to")
    }
    fn blast_radius(&self, _root_id: &str, _open_only: bool) -> StoreResult<BlastReport> {
        unimpl("blast_radius")
    }
    fn blast_radius_with_link_types(
        &self,
        _root_id: &str,
        _open_only: bool,
        _link_types: &[&str],
    ) -> StoreResult<BlastReport> {
        unimpl("blast_radius_with_link_types")
    }
    fn capture_synaptic_event(
        &self,
        _request: &SynapticCaptureRequest,
    ) -> StoreResult<DurableSynapticCapture> {
        unimpl("capture_synaptic_event")
    }
    fn checkpoint_wal(&self, _mode: WalCheckpointMode) -> StoreResult<WalCheckpointStatus> {
        unimpl("checkpoint_wal")
    }
    fn clear_dream_page_tags(
        &self,
        _ids: &[String],
        _started_at: DateTime<Utc>,
    ) -> StoreResult<usize> {
        unimpl("clear_dream_page_tags")
    }
    fn closed_issue_nodes(
        &self,
        _source_system: &str,
        _scope: &str,
    ) -> StoreResult<Vec<ClosedIssueNode>> {
        unimpl("closed_issue_nodes")
    }
    fn code_anchors_for_node(&self, _node_id: &str) -> StoreResult<Vec<CodeAnchor>> {
        unimpl("code_anchors_for_node")
    }
    fn code_anchors_for_nodes(
        &self,
        _node_ids: &[String],
    ) -> StoreResult<HashMap<String, Vec<CodeAnchor>>> {
        unimpl("code_anchors_for_nodes")
    }
    fn commit_intention_check(
        &self,
        _changes: &[(IntentionRecord, IntentionRecord)],
    ) -> Result<(), String> {
        unimpl_str("commit_intention_check")
    }
    fn concrete_search_filtered(
        &self,
        _query: &str,
        _limit: i32,
        _include_types: Option<&[String]>,
        _exclude_types: Option<&[String]>,
    ) -> StoreResult<Vec<crate::memory::SearchResult>> {
        unimpl("concrete_search_filtered")
    }
    fn count_memories_below_retention(&self, _threshold: f64) -> StoreResult<i64> {
        unimpl("count_memories_below_retention")
    }
    fn count_memories_since(&self, _since: DateTime<Utc>) -> StoreResult<i64> {
        unimpl("count_memories_since")
    }
    fn count_pending_memory_prs(&self) -> StoreResult<i64> {
        unimpl("count_pending_memory_prs")
    }
    fn count_suppressed(&self) -> StoreResult<usize> {
        unimpl("count_suppressed")
    }
    fn coverage_snapshot(&self) -> StoreResult<CoverageSnapshot> {
        unimpl("coverage_snapshot")
    }
    fn create_context_ablation_replay(
        &self,
        _source_receipt_id: &str,
        _withheld_slots: &[String],
    ) -> StoreResult<DurableCounterfactualReplay> {
        unimpl("create_context_ablation_replay")
    }
    fn replay_receipt(&self, _receipt_id: &str) -> StoreResult<Value> {
        unimpl("replay_receipt")
    }
    fn current_code_context_nodes(
        &self,
        _node_type: &str,
        _tag: Option<&str>,
        _scope: &str,
        _limit: i32,
    ) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("current_code_context_nodes")
    }
    fn current_code_context_scope_counts(
        &self,
        _node_type: &str,
        _tag: Option<&str>,
    ) -> StoreResult<Vec<(String, usize)>> {
        unimpl("current_code_context_scope_counts")
    }
    fn data_dir(&self) -> &Path {
        Path::new("")
    }
    fn db_path(&self) -> &Path {
        Path::new("")
    }
    fn is_strata(&self) -> bool {
        false
    }
    fn decide_memory_pr(&self, _id: &str, _action: MemoryPrAction) -> StoreResult<MemoryPr> {
        unimpl("decide_memory_pr")
    }
    fn decide_pending_memory_mutation(
        &self,
        _id: &str,
        _action: MemoryPrAction,
    ) -> StoreResult<Option<PendingMemoryMutationDecision>> {
        unimpl("decide_pending_memory_mutation")
    }
    fn delete_node(&self, _id: &str) -> StoreResult<bool> {
        unimpl("delete_node")
    }
    fn demote_memory(&self, _id: &str) -> StoreResult<KnowledgeNode> {
        unimpl("demote_memory")
    }
    fn demote_memory_as_actor(
        &self,
        _id: &str,
        _claimed_role: Option<&str>,
        _tool: &str,
    ) -> StoreResult<ActorMutationOutcome> {
        unimpl("demote_memory_as_actor")
    }
    fn due_for_review_node_ids(&self, _limit: usize) -> StoreResult<Vec<String>> {
        unimpl("due_for_review_node_ids")
    }
    fn expire_stale_reconsolidation_plans(&self) -> StoreResult<Vec<String>> {
        unimpl("expire_stale_reconsolidation_plans")
    }
    fn export_portable_archive_to_path(&self, _path: &Path) -> StoreResult<PortableArchive> {
        unimpl("export_portable_archive_to_path")
    }
    fn find_duplicate_by_canonical_hash(
        &self,
        _scope: &str,
        _content: &str,
    ) -> StoreResult<Option<String>> {
        Ok(None)
    }
    fn find_intent_record(
        &self,
        _scope: &str,
        _intent_id: &str,
    ) -> StoreResult<Option<(String, u64, String)>> {
        Ok(None)
    }
    fn get_active_intentions(&self) -> StoreResult<Vec<IntentionRecord>> {
        unimpl("get_active_intentions")
    }
    fn get_active_intentions_in_scope(&self, _scope: &str) -> StoreResult<Vec<IntentionRecord>> {
        unimpl("get_active_intentions_in_scope")
    }
    fn get_agent_run(&self, _run_id: &str) -> StoreResult<Option<AgentRunSummary>> {
        unimpl("get_agent_run")
    }
    fn get_all_connections(&self) -> StoreResult<Vec<ConnectionRecord>> {
        unimpl("get_all_connections")
    }
    fn get_all_nodes(&self, _limit: i32, _offset: i32) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("get_all_nodes")
    }
    fn get_all_nodes_in_scope(
        &self,
        _scope: &str,
        _limit: i32,
        _offset: i32,
    ) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("get_all_nodes_in_scope")
    }
    fn get_avg_retention(&self) -> StoreResult<f64> {
        unimpl("get_avg_retention")
    }
    fn get_composition_event(&self, _id: &str) -> StoreResult<Option<CompositionEventRecord>> {
        unimpl("get_composition_event")
    }
    fn get_composition_members(
        &self,
        _event_id: &str,
    ) -> StoreResult<Vec<CompositionMemberRecord>> {
        unimpl("get_composition_members")
    }
    fn get_composition_neighbors(
        &self,
        _memory_id: &str,
        _limit: i32,
    ) -> StoreResult<Vec<CompositionNeighborRecord>> {
        unimpl("get_composition_neighbors")
    }
    fn get_composition_outcomes(
        &self,
        _event_id: &str,
    ) -> StoreResult<Vec<CompositionOutcomeRecord>> {
        unimpl("get_composition_outcomes")
    }
    fn get_compositions_for_memory(
        &self,
        _memory_id: &str,
        _limit: i32,
    ) -> StoreResult<Vec<CompositionEventRecord>> {
        unimpl("get_compositions_for_memory")
    }
    fn get_connections_for_memory(&self, _memory_id: &str) -> StoreResult<Vec<ConnectionRecord>> {
        unimpl("get_connections_for_memory")
    }
    fn get_consolidation_history(
        &self,
        _limit: i32,
    ) -> StoreResult<Vec<ConsolidationHistoryRecord>> {
        unimpl("get_consolidation_history")
    }
    fn get_context_ablation_replay(
        &self,
        _replay_id: &str,
    ) -> StoreResult<Option<StoredCounterfactualReplay>> {
        unimpl("get_context_ablation_replay")
    }
    fn get_dream_history(&self, _limit: i32) -> StoreResult<Vec<DreamHistoryRecord>> {
        unimpl("get_dream_history")
    }
    fn get_insights(&self, _limit: i32) -> StoreResult<Vec<InsightRecord>> {
        unimpl("get_insights")
    }
    fn get_intention(&self, _id: &str) -> StoreResult<Option<IntentionRecord>> {
        unimpl("get_intention")
    }
    fn get_intentions_by_status(&self, _status: &str) -> StoreResult<Vec<IntentionRecord>> {
        unimpl("get_intentions_by_status")
    }
    fn get_last_consolidation(&self) -> StoreResult<Option<DateTime<Utc>>> {
        unimpl("get_last_consolidation")
    }
    fn get_last_dream(&self) -> StoreResult<Option<DateTime<Utc>>> {
        unimpl("get_last_dream")
    }
    fn get_memory_pr(&self, _id: &str) -> StoreResult<Option<MemoryPr>> {
        unimpl("get_memory_pr")
    }
    fn get_memory_subgraph(
        &self,
        _center_id: &str,
        _depth: u32,
        _max_nodes: usize,
    ) -> StoreResult<(Vec<KnowledgeNode>, Vec<ConnectionRecord>)> {
        unimpl("get_memory_subgraph")
    }
    fn get_merge_operation(&self, _operation_id: &str) -> StoreResult<Option<MergeOperation>> {
        unimpl("get_merge_operation")
    }
    fn get_merge_policy(&self) -> StoreResult<MergePolicy> {
        unimpl("get_merge_policy")
    }
    fn get_most_connected_memory(&self) -> StoreResult<Option<String>> {
        unimpl("get_most_connected_memory")
    }
    fn get_never_composed_candidates(
        &self,
        _limit: i32,
        _tag_filter: Option<&[String]>,
    ) -> StoreResult<Vec<NeverComposedCandidate>> {
        unimpl("get_never_composed_candidates")
    }
    fn get_never_composed_candidates_in_scope(
        &self,
        _limit: i32,
        _tag_filter: Option<&[String]>,
        _scope: Option<&str>,
    ) -> StoreResult<Vec<NeverComposedCandidate>> {
        unimpl("get_never_composed_candidates_in_scope")
    }
    fn get_node(&self, _id: &str) -> StoreResult<Option<KnowledgeNode>> {
        unimpl("get_node")
    }
    fn get_overdue_intentions(&self) -> StoreResult<Vec<IntentionRecord>> {
        unimpl("get_overdue_intentions")
    }
    fn get_receipt(&self, _receipt_id: &str) -> StoreResult<Option<Receipt>> {
        unimpl("get_receipt")
    }
    fn get_receipt_attestation_envelope(
        &self,
        _receipt_id: &str,
    ) -> StoreResult<Option<DsseEnvelope>> {
        unimpl("get_receipt_attestation_envelope")
    }
    fn get_recent_composition_events(
        &self,
        _limit: i32,
    ) -> StoreResult<Vec<CompositionEventRecord>> {
        unimpl("get_recent_composition_events")
    }
    fn get_recent_composition_events_page(
        &self,
        _limit: i32,
        _offset: i32,
    ) -> StoreResult<Vec<CompositionEventRecord>> {
        unimpl("get_recent_composition_events_page")
    }
    fn get_recent_connections(&self, _limit: usize) -> StoreResult<Vec<ConnectionRecord>> {
        unimpl("get_recent_connections")
    }
    fn get_recent_state_transitions(&self, _limit: i32) -> StoreResult<Vec<StateTransitionRecord>> {
        unimpl("get_recent_state_transitions")
    }
    fn get_retention_distribution(&self) -> StoreResult<Vec<(String, i64)>> {
        unimpl("get_retention_distribution")
    }
    fn get_retention_trend(&self) -> StoreResult<String> {
        unimpl("get_retention_trend")
    }
    fn get_retrieval_replay_capsule(
        &self,
        _source_receipt_id: &str,
    ) -> StoreResult<Option<RetrievalReplayCapsuleSummary>> {
        unimpl("get_retrieval_replay_capsule")
    }
    fn get_review_queue(&self, _limit: i32) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("get_review_queue")
    }
    fn get_state_transitions(
        &self,
        _memory_id: &str,
        _limit: i32,
    ) -> StoreResult<Vec<StateTransitionRecord>> {
        unimpl("get_state_transitions")
    }
    fn get_stats(&self) -> StoreResult<MemoryStats> {
        unimpl("get_stats")
    }
    fn get_trace(&self, _run_id: &str) -> StoreResult<Vec<MemoryTraceEvent>> {
        unimpl("get_trace")
    }
    fn get_walk_receipt(&self, _receipt_id: &str) -> StoreResult<Option<StoredWalkReceipt>> {
        unimpl("get_walk_receipt")
    }
    fn git_commit_nodes(&self, _limit: usize) -> StoreResult<Vec<GitCommitNode>> {
        unimpl("git_commit_nodes")
    }
    fn grant_actor_role(
        &self,
        _actor_did: &str,
        _role: &str,
        _note: Option<&str>,
    ) -> StoreResult<u64> {
        unimpl("grant_actor_role")
    }
    fn hybrid_search(
        &self,
        _query: &str,
        _limit: i32,
        _keyword_weight: f32,
        _semantic_weight: f32,
    ) -> StoreResult<Vec<crate::memory::SearchResult>> {
        unimpl("hybrid_search")
    }
    fn hybrid_search_filtered(
        &self,
        _query: &str,
        _limit: i32,
        _keyword_weight: f32,
        _semantic_weight: f32,
        _include_types: Option<&[String]>,
        _exclude_types: Option<&[String]>,
    ) -> StoreResult<Vec<crate::memory::SearchResult>> {
        unimpl("hybrid_search_filtered")
    }
    fn hygiene_snapshot(&self, _scope: Option<&str>) -> StoreResult<HygieneSnapshot> {
        unimpl("hygiene_snapshot")
    }
    fn import_portable_archive(
        &self,
        _archive: &PortableArchive,
        _mode: PortableImportMode,
    ) -> StoreResult<PortableImportReport> {
        unimpl("import_portable_archive")
    }
    fn import_portable_archive_from_path(
        &self,
        _path: &Path,
        _mode: PortableImportMode,
    ) -> StoreResult<PortableImportReport> {
        unimpl("import_portable_archive_from_path")
    }
    fn ingest(&self, _input: IngestInput) -> StoreResult<KnowledgeNode> {
        unimpl("ingest")
    }
    fn ingest_in_scope(&self, _input: IngestInput, _scope: &str) -> StoreResult<KnowledgeNode> {
        unimpl("ingest_in_scope")
    }
    fn ingest_in_scope_with_secret_policy(
        &self,
        _input: IngestInput,
        _scope: &str,
        _policy: SecretPolicy,
    ) -> StoreResult<KnowledgeNode> {
        unimpl("ingest_in_scope_with_secret_policy")
    }
    fn ingest_with_secret_policy(
        &self,
        _input: IngestInput,
        _policy: SecretPolicy,
    ) -> StoreResult<KnowledgeNode> {
        unimpl("ingest_with_secret_policy")
    }
    fn is_strata_log(&self) -> bool {
        false
    }
    fn intention_memory_snapshot(
        &self,
        _scope: &str,
        _memory_id: &str,
        _now: DateTime<Utc>,
    ) -> Result<Value, String> {
        unimpl_str("intention_memory_snapshot")
    }
    fn last_backup_timestamp(&self) -> Option<DateTime<Utc>> {
        None
    }
    fn last_session_failed_calls(&self, _run_id: Option<&str>) -> StoreResult<Vec<FailedToolCall>> {
        unimpl("last_session_failed_calls")
    }
    fn latest_receipt_chain_entry(&self) -> StoreResult<Option<ChainEntry>> {
        unimpl("latest_receipt_chain_entry")
    }
    fn latest_receipt_id_for_node(&self, _node_id: &str) -> Option<String> {
        None
    }
    fn link_receipt_to_run(&self, _receipt_id: &str, _run_id: &str) -> StoreResult<bool> {
        unimpl("link_receipt_to_run")
    }
    fn list_agent_runs(&self, _limit: usize) -> StoreResult<Vec<AgentRunSummary>> {
        unimpl("list_agent_runs")
    }
    fn list_endorsement_events(
        &self,
        _memory_id: Option<&str>,
        _actor_did: Option<&str>,
        _limit: usize,
    ) -> StoreResult<Vec<EndorsementEventRecord>> {
        unimpl("list_endorsement_events")
    }
    fn list_memory_prs(
        &self,
        _status: Option<MemoryPrStatus>,
        _limit: usize,
    ) -> StoreResult<Vec<MemoryPr>> {
        unimpl("list_memory_prs")
    }
    fn list_merge_operations(&self, _limit: usize) -> StoreResult<Vec<MergeOperation>> {
        unimpl("list_merge_operations")
    }
    fn list_receipts(&self, _limit: usize) -> StoreResult<Vec<Receipt>> {
        unimpl("list_receipts")
    }
    fn list_receipts_for_run(&self, _run_id: &str, _limit: usize) -> StoreResult<Vec<Receipt>> {
        unimpl("list_receipts_for_run")
    }
    fn list_reconsolidation_plans(&self, _limit: usize) -> StoreResult<Vec<(MergePlan, String)>> {
        unimpl("list_reconsolidation_plans")
    }
    fn list_tag_operations(
        &self,
        _limit: usize,
        _scope: Option<&str>,
    ) -> StoreResult<Vec<MergeOperation>> {
        unimpl("list_tag_operations")
    }
    fn load_active_synaptic_tags(&self) -> StoreResult<Vec<SynapticTag>> {
        unimpl("load_active_synaptic_tags")
    }
    fn lowest_retention_nodes(&self, _limit: usize) -> StoreResult<Vec<(String, f64)>> {
        unimpl("lowest_retention_nodes")
    }
    fn maintain_gc_batch(
        &self,
        _limit: usize,
        _after: Option<&str>,
        _budget_ms: u64,
        _dry_run: bool,
        _min_retention: f64,
        _max_age_days: Option<u64>,
    ) -> StoreResult<Value> {
        unimpl("maintain_gc_batch")
    }
    fn maintain_lifecycle_batch(
        &self,
        _limit: usize,
        _after: Option<&str>,
        _budget_ms: u64,
        _dry_run: bool,
    ) -> StoreResult<Value> {
        unimpl("maintain_lifecycle_batch")
    }
    fn maintain_log_batch(&self, _limit: usize, _dry_run: bool) -> StoreResult<Value> {
        unimpl("maintain_log_batch")
    }
    fn maintenance_memory_page(
        &self,
        _limit: usize,
        _after: Option<&str>,
        _scope: &str,
    ) -> StoreResult<(Vec<crate::KnowledgeNode>, bool)> {
        unimpl("maintenance_memory_page")
    }
    fn mark_reviewed(&self, _id: &str, _rating: Rating) -> StoreResult<KnowledgeNode> {
        unimpl("mark_reviewed")
    }
    fn merge_candidates(
        &self,
        _policy: MergePolicy,
        _limit: usize,
        _tag_filter: &[String],
    ) -> StoreResult<Vec<MergeCandidate>> {
        unimpl("merge_candidates")
    }
    fn merge_undo(&self, _op_id: &str) -> StoreResult<MergeOperation> {
        unimpl("merge_undo")
    }
    fn node_effect_seq(&self, _node_id: &str) -> Option<u64> {
        None
    }
    fn node_is_in_scope(&self, _id: &str, _scope: &str) -> StoreResult<bool> {
        unimpl("node_is_in_scope")
    }
    fn open_failures_touching(
        &self,
        _changed_files: &[String],
    ) -> StoreResult<Vec<OpenFailureTouching>> {
        unimpl("open_failures_touching")
    }
    fn preview_tag_mutation(
        &self,
        _source_tags: &[String],
        _target_tag: &str,
        _scope: Option<&str>,
    ) -> StoreResult<serde_json::Value> {
        unimpl("preview_tag_mutation")
    }
    fn process_actor_did(&self) -> Option<String> {
        None
    }
    fn process_synaptic_ingest(
        &self,
        _request: &SynapticIngestRequest,
    ) -> StoreResult<SynapticIngestOutcome> {
        unimpl("process_synaptic_ingest")
    }
    fn projection_candidates(
        &self,
        _scope: &str,
        _min_retention: f64,
        _limit: i32,
    ) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("projection_candidates")
    }
    fn promote_memory(&self, _id: &str) -> StoreResult<KnowledgeNode> {
        unimpl("promote_memory")
    }
    fn promote_memory_as_actor(
        &self,
        _id: &str,
        _claimed_role: Option<&str>,
        _tool: &str,
    ) -> StoreResult<ActorMutationOutcome> {
        unimpl("promote_memory_as_actor")
    }
    fn apply_salience_change(
        &self,
        _change: &crate::advanced::retroactive_backfill::SalienceChange,
    ) -> StoreResult<Option<Value>> {
        Err(StorageError::Refused(
            "backfill is not supported by this backend".into(),
        ))
    }
    fn salience_receipts(&self) -> StoreResult<Vec<Value>> {
        Ok(Vec::new())
    }
    fn undo_salience_change(&self, _receipt_id: &str) -> StoreResult<Value> {
        Err(StorageError::Refused(
            "backfill undo is not supported by this backend".into(),
        ))
    }
    fn promote_memory_backfill(&self, _id: &str) -> StoreResult<KnowledgeNode> {
        unimpl("promote_memory_backfill")
    }
    fn prune_agent_traces(&self) -> StoreResult<i64> {
        unimpl("prune_agent_traces")
    }
    fn purge_node(&self, _id: &str, _reason: Option<&str>) -> StoreResult<PurgeReport> {
        unimpl("purge_node")
    }
    fn query_time_range(
        &self,
        _start: Option<DateTime<Utc>>,
        _end: Option<DateTime<Utc>>,
        _limit: i32,
        _node_type: Option<&str>,
        _tags: Option<&[String]>,
    ) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("query_time_range")
    }
    fn recall(&self, _input: RecallInput) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("recall")
    }
    fn receipt_attestation_status(
        &self,
        _receipt_id: &str,
    ) -> StoreResult<Option<ReceiptAttestationStatus>> {
        unimpl("receipt_attestation_status")
    }
    fn record_anchor_verification(
        &self,
        _anchor_id: &str,
        _status: AnchorStatus,
        _checked_at: DateTime<Utc>,
    ) -> StoreResult<()> {
        unimpl("record_anchor_verification")
    }
    fn record_batch_retrieval(&self, _ids: &[&str]) -> StoreResult<()> {
        unimpl("record_batch_retrieval")
    }
    fn record_code_anchors(&self, _anchors: &[CodeAnchor]) -> StoreResult<usize> {
        unimpl("record_code_anchors")
    }
    fn record_composition_outcome(&self, _outcome: &CompositionOutcomeRecord) -> StoreResult<()> {
        unimpl("record_composition_outcome")
    }
    fn record_memory_access(&self, _memory_id: &str) -> StoreResult<()> {
        unimpl("record_memory_access")
    }
    fn record_intent_entry(
        &self,
        _scope: &str,
        _intent_id: &str,
        _node_id: &str,
        _effect_seq: u64,
        _response_digest: &str,
    ) -> StoreResult<()> {
        Ok(())
    }
    fn record_reinforce_endorsement(
        &self,
        _id: &str,
        _claimed_role: Option<&str>,
        _tool: &str,
    ) -> StoreResult<ActorMutationOutcome> {
        unimpl("record_reinforce_endorsement")
    }
    fn registered_receipt_signing_key(
        &self,
        _key_id: &str,
    ) -> StoreResult<Option<TrustedSigningKey>> {
        unimpl("registered_receipt_signing_key")
    }
    fn release_quarantine(&self, _id: &str) -> StoreResult<KnowledgeNode> {
        unimpl("release_quarantine")
    }
    fn replace_code_anchors(
        &self,
        _node_id: &str,
        _scope: &str,
        _anchors: &[CodeAnchor],
    ) -> StoreResult<usize> {
        unimpl("replace_code_anchors")
    }
    fn replay_intention_graph(&self, _scope: &str) -> Result<Value, String> {
        unimpl_str("replay_intention_graph")
    }
    fn resolve_actor_role(
        &self,
        _claimed_role: Option<&str>,
    ) -> StoreResult<(String, RoleResolution)> {
        unimpl("resolve_actor_role")
    }
    fn resolve_commit_sha_root(&self, _sha_prefix: &str) -> StoreResult<Option<String>> {
        unimpl("resolve_commit_sha_root")
    }
    fn resolve_handle(&self, _query: &str) -> HandleResolution {
        HandleResolution {
            kind: super::types::HandleKind::Unknown,
            ids: Vec::new(),
            exact: false,
            candidates: Vec::new(),
            handle_required: Some("resolve_handle is not implemented by this backend".to_string()),
        }
    }
    fn retire_affected(&self, ids: &[&str], _reason: &str) -> Vec<RetireOutcome> {
        ids.iter()
            .map(|id| RetireOutcome {
                id: (*id).to_string(),
                suppressed: false,
                suppression_count: 0,
                error: Some("retire_affected is not implemented by this backend".to_string()),
            })
            .collect()
    }
    fn reverse_suppression(&self, _id: &str, _labile_hours: i64) -> StoreResult<KnowledgeNode> {
        unimpl("reverse_suppression")
    }
    fn run_consolidation(&self) -> StoreResult<ConsolidationResult> {
        unimpl("run_consolidation")
    }
    fn save_composition(
        &self,
        _event: &CompositionEventRecord,
        _members: &[CompositionMemberRecord],
        _outcomes: &[CompositionOutcomeRecord],
    ) -> StoreResult<()> {
        unimpl("save_composition")
    }
    fn save_connection(&self, _connection: &ConnectionRecord) -> StoreResult<()> {
        unimpl("save_connection")
    }
    fn save_connections(&self, connections: &[ConnectionRecord]) -> StoreResult<Option<String>> {
        for connection in connections {
            self.save_connection(connection)?;
        }
        Ok(None)
    }
    fn save_counterfactual_replay_receipt(
        &self,
        _replay_id: &str,
        _receipt: &Receipt,
        _run_id: Option<&str>,
        _tool: Option<&str>,
    ) -> StoreResult<()> {
        unimpl("save_counterfactual_replay_receipt")
    }
    fn save_dream_history(&self, _record: &DreamHistoryRecord) -> StoreResult<i64> {
        unimpl("save_dream_history")
    }
    fn save_insight(&self, _insight: &InsightRecord) -> StoreResult<()> {
        unimpl("save_insight")
    }
    fn save_intention(&self, _intention: &IntentionRecord) -> StoreResult<()> {
        unimpl("save_intention")
    }
    fn save_memory_pr(&self, _pr: &MemoryPr) -> StoreResult<()> {
        unimpl("save_memory_pr")
    }
    fn save_receipt(
        &self,
        _receipt: &Receipt,
        _run_id: Option<&str>,
        _tool: Option<&str>,
        _query: Option<&str>,
    ) -> StoreResult<()> {
        unimpl("save_receipt")
    }
    fn save_retrieval_receipt_with_replay_capsule(
        &self,
        _receipt: &Receipt,
        _run_id: Option<&str>,
        _tool: Option<&str>,
        _draft: &RetrievalReplayCapsuleDraft,
    ) -> StoreResult<DurableRetrievalReplayCapsule> {
        unimpl("save_retrieval_receipt_with_replay_capsule")
    }
    fn save_signed_retrieval_receipt_with_replay_capsule_atomic(
        &self,
        _write: SignedReceiptWrite<'_>,
        _draft: &RetrievalReplayCapsuleDraft,
    ) -> StoreResult<DurableSignedRetrievalReceipt> {
        unimpl("save_signed_retrieval_receipt_with_replay_capsule_atomic")
    }
    fn save_synaptic_tag(&self, _tag: &SynapticTag) -> StoreResult<String> {
        unimpl("save_synaptic_tag")
    }
    fn save_walk_receipt(
        &self,
        _canonical_json: &str,
        _params: &Value,
    ) -> StoreResult<WalkReceiptHandle> {
        unimpl("save_walk_receipt")
    }
    fn schema_introspection(&self) -> StoreResult<SchemaIntrospection> {
        unimpl("schema_introspection")
    }
    fn search(&self, _query: &str, _limit: i32) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("search")
    }
    fn set_created_at(&self, _id: &str, _when: DateTime<Utc>) -> StoreResult<()> {
        unimpl("set_created_at")
    }
    fn set_merge_policy(&self, _policy: crate::advanced::MergePolicy) -> StoreResult<()> {
        unimpl("set_merge_policy")
    }
    fn set_process_actor(&self, _did: &str) -> StoreResult<()> {
        unimpl("set_process_actor")
    }
    fn set_protected(&self, _id: &str, _protected: bool) -> StoreResult<()> {
        unimpl("set_protected")
    }
    fn sidecar_dir(&self, name: &str) -> PathBuf {
        self.data_dir().join(name)
    }
    fn register_receipt_signing_key(&self, _key: &TrustedSigningKey) -> StoreResult<bool> {
        unimpl("register_receipt_signing_key")
    }
    fn export_portable_archive(&self) -> StoreResult<PortableArchive> {
        unimpl("export_portable_archive")
    }
    fn reconcile_source_tombstones(
        &self,
        _source_system: &str,
        _scope: &str,
        _live_ids: &[String],
    ) -> StoreResult<ReconcileReport> {
        unimpl("reconcile_source_tombstones")
    }
    fn get_connector_cursor(
        &self,
        _source_system: &str,
        _scope: &str,
    ) -> StoreResult<ConnectorCursor> {
        unimpl("get_connector_cursor")
    }
    fn save_connector_cursor(&self, _cursor: &ConnectorCursor) -> StoreResult<()> {
        unimpl("save_connector_cursor")
    }
    fn dream_compile_candidates(
        &self,
        _scope: &str,
        _limit: usize,
    ) -> StoreResult<Vec<KnowledgeNode>> {
        unimpl("dream_compile_candidates")
    }
    fn strengthen_connection(
        &self,
        _source_id: &str,
        _target_id: &str,
        _boost: f64,
    ) -> StoreResult<bool> {
        unimpl("strengthen_connection")
    }
    fn run_rac1_cascade_sweep(&self) -> StoreResult<(usize, usize)> {
        unimpl("run_rac1_cascade_sweep")
    }
    fn smart_ingest_excluding_in_scope_with_secret_policy_and_labile(
        &self,
        _input: IngestInput,
        _scope: &str,
        _excluded_node_ids: &[String],
        _policy: SecretPolicy,
        _labile: &[LabileCandidate],
    ) -> StoreResult<SmartIngestResult> {
        unimpl("smart_ingest_excluding_in_scope_with_secret_policy_and_labile")
    }
    fn snooze_intention(&self, _id: &str, _until: DateTime<Utc>) -> StoreResult<bool> {
        unimpl("snooze_intention")
    }
    fn state_distribution(&self) -> StoreResult<(i64, i64, i64, i64)> {
        unimpl("state_distribution")
    }
    fn superseded_node_ids(&self) -> StoreResult<HashSet<String>> {
        unimpl("superseded_node_ids")
    }
    fn supersession_pairs(&self) -> StoreResult<Vec<(String, String)>> {
        unimpl("supersession_pairs")
    }
    fn suppress_memory(&self, _id: &str) -> StoreResult<KnowledgeNode> {
        unimpl("suppress_memory")
    }
    fn sync_portable_archive_cloud(
        &self,
        _endpoint: &str,
        _sync_key: &str,
        _encryption_key: Option<String>,
    ) -> StoreResult<PortableSyncReport> {
        unimpl("sync_portable_archive_cloud")
    }
    fn sync_portable_archive_file(&self, _path: &Path) -> StoreResult<PortableSyncReport> {
        unimpl("sync_portable_archive_file")
    }
    fn tag_vocabulary(&self, _scope: Option<&str>) -> StoreResult<TagVocabulary> {
        unimpl("tag_vocabulary")
    }
    fn undo_tag_mutation(&self, _operation_id: &str) -> StoreResult<MergeOperation> {
        unimpl("undo_tag_mutation")
    }
    fn update_intention_status(&self, _id: &str, _status: &str) -> StoreResult<bool> {
        unimpl("update_intention_status")
    }
    fn update_memory_state(
        &self,
        _memory_id: &str,
        _new_state: &str,
        _reason: &str,
    ) -> StoreResult<bool> {
        unimpl("update_memory_state")
    }
    fn update_node_content(&self, _id: &str, _new_content: &str) -> StoreResult<()> {
        unimpl("update_node_content")
    }
    fn upsert_by_source(&self, _input: IngestInput) -> StoreResult<SourceUpsertResult> {
        unimpl("upsert_by_source")
    }
    fn verify_stored_receipt_attestation(
        &self,
        _receipt_id: &str,
    ) -> StoreResult<Option<StoredReceiptAttestationVerification>> {
        unimpl("verify_stored_receipt_attestation")
    }
}

pub type BoxedStoreFuture<'a, T> = Pin<Box<dyn Future<Output = MemoryStoreResult<T>> + Send + 'a>>;

macro_rules! impl_dyn_memory_store {
    ($(fn $name:ident(&self $(, $arg:ident : $arg_ty:ty)*) $(-> $ret:ty)?;)*) => {
        pub trait MemoryStore: Send + Sync + 'static {
            fn init(&self) -> BoxedStoreFuture<'_, ()>;
            fn health_check(&self) -> BoxedStoreFuture<'_, HealthStatus>;
            fn registered_model(&self) -> BoxedStoreFuture<'_, Option<ModelSignature>>;
            fn register_model<'a>(&'a self, sig: &'a ModelSignature) -> BoxedStoreFuture<'a, ()>;
            fn insert<'a>(&'a self, record: &'a MemoryRecord) -> BoxedStoreFuture<'a, Uuid>;
            fn get(&self, id: Uuid) -> BoxedStoreFuture<'_, Option<MemoryRecord>>;
            fn update<'a>(&'a self, record: &'a MemoryRecord) -> BoxedStoreFuture<'a, ()>;
            fn delete(&self, id: Uuid) -> BoxedStoreFuture<'_, ()>;
            fn search_records<'a>(&'a self, query: &'a SearchQuery) -> BoxedStoreFuture<'a, Vec<SearchResult>>;
            fn fts_search<'a>(&'a self, text: &'a str, limit: usize) -> BoxedStoreFuture<'a, Vec<SearchResult>>;
            fn vector_search<'a>(&'a self, embedding: &'a [f32], limit: usize) -> BoxedStoreFuture<'a, Vec<SearchResult>>;
            fn get_scheduling(&self, memory_id: Uuid) -> BoxedStoreFuture<'_, Option<SchedulingState>>;
            fn update_scheduling<'a>(&'a self, state: &'a SchedulingState) -> BoxedStoreFuture<'a, ()>;
            fn get_due_memories(&self, before: DateTime<Utc>, limit: usize) -> BoxedStoreFuture<'_, Vec<(MemoryRecord, SchedulingState)>>;
            fn add_edge<'a>(&'a self, edge: &'a MemoryEdge) -> BoxedStoreFuture<'a, ()>;
            fn get_edges<'a>(&'a self, node_id: Uuid, edge_type: Option<&'a str>) -> BoxedStoreFuture<'a, Vec<MemoryEdge>>;
            fn remove_edge(&self, source: Uuid, target: Uuid) -> BoxedStoreFuture<'_, ()>;
            fn get_neighbors(&self, node_id: Uuid, depth: usize) -> BoxedStoreFuture<'_, Vec<(MemoryRecord, f64)>>;
            fn list_domains(&self) -> BoxedStoreFuture<'_, Vec<Domain>>;
            fn get_domain<'a>(&'a self, id: &'a str) -> BoxedStoreFuture<'a, Option<Domain>>;
            fn upsert_domain<'a>(&'a self, domain: &'a Domain) -> BoxedStoreFuture<'a, ()>;
            fn delete_domain<'a>(&'a self, id: &'a str) -> BoxedStoreFuture<'a, ()>;
            fn classify<'a>(&'a self, embedding: &'a [f32]) -> BoxedStoreFuture<'a, Vec<(String, f64)>>;
            fn count(&self) -> BoxedStoreFuture<'_, usize>;
            fn get_store_stats(&self) -> BoxedStoreFuture<'_, StoreStats>;
            fn vacuum(&self) -> BoxedStoreFuture<'_, ()>;
            $(fn $name(&self $(, $arg: $arg_ty)*) $(-> $ret)?;)*
        }

        impl<T: MemoryStoreSend> MemoryStore for T {
            fn init(&self) -> BoxedStoreFuture<'_, ()> { Box::pin(<T as MemoryStoreSend>::init(self)) }
            fn health_check(&self) -> BoxedStoreFuture<'_, HealthStatus> { Box::pin(<T as MemoryStoreSend>::health_check(self)) }
            fn registered_model(&self) -> BoxedStoreFuture<'_, Option<ModelSignature>> { Box::pin(<T as MemoryStoreSend>::registered_model(self)) }
            fn register_model<'a>(&'a self, sig: &'a ModelSignature) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::register_model(self, sig)) }
            fn insert<'a>(&'a self, record: &'a MemoryRecord) -> BoxedStoreFuture<'a, Uuid> { Box::pin(<T as MemoryStoreSend>::insert(self, record)) }
            fn get(&self, id: Uuid) -> BoxedStoreFuture<'_, Option<MemoryRecord>> { Box::pin(<T as MemoryStoreSend>::get(self, id)) }
            fn update<'a>(&'a self, record: &'a MemoryRecord) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::update(self, record)) }
            fn delete(&self, id: Uuid) -> BoxedStoreFuture<'_, ()> { Box::pin(<T as MemoryStoreSend>::delete(self, id)) }
            fn search_records<'a>(&'a self, query: &'a SearchQuery) -> BoxedStoreFuture<'a, Vec<SearchResult>> { Box::pin(<T as MemoryStoreSend>::search_records(self, query)) }
            fn fts_search<'a>(&'a self, text: &'a str, limit: usize) -> BoxedStoreFuture<'a, Vec<SearchResult>> { Box::pin(<T as MemoryStoreSend>::fts_search(self, text, limit)) }
            fn vector_search<'a>(&'a self, embedding: &'a [f32], limit: usize) -> BoxedStoreFuture<'a, Vec<SearchResult>> { Box::pin(<T as MemoryStoreSend>::vector_search(self, embedding, limit)) }
            fn get_scheduling(&self, memory_id: Uuid) -> BoxedStoreFuture<'_, Option<SchedulingState>> { Box::pin(<T as MemoryStoreSend>::get_scheduling(self, memory_id)) }
            fn update_scheduling<'a>(&'a self, state: &'a SchedulingState) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::update_scheduling(self, state)) }
            fn get_due_memories(&self, before: DateTime<Utc>, limit: usize) -> BoxedStoreFuture<'_, Vec<(MemoryRecord, SchedulingState)>> { Box::pin(<T as MemoryStoreSend>::get_due_memories(self, before, limit)) }
            fn add_edge<'a>(&'a self, edge: &'a MemoryEdge) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::add_edge(self, edge)) }
            fn get_edges<'a>(&'a self, node_id: Uuid, edge_type: Option<&'a str>) -> BoxedStoreFuture<'a, Vec<MemoryEdge>> { Box::pin(<T as MemoryStoreSend>::get_edges(self, node_id, edge_type)) }
            fn remove_edge(&self, source: Uuid, target: Uuid) -> BoxedStoreFuture<'_, ()> { Box::pin(<T as MemoryStoreSend>::remove_edge(self, source, target)) }
            fn get_neighbors(&self, node_id: Uuid, depth: usize) -> BoxedStoreFuture<'_, Vec<(MemoryRecord, f64)>> { Box::pin(<T as MemoryStoreSend>::get_neighbors(self, node_id, depth)) }
            fn list_domains(&self) -> BoxedStoreFuture<'_, Vec<Domain>> { Box::pin(<T as MemoryStoreSend>::list_domains(self)) }
            fn get_domain<'a>(&'a self, id: &'a str) -> BoxedStoreFuture<'a, Option<Domain>> { Box::pin(<T as MemoryStoreSend>::get_domain(self, id)) }
            fn upsert_domain<'a>(&'a self, domain: &'a Domain) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::upsert_domain(self, domain)) }
            fn delete_domain<'a>(&'a self, id: &'a str) -> BoxedStoreFuture<'a, ()> { Box::pin(<T as MemoryStoreSend>::delete_domain(self, id)) }
            fn classify<'a>(&'a self, embedding: &'a [f32]) -> BoxedStoreFuture<'a, Vec<(String, f64)>> { Box::pin(<T as MemoryStoreSend>::classify(self, embedding)) }
            fn count(&self) -> BoxedStoreFuture<'_, usize> { Box::pin(<T as MemoryStoreSend>::count(self)) }
            fn get_store_stats(&self) -> BoxedStoreFuture<'_, StoreStats> { Box::pin(<T as MemoryStoreSend>::get_store_stats(self)) }
            fn vacuum(&self) -> BoxedStoreFuture<'_, ()> { Box::pin(<T as MemoryStoreSend>::vacuum(self)) }
            $(fn $name(&self $(, $arg: $arg_ty)*) $(-> $ret)? { <T as MemoryStoreSend>::$name(self $(, $arg)*) })*
        }
    };
}

impl_dyn_memory_store! {
    fn admit_projection(&self, memory_ids: &[String], target: &str, region: &[u8]) -> StoreResult<(String, String)>;
    fn actor_policy_snapshot(&self) -> StoreResult<ActorPolicySnapshot>;
    fn append_mcp_call_outcome(&self, run_id: &str, tool: &str, success: bool, error: Option<&str>, at_ms: i64) -> StoreResult<()>;
    fn append_trace_event(&self, event: &MemoryTraceEvent) -> StoreResult<i64>;
    fn apply_failure_feedback(&self, failure_id: &str, window: Duration) -> StoreResult<FailureFeedbackReport>;
    fn apply_intention_graph(&self, scope: &str, command: Command, now: DateTime<Utc>) -> Result<Value, String>;
    fn apply_tag_mutation(&self, source_tags: &[String], target_tag: &str, scope: Option<&str>, preview_token: &str, op_type: &str, reason: &str) -> StoreResult<MergeOperation>;
    fn backup_to(&self, path: &Path) -> StoreResult<()>;
    fn blast_radius(&self, root_id: &str, open_only: bool) -> StoreResult<BlastReport>;
    fn blast_radius_with_link_types(&self, root_id: &str, open_only: bool, link_types: &[&str]) -> StoreResult<BlastReport>;
    fn capture_synaptic_event(&self, request: &SynapticCaptureRequest) -> StoreResult<DurableSynapticCapture>;
    fn checkpoint_wal(&self, mode: WalCheckpointMode) -> StoreResult<WalCheckpointStatus>;
    fn clear_dream_page_tags(&self, ids: &[String], started_at: DateTime<Utc>) -> StoreResult<usize>;
    fn closed_issue_nodes(&self, source_system: &str, scope: &str) -> StoreResult<Vec<ClosedIssueNode>>;
    fn code_anchors_for_node(&self, node_id: &str) -> StoreResult<Vec<CodeAnchor>>;
    fn code_anchors_for_nodes(&self, node_ids: &[String]) -> StoreResult<HashMap<String, Vec<CodeAnchor>>>;
    fn commit_intention_check(&self, changes: &[(IntentionRecord, IntentionRecord)]) -> Result<(), String>;
    fn concrete_search_filtered(&self, query: &str, limit: i32, include_types: Option<&[String]>, exclude_types: Option<&[String]>) -> StoreResult<Vec<crate::memory::SearchResult>>;
    fn count_memories_below_retention(&self, threshold: f64) -> StoreResult<i64>;
    fn count_memories_since(&self, since: DateTime<Utc>) -> StoreResult<i64>;
    fn count_pending_memory_prs(&self) -> StoreResult<i64>;
    fn count_suppressed(&self) -> StoreResult<usize>;
    fn coverage_snapshot(&self) -> StoreResult<CoverageSnapshot>;
    fn create_context_ablation_replay(&self, source_receipt_id: &str, withheld_slots: &[String]) -> StoreResult<DurableCounterfactualReplay>;
    fn replay_receipt(&self, receipt_id: &str) -> StoreResult<Value>;
    fn current_code_context_nodes(&self, node_type: &str, tag: Option<&str>, scope: &str, limit: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn current_code_context_scope_counts(&self, node_type: &str, tag: Option<&str>) -> StoreResult<Vec<(String, usize)>>;
    fn data_dir(&self) -> &Path;
    fn db_path(&self) -> &Path;
    fn is_strata(&self) -> bool;
    fn decide_memory_pr(&self, id: &str, action: MemoryPrAction) -> StoreResult<MemoryPr>;
    fn decide_pending_memory_mutation(&self, id: &str, action: MemoryPrAction) -> StoreResult<Option<PendingMemoryMutationDecision>>;
    fn delete_node(&self, id: &str) -> StoreResult<bool>;
    fn demote_memory(&self, id: &str) -> StoreResult<KnowledgeNode>;
    fn demote_memory_as_actor(&self, id: &str, claimed_role: Option<&str>, tool: &str) -> StoreResult<ActorMutationOutcome>;
    fn due_for_review_node_ids(&self, limit: usize) -> StoreResult<Vec<String>>;
    fn expire_stale_reconsolidation_plans(&self) -> StoreResult<Vec<String>>;
    fn export_portable_archive_to_path(&self, path: &Path) -> StoreResult<PortableArchive>;
    fn find_duplicate_by_canonical_hash(&self, scope: &str, content: &str) -> StoreResult<Option<String>>;
    fn find_intent_record(&self, scope: &str, intent_id: &str) -> StoreResult<Option<(String, u64, String)>>;
    fn get_active_intentions(&self) -> StoreResult<Vec<IntentionRecord>>;
    fn get_active_intentions_in_scope(&self, scope: &str) -> StoreResult<Vec<IntentionRecord>>;
    fn get_agent_run(&self, run_id: &str) -> StoreResult<Option<AgentRunSummary>>;
    fn get_all_connections(&self) -> StoreResult<Vec<ConnectionRecord>>;
    fn get_all_nodes(&self, limit: i32, offset: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn get_all_nodes_in_scope(&self, scope: &str, limit: i32, offset: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn get_avg_retention(&self) -> StoreResult<f64>;
    fn get_composition_event(&self, id: &str) -> StoreResult<Option<CompositionEventRecord>>;
    fn get_composition_members(&self, event_id: &str) -> StoreResult<Vec<CompositionMemberRecord>>;
    fn get_composition_neighbors(&self, memory_id: &str, limit: i32) -> StoreResult<Vec<CompositionNeighborRecord>>;
    fn get_composition_outcomes(&self, event_id: &str) -> StoreResult<Vec<CompositionOutcomeRecord>>;
    fn get_compositions_for_memory(&self, memory_id: &str, limit: i32) -> StoreResult<Vec<CompositionEventRecord>>;
    fn get_connections_for_memory(&self, memory_id: &str) -> StoreResult<Vec<ConnectionRecord>>;
    fn get_consolidation_history(&self, limit: i32) -> StoreResult<Vec<ConsolidationHistoryRecord>>;
    fn get_context_ablation_replay(&self, replay_id: &str) -> StoreResult<Option<StoredCounterfactualReplay>>;
    fn get_dream_history(&self, limit: i32) -> StoreResult<Vec<DreamHistoryRecord>>;
    fn get_insights(&self, limit: i32) -> StoreResult<Vec<InsightRecord>>;
    fn get_intention(&self, id: &str) -> StoreResult<Option<IntentionRecord>>;
    fn get_intentions_by_status(&self, status: &str) -> StoreResult<Vec<IntentionRecord>>;
    fn get_last_consolidation(&self) -> StoreResult<Option<DateTime<Utc>>>;
    fn get_last_dream(&self) -> StoreResult<Option<DateTime<Utc>>>;
    fn get_memory_pr(&self, id: &str) -> StoreResult<Option<MemoryPr>>;
    fn get_memory_subgraph(&self, center_id: &str, depth: u32, max_nodes: usize) -> StoreResult<(Vec<KnowledgeNode>, Vec<ConnectionRecord>)>;
    fn get_merge_operation(&self, operation_id: &str) -> StoreResult<Option<MergeOperation>>;
    fn get_merge_policy(&self) -> StoreResult<MergePolicy>;
    fn get_most_connected_memory(&self) -> StoreResult<Option<String>>;
    fn get_never_composed_candidates(&self, limit: i32, tag_filter: Option<&[String]>) -> StoreResult<Vec<NeverComposedCandidate>>;
    fn get_never_composed_candidates_in_scope(&self, limit: i32, tag_filter: Option<&[String]>, scope: Option<&str>) -> StoreResult<Vec<NeverComposedCandidate>>;
    fn get_node(&self, id: &str) -> StoreResult<Option<KnowledgeNode>>;
    fn get_overdue_intentions(&self) -> StoreResult<Vec<IntentionRecord>>;
    fn get_receipt(&self, receipt_id: &str) -> StoreResult<Option<Receipt>>;
    fn get_receipt_attestation_envelope(&self, receipt_id: &str) -> StoreResult<Option<DsseEnvelope>>;
    fn get_recent_composition_events(&self, limit: i32) -> StoreResult<Vec<CompositionEventRecord>>;
    fn get_recent_composition_events_page(&self, limit: i32, offset: i32) -> StoreResult<Vec<CompositionEventRecord>>;
    fn get_recent_connections(&self, limit: usize) -> StoreResult<Vec<ConnectionRecord>>;
    fn get_recent_state_transitions(&self, limit: i32) -> StoreResult<Vec<StateTransitionRecord>>;
    fn get_retention_distribution(&self) -> StoreResult<Vec<(String, i64)>>;
    fn get_retention_trend(&self) -> StoreResult<String>;
    fn get_retrieval_replay_capsule(&self, source_receipt_id: &str) -> StoreResult<Option<RetrievalReplayCapsuleSummary>>;
    fn get_review_queue(&self, limit: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn get_state_transitions(&self, memory_id: &str, limit: i32) -> StoreResult<Vec<StateTransitionRecord>>;
    fn get_stats(&self) -> StoreResult<MemoryStats>;
    fn get_trace(&self, run_id: &str) -> StoreResult<Vec<MemoryTraceEvent>>;
    fn get_walk_receipt(&self, receipt_id: &str) -> StoreResult<Option<StoredWalkReceipt>>;
    fn git_commit_nodes(&self, limit: usize) -> StoreResult<Vec<GitCommitNode>>;
    fn grant_actor_role(&self, actor_did: &str, role: &str, note: Option<&str>) -> StoreResult<u64>;
    fn hybrid_search(&self, query: &str, limit: i32, keyword_weight: f32, semantic_weight: f32) -> StoreResult<Vec<crate::memory::SearchResult>>;
    fn hybrid_search_filtered(&self, query: &str, limit: i32, keyword_weight: f32, semantic_weight: f32, include_types: Option<&[String]>, exclude_types: Option<&[String]>) -> StoreResult<Vec<crate::memory::SearchResult>>;
    fn hygiene_snapshot(&self, scope: Option<&str>) -> StoreResult<HygieneSnapshot>;
    fn import_portable_archive(&self, archive: &PortableArchive, mode: PortableImportMode) -> StoreResult<PortableImportReport>;
    fn import_portable_archive_from_path(&self, path: &Path, mode: PortableImportMode) -> StoreResult<PortableImportReport>;
    fn ingest(&self, input: IngestInput) -> StoreResult<KnowledgeNode>;
    fn ingest_in_scope(&self, input: IngestInput, scope: &str) -> StoreResult<KnowledgeNode>;
    fn ingest_in_scope_with_secret_policy(&self, input: IngestInput, scope: &str, policy: SecretPolicy) -> StoreResult<KnowledgeNode>;
    fn ingest_with_secret_policy(&self, input: IngestInput, policy: SecretPolicy) -> StoreResult<KnowledgeNode>;
    fn is_strata_log(&self) -> bool;
    fn intention_memory_snapshot(&self, scope: &str, memory_id: &str, now: DateTime<Utc>) -> Result<Value, String>;
    fn last_backup_timestamp(&self) -> Option<DateTime<Utc>>;
    fn last_session_failed_calls(&self, run_id: Option<&str>) -> StoreResult<Vec<FailedToolCall>>;
    fn latest_receipt_chain_entry(&self) -> StoreResult<Option<ChainEntry>>;
    fn latest_receipt_id_for_node(&self, node_id: &str) -> Option<String>;
    fn link_receipt_to_run(&self, receipt_id: &str, run_id: &str) -> StoreResult<bool>;
    fn list_agent_runs(&self, limit: usize) -> StoreResult<Vec<AgentRunSummary>>;
    fn list_endorsement_events(&self, memory_id: Option<&str>, actor_did: Option<&str>, limit: usize) -> StoreResult<Vec<EndorsementEventRecord>>;
    fn list_memory_prs(&self, status: Option<MemoryPrStatus>, limit: usize) -> StoreResult<Vec<MemoryPr>>;
    fn list_merge_operations(&self, limit: usize) -> StoreResult<Vec<MergeOperation>>;
    fn list_receipts(&self, limit: usize) -> StoreResult<Vec<Receipt>>;
    fn list_receipts_for_run(&self, run_id: &str, limit: usize) -> StoreResult<Vec<Receipt>>;
    fn list_reconsolidation_plans(&self, limit: usize) -> StoreResult<Vec<(MergePlan, String)>>;
    fn list_tag_operations(&self, limit: usize, scope: Option<&str>) -> StoreResult<Vec<MergeOperation>>;
    fn load_active_synaptic_tags(&self) -> StoreResult<Vec<SynapticTag>>;
    fn lowest_retention_nodes(&self, limit: usize) -> StoreResult<Vec<(String, f64)>>;
    fn maintain_gc_batch(&self, limit: usize, after: Option<&str>, budget_ms: u64, dry_run: bool, min_retention: f64, max_age_days: Option<u64>) -> StoreResult<Value>;
    fn maintain_lifecycle_batch(&self, limit: usize, after: Option<&str>, budget_ms: u64, dry_run: bool) -> StoreResult<Value>;
    fn maintain_log_batch(&self, limit: usize, dry_run: bool) -> StoreResult<Value>;
    fn maintenance_memory_page(&self, limit: usize, after: Option<&str>, scope: &str) -> StoreResult<(Vec<crate::KnowledgeNode>, bool)>;
    fn mark_reviewed(&self, id: &str, rating: Rating) -> StoreResult<KnowledgeNode>;
    fn merge_candidates(&self, policy: MergePolicy, limit: usize, tag_filter: &[String]) -> StoreResult<Vec<MergeCandidate>>;
    fn merge_undo(&self, op_id: &str) -> StoreResult<MergeOperation>;
    fn node_effect_seq(&self, node_id: &str) -> Option<u64>;
    fn node_is_in_scope(&self, id: &str, scope: &str) -> StoreResult<bool>;
    fn open_failures_touching(&self, changed_files: &[String]) -> StoreResult<Vec<OpenFailureTouching>>;
    fn preview_tag_mutation(&self, source_tags: &[String], target_tag: &str, scope: Option<&str>) -> StoreResult<serde_json::Value>;
    fn process_actor_did(&self) -> Option<String>;
    fn process_synaptic_ingest(&self, request: &SynapticIngestRequest) -> StoreResult<SynapticIngestOutcome>;
    fn projection_candidates(&self, scope: &str, min_retention: f64, limit: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn promote_memory(&self, id: &str) -> StoreResult<KnowledgeNode>;
    fn promote_memory_as_actor(&self, id: &str, claimed_role: Option<&str>, tool: &str) -> StoreResult<ActorMutationOutcome>;
    fn apply_salience_change(&self, change: &crate::advanced::retroactive_backfill::SalienceChange) -> StoreResult<Option<Value>>;
    fn salience_receipts(&self) -> StoreResult<Vec<Value>>;
    fn undo_salience_change(&self, receipt_id: &str) -> StoreResult<Value>;
    fn promote_memory_backfill(&self, id: &str) -> StoreResult<KnowledgeNode>;
    fn prune_agent_traces(&self) -> StoreResult<i64>;
    fn purge_node(&self, id: &str, reason: Option<&str>) -> StoreResult<PurgeReport>;
    fn query_time_range(&self, start: Option<DateTime<Utc>>, end: Option<DateTime<Utc>>, limit: i32, node_type: Option<&str>, tags: Option<&[String]>) -> StoreResult<Vec<KnowledgeNode>>;
    fn recall(&self, input: RecallInput) -> StoreResult<Vec<KnowledgeNode>>;
    fn receipt_attestation_status(&self, receipt_id: &str) -> StoreResult<Option<ReceiptAttestationStatus>>;
    fn record_anchor_verification(&self, anchor_id: &str, status: AnchorStatus, checked_at: DateTime<Utc>) -> StoreResult<()>;
    fn record_batch_retrieval(&self, ids: &[&str]) -> StoreResult<()>;
    fn record_code_anchors(&self, anchors: &[CodeAnchor]) -> StoreResult<usize>;
    fn record_composition_outcome(&self, outcome: &CompositionOutcomeRecord) -> StoreResult<()>;
    fn record_memory_access(&self, memory_id: &str) -> StoreResult<()>;
    fn record_intent_entry(&self, scope: &str, intent_id: &str, node_id: &str, effect_seq: u64, response_digest: &str) -> StoreResult<()>;
    fn record_reinforce_endorsement(&self, id: &str, claimed_role: Option<&str>, tool: &str) -> StoreResult<ActorMutationOutcome>;
    fn registered_receipt_signing_key(&self, key_id: &str) -> StoreResult<Option<TrustedSigningKey>>;
    fn release_quarantine(&self, id: &str) -> StoreResult<KnowledgeNode>;
    fn replace_code_anchors(&self, node_id: &str, scope: &str, anchors: &[CodeAnchor]) -> StoreResult<usize>;
    fn replay_intention_graph(&self, scope: &str) -> Result<Value, String>;
    fn resolve_actor_role(&self, claimed_role: Option<&str>) -> StoreResult<(String, RoleResolution)>;
    fn resolve_commit_sha_root(&self, sha_prefix: &str) -> StoreResult<Option<String>>;
    fn resolve_handle(&self, query: &str) -> HandleResolution;
    fn retire_affected(&self, ids: &[&str], reason: &str) -> Vec<RetireOutcome>;
    fn reverse_suppression(&self, id: &str, labile_hours: i64) -> StoreResult<KnowledgeNode>;
    fn run_consolidation(&self) -> StoreResult<ConsolidationResult>;
    fn save_composition(&self, event: &CompositionEventRecord, members: &[CompositionMemberRecord], outcomes: &[CompositionOutcomeRecord]) -> StoreResult<()>;
    fn save_connection(&self, connection: &ConnectionRecord) -> StoreResult<()>;
    fn save_connections(&self, connections: &[ConnectionRecord]) -> StoreResult<Option<String>>;
    fn save_counterfactual_replay_receipt(&self, replay_id: &str, receipt: &Receipt, run_id: Option<&str>, tool: Option<&str>) -> StoreResult<()>;
    fn save_dream_history(&self, record: &DreamHistoryRecord) -> StoreResult<i64>;
    fn save_insight(&self, insight: &InsightRecord) -> StoreResult<()>;
    fn save_intention(&self, intention: &IntentionRecord) -> StoreResult<()>;
    fn save_memory_pr(&self, pr: &MemoryPr) -> StoreResult<()>;
    fn save_receipt(&self, receipt: &Receipt, run_id: Option<&str>, tool: Option<&str>, query: Option<&str>) -> StoreResult<()>;
    fn save_retrieval_receipt_with_replay_capsule(&self, receipt: &Receipt, run_id: Option<&str>, tool: Option<&str>, draft: &RetrievalReplayCapsuleDraft) -> StoreResult<DurableRetrievalReplayCapsule>;
    fn save_signed_retrieval_receipt_with_replay_capsule_atomic(&self, write: SignedReceiptWrite<'_>, draft: &RetrievalReplayCapsuleDraft) -> StoreResult<DurableSignedRetrievalReceipt>;
    fn save_synaptic_tag(&self, tag: &SynapticTag) -> StoreResult<String>;
    fn save_walk_receipt(&self, canonical_json: &str, params: &Value) -> StoreResult<WalkReceiptHandle>;
    fn schema_introspection(&self) -> StoreResult<SchemaIntrospection>;
    fn search(&self, query: &str, limit: i32) -> StoreResult<Vec<KnowledgeNode>>;
    fn set_created_at(&self, id: &str, when: DateTime<Utc>) -> StoreResult<()>;
    fn set_merge_policy(&self, policy: crate::advanced::MergePolicy) -> StoreResult<()>;
    fn set_process_actor(&self, did: &str) -> StoreResult<()>;
    fn set_protected(&self, id: &str, protected: bool) -> StoreResult<()>;
    fn sidecar_dir(&self, name: &str) -> PathBuf;
    fn register_receipt_signing_key(&self, key: &TrustedSigningKey) -> StoreResult<bool>;
    fn export_portable_archive(&self) -> StoreResult<PortableArchive>;
    fn reconcile_source_tombstones(&self, source_system: &str, scope: &str, live_ids: &[String]) -> StoreResult<ReconcileReport>;
    fn get_connector_cursor(&self, source_system: &str, scope: &str) -> StoreResult<ConnectorCursor>;
    fn save_connector_cursor(&self, cursor: &ConnectorCursor) -> StoreResult<()>;
    fn dream_compile_candidates(&self, scope: &str, limit: usize) -> StoreResult<Vec<KnowledgeNode>>;
    fn strengthen_connection(&self, source_id: &str, target_id: &str, boost: f64) -> StoreResult<bool>;
    fn run_rac1_cascade_sweep(&self) -> StoreResult<(usize, usize)>;
    fn smart_ingest_excluding_in_scope_with_secret_policy_and_labile(&self, input: IngestInput, scope: &str, excluded_node_ids: &[String], policy: SecretPolicy, labile: &[LabileCandidate]) -> StoreResult<SmartIngestResult>;
    fn snooze_intention(&self, id: &str, until: DateTime<Utc>) -> StoreResult<bool>;
    fn state_distribution(&self) -> StoreResult<(i64, i64, i64, i64)>;
    fn superseded_node_ids(&self) -> StoreResult<HashSet<String>>;
    fn supersession_pairs(&self) -> StoreResult<Vec<(String, String)>>;
    fn suppress_memory(&self, id: &str) -> StoreResult<KnowledgeNode>;
    fn sync_portable_archive_cloud(&self, endpoint: &str, sync_key: &str, encryption_key: Option<String>) -> StoreResult<PortableSyncReport>;
    fn sync_portable_archive_file(&self, path: &Path) -> StoreResult<PortableSyncReport>;
    fn tag_vocabulary(&self, scope: Option<&str>) -> StoreResult<TagVocabulary>;
    fn undo_tag_mutation(&self, operation_id: &str) -> StoreResult<MergeOperation>;
    fn update_intention_status(&self, id: &str, status: &str) -> StoreResult<bool>;
    fn update_memory_state(&self, memory_id: &str, new_state: &str, reason: &str) -> StoreResult<bool>;
    fn update_node_content(&self, id: &str, new_content: &str) -> StoreResult<()>;
    fn upsert_by_source(&self, input: IngestInput) -> StoreResult<SourceUpsertResult>;
    fn verify_stored_receipt_attestation(&self, receipt_id: &str) -> StoreResult<Option<StoredReceiptAttestationVerification>>;
}
