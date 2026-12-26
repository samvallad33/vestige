use super::{
    ActorMutationOutcome, ActorPolicySnapshot, AgentRunSummary, AnchorStatus, BlastReport,
    ChainEntry, ClosedIssueNode, CodeAnchor, Command, CompositionEventRecord,
    CompositionMemberRecord, CompositionNeighborRecord, CompositionOutcomeRecord, ConnectionRecord,
    ConnectorCursor, ConsolidationHistoryRecord, ConsolidationResult, CoverageSnapshot, DateTime,
    Domain, DreamHistoryRecord, DsseEnvelope, DurableCounterfactualReplay,
    DurableRetrievalReplayCapsule, DurableSignedRetrievalReceipt, DurableSynapticCapture, Duration,
    EndorsementEventRecord, FailedToolCall, FailureFeedbackReport, Future, GitCommitNode,
    HandleResolution, HashMap, HashSet, HealthStatus, HygieneSnapshot, IngestInput, InsightRecord,
    IntentionRecord, KnowledgeNode, LabileCandidate, MemoryEdge, MemoryPr, MemoryPrAction,
    MemoryPrStatus, MemoryRecord, MemoryStats, MemoryStoreResult, MemoryStoreSend,
    MemoryTraceEvent, MergeCandidate, MergeOperation, MergePlan, MergePolicy, ModelSignature,
    NeverComposedCandidate, OpenFailureTouching, Path, PathBuf, PendingMemoryMutationDecision, Pin,
    PortableArchive, PortableImportMode, PortableImportReport, PortableSyncReport, PurgeReport,
    Rating, RecallInput, Receipt, ReceiptAttestationStatus, ReconcileReport, RetireOutcome,
    RetrievalReplayCapsuleDraft, RetrievalReplayCapsuleSummary, RoleResolution, SchedulingState,
    SchemaIntrospection, SearchQuery, SearchResult, SecretPolicy, SignedReceiptWrite,
    SmartIngestResult, SourceUpsertResult, StateTransitionRecord, StoreResult, StoreStats,
    StoredCounterfactualReplay, StoredReceiptAttestationVerification, StoredWalkReceipt,
    SynapticCaptureRequest, SynapticIngestOutcome, SynapticIngestRequest, SynapticTag,
    TagVocabulary, TrustedSigningKey, Utc, Uuid, Value, WalCheckpointMode, WalCheckpointStatus,
    WalkReceiptHandle,
};

pub type BoxedStoreFuture<'a, T> = Pin<Box<dyn Future<Output = MemoryStoreResult<T>> + Send + 'a>>;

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
