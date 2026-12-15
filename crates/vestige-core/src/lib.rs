//! Vestige Core — cognitive memory engine, FSRS-7 scheduling, causal provenance, and lexical retrieval.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(rustdoc::missing_crate_level_docs)]

pub mod actor;
pub mod advanced;
/// Canonical Strata causal graph engine, `EDGE_RULES`, 6-tier `why_not`, and bitemporal `evaluate_forgotten_at`.
pub mod causal;
pub mod causal_algebra;
/// Receipt-frame names (`SignedWriterFrame`, `fold_writer_chains`) the mesh
/// fold in `strata-store` does not expose. See `chain_fold` module docs.
pub mod chain_fold;
pub mod codebase;
pub mod cognitive;
pub mod composition;
pub mod conceptnet;
pub mod config;
pub mod connectors;
pub mod consolidation;
pub mod data_dir;
pub mod focusing;
pub mod fsrs;
pub mod geonames;
pub mod hypervector_tropical;
pub mod intention_graph;
pub mod memory;
pub mod neuroscience;
pub mod projection;
pub mod provenance;
pub mod providers;
pub mod retrieval;
pub mod roget;
pub mod security;
pub mod storage;
pub mod trace;
pub mod wikidata;
pub mod wordnet;
pub(crate) mod zero_overlap;

pub use actor::{
    ACTOR_KEY_FILE, ActorIdentityError, ActorPolicySnapshot, ED25519_MULTICODEC_PREFIX,
    FLAT_POLICY_V1, INITIAL_POLICY_VERSION, MAX_AGGREGATE_ENDORSEMENT_WEIGHT, MAX_ROLE_WEIGHT,
    NEUTRAL_WEIGHT, ProcessActor, ResolutionDisposition, RoleResolution, UNATTRIBUTED_ROLE,
    actor_key_path_for_data_dir, base58btc_decode, base58btc_encode, bounded_aggregate,
    did_key_from_ed25519_public_key, ed25519_public_key_from_did_key, endorsement_event_id,
    revision_digest,
};
pub use advanced::{
    AccessContext, AccessTrigger, ActionType, ActivityStats, ActivityTracker, ApplicableKnowledge,
    AppliedModification, ChangeSummary, ConnectionGraph, ConnectionReason, ConnectionStats,
    ConsolidationReport, ConsolidationScheduler, CrossProjectLearner, DetectedIntent,
    DiscoveredConnection, DiscoveredConnectionType, DreamConfig, DreamMemory, DreamResult,
    ImportanceDecayConfig, ImportanceScore, ImportanceTracker, IntentDetector, LabileCandidate,
    LabileState, MaintenanceType, MatchClass, MatchSignals, MemoryConnection, MemoryDreamer,
    MemoryReplay, MemorySnapshot, MergeCandidate, MergeOperation, MergePlan, MergePolicy,
    Modification, Pattern, PatternType, PlanKind, ProjectContext, ReconsolidatedMemory,
    ReconsolidationManager, ReconsolidationMeta, ReconsolidationStats, RelationshipType,
    RetrievalRecord, SynthesizedInsight, UniversalPattern, UsageEvent, UserAction,
};
pub use config::{CONFIG_FILE, OutputConfig, OutputDefaults, OutputProfile, VestigeConfig};
pub use consolidation::{
    DreamCompileConfig, DreamCompilePhase, DreamCompilePr, DreamCompileReport,
};
pub use focusing::{
    CarryingForwardOutcome, ClearingSpaceReport, ConcernKind, CornellTangle, DirectReferent,
    DisidentifiedStance, EvidenceFacet, ExpAssessment, ExpStage, FOCUSING_CLAIM_BOUNDARY,
    FOCUSING_PROTOCOL_VERSION, FacetCrossing, FocusingAuditError, FocusingProcess,
    FocusingProcessSummary, HandleCandidate, MovementState, ParkedConcern, ResonanceVerdict,
    SpaceCandidate, StructuralProcessEvidence, assess_exp_stage, clear_a_space, cross_facets,
    untangle_conflict,
};
pub use fsrs::{
    FSRSParameters, FSRSScheduler, FSRSState, LearningState, PreviewResults, Rating, ReviewResult,
    initial_difficulty, initial_stability, next_interval, retrievability,
    retrievability_with_decay,
};
pub use memory::{
    ConsolidationResult, EdgeType, IngestInput, KnowledgeEdge, KnowledgeNode, MatchType,
    MemoryScope, MemoryStats, MemorySystem, NodeType, RecallInput, SchemaIntrospection, SearchMode,
    SearchResult, SourceEnvelope, TableIntrospection, TemporalRange,
};
pub use neuroscience::{
    AccessPattern, AccessibilityCalculator, ActivatedMemory, ActivationConfig, ActivationNetwork,
    ActivationNode, ArousalExplanation, ArousalSignal, AssociatedMemory, AssociationEdge,
    AttentionExplanation, AttentionSignal, BatchUpdateResult, CaptureResult, CaptureWindow,
    CapturedMemory, CompetitionCandidate, CompetitionConfig, CompetitionEvent, CompetitionManager,
    CompetitionResult, CompositeWeights, ConsolidationPriority, Context as ImportanceContext,
    DecayFunction, EmotionalMarker, ImportanceCluster, ImportanceConsolidationConfig,
    ImportanceEncodingConfig, ImportanceEventType, ImportanceRetrievalConfig, ImportanceSignals,
    LifecycleSummary, LinkType, MarkerType, MemoryLifecycle, MemoryState, MemoryStateInfo,
    NoveltyExplanation, NoveltySignal, Outcome, OutcomeType, RewardExplanation, RewardSignal,
    SentimentAnalyzer, SentimentResult, Session as AttentionSession, StateDecayConfig,
    StatePercentages, StateTimeAccumulator, StateTransition, StateTransitionReason,
    StateUpdateService, SynapticTag, SynapticTaggingConfig, SynapticTaggingSystem, TaggingStats,
};
pub use providers::{
    CONFIDENCE_Q16_ONE, DeterministicRuleGuardProvider, GuardAuthority, GuardDecision,
    GuardEvalRequest, GuardEvalVerdict, IdentityRerankProvider, RerankCandidate, RerankProvider,
    RerankRequest, RerankResponse, RerankScore, SeedGuardProvider, active_rerank_provider,
    active_seed_guard_provider, enforce_slot0_lock, install_rerank_provider,
    install_seed_guard_provider,
};
pub use security::{SecretConfidence, SecretFinding, SecretKind, SecretPolicy, scan_secrets};
pub use storage::v3_guard::{
    MIGRATION_HINT, SQLITE_MAGIC, V3Info, detect_v3, detect_v3_strict, ensure_not_v3,
    v3_rw_guard_armed,
};
pub use storage::{
    ACCESS_LOG_RETENTION_DAYS, AgentRunSummary, BLAST_LINK_TYPES, BLAST_MAX_DEPTH,
    BLAST_SCAN_NODE_CAP, BlastAffected, BlastReport, ClassificationResult, CompositionEventRecord,
    CompositionMemberRecord, CompositionNeighborRecord, CompositionOutcomeRecord, ConnectionRecord,
    ConnectorCursor, ConsolidationHistoryRecord, CounterfactualReplayResult, DEFAULT_MEMORY_SCOPE,
    Domain, DreamHistoryRecord, DurableCounterfactualReplay, DurableRetrievalReplayCapsule,
    DurableSynapticCapture, DurableSynapticPairReceipt, HealthStatus, HygieneNodeSummary,
    HygieneSnapshot, InsightRecord, IntentionRecord, LegacySqliteDisabled, LocalMemoryStore,
    MemoryEdge, MemoryRecord, MemoryStore, MemoryStoreError, MemoryStoreResult, MemoryStoreSend,
    ModelSignature, NeverComposedCandidate, PORTABLE_ARCHIVE_FORMAT, PendingMemoryMutationDecision,
    PendingMemoryMutationEffect, PortableArchive, PortableImportMode, PortableImportReport,
    PortableSyncReport, REPLAY_ALGORITHM_VERSION, REPLAY_CLAIM_BOUNDARY, REPLAY_SCHEMA_VERSION,
    REPLAY_SELECTION_BOUNDARY, ReconcileReport, ReplayDecayRisk, ReplayEvidenceItemSummary,
    ReplayEvidenceSetSummary, ReplayInfluence, ReplayPrivacyState, Result, RetireOutcome,
    RetrievalReplayCapsuleDraft, RetrievalReplayCapsuleSummary, RetrievalReplayItemDraft,
    SYNAPTIC_CAPTURE_ALGORITHM_V1, SYNAPTIC_CAPTURE_ALGORITHM_V2, SYNAPTIC_CAPTURE_CLAIM_BOUNDARY,
    SYNAPTIC_CAPTURE_SCHEMA_V1, SYNAPTIC_CAPTURE_SCHEMA_V2, SYNAPTIC_CONTEXT_ALGORITHM_V1,
    SYNAPTIC_CONTEXT_THRESHOLD_V1, SchedulingState, SearchQuery, SmartIngestResult,
    SourceUpsertOutcome, SourceUpsertResult, StateTransitionRecord, Storage, StorageError,
    StoreStats, StoredCounterfactualReplay, SynapticCapturePolicy, SynapticCaptureRequest,
    SynapticImportanceEvent, SynapticIngestOutcome, SynapticIngestRequest, SynapticSignalSnapshot,
    TagVocabulary, commit_sha_of, install_open_storage_hook, open_storage, private_evidence_digest,
    replay_evidence_slot, replay_idempotency_key, replay_policy_digest,
};
pub use trace::{
    ActorProvenance, BACKFILL_RECEIPT_CLAIM_BOUNDARY, BACKFILL_RECEIPT_SCHEMA_V1,
    BackfillCandidateEvidence, DecayRisk, HIGH_TRUST_FLOOR, LOW_CONFIDENCE_FLOOR, MemoryPr,
    MemoryPrAction, MemoryPrKind, MemoryPrStatus, MemoryTraceEvent, Receipt, ReceiptEvidence,
    ReceiptMutation, ReviewMode, RiskClass, RiskSignal, StrengthDelta, SuppressReason,
    SuppressedReceiptEntry, SynapticCaptureCandidate, SynapticCaptureDisposition,
    SynapticCaptureEvidence, SynapticCaptureTrigger, SynapticCaptureWindow, SynapticStrengthChange,
    WALK_RECEIPT_CLAIM_BOUNDARY, WALK_RECEIPT_SCHEMA_V1, WriteContext, WriteSource, classify_write,
};

#[macro_export]
macro_rules! install_strata_open_hook {
    ($hook:expr) => {
        $crate::install_open_storage_hook($hook)
    };
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const FSRS_VERSION: u8 = 7;

pub use neuroscience::ImportanceEvent;

pub mod prelude {
    pub use crate::{
        AccessPattern, AccessibilityCalculator, ActivityTracker, ArousalSignal, AttentionSession,
        AttentionSignal, CapturedMemory, CompetitionManager, CompositeWeights,
        ConsolidationPriority, ConsolidationReport, ConsolidationResult, ConsolidationScheduler,
        CrossProjectLearner, FSRSScheduler, FSRSState, ImportanceCluster, ImportanceContext,
        ImportanceEvent, ImportanceSignals, ImportanceTracker, IngestInput, IntentDetector,
        KnowledgeNode, LabileCandidate, LabileState, MemoryDreamer, MemoryLifecycle, MemoryReplay,
        MemoryState, MemoryStats, Modification, NodeType, NoveltySignal, Outcome, OutcomeType,
        Rating, RecallInput, ReconsolidatedMemory, ReconsolidationManager, Result, RewardSignal,
        SearchMode, StateUpdateService, Storage, StorageError, SynapticTag, SynapticTaggingSystem,
    };
}
