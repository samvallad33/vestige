//! Biologically grounded mechanisms powering Vestige's memory lifecycle.

pub mod active_forgetting;
pub mod importance_signals;
pub mod memory_states;
pub mod prospective_memory;
pub mod spreading_activation;
pub mod synaptic_tagging;

pub use active_forgetting::{
    ActiveForgettingSystem, DEFAULT_CASCADE_DECAY, DEFAULT_LABILE_HOURS, DEFAULT_MAX_PENALTY,
    DEFAULT_SIF_K, SuppressionStats,
};
pub use importance_signals::{
    AccessPattern, ArousalExplanation, ArousalSignal, AttentionExplanation, AttentionSignal,
    CompositeWeights, ConsolidationPriority, Context, EmotionalMarker,
    ImportanceConsolidationConfig, ImportanceEncodingConfig, ImportanceRetrievalConfig,
    ImportanceScore, ImportanceSignals, MarkerType, NoveltyExplanation, NoveltySignal, Outcome,
    OutcomeType, RewardExplanation, RewardSignal, SentimentAnalyzer, SentimentResult, Session,
};
pub use memory_states::{
    ACCESSIBILITY_ACTIVE, ACCESSIBILITY_DORMANT, ACCESSIBILITY_SILENT, ACCESSIBILITY_UNAVAILABLE,
    AccessibilityCalculator, BatchUpdateResult, COMPETITION_SIMILARITY_THRESHOLD,
    CompetitionCandidate, CompetitionConfig, CompetitionEvent, CompetitionManager,
    CompetitionResult, DEFAULT_ACTIVE_DECAY_HOURS, DEFAULT_DORMANT_DECAY_DAYS, LifecycleSummary,
    MemoryLifecycle, MemoryState, MemoryStateInfo, StateDecayConfig, StatePercentages,
    StateTimeAccumulator, StateTransition, StateTransitionReason, StateUpdateService,
};
pub use prospective_memory::{
    Context as ProspectiveContext, ContextMonitor, ContextPattern, Intention, IntentionParser,
    IntentionSource, IntentionStats, IntentionStatus, IntentionTrigger, Priority,
    ProspectiveMemory, ProspectiveMemoryConfig, ProspectiveMemoryError, RecurrencePattern,
    TriggerPattern,
};
pub use spreading_activation::{
    ActivatedMemory, ActivationConfig, ActivationNetwork, ActivationNode, AssociatedMemory,
    AssociationEdge, LinkType,
};
pub use synaptic_tagging::{
    CaptureResult, CaptureWindow, CapturedMemory, DecayFunction, ImportanceCluster,
    ImportanceEvent, ImportanceEventType, SynapticTag, SynapticTaggingConfig,
    SynapticTaggingSystem, TaggingStats,
};
