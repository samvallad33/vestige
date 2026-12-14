//! Real-time event system for the Vestige dashboard.

use chrono::{DateTime, Utc};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", content = "data")]
pub enum VestigeEvent {
    MemoryCreated {
        id: String,
        content_preview: String,
        node_type: String,
        tags: Vec<String>,
        timestamp: DateTime<Utc>,
    },
    MemoryUpdated {
        id: String,
        content_preview: String,
        field: String,
        timestamp: DateTime<Utc>,
    },
    MemoryDeleted {
        id: String,
        timestamp: DateTime<Utc>,
    },
    MemoryPromoted {
        id: String,
        new_retention: f64,
        timestamp: DateTime<Utc>,
    },
    MemoryShown {
        id: String,
        by: String,
        reason: String,
        timestamp: DateTime<Utc>,
    },
    MemoryDemoted {
        id: String,
        new_retention: f64,
        timestamp: DateTime<Utc>,
    },
    MemorySuppressed {
        id: String,
        suppression_count: i32,
        estimated_cascade: usize,
        reversible_until: DateTime<Utc>,
        timestamp: DateTime<Utc>,
    },
    MemoryUnsuppressed {
        id: String,
        remaining_count: i32,
        timestamp: DateTime<Utc>,
    },
    Rac1CascadeSwept {
        seeds: usize,
        neighbors_affected: usize,
        timestamp: DateTime<Utc>,
    },
    SearchPerformed {
        query: String,
        result_count: usize,
        result_ids: Vec<String>,
        duration_ms: u64,
        timestamp: DateTime<Utc>,
    },
    DeepReferenceCompleted {
        query: String,
        intent: String,
        status: String,
        confidence: f64,
        primary_id: Option<String>,
        supporting_ids: Vec<String>,
        contradicting_ids: Vec<String>,
        contradiction_pairs: Vec<(String, String)>,
        memories_analyzed: usize,
        duration_ms: u64,
        timestamp: DateTime<Utc>,
    },
    BackfillFired {
        run_id: String,
        receipt_id: String,
        failure_id: String,
        candidate_ids: Vec<String>,
        path_ids: Vec<String>,
        shared_entities: Vec<String>,
        promoted: bool,
        timestamp: DateTime<Utc>,
    },
    HookVerdictRecorded {
        hook: String,
        verdict: String,
        phase: String,
        reason: String,
        receipt_id: Option<String>,
        timestamp: DateTime<Utc>,
    },
    DreamStarted {
        memory_count: usize,
        timestamp: DateTime<Utc>,
    },
    DreamProgress {
        phase: String,
        memory_id: Option<String>,
        progress_pct: f64,
        timestamp: DateTime<Utc>,
    },
    DreamCompleted {
        memories_replayed: usize,
        connections_found: usize,
        insights_generated: usize,
        duration_ms: u64,
        timestamp: DateTime<Utc>,
    },
    ConsolidationStarted {
        timestamp: DateTime<Utc>,
    },
    ConsolidationCompleted {
        nodes_processed: usize,
        decay_applied: usize,
        embeddings_generated: usize,
        duration_ms: u64,
        timestamp: DateTime<Utc>,
    },
    RetentionDecayed {
        id: String,
        old_retention: f64,
        new_retention: f64,
        timestamp: DateTime<Utc>,
    },
    ConnectionDiscovered {
        source_id: String,
        target_id: String,
        connection_type: String,
        weight: f64,
        timestamp: DateTime<Utc>,
    },
    ActivationSpread {
        source_id: String,
        activated_ids: Vec<String>,
        timestamp: DateTime<Utc>,
    },
    ImportanceScored {
        #[serde(default)]
        memory_id: Option<String>,
        content_preview: String,
        composite_score: f64,
        novelty: f64,
        arousal: f64,
        reward: f64,
        attention: f64,
        timestamp: DateTime<Utc>,
    },
    TraceEvent {
        run_id: String,
        seq: i64,
        event: vestige_core::MemoryTraceEvent,
        timestamp: DateTime<Utc>,
    },
    MemoryPrOpened {
        id: String,
        kind: String,
        title: String,
        signal_count: usize,
        run_id: Option<String>,
        timestamp: DateTime<Utc>,
    },
    MemoryPrDecided {
        id: String,
        decision: String,
        status: String,
        timestamp: DateTime<Utc>,
    },
    Heartbeat {
        uptime_secs: u64,
        memory_count: usize,
        avg_retention: f64,
        #[serde(default)]
        suppressed_count: usize,
        timestamp: DateTime<Utc>,
    },
}

impl VestigeEvent {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}
