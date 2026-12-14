//! Dream Compile report and configuration structures for Strata edge replay.

use serde::Serialize;

/// Replay strengthens a co-hit edge by this delta (capped at 1.0 by storage).
pub const REPLAY_STRENGTHEN_BOOST: f64 = 0.1;
/// Edges weaker than this threshold are eligible for synaptic downscaling.
pub const WEAK_EDGE_FLOOR: f64 = 0.5;

/// Configuration for dream compile.
#[derive(Debug, Clone)]
pub struct DreamCompileConfig {
    pub scope: String,
    pub memory_count: usize,
    pub max_prs: usize,
}

impl Default for DreamCompileConfig {
    fn default() -> Self {
        Self {
            scope: "user".to_string(),
            memory_count: 50,
            max_prs: 20,
        }
    }
}

/// One phase of an executed dream compile.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DreamCompilePhase {
    pub phase: String,
    pub duration_ms: u64,
    pub memories_processed: usize,
    pub actions: Vec<String>,
}

/// Memory PR filed by a dream compile run.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DreamCompilePr {
    pub id: String,
    pub title: String,
    pub kind: String,
    pub source_ids: Vec<String>,
}

/// Wire report for a completed dream compile run.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DreamCompileReport {
    pub status: String,
    pub scope: String,
    pub memories_selected: usize,
    pub memories_replayed: usize,
    pub phases: Vec<DreamCompilePhase>,
    pub edges_strengthened: usize,
    pub edges_downscaled: usize,
    pub contradictions_found: usize,
    pub insights_generated: usize,
    pub prs_filed: Vec<DreamCompilePr>,
    pub dream_history_recorded: bool,
    pub duration_ms: u64,
}
