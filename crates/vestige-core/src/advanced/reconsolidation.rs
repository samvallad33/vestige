//! Memory reconsolidation: labile window tracking and post-retrieval modification.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Default labile window duration (5 minutes).
pub const DEFAULT_LABILE_WINDOW_SECS: i64 = 300;
/// Minimum env-configured labile window (seconds).
pub const MIN_LABILE_WINDOW_SECS: i64 = 10;
/// Maximum env-configured labile window (6 hours).
pub const MAX_LABILE_WINDOW_SECS: i64 = 6 * 60 * 60;

const MAX_MODIFICATIONS_PER_WINDOW: usize = 10;
const RETRIEVAL_HISTORY_DAYS: i64 = 30;

/// Read `VESTIGE_LABILE_WINDOW_SECS`, clamped to `[MIN_LABILE_WINDOW_SECS, MAX_LABILE_WINDOW_SECS]`.
pub fn labile_window_from_env() -> Option<Duration> {
    labile_window_from_raw(std::env::var("VESTIGE_LABILE_WINDOW_SECS").ok().as_deref())
}

/// Pure parse helper for [`labile_window_from_env`].
pub fn labile_window_from_raw(raw: Option<&str>) -> Option<Duration> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed
        .parse::<i64>()
        .ok()
        .map(|secs| Duration::seconds(secs.clamp(MIN_LABILE_WINDOW_SECS, MAX_LABILE_WINDOW_SECS)))
}

/// A memory currently inside its labile window, handed to the write path for merge planning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabileCandidate {
    pub memory_id: String,
    pub snapshot: MemorySnapshot,
    pub window_expires_at: DateTime<Utc>,
}

/// State of a memory that has become labile (modifiable) after access.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabileState {
    pub memory_id: String,
    pub accessed_at: DateTime<Utc>,
    pub original_state: MemorySnapshot,
    pub modifications: Vec<Modification>,
    pub access_context: Option<AccessContext>,
    pub reconsolidated: bool,
}

impl LabileState {
    pub fn new(memory_id: String, original: MemorySnapshot) -> Self {
        Self {
            memory_id,
            accessed_at: Utc::now(),
            original_state: original,
            modifications: Vec::new(),
            access_context: None,
            reconsolidated: false,
        }
    }

    pub fn is_within_window(&self, window: Duration) -> bool {
        Utc::now() - self.accessed_at < window
    }

    pub fn add_modification(&mut self, modification: Modification) -> bool {
        if self.modifications.len() < MAX_MODIFICATIONS_PER_WINDOW {
            self.modifications.push(modification);
            true
        } else {
            false
        }
    }

    pub fn with_context(mut self, context: AccessContext) -> Self {
        self.access_context = Some(context);
        self
    }
}

/// Snapshot of a memory's state before modification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub content: String,
    pub tags: Vec<String>,
    pub retention_strength: f64,
    pub storage_strength: f64,
    pub retrieval_strength: f64,
    pub connection_ids: Vec<String>,
    pub captured_at: DateTime<Utc>,
}

impl MemorySnapshot {
    pub fn capture(
        content: String,
        tags: Vec<String>,
        retention_strength: f64,
        storage_strength: f64,
        retrieval_strength: f64,
        connection_ids: Vec<String>,
    ) -> Self {
        Self {
            content,
            tags,
            retention_strength,
            storage_strength,
            retrieval_strength,
            connection_ids,
            captured_at: Utc::now(),
        }
    }
}

/// Modifications that can be applied during the labile window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Modification {
    AddContext {
        context: String,
    },
    StrengthenConnection {
        target_memory_id: String,
        boost: f64,
    },
    AddTag {
        tag: String,
    },
    RemoveTag {
        tag: String,
    },
    UpdateEmotion {
        sentiment_score: Option<f64>,
        sentiment_magnitude: Option<f64>,
    },
    LinkMemory {
        related_memory_id: String,
        relationship: RelationshipType,
    },
    UpdateContent {
        new_content: Option<String>,
        is_correction: bool,
    },
    AddSource {
        source: String,
    },
    BoostRetrieval {
        boost: f64,
    },
    Explicate {
        referent_id: String,
        crux: String,
    },
}

/// Relationships between linked memories.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum RelationshipType {
    Supports,
    Contradicts,
    Elaborates,
    Generalizes,
    Exemplifies,
    TemporallyRelated,
    Causes,
    SimilarTo,
    Explicates,
}

impl Modification {
    pub fn description(&self) -> String {
        match self {
            Self::AddContext { context } => format!("Add context: {}", truncate(context, 50)),
            Self::StrengthenConnection {
                target_memory_id,
                boost,
            } => format!("Strengthen connection to {target_memory_id} by {boost:.2}"),
            Self::AddTag { tag } => format!("Add tag: {tag}"),
            Self::RemoveTag { tag } => format!("Remove tag: {tag}"),
            Self::UpdateEmotion {
                sentiment_score,
                sentiment_magnitude,
            } => format!(
                "Update emotion: score={sentiment_score:?}, magnitude={sentiment_magnitude:?}"
            ),
            Self::LinkMemory {
                related_memory_id,
                relationship,
            } => format!("Link to {related_memory_id} ({relationship:?})"),
            Self::UpdateContent { is_correction, .. } => {
                format!("Update content (correction={is_correction})")
            }
            Self::AddSource { source } => format!("Add source: {}", truncate(source, 50)),
            Self::BoostRetrieval { boost } => format!("Boost retrieval by {boost:.2}"),
            Self::Explicate { referent_id, crux } => {
                format!("Explicate {referent_id}: {}", truncate(crux, 50))
            }
        }
    }
}

/// Context about how/why a memory was accessed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccessContext {
    pub trigger: AccessTrigger,
    pub query: Option<String>,
    pub co_retrieved: Vec<String>,
    pub session_id: Option<String>,
}

/// Trigger of a memory retrieval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AccessTrigger {
    Search,
    Automatic,
    ConsolidationReplay,
    LinkedRetrieval,
    DirectAccess,
    Review,
}

/// Result of reconsolidating a memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconsolidatedMemory {
    pub memory_id: String,
    pub reconsolidated_at: DateTime<Utc>,
    pub labile_duration: Duration,
    pub applied_modifications: Vec<AppliedModification>,
    pub was_modified: bool,
    pub change_summary: ChangeSummary,
    pub retrieval_count: u32,
}

/// A modification applied during reconsolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppliedModification {
    pub modification: Modification,
    pub applied_at: DateTime<Utc>,
    pub success: bool,
    pub error: Option<String>,
}

/// Summary of changes made during reconsolidation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChangeSummary {
    pub tags_added: usize,
    pub tags_removed: usize,
    pub connections_strengthened: usize,
    pub links_created: usize,
    pub content_updated: bool,
    pub emotion_updated: bool,
    pub retrieval_boost: f64,
}

impl ChangeSummary {
    pub fn has_changes(&self) -> bool {
        self.tags_added > 0
            || self.tags_removed > 0
            || self.connections_strengthened > 0
            || self.links_created > 0
            || self.content_updated
            || self.emotion_updated
            || self.retrieval_boost > 0.0
    }
}

/// Record of a memory retrieval event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalRecord {
    pub memory_id: String,
    pub retrieved_at: DateTime<Utc>,
    pub context: Option<AccessContext>,
    pub was_modified: bool,
    pub retrieval_strength_at_access: f64,
}

/// Tracks labile memories and applies modifications during the labile window.
#[derive(Debug)]
pub struct ReconsolidationManager {
    labile_memories: HashMap<String, LabileState>,
    labile_window: Duration,
    retrieval_history: Arc<RwLock<Vec<RetrievalRecord>>>,
    stats: ReconsolidationStats,
    enabled: bool,
}

impl Default for ReconsolidationManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ReconsolidationManager {
    pub fn new() -> Self {
        Self {
            labile_memories: HashMap::new(),
            labile_window: labile_window_from_env()
                .unwrap_or_else(|| Duration::seconds(DEFAULT_LABILE_WINDOW_SECS)),
            retrieval_history: Arc::new(RwLock::new(Vec::new())),
            stats: ReconsolidationStats::default(),
            enabled: true,
        }
    }

    pub fn with_window(window_seconds: i64) -> Self {
        Self {
            labile_window: Duration::seconds(window_seconds),
            ..Self::new()
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn mark_labile(&mut self, memory_id: &str, snapshot: MemorySnapshot) {
        self.insert_labile(memory_id, snapshot, None);
    }

    pub fn mark_labile_with_context(
        &mut self,
        memory_id: &str,
        snapshot: MemorySnapshot,
        context: AccessContext,
    ) {
        self.insert_labile(memory_id, snapshot, Some(context));
    }

    fn insert_labile(
        &mut self,
        memory_id: &str,
        snapshot: MemorySnapshot,
        context: Option<AccessContext>,
    ) {
        if !self.enabled {
            return;
        }
        let mut state = LabileState::new(memory_id.to_string(), snapshot);
        state.access_context = context;
        self.labile_memories.insert(memory_id.to_string(), state);
        self.stats.total_marked_labile += 1;
    }

    pub fn is_labile(&self, memory_id: &str) -> bool {
        self.get_labile_state(memory_id).is_some()
    }

    pub fn get_labile_state(&self, memory_id: &str) -> Option<&LabileState> {
        self.labile_memories
            .get(memory_id)
            .filter(|state| state.is_within_window(self.labile_window))
    }

    pub fn remaining_labile_time(&self, memory_id: &str) -> Option<Duration> {
        self.labile_memories.get(memory_id).and_then(|state| {
            let elapsed = Utc::now() - state.accessed_at;
            (elapsed < self.labile_window).then(|| self.labile_window - elapsed)
        })
    }

    pub fn apply_modification(&mut self, memory_id: &str, modification: Modification) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(state) = self.labile_memories.get_mut(memory_id)
            && state.is_within_window(self.labile_window)
            && state.add_modification(modification)
        {
            self.stats.total_modifications += 1;
            return true;
        }
        false
    }

    pub fn apply_modifications(
        &mut self,
        memory_id: &str,
        modifications: Vec<Modification>,
    ) -> usize {
        modifications.into_iter().fold(0, |acc, m| {
            acc + usize::from(self.apply_modification(memory_id, m))
        })
    }

    pub fn reconsolidate(&mut self, memory_id: &str) -> Option<ReconsolidatedMemory> {
        let state = self.labile_memories.remove(memory_id)?;
        if state.reconsolidated {
            return None;
        }

        let labile_duration = Utc::now() - state.accessed_at;
        let mut change_summary = ChangeSummary::default();
        let mut applied_modifications = Vec::with_capacity(state.modifications.len());

        for modification in &state.modifications {
            match modification {
                Modification::AddTag { .. } => change_summary.tags_added += 1,
                Modification::RemoveTag { .. } => change_summary.tags_removed += 1,
                Modification::StrengthenConnection { .. } => {
                    change_summary.connections_strengthened += 1;
                }
                Modification::LinkMemory { .. } => change_summary.links_created += 1,
                Modification::UpdateContent { .. } => change_summary.content_updated = true,
                Modification::UpdateEmotion { .. } => change_summary.emotion_updated = true,
                Modification::BoostRetrieval { boost } => change_summary.retrieval_boost += boost,
                Modification::Explicate { .. } => {
                    change_summary.links_created += 1;
                    change_summary.content_updated = true;
                }
                Modification::AddContext { .. } | Modification::AddSource { .. } => {}
            }
            applied_modifications.push(AppliedModification {
                modification: modification.clone(),
                applied_at: Utc::now(),
                success: true,
                error: None,
            });
        }

        let was_modified = change_summary.has_changes();
        self.record_retrieval(RetrievalRecord {
            memory_id: memory_id.to_string(),
            retrieved_at: state.accessed_at,
            context: state.access_context,
            was_modified,
            retrieval_strength_at_access: state.original_state.retrieval_strength,
        });

        self.stats.total_reconsolidated += 1;
        if was_modified {
            self.stats.total_modified += 1;
        }

        Some(ReconsolidatedMemory {
            memory_id: memory_id.to_string(),
            reconsolidated_at: Utc::now(),
            labile_duration,
            applied_modifications,
            was_modified,
            change_summary,
            retrieval_count: self.get_retrieval_count(memory_id),
        })
    }

    #[allow(
        clippy::needless_collect,
        reason = "ends shared borrow of labile_memories before &mut self.reconsolidate"
    )]
    pub fn reconsolidate_expired(&mut self) -> Vec<ReconsolidatedMemory> {
        let expired_ids: Vec<String> = self
            .labile_memories
            .iter()
            .filter(|(_, state)| !state.is_within_window(self.labile_window))
            .map(|(id, _)| id.clone())
            .collect();
        expired_ids
            .into_iter()
            .filter_map(|id| self.reconsolidate(&id))
            .collect()
    }

    pub fn get_labile_memory_ids(&self) -> Vec<String> {
        self.labile_memories
            .iter()
            .filter(|(_, state)| state.is_within_window(self.labile_window))
            .map(|(id, _)| id.clone())
            .collect()
    }

    pub fn labile_candidates(&self) -> Vec<LabileCandidate> {
        self.labile_memories
            .iter()
            .filter(|(_, state)| state.is_within_window(self.labile_window))
            .map(|(id, state)| LabileCandidate {
                memory_id: id.clone(),
                snapshot: state.original_state.clone(),
                window_expires_at: state.accessed_at + self.labile_window,
            })
            .collect()
    }

    pub fn labile_snapshot(&self, memory_id: &str) -> Option<MemorySnapshot> {
        self.get_labile_state(memory_id)
            .map(|state| state.original_state.clone())
    }

    pub fn close_window(&mut self, memory_id: &str) -> bool {
        self.reconsolidate(memory_id).is_some()
    }

    fn record_retrieval(&self, record: RetrievalRecord) {
        if let Ok(mut history) = self.retrieval_history.write() {
            history.push(record);
            let cutoff = Utc::now() - Duration::days(RETRIEVAL_HISTORY_DAYS);
            history.retain(|r| r.retrieved_at >= cutoff);
        }
    }

    pub fn get_retrieval_count(&self, memory_id: &str) -> u32 {
        self.retrieval_history.read().map_or(0, |history| {
            u32::try_from(history.iter().filter(|r| r.memory_id == memory_id).count())
                .unwrap_or(u32::MAX)
        })
    }

    pub fn get_retrieval_history(&self, memory_id: &str) -> Vec<RetrievalRecord> {
        self.retrieval_history.read().map_or_else(
            |_| Vec::new(),
            |history| {
                history
                    .iter()
                    .filter(|r| r.memory_id == memory_id)
                    .cloned()
                    .collect()
            },
        )
    }

    pub fn get_recent_retrievals(&self, limit: usize) -> Vec<RetrievalRecord> {
        self.retrieval_history.read().map_or_else(
            |_| Vec::new(),
            |history| {
                let mut recent = history.clone();
                recent.sort_by_key(|b| Reverse(b.retrieved_at));
                recent.into_iter().take(limit).collect()
            },
        )
    }

    pub fn get_co_retrieved_memories(&self, memory_id: &str) -> HashMap<String, usize> {
        let mut co_retrieved = HashMap::new();
        if let Ok(history) = self.retrieval_history.read() {
            for record in history.iter().filter(|r| r.memory_id == memory_id) {
                if let Some(context) = &record.context {
                    for co_id in context.co_retrieved.iter().filter(|id| *id != memory_id) {
                        *co_retrieved.entry(co_id.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        co_retrieved
    }

    pub fn get_stats(&self) -> &ReconsolidationStats {
        &self.stats
    }

    pub fn get_labile_window(&self) -> Duration {
        self.labile_window
    }

    pub fn set_labile_window(&mut self, window: Duration) {
        self.labile_window = window;
    }

    pub fn clear_labile_states(&mut self) {
        self.labile_memories.clear();
    }
}

/// Statistics about reconsolidation operations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReconsolidationStats {
    pub total_marked_labile: usize,
    pub total_reconsolidated: usize,
    pub total_modified: usize,
    pub total_modifications: usize,
}

impl ReconsolidationStats {
    pub fn modification_rate(&self) -> f64 {
        ratio(self.total_modifications, self.total_marked_labile)
    }

    pub fn modified_rate(&self) -> f64 {
        ratio(self.total_modified, self.total_reconsolidated)
    }
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        f64::from(u32::try_from(num).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(den).unwrap_or(u32::MAX))
    }
}

fn truncate(s: &str, max_len: usize) -> &str {
    s.get(..s.floor_char_boundary(max_len)).unwrap_or(s)
}
