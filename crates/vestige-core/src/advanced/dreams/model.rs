use super::{
    ConnectionGraph, DateTime, Deserialize, HashSet, MAX_INSIGHTS_PER_DREAM, MIN_NOVELTY_SCORE,
    MIN_SIMILARITY_FOR_CONNECTION, Serialize, Utc, usize_to_f64,
};

/// Result of memory replay during consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryReplay {
    pub sequence: Vec<String>,
    pub synthetic_combinations: Vec<(String, String)>,
    pub discovered_patterns: Vec<Pattern>,
    pub replayed_at: DateTime<Utc>,
}

/// Discovered pattern from memory replay analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pattern {
    pub id: String,
    pub pattern_type: PatternType,
    pub description: String,
    pub memory_ids: Vec<String>,
    pub confidence: f64,
    pub discovered_at: DateTime<Utc>,
}

/// Pattern categories discovered during consolidation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum PatternType {
    Recurring,
    Sequential,
    CoOccurrence,
    Temporal,
    Causal,
}

/// Weighted edge between two memories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConnection {
    pub target_id: String,
    pub strength: f64,
    pub reason: ConnectionReason,
    pub created_at: DateTime<Utc>,
    pub last_strengthened: DateTime<Utc>,
}

/// Reason a memory connection was created.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ConnectionReason {
    Semantic,
    CrossReference,
    Sequential,
    SharedConcepts,
    UserDefined,
    Pattern,
}

impl ConnectionGraph {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public API signature clones reason into both symmetric bidirectional edges"
    )]
    pub fn add_connection(
        &mut self,
        from_id: &str,
        to_id: &str,
        strength: f64,
        reason: ConnectionReason,
    ) {
        let now = Utc::now();
        for (a, b) in [(from_id, to_id), (to_id, from_id)] {
            let list = self.connections.entry(a.to_string()).or_default();
            if let Some(existing) = list.iter_mut().find(|c| c.target_id == b) {
                existing.strength = (existing.strength + strength).min(2.0);
                existing.last_strengthened = now;
            } else {
                list.push(MemoryConnection {
                    target_id: b.to_string(),
                    strength,
                    reason: reason.clone(),
                    created_at: now,
                    last_strengthened: now,
                });
                self.total_created += 1;
            }
        }
    }

    pub fn strengthen_connection(&mut self, from_id: &str, to_id: &str, boost: f64) -> bool {
        let now = Utc::now();
        let mut strengthened = false;
        for (a, b) in [(from_id, to_id), (to_id, from_id)] {
            if let Some(list) = self.connections.get_mut(a)
                && let Some(conn) = list.iter_mut().find(|c| c.target_id == b)
            {
                conn.strength = (conn.strength + boost).min(2.0);
                conn.last_strengthened = now;
                strengthened = true;
            }
        }
        strengthened
    }

    pub fn apply_decay(&mut self, decay_factor: f64) {
        for list in self.connections.values_mut() {
            for conn in list.iter_mut() {
                conn.strength *= decay_factor;
            }
        }
    }

    pub fn prune_weak(&mut self, min_strength: f64) -> usize {
        let mut pruned = 0;
        for list in self.connections.values_mut() {
            let before = list.len();
            list.retain(|c| c.strength >= min_strength);
            pruned += before - list.len();
        }
        self.total_pruned += pruned;
        pruned
    }

    pub fn connection_count(&self, memory_id: &str) -> usize {
        self.connections.get(memory_id).map_or(0, Vec::len)
    }

    pub fn total_connection_strength(&self, memory_id: &str) -> f64 {
        self.connections
            .get(memory_id)
            .map_or(0.0, |list| list.iter().map(|c| c.strength).sum())
    }

    pub fn get_connections(&self, memory_id: &str) -> Vec<&MemoryConnection> {
        self.connections
            .get(memory_id)
            .map_or_else(Vec::new, |list| list.iter().collect())
    }

    pub fn get_stats(&self) -> ConnectionStats {
        let total_connections: usize = self.connections.values().map(Vec::len).sum();
        let total_strength: f64 = self
            .connections
            .values()
            .flat_map(|c| c.iter())
            .map(|c| c.strength)
            .sum();
        ConnectionStats {
            total_memories: self.connections.len(),
            total_connections: total_connections / 2,
            average_strength: if total_connections > 0 {
                total_strength / usize_to_f64(total_connections)
            } else {
                0.0
            },
            total_created: self.total_created / 2,
            total_pruned: self.total_pruned / 2,
        }
    }
}

/// Summary statistics for [`ConnectionGraph`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectionStats {
    pub total_memories: usize,
    pub total_connections: usize,
    pub average_strength: f64,
    pub total_created: usize,
    pub total_pruned: usize,
}

/// Report from a 5-stage consolidation cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationReport {
    pub stage1_replay: Option<MemoryReplay>,
    pub stage2_connections: usize,
    pub stage3_strengthened: usize,
    pub stage4_pruned: usize,
    pub stage5_transferred: Vec<String>,
    pub dream_result: Option<DreamResult>,
    pub duration_ms: u64,
    pub completed_at: DateTime<Utc>,
}

impl Default for ConsolidationReport {
    fn default() -> Self {
        Self::new()
    }
}

impl ConsolidationReport {
    pub fn new() -> Self {
        Self {
            stage1_replay: None,
            stage2_connections: 0,
            stage3_strengthened: 0,
            stage4_pruned: 0,
            stage5_transferred: Vec::new(),
            dream_result: None,
            duration_ms: 0,
            completed_at: Utc::now(),
        }
    }

    pub fn total_insights(&self) -> usize {
        self.dream_result
            .as_ref()
            .map_or(0, |r| r.insights_generated.len())
    }

    pub fn total_new_connections(&self) -> usize {
        self.stage2_connections
            + self
                .dream_result
                .as_ref()
                .map_or(0, |r| r.new_connections_found)
    }
}

pub(super) fn jaccard_ratio<T: Eq + std::hash::Hash>(
    set_a: &HashSet<T>,
    set_b: &HashSet<T>,
) -> f64 {
    let union = set_a.union(set_b).count();
    if union == 0 {
        0.0
    } else {
        usize_to_f64(set_a.intersection(set_b).count()) / usize_to_f64(union)
    }
}

pub(super) fn calculate_memory_similarity(a: &DreamMemory, b: &DreamMemory) -> f64 {
    tag_similarity(&a.tags, &b.tags) * 0.4 + content_word_similarity(&a.content, &b.content) * 0.6
}

pub(super) fn tag_similarity(tags_a: &[String], tags_b: &[String]) -> f64 {
    if tags_a.is_empty() && tags_b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<_> = tags_a.iter().collect();
    let set_b: HashSet<_> = tags_b.iter().collect();
    jaccard_ratio(&set_a, &set_b)
}

pub(super) fn content_words(content: &str) -> HashSet<String> {
    content
        .split_whitespace()
        .map(str::to_lowercase)
        .filter(|w| w.len() > 3)
        .collect()
}

pub(super) fn content_word_similarity(content_a: &str, content_b: &str) -> f64 {
    jaccard_ratio(&content_words(content_a), &content_words(content_b))
}

/// Result of a dream cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamResult {
    pub new_connections_found: usize,
    pub memories_strengthened: usize,
    pub memories_compressed: usize,
    pub insights_generated: Vec<SynthesizedInsight>,
    pub duration_ms: u64,
    pub dreamed_at: DateTime<Utc>,
    pub stats: DreamStats,
}

/// Statistics from a dream cycle.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DreamStats {
    pub memories_analyzed: usize,
    pub connections_evaluated: usize,
    pub clusters_found: usize,
    pub candidates_considered: usize,
}

/// Synthesized insight generated from a memory cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesizedInsight {
    pub id: String,
    pub insight: String,
    pub source_memories: Vec<String>,
    pub confidence: f64,
    pub novelty_score: f64,
    pub insight_type: InsightType,
    pub generated_at: DateTime<Utc>,
    pub tags: Vec<String>,
}

/// Categories of synthesized insights.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum InsightType {
    HiddenConnection,
    RecurringPattern,
    Generalization,
    Contradiction,
    KnowledgeGap,
    TemporalTrend,
    Synthesis,
}

impl InsightType {
    pub const fn description(&self) -> &str {
        match self {
            Self::HiddenConnection => "Hidden connection discovered between concepts",
            Self::RecurringPattern => "Recurring pattern identified across memories",
            Self::Generalization => "General principle derived from specific cases",
            Self::Contradiction => "Potential contradiction detected",
            Self::KnowledgeGap => "Gap in knowledge identified",
            Self::TemporalTrend => "Trend or evolution observed over time",
            Self::Synthesis => "New understanding from combining sources",
        }
    }
}

/// Configuration for dream cycles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamConfig {
    pub max_memories_per_dream: usize,
    pub min_similarity: f64,
    pub max_insights: usize,
    pub min_novelty: f64,
    pub enable_compression: bool,
    pub enable_strengthening: bool,
    pub focus_tags: Vec<String>,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            max_memories_per_dream: 1000,
            min_similarity: MIN_SIMILARITY_FOR_CONNECTION,
            max_insights: MAX_INSIGHTS_PER_DREAM,
            min_novelty: MIN_NOVELTY_SCORE,
            enable_compression: true,
            enable_strengthening: true,
            focus_tags: Vec::new(),
        }
    }
}

/// Memory input snapshot for dreaming.
#[derive(Debug, Clone)]
pub struct DreamMemory {
    pub id: String,
    pub content: String,
    pub embedding: Option<Vec<f32>>,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub access_count: u32,
}

/// Discovered connection between two memories during dreaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredConnection {
    pub from_id: String,
    pub to_id: String,
    pub similarity: f64,
    pub connection_type: DiscoveredConnectionType,
    pub reasoning: String,
    #[serde(default = "Utc::now")]
    pub discovered_at: DateTime<Utc>,
}

/// Categories of connections discovered during dreaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DiscoveredConnectionType {
    Semantic,
    SharedConcept,
    Temporal,
    Complementary,
    CausalChain,
}
