//! Memory Dreams — sleep-inspired consolidation, connection discovery, and insight synthesis.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

const MIN_SIMILARITY_FOR_CONNECTION: f64 = 0.5;
const MAX_INSIGHTS_PER_DREAM: usize = 10;
const MIN_NOVELTY_SCORE: f64 = 0.3;
const MIN_MEMORIES_FOR_INSIGHT: usize = 2;
const DEFAULT_CONSOLIDATION_INTERVAL_HOURS: i64 = 6;
const DEFAULT_ACTIVITY_WINDOW_SECS: i64 = 300;
const MIN_IDLE_TIME_FOR_CONSOLIDATION_MINS: i64 = 30;
const MIN_BRIEF_IDLE_MINS: i64 = 5;
const CONNECTION_DECAY_FACTOR: f64 = 0.95;
const MIN_CONNECTION_STRENGTH: f64 = 0.1;
const MAX_STORED_DREAM_CONNECTIONS: usize = 200_000;
const MAX_REPLAY_MEMORIES: usize = 100;

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Tracks user activity timestamps to detect low-activity periods.
#[derive(Debug, Clone)]
pub struct ActivityTracker {
    activity_log: VecDeque<DateTime<Utc>>,
    max_log_size: usize,
    activity_window: Duration,
}

impl Default for ActivityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivityTracker {
    pub fn new() -> Self {
        Self {
            activity_log: VecDeque::with_capacity(1000),
            max_log_size: 1000,
            activity_window: Duration::seconds(DEFAULT_ACTIVITY_WINDOW_SECS),
        }
    }

    pub fn record_activity(&mut self) {
        self.activity_log.push_back(Utc::now());
        while self.activity_log.len() > self.max_log_size {
            self.activity_log.pop_front();
        }
    }

    pub fn activity_rate(&self) -> f64 {
        let window_start = Utc::now() - self.activity_window;
        let recent_count = self
            .activity_log
            .iter()
            .filter(|&&t| t >= window_start)
            .count();
        let window_secs = f64::from(
            i32::try_from(
                self.activity_window
                    .num_seconds()
                    .clamp(0, i64::from(i32::MAX)),
            )
            .unwrap_or(i32::MAX),
        );
        let window_minutes = window_secs / 60.0;
        if window_minutes > 0.0 {
            usize_to_f64(recent_count) / window_minutes
        } else {
            0.0
        }
    }

    pub fn time_since_last_activity(&self) -> Option<Duration> {
        self.activity_log.back().map(|&last| Utc::now() - last)
    }

    pub fn is_idle(&self) -> bool {
        self.time_since_last_activity()
            .is_none_or(|d| d >= Duration::minutes(MIN_IDLE_TIME_FOR_CONSOLIDATION_MINS))
    }

    pub fn get_stats(&self) -> ActivityStats {
        ActivityStats {
            total_events: self.activity_log.len(),
            events_per_minute: self.activity_rate(),
            last_activity: self.activity_log.back().copied(),
            is_idle: self.is_idle(),
        }
    }
}

/// Activity rate snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityStats {
    pub total_events: usize,
    pub events_per_minute: f64,
    pub last_activity: Option<DateTime<Utc>>,
    pub is_idle: bool,
}

/// Schedules and runs 5-stage sleep-inspired consolidation cycles.
#[derive(Debug)]
pub struct ConsolidationScheduler {
    last_consolidation: DateTime<Utc>,
    consolidation_interval: Duration,
    activity_tracker: ActivityTracker,
    consolidation_history: Vec<ConsolidationReport>,
    auto_enabled: bool,
    dreamer: MemoryDreamer,
    connections: Arc<RwLock<ConnectionGraph>>,
}

impl Default for ConsolidationScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl ConsolidationScheduler {
    pub fn new() -> Self {
        let interval = Duration::hours(DEFAULT_CONSOLIDATION_INTERVAL_HOURS);
        Self {
            last_consolidation: Utc::now() - interval,
            consolidation_interval: interval,
            activity_tracker: ActivityTracker::new(),
            consolidation_history: Vec::new(),
            auto_enabled: true,
            dreamer: MemoryDreamer::new(),
            connections: Arc::new(RwLock::new(ConnectionGraph::new())),
        }
    }

    pub fn with_interval(interval_hours: i64) -> Self {
        let mut scheduler = Self::new();
        scheduler.consolidation_interval = Duration::hours(interval_hours);
        scheduler
    }

    pub fn record_activity(&mut self) {
        self.activity_tracker.record_activity();
    }

    pub fn should_consolidate(&self) -> bool {
        if !self.auto_enabled {
            return false;
        }
        let time_since_last = Utc::now() - self.last_consolidation;
        let is_idle = self.activity_tracker.is_idle();
        if time_since_last >= self.consolidation_interval && is_idle {
            return true;
        }
        let briefly_idle = self
            .activity_tracker
            .time_since_last_activity()
            .is_none_or(|d| d >= Duration::minutes(MIN_BRIEF_IDLE_MINS));
        (time_since_last >= Duration::hours(6) && briefly_idle)
            || (time_since_last >= Duration::hours(2) && briefly_idle && !is_idle)
    }

    pub fn should_consolidate_force(&self) -> bool {
        Utc::now() - self.last_consolidation >= self.consolidation_interval
    }

    pub async fn run_consolidation_cycle(
        &mut self,
        memories: &[DreamMemory],
    ) -> ConsolidationReport {
        let start = Instant::now();
        let replay = Self::stage1_replay(memories);
        let stage2_connections = self.stage2_cross_reference(memories, &replay);
        let stage3_strengthened = self.stage3_strengthen(&replay);
        let stage4_pruned = self.stage4_prune();
        let stage5_transferred = self.stage5_transfer(memories);
        let dream_result = Some(self.dreamer.dream(memories).await);

        let now = Utc::now();
        self.last_consolidation = now;
        let report = ConsolidationReport {
            stage1_replay: Some(replay),
            stage2_connections,
            stage3_strengthened,
            stage4_pruned,
            stage5_transferred,
            dream_result,
            duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            completed_at: now,
        };
        self.consolidation_history.push(report.clone());
        if self.consolidation_history.len() > 100 {
            self.consolidation_history.remove(0);
        }
        report
    }

    fn stage1_replay(memories: &[DreamMemory]) -> MemoryReplay {
        let mut sorted: Vec<_> = memories.iter().collect();
        sorted.sort_by_key(|m| std::cmp::Reverse(m.created_at));
        sorted.truncate(MAX_REPLAY_MEMORIES);
        sorted.sort_by_key(|m| m.created_at);

        let sequence: Vec<String> = sorted.iter().map(|m| m.id.clone()).collect();
        let mut synthetic_combinations = Vec::new();
        for (i, first) in sorted
            .iter()
            .enumerate()
            .take(sorted.len().saturating_sub(1))
        {
            if let Some(window) = sorted.get((i + 1)..sorted.len().min(i + 5)) {
                for second in window {
                    synthetic_combinations.push((first.id.clone(), second.id.clone()));
                }
            }
        }
        MemoryReplay {
            sequence,
            synthetic_combinations,
            discovered_patterns: Self::discover_replay_patterns(&sorted),
            replayed_at: Utc::now(),
        }
    }

    fn discover_replay_patterns(memories: &[&DreamMemory]) -> Vec<Pattern> {
        let mut tag_counts: HashMap<String, usize> = HashMap::new();
        for memory in memories {
            for tag in &memory.tags {
                *tag_counts.entry(tag.clone()).or_default() += 1;
            }
        }
        let mem_count_f = usize_to_f64(memories.len());
        tag_counts
            .into_iter()
            .filter(|(_, count)| *count >= 3)
            .map(|(tag, count)| Pattern {
                id: format!("pattern-{}", Uuid::new_v4()),
                pattern_type: PatternType::Recurring,
                description: format!("Recurring theme '{tag}' across {count} memories"),
                memory_ids: memories
                    .iter()
                    .filter(|m| m.tags.contains(&tag))
                    .map(|m| m.id.clone())
                    .collect(),
                confidence: (usize_to_f64(count) / mem_count_f).min(1.0),
                discovered_at: Utc::now(),
            })
            .collect()
    }

    fn stage2_cross_reference(&self, memories: &[DreamMemory], replay: &MemoryReplay) -> usize {
        let memory_map: HashMap<_, _> = memories.iter().map(|m| (m.id.as_str(), m)).collect();
        let mut connections_found = 0;
        if let Ok(mut graph) = self.connections.write() {
            for (id_a, id_b) in &replay.synthetic_combinations {
                if let (Some(&mem_a), Some(&mem_b)) =
                    (memory_map.get(id_a.as_str()), memory_map.get(id_b.as_str()))
                {
                    let similarity = calculate_memory_similarity(mem_a, mem_b);
                    if similarity >= MIN_SIMILARITY_FOR_CONNECTION {
                        graph.add_connection(
                            id_a,
                            id_b,
                            similarity,
                            ConnectionReason::CrossReference,
                        );
                        connections_found += 1;
                    }
                }
            }
        }
        connections_found
    }

    fn stage3_strengthen(&self, replay: &MemoryReplay) -> usize {
        let mut strengthened = 0;
        if let Ok(mut graph) = self.connections.write() {
            for window in replay.sequence.windows(2) {
                if let [id_a, id_b] = window
                    && graph.strengthen_connection(id_a, id_b, 0.1)
                {
                    strengthened += 1;
                }
            }
            for pattern in &replay.discovered_patterns {
                for (i, id_i) in pattern.memory_ids.iter().enumerate() {
                    if let Some(rest) = pattern.memory_ids.get(i + 1..) {
                        for id_j in rest {
                            if graph.strengthen_connection(id_i, id_j, 0.05 * pattern.confidence) {
                                strengthened += 1;
                            }
                        }
                    }
                }
            }
        }
        strengthened
    }

    fn stage4_prune(&self) -> usize {
        self.connections.write().map_or(0, |mut graph| {
            graph.apply_decay(CONNECTION_DECAY_FACTOR);
            graph.prune_weak(MIN_CONNECTION_STRENGTH)
        })
    }

    fn stage5_transfer(&self, memories: &[DreamMemory]) -> Vec<String> {
        self.connections.read().map_or_else(
            |_| Vec::new(),
            |graph| {
                memories
                    .iter()
                    .filter(|m| {
                        m.access_count >= 3
                            && graph.connection_count(&m.id) >= 2
                            && graph.total_connection_strength(&m.id) >= 1.0
                    })
                    .map(|m| m.id.clone())
                    .collect()
            },
        )
    }

    pub fn set_auto_enabled(&mut self, enabled: bool) {
        self.auto_enabled = enabled;
    }
    pub fn get_history(&self) -> &[ConsolidationReport] {
        &self.consolidation_history
    }
    pub fn get_activity_stats(&self) -> ActivityStats {
        self.activity_tracker.get_stats()
    }

    pub fn time_until_next(&self) -> Duration {
        let elapsed = Utc::now() - self.last_consolidation;
        if elapsed >= self.consolidation_interval {
            Duration::zero()
        } else {
            self.consolidation_interval - elapsed
        }
    }

    pub fn dreamer(&self) -> &MemoryDreamer {
        &self.dreamer
    }

    pub fn get_connection_stats(&self) -> Option<ConnectionStats> {
        self.connections.read().ok().map(|g| g.get_stats())
    }
}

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

/// Bidirectional connection graph between memories.
#[derive(Debug, Clone, Default)]
pub struct ConnectionGraph {
    connections: HashMap<String, Vec<MemoryConnection>>,
    total_created: usize,
    total_pruned: usize,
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

fn jaccard_ratio<T: Eq + std::hash::Hash>(set_a: &HashSet<T>, set_b: &HashSet<T>) -> f64 {
    let union = set_a.union(set_b).count();
    if union == 0 {
        0.0
    } else {
        usize_to_f64(set_a.intersection(set_b).count()) / usize_to_f64(union)
    }
}

fn calculate_memory_similarity(a: &DreamMemory, b: &DreamMemory) -> f64 {
    tag_similarity(&a.tags, &b.tags) * 0.4 + content_word_similarity(&a.content, &b.content) * 0.6
}

fn tag_similarity(tags_a: &[String], tags_b: &[String]) -> f64 {
    if tags_a.is_empty() && tags_b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<_> = tags_a.iter().collect();
    let set_b: HashSet<_> = tags_b.iter().collect();
    jaccard_ratio(&set_a, &set_b)
}

fn content_words(content: &str) -> HashSet<String> {
    content
        .split_whitespace()
        .map(str::to_lowercase)
        .filter(|w| w.len() > 3)
        .collect()
}

fn content_word_similarity(content_a: &str, content_b: &str) -> f64 {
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

/// Shared-state memory dreamer for enhanced consolidation.
#[derive(Debug, Clone)]
pub struct MemoryDreamer {
    config: DreamConfig,
    dream_history: Arc<RwLock<Vec<DreamResult>>>,
    insights: Arc<RwLock<Vec<SynthesizedInsight>>>,
    connections: Arc<RwLock<Vec<DiscoveredConnection>>>,
}

impl Default for MemoryDreamer {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryDreamer {
    pub fn new() -> Self {
        Self::with_config(DreamConfig::default())
    }

    pub fn with_config(config: DreamConfig) -> Self {
        Self {
            config,
            dream_history: Arc::new(RwLock::new(Vec::new())),
            insights: Arc::new(RwLock::new(Vec::new())),
            connections: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub async fn dream(&self, memories: &[DreamMemory]) -> DreamResult {
        self.dream_with_connections(memories).await.0
    }

    pub async fn dream_with_config(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> DreamResult {
        self.dream_with_config_and_connections(memories, config)
            .await
            .0
    }

    pub fn dream_with_connections(
        &self,
        memories: &[DreamMemory],
    ) -> impl Future<Output = (DreamResult, Vec<DiscoveredConnection>)> {
        std::future::ready(self.run_dream(memories, &self.config))
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public signature takes owned DreamConfig to match blocking sibling"
    )]
    pub fn dream_with_config_and_connections(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> impl Future<Output = (DreamResult, Vec<DiscoveredConnection>)> {
        std::future::ready(self.run_dream(memories, &config))
    }

    pub fn dream_with_connections_blocking(
        &self,
        memories: &[DreamMemory],
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        self.run_dream(memories, &self.config)
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public blocking twin matches async signature taking owned DreamConfig"
    )]
    pub fn dream_with_config_and_connections_blocking(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        self.run_dream(memories, &config)
    }

    fn run_dream(
        &self,
        memories: &[DreamMemory],
        config: &DreamConfig,
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        let start = Instant::now();
        let mut stats = DreamStats::default();
        let working_memories: Vec<_> = memories
            .iter()
            .filter(|m| {
                config.focus_tags.is_empty() || m.tags.iter().any(|t| config.focus_tags.contains(t))
            })
            .take(config.max_memories_per_dream)
            .collect();
        stats.memories_analyzed = working_memories.len();

        let new_connections =
            Self::discover_connections(&working_memories, &mut stats, config.min_similarity);
        let clusters = Self::find_clusters(&new_connections);
        stats.clusters_found = clusters.len();
        let insights = Self::generate_insights(&working_memories, &clusters, &mut stats, config);

        let memories_strengthened = if config.enable_strengthening {
            Self::identify_memories_to_strengthen(&new_connections)
        } else {
            0
        };
        let memories_compressed = if config.enable_compression {
            Self::identify_compression_candidates(&working_memories)
        } else {
            0
        };

        self.store_connections(&new_connections);
        self.store_insights(&insights);

        let result = DreamResult {
            new_connections_found: new_connections.len(),
            memories_strengthened,
            memories_compressed,
            insights_generated: insights,
            duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            dreamed_at: Utc::now(),
            stats,
        };
        if let Ok(mut history) = self.dream_history.write() {
            history.push(result.clone());
            if history.len() > 100 {
                history.remove(0);
            }
        }
        (result, new_connections)
    }

    pub fn synthesize_insights(&self, memories: &[DreamMemory]) -> Vec<SynthesizedInsight> {
        let mut stats = DreamStats::default();
        let refs: Vec<_> = memories.iter().collect();
        let connections = Self::discover_connections(&refs, &mut stats, self.config.min_similarity);
        let clusters = Self::find_clusters(&connections);
        Self::generate_insights(&refs, &clusters, &mut stats, &self.config)
    }

    pub fn get_insights(&self) -> Vec<SynthesizedInsight> {
        self.insights
            .read()
            .map_or_else(|_| Vec::new(), |i| i.clone())
    }

    pub fn get_insights_by_type(&self, insight_type: &InsightType) -> Vec<SynthesizedInsight> {
        self.insights.read().map_or_else(
            |_| Vec::new(),
            |insights| {
                insights
                    .iter()
                    .filter(|i| {
                        std::mem::discriminant(&i.insight_type)
                            == std::mem::discriminant(insight_type)
                    })
                    .cloned()
                    .collect()
            },
        )
    }

    pub fn get_dream_history(&self) -> Vec<DreamResult> {
        self.dream_history
            .read()
            .map_or_else(|_| Vec::new(), |h| h.clone())
    }

    pub fn get_connections(&self) -> Vec<DiscoveredConnection> {
        self.connections
            .read()
            .map_or_else(|_| Vec::new(), |c| c.clone())
    }

    fn discover_connections(
        memories: &[&DreamMemory],
        stats: &mut DreamStats,
        min_similarity: f64,
    ) -> Vec<DiscoveredConnection> {
        let mut connections = Vec::new();
        for (i, mem_a) in memories.iter().enumerate() {
            if let Some(rest) = memories.get(i + 1..) {
                for mem_b in rest {
                    stats.connections_evaluated += 1;
                    let similarity = calculate_memory_similarity(mem_a, mem_b);
                    if similarity >= min_similarity {
                        let connection_type =
                            Self::determine_connection_type(mem_a, mem_b, similarity);
                        let reasoning =
                            Self::generate_connection_reasoning(mem_a, mem_b, &connection_type);
                        connections.push(DiscoveredConnection {
                            from_id: mem_a.id.clone(),
                            to_id: mem_b.id.clone(),
                            similarity,
                            connection_type,
                            reasoning,
                            discovered_at: Utc::now(),
                        });
                    }
                }
            }
        }
        connections
    }

    fn determine_connection_type(
        a: &DreamMemory,
        b: &DreamMemory,
        similarity: f64,
    ) -> DiscoveredConnectionType {
        if a.tags.iter().filter(|t| b.tags.contains(t)).count() >= 2 {
            DiscoveredConnectionType::SharedConcept
        } else if (a.created_at - b.created_at).num_hours().abs() <= 24 && similarity > 0.6 {
            DiscoveredConnectionType::Temporal
        } else if similarity > 0.8 {
            DiscoveredConnectionType::Semantic
        } else {
            DiscoveredConnectionType::Complementary
        }
    }

    fn generate_connection_reasoning(
        a: &DreamMemory,
        b: &DreamMemory,
        conn_type: &DiscoveredConnectionType,
    ) -> String {
        match conn_type {
            DiscoveredConnectionType::Semantic => format!(
                "High semantic similarity between '{}...' and '{}...'",
                truncate(&a.content, 30),
                truncate(&b.content, 30)
            ),
            DiscoveredConnectionType::SharedConcept => {
                let shared: Vec<_> = a.tags.iter().filter(|t| b.tags.contains(t)).collect();
                format!("Shared concepts: {shared:?}")
            }
            DiscoveredConnectionType::Temporal => "Created within close time proximity".to_string(),
            DiscoveredConnectionType::Complementary => {
                "Memories provide complementary information".to_string()
            }
            DiscoveredConnectionType::CausalChain => {
                "Potential cause-effect relationship".to_string()
            }
        }
    }

    fn find_clusters(connections: &[DiscoveredConnection]) -> Vec<Vec<String>> {
        let mut clusters: Vec<HashSet<String>> = Vec::new();
        for conn in connections {
            let found_idx = clusters
                .iter()
                .position(|c| c.contains(&conn.from_id) || c.contains(&conn.to_id));
            if let Some(cluster) = found_idx.and_then(|i| clusters.get_mut(i)) {
                cluster.insert(conn.from_id.clone());
                cluster.insert(conn.to_id.clone());
            } else {
                clusters.push(HashSet::from([conn.from_id.clone(), conn.to_id.clone()]));
            }
        }

        let mut merged = true;
        while merged {
            merged = false;
            for i in 0..clusters.len() {
                let (head, tail) = clusters.split_at_mut(i + 1);
                let Some(left) = head.get_mut(i) else { break };
                for right in tail {
                    if !left.is_disjoint(right) {
                        left.extend(std::mem::take(right));
                        merged = true;
                        break;
                    }
                }
                if merged {
                    clusters.retain(|c| !c.is_empty());
                    break;
                }
            }
        }

        clusters
            .into_iter()
            .filter(|c| c.len() >= MIN_MEMORIES_FOR_INSIGHT)
            .map(|c| c.into_iter().collect())
            .collect()
    }

    fn generate_insights(
        memories: &[&DreamMemory],
        clusters: &[Vec<String>],
        stats: &mut DreamStats,
        config: &DreamConfig,
    ) -> Vec<SynthesizedInsight> {
        let mut insights = Vec::new();
        let memory_map: HashMap<_, _> = memories.iter().map(|m| (&m.id, *m)).collect();

        for cluster in clusters {
            stats.candidates_considered += 1;
            let cluster_memories: Vec<_> = cluster
                .iter()
                .filter_map(|id| memory_map.get(&id).copied())
                .collect();
            if cluster_memories.len() < MIN_MEMORIES_FOR_INSIGHT {
                continue;
            }
            if let Some(insight) = Self::generate_insight_from_cluster(&cluster_memories)
                && insight.novelty_score >= config.min_novelty
            {
                insights.push(insight);
            }
            if insights.len() >= config.max_insights {
                break;
            }
        }
        insights
    }

    fn generate_insight_from_cluster(memories: &[&DreamMemory]) -> Option<SynthesizedInsight> {
        if memories.is_empty() {
            return None;
        }
        let all_tags: HashSet<_> = memories
            .iter()
            .flat_map(|m| m.tags.iter().cloned())
            .collect();
        let common_tags: Vec<_> = all_tags
            .into_iter()
            .filter(|t| memories.iter().filter(|m| m.tags.contains(t)).count() > memories.len() / 2)
            .collect();

        let (insight_text, insight_type) = Self::synthesize_insight_text(memories, &common_tags);
        let novelty_score = Self::calculate_novelty(&insight_text, memories);
        let confidence = Self::calculate_insight_confidence(memories);

        Some(SynthesizedInsight {
            id: format!("insight-{}", Uuid::new_v4()),
            insight: insight_text,
            source_memories: memories.iter().map(|m| m.id.clone()).collect(),
            confidence,
            novelty_score,
            insight_type,
            generated_at: Utc::now(),
            tags: common_tags,
        })
    }

    fn synthesize_insight_text(
        memories: &[&DreamMemory],
        common_tags: &[String],
    ) -> (String, InsightType) {
        let time_span_days = memories
            .iter()
            .map(|m| m.created_at)
            .fold(None::<(DateTime<Utc>, DateTime<Utc>)>, |acc, t| match acc {
                None => Some((t, t)),
                Some((lo, hi)) => Some((lo.min(t), hi.max(t))),
            })
            .map_or(0, |(lo, hi)| (hi - lo).num_days());

        let topic = common_tags.first().map_or("topic", String::as_str);
        let len = memories.len();
        if time_span_days > 30 {
            (
                format!(
                    "Pattern observed over {time_span_days} days in '{topic}': recurring theme across {len} related memories"
                ),
                InsightType::TemporalTrend,
            )
        } else if common_tags.len() >= 2 {
            let tag_a = common_tags.first().map_or("A", String::as_str);
            let tag_b = common_tags.get(1).map_or("B", String::as_str);
            (
                format!("Connection between '{tag_a}' and '{tag_b}' found across {len} memories"),
                InsightType::HiddenConnection,
            )
        } else if len >= 3 {
            (
                format!(
                    "Recurring pattern in '{topic}': {len} instances identified with common characteristics"
                ),
                InsightType::RecurringPattern,
            )
        } else {
            (
                format!(
                    "Synthesis: {len} related memories about '{topic}' suggest broader understanding"
                ),
                InsightType::Synthesis,
            )
        }
    }

    fn calculate_novelty(insight: &str, source_memories: &[&DreamMemory]) -> f64 {
        let insight_words = content_words(insight);
        if insight_words.is_empty() {
            return 0.3;
        }
        let source_words: HashSet<_> = source_memories
            .iter()
            .flat_map(|m| m.content.split_whitespace())
            .map(str::to_lowercase)
            .filter(|w| w.len() > 3)
            .collect();

        let novel_f = usize_to_f64(insight_words.difference(&source_words).count());
        let word_novelty = (novel_f / usize_to_f64(insight_words.len())) * 0.5;
        let source_bonus = ((usize_to_f64(source_memories.len()) - 2.0) * 0.1).clamp(0.0, 0.3);
        (word_novelty + source_bonus + 0.2).min(1.0)
    }

    fn calculate_insight_confidence(memories: &[&DreamMemory]) -> f64 {
        let count_f = usize_to_f64(memories.len());
        let count_factor = (count_f / 5.0).min(1.0) * 0.4;
        let avg_access = memories
            .iter()
            .map(|m| f64::from(m.access_count))
            .sum::<f64>()
            / count_f;
        let access_factor = (avg_access / 10.0).min(1.0) * 0.3;
        let tag_factor = Self::average_tag_overlap(memories) * 0.3;
        (count_factor + access_factor + tag_factor).min(0.95)
    }

    fn average_tag_overlap(memories: &[&DreamMemory]) -> f64 {
        if memories.len() < 2 {
            return 0.0;
        }
        let mut total_overlap = 0.0;
        let mut comparisons = 0u32;
        for (i, mem_a) in memories.iter().enumerate() {
            if let Some(rest) = memories.get(i + 1..) {
                for mem_b in rest {
                    total_overlap += tag_similarity(&mem_a.tags, &mem_b.tags);
                    comparisons += 1;
                }
            }
        }
        if comparisons == 0 {
            0.0
        } else {
            total_overlap / f64::from(comparisons)
        }
    }

    fn identify_memories_to_strengthen(connections: &[DiscoveredConnection]) -> usize {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for conn in connections {
            *counts.entry(&conn.from_id).or_default() += 1;
            *counts.entry(&conn.to_id).or_default() += 1;
        }
        if counts.is_empty() {
            return 0;
        }
        let avg = usize_to_f64(counts.values().sum()) / usize_to_f64(counts.len());
        counts.values().filter(|&&c| usize_to_f64(c) > avg).count()
    }

    fn identify_compression_candidates(memories: &[&DreamMemory]) -> usize {
        let old_threshold = Utc::now() - Duration::days(60);
        memories
            .iter()
            .filter(|m| m.created_at < old_threshold && m.access_count < 3)
            .count()
            / 3
    }

    fn store_connections(&self, connections: &[DiscoveredConnection]) {
        if let Ok(mut stored) = self.connections.write() {
            stored.extend(connections.iter().cloned());
            if stored.len() > MAX_STORED_DREAM_CONNECTIONS {
                let now = Utc::now();
                stored.sort_unstable_by(|a, b| {
                    let score = |c: &DiscoveredConnection| -> f64 {
                        let secs = now
                            .signed_duration_since(c.discovered_at)
                            .num_seconds()
                            .clamp(0, i64::from(i32::MAX));
                        let age_days =
                            f64::from(i32::try_from(secs).unwrap_or(i32::MAX)) / 86_400.0;
                        c.similarity * 0.6 + (0.5_f64).powf(age_days / 7.0) * 0.4
                    };
                    score(b).total_cmp(&score(a))
                });
                stored.truncate(MAX_STORED_DREAM_CONNECTIONS);
            }
        }
    }

    fn store_insights(&self, insights: &[SynthesizedInsight]) {
        if let Ok(mut stored) = self.insights.write() {
            stored.extend(insights.iter().cloned());
            let len = stored.len();
            if len > 500 {
                stored.drain(0..(len - 500));
            }
        }
    }
}

fn truncate(s: &str, max_len: usize) -> &str {
    s.get(..s.floor_char_boundary(max_len)).unwrap_or(s)
}
