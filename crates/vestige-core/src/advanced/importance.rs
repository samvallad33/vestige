//! Memory importance evolution from retrieval feedback, recency, and decay.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

const DEFAULT_DECAY_RATE: f64 = 0.95;
const MIN_IMPORTANCE: f64 = 0.01;
const MAX_IMPORTANCE: f64 = 1.0;
const HELPFUL_BOOST: f64 = 1.15;
const UNHELPFUL_PENALTY: f64 = 0.95;

/// Importance score components for a memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceScore {
    pub memory_id: String,
    pub base_importance: f64,
    pub usage_importance: f64,
    pub recency_importance: f64,
    pub connection_importance: f64,
    pub final_score: f64,
    pub retrieval_count: u32,
    pub helpful_count: u32,
    pub last_accessed: Option<DateTime<Utc>>,
    pub calculated_at: DateTime<Utc>,
}

impl ImportanceScore {
    pub fn new(memory_id: &str) -> Self {
        Self {
            memory_id: memory_id.to_string(),
            base_importance: 0.5,
            usage_importance: 0.1,
            recency_importance: 0.5,
            connection_importance: 0.0,
            final_score: 0.5,
            retrieval_count: 0,
            helpful_count: 0,
            last_accessed: None,
            calculated_at: Utc::now(),
        }
    }

    pub fn calculate_final(&mut self) {
        self.final_score = (self.base_importance * 0.2
            + self.usage_importance * 0.4
            + self.recency_importance * 0.25
            + self.connection_importance * 0.15)
            .clamp(MIN_IMPORTANCE, MAX_IMPORTANCE);
        self.calculated_at = Utc::now();
    }

    pub fn helpfulness_ratio(&self) -> f64 {
        if self.retrieval_count == 0 {
            0.5
        } else {
            f64::from(self.helpful_count) / f64::from(self.retrieval_count)
        }
    }
}

/// A usage event for tracking retrieval feedback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageEvent {
    pub memory_id: String,
    pub was_helpful: bool,
    pub context: Option<String>,
    pub timestamp: DateTime<Utc>,
}

/// Configuration for importance decay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceDecayConfig {
    pub decay_rate: f64,
    pub min_importance: f64,
    pub max_importance: f64,
    pub grace_period_days: u32,
    pub recency_half_life_days: f64,
}

impl Default for ImportanceDecayConfig {
    fn default() -> Self {
        Self {
            decay_rate: DEFAULT_DECAY_RATE,
            min_importance: MIN_IMPORTANCE,
            max_importance: MAX_IMPORTANCE,
            grace_period_days: 7,
            recency_half_life_days: 14.0,
        }
    }
}

/// Tracks and evolves memory importance over time.
pub struct ImportanceTracker {
    scores: Arc<RwLock<HashMap<String, ImportanceScore>>>,
    recent_events: Arc<RwLock<Vec<UsageEvent>>>,
    config: ImportanceDecayConfig,
}

impl Default for ImportanceTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportanceTracker {
    pub fn new() -> Self {
        Self::with_config(ImportanceDecayConfig::default())
    }

    pub fn with_config(config: ImportanceDecayConfig) -> Self {
        Self {
            scores: Arc::new(RwLock::new(HashMap::new())),
            recent_events: Arc::new(RwLock::new(Vec::new())),
            config,
        }
    }

    pub fn on_retrieved(&self, memory_id: &str, was_helpful: bool) {
        self.record_retrieval(memory_id, was_helpful, None);
    }

    pub fn on_retrieved_with_context(&self, memory_id: &str, was_helpful: bool, context: &str) {
        self.record_retrieval(memory_id, was_helpful, Some(context.to_string()));
    }

    fn record_retrieval(&self, memory_id: &str, was_helpful: bool, context: Option<String>) {
        let now = Utc::now();
        if let Ok(mut events) = self.recent_events.write() {
            events.push(UsageEvent {
                memory_id: memory_id.to_string(),
                was_helpful,
                context,
                timestamp: now,
            });
            let cutoff = now - Duration::days(30);
            events.retain(|e| e.timestamp > cutoff);
        }

        if let Ok(mut scores) = self.scores.write() {
            let score = scores
                .entry(memory_id.to_string())
                .or_insert_with(|| ImportanceScore::new(memory_id));
            score.retrieval_count += 1;
            score.last_accessed = Some(now);
            if was_helpful {
                score.helpful_count += 1;
                score.usage_importance =
                    (score.usage_importance * HELPFUL_BOOST).min(self.config.max_importance);
            } else {
                score.usage_importance =
                    (score.usage_importance * UNHELPFUL_PENALTY).max(self.config.min_importance);
            }
            score.recency_importance = 1.0;
            score.calculate_final();
        }
    }

    pub fn apply_importance_decay(&self) {
        let now = Utc::now();
        if let Ok(mut scores) = self.scores.write() {
            for score in scores.values_mut() {
                let days_inactive = score
                    .last_accessed
                    .map_or(self.config.grace_period_days + 1, |last| {
                        u32::try_from((now - last).num_days().max(0)).unwrap_or(u32::MAX)
                    });
                if days_inactive > self.config.grace_period_days {
                    let decay_days = days_inactive - self.config.grace_period_days;
                    let decay_factor = self
                        .config
                        .decay_rate
                        .powi(i32::try_from(decay_days).unwrap_or(i32::MAX));
                    score.usage_importance =
                        (score.usage_importance * decay_factor).max(self.config.min_importance);
                }

                let recency_days =
                    score
                        .last_accessed
                        .map_or(self.config.recency_half_life_days * 2.0, |last| {
                            f64::from(
                                i32::try_from(
                                    (now - last).num_days().clamp(0, i64::from(i32::MAX)),
                                )
                                .unwrap_or(i32::MAX),
                            )
                        });
                score.recency_importance =
                    0.5_f64.powf(recency_days / self.config.recency_half_life_days);
                score.calculate_final();
            }
        }
    }

    pub fn weight_by_importance<T: HasMemoryId + Clone>(
        &self,
        results: Vec<T>,
    ) -> Vec<WeightedResult<T>> {
        let scores = self.scores.read().ok();
        results
            .into_iter()
            .map(|result| {
                let importance = scores
                    .as_ref()
                    .and_then(|s| s.get(result.memory_id()))
                    .map_or(0.5, |s| s.final_score);
                WeightedResult { result, importance }
            })
            .collect()
    }

    pub fn get_importance(&self, memory_id: &str) -> Option<ImportanceScore> {
        self.scores
            .read()
            .ok()
            .and_then(|scores| scores.get(memory_id).cloned())
    }

    pub fn set_base_importance(&self, memory_id: &str, base_importance: f64) {
        self.update_clamped(memory_id, base_importance, |s, v| s.base_importance = v);
    }

    pub fn set_connection_importance(&self, memory_id: &str, connection_importance: f64) {
        self.update_clamped(memory_id, connection_importance, |s, v| {
            s.connection_importance = v;
        });
    }

    fn update_clamped(&self, memory_id: &str, value: f64, set: fn(&mut ImportanceScore, f64)) {
        if let Ok(mut scores) = self.scores.write() {
            let score = scores
                .entry(memory_id.to_string())
                .or_insert_with(|| ImportanceScore::new(memory_id));
            set(
                score,
                value.clamp(self.config.min_importance, self.config.max_importance),
            );
            score.calculate_final();
        }
    }

    pub fn get_all_scores(&self) -> Vec<ImportanceScore> {
        self.scores
            .read()
            .map_or_else(|_| Vec::new(), |scores| scores.values().cloned().collect())
    }

    pub fn get_top_by_importance(&self, limit: usize) -> Vec<ImportanceScore> {
        let mut scores = self.get_all_scores();
        scores.sort_by(|a, b| b.final_score.total_cmp(&a.final_score));
        scores.truncate(limit);
        scores
    }

    pub fn get_neglected_memories(&self, limit: usize) -> Vec<ImportanceScore> {
        let mut scores: Vec<_> = self
            .get_all_scores()
            .into_iter()
            .filter(|s| s.base_importance > 0.6 && s.usage_importance < 0.3)
            .collect();
        scores.sort_by(|a, b| {
            (b.base_importance - b.usage_importance)
                .total_cmp(&(a.base_importance - a.usage_importance))
        });
        scores.truncate(limit);
        scores
    }

    pub fn clear(&self) {
        if let Ok(mut scores) = self.scores.write() {
            scores.clear();
        }
        if let Ok(mut events) = self.recent_events.write() {
            events.clear();
        }
    }
}

/// Trait for types carrying a memory ID.
pub trait HasMemoryId {
    fn memory_id(&self) -> &str;
}

/// A search result weighted by importance.
#[derive(Debug, Clone)]
pub struct WeightedResult<T> {
    pub result: T,
    pub importance: f64,
}

impl<T> WeightedResult<T> {
    pub fn combined_score(&self, relevance: f64) -> f64 {
        relevance * (0.7 + 0.6 * self.importance)
    }
}

/// Simple memory ID wrapper for search results.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f64,
}

impl HasMemoryId for SearchResult {
    fn memory_id(&self) -> &str {
        &self.id
    }
}
