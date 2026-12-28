use super::{
    Arc, DateTime, Deserialize, HashMap, HashSet, MAX_IMPORTANCE, MAX_OUTCOME_HISTORY,
    MIN_IMPORTANCE, RwLock, Serialize, Utc,
};

/// Result of sentiment analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentResult {
    pub polarity: f64,
    pub magnitude: f64,
    pub contributing_words: Vec<String>,
}

/// Reinforcement-learning reward signal tracking memory outcome history.
#[derive(Debug)]
pub struct RewardSignal {
    pub(super) outcome_history: Arc<RwLock<HashMap<String, Outcome>>>,
    pub(super) reward_patterns: Arc<RwLock<Vec<RewardPattern>>>,
}

impl Default for RewardSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl RewardSignal {
    pub fn new() -> Self {
        Self {
            outcome_history: Arc::new(RwLock::new(HashMap::new())),
            reward_patterns: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub fn record_outcome(&self, memory_id: &str, outcome_type: OutcomeType) {
        if let Ok(mut history) = self.outcome_history.write() {
            history
                .entry(memory_id.to_string())
                .or_insert_with(|| Outcome::new(memory_id))
                .record(outcome_type);
            if history.len() > MAX_OUTCOME_HISTORY {
                Self::prune_old_outcomes(&mut history);
            }
        }
    }

    pub fn record_outcome_with_context(
        &self,
        memory_id: &str,
        outcome_type: OutcomeType,
        context_tags: &[String],
    ) {
        let delta = match outcome_type {
            OutcomeType::Helpful | OutcomeType::VeryHelpful => Some(1.0),
            OutcomeType::NotHelpful | OutcomeType::Harmful => Some(-0.5),
            OutcomeType::Neutral => None,
        };
        self.record_outcome(memory_id, outcome_type);
        if let Some(reward) = delta {
            self.learn_pattern(context_tags, reward);
        }
    }

    pub fn compute(&self, memory_id: &str) -> f64 {
        self.outcome_history
            .read()
            .ok()
            .and_then(|h| h.get(memory_id).map(Outcome::reward_score))
            .unwrap_or(0.5)
    }

    pub fn compute_with_context(&self, memory_id: &str, context_tags: &[String]) -> f64 {
        let base_score = self.compute(memory_id);
        let pattern_score = self.compute_pattern_score(context_tags);
        (base_score * 0.7 + pattern_score * 0.3).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub fn explain(&self, memory_id: &str) -> RewardExplanation {
        let score = self.compute(memory_id);
        let (helpful_count, total_count, last_outcome) = self
            .outcome_history
            .read()
            .ok()
            .and_then(|h| {
                h.get(memory_id)
                    .map(|o| (o.helpful_count, o.total_count, o.last_outcome.clone()))
            })
            .unwrap_or((0, 0, None));
        RewardExplanation {
            score,
            helpful_count,
            total_count,
            helpfulness_ratio: if total_count > 0 {
                f64::from(helpful_count) / f64::from(total_count)
            } else {
                0.5
            },
            last_outcome,
        }
    }

    pub fn get_top_performers(&self, limit: usize) -> Vec<(String, f64)> {
        let Ok(history) = self.outcome_history.read() else {
            return Vec::new();
        };
        let mut scores: Vec<_> = history
            .iter()
            .map(|(id, outcome)| (id.clone(), outcome.reward_score()))
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(limit);
        scores
    }

    pub(super) fn learn_pattern(&self, tags: &[String], reward: f64) {
        if let Ok(mut patterns) = self.reward_patterns.write() {
            if let Some(pattern) = patterns.iter_mut().find(|p| p.matches(tags)) {
                pattern.update(reward);
                return;
            }
            patterns.push(RewardPattern::new(tags, reward));
            if patterns.len() > 1000 {
                patterns.sort_by(|a, b| b.strength.total_cmp(&a.strength));
                patterns.truncate(500);
            }
        }
    }

    pub(super) fn compute_pattern_score(&self, tags: &[String]) -> f64 {
        let Ok(patterns) = self.reward_patterns.read() else {
            return 0.5;
        };
        let matching: Vec<_> = patterns.iter().filter(|p| p.matches(tags)).collect();
        if matching.is_empty() {
            return 0.5;
        }
        let total_strength: f64 = matching.iter().map(|p| p.strength.abs()).sum();
        if total_strength <= f64::EPSILON {
            return 0.5;
        }
        let weighted_sum: f64 = matching
            .iter()
            .map(|p| p.strength * (0.5 + p.strength.signum() * 0.5))
            .sum();
        (weighted_sum / total_strength).clamp(0.0, 1.0)
    }

    pub(super) fn prune_old_outcomes(history: &mut HashMap<String, Outcome>) {
        let mut entries: Vec<_> = history
            .iter()
            .map(|(k, v)| (k.clone(), v.reward_score(), v.last_accessed))
            .collect();
        entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
        let keep_count = MAX_OUTCOME_HISTORY * 4 / 5;
        let remove: HashSet<_> = entries
            .into_iter()
            .skip(keep_count)
            .map(|(id, _, _)| id)
            .collect();
        history.retain(|k, _| !remove.contains(k));
    }
}

/// Outcome tracking for a single memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outcome {
    pub memory_id: String,
    pub total_count: u32,
    pub helpful_count: u32,
    pub very_helpful_count: u32,
    pub not_helpful_count: u32,
    pub harmful_count: u32,
    pub last_outcome: Option<OutcomeType>,
    pub last_accessed: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

impl Outcome {
    pub(super) fn new(memory_id: &str) -> Self {
        let now = Utc::now();
        Self {
            memory_id: memory_id.to_string(),
            total_count: 0,
            helpful_count: 0,
            very_helpful_count: 0,
            not_helpful_count: 0,
            harmful_count: 0,
            last_outcome: None,
            last_accessed: now,
            created_at: now,
        }
    }

    pub(super) fn record(&mut self, outcome: OutcomeType) {
        self.total_count += 1;
        self.last_accessed = Utc::now();
        match &outcome {
            OutcomeType::Helpful => self.helpful_count += 1,
            OutcomeType::VeryHelpful => {
                self.helpful_count += 1;
                self.very_helpful_count += 1;
            }
            OutcomeType::NotHelpful => self.not_helpful_count += 1,
            OutcomeType::Harmful => self.harmful_count += 1,
            OutcomeType::Neutral => {}
        }
        self.last_outcome = Some(outcome);
    }

    pub(super) fn reward_score(&self) -> f64 {
        if self.total_count == 0 {
            return 0.5;
        }
        let positive = f64::from(self.helpful_count) + f64::from(self.very_helpful_count) * 0.5;
        let negative = f64::from(self.not_helpful_count) + f64::from(self.harmful_count) * 2.0;
        let ratio = positive / (positive + negative + 1.0);
        let confidence = 1.0 - (1.0 / (f64::from(self.total_count) + 1.0));
        (0.5 * (1.0 - confidence) + ratio * confidence).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }
}

/// Recorded outcome categories.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum OutcomeType {
    VeryHelpful,
    Helpful,
    Neutral,
    NotHelpful,
    Harmful,
}

#[derive(Debug, Clone)]
pub(super) struct RewardPattern {
    pub(super) tags: HashSet<String>,
    pub(super) strength: f64,
    pub(super) observations: u32,
}

impl RewardPattern {
    pub(super) fn new(tags: &[String], initial_reward: f64) -> Self {
        Self {
            tags: tags.iter().cloned().collect(),
            strength: initial_reward.clamp(-1.0, 1.0),
            observations: 1,
        }
    }

    pub(super) fn matches(&self, tags: &[String]) -> bool {
        let tag_set: HashSet<_> = tags.iter().cloned().collect();
        let overlap = self.tags.intersection(&tag_set).count();
        let smaller = self.tags.len().min(tag_set.len());
        overlap >= 1 && overlap * 2 >= smaller
    }

    pub(super) fn update(&mut self, reward: f64) {
        self.observations += 1;
        let alpha = 2.0 / (f64::from(self.observations) + 1.0);
        self.strength = self.strength * (1.0 - alpha) + reward * alpha;
    }
}

/// Transparency breakdown of reward scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardExplanation {
    pub score: f64,
    pub helpful_count: u32,
    pub total_count: u32,
    pub helpfulness_ratio: f64,
    pub last_outcome: Option<OutcomeType>,
}

impl RewardExplanation {
    pub fn explain(&self) -> String {
        if self.total_count == 0 {
            "No usage history yet. Default neutral score.".to_string()
        } else {
            format!(
                "Helpful {}/{} times ({:.0}%). Score: {:.2}",
                self.helpful_count,
                self.total_count,
                self.helpfulness_ratio * 100.0,
                self.score
            )
        }
    }
}
