use super::{
    AccessPattern, ArousalExplanation, ArousalSignal, AttentionExplanation, AttentionSignal,
    Context, DEFAULT_AROUSAL_WEIGHT, DEFAULT_ATTENTION_WEIGHT, DEFAULT_NOVELTY_WEIGHT,
    DEFAULT_REWARD_WEIGHT, DateTime, Deserialize, NoveltyExplanation, NoveltySignal, OutcomeType,
    RewardExplanation, RewardSignal, Serialize, Session, Utc,
};

/// Composite multi-channel importance signaling system.
#[derive(Debug)]
pub struct ImportanceSignals {
    pub novelty: NoveltySignal,
    pub arousal: ArousalSignal,
    pub reward: RewardSignal,
    pub attention: AttentionSignal,
    pub(super) weights: CompositeWeights,
}

impl Default for ImportanceSignals {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportanceSignals {
    pub fn new() -> Self {
        Self {
            novelty: NoveltySignal::new(),
            arousal: ArousalSignal::new(),
            reward: RewardSignal::new(),
            attention: AttentionSignal::new(),
            weights: CompositeWeights::default(),
        }
    }

    pub fn with_weights(mut self, weights: CompositeWeights) -> Self {
        self.weights = weights;
        self
    }

    pub fn compute_importance(&self, content: &str, context: &Context) -> ImportanceScore {
        let _ = (content, context);
        ImportanceScore::not_scored(&self.weights)
    }

    pub fn compute_importance_explicit(
        &self,
        content: &str,
        context: &Context,
        memory_id: Option<&str>,
        access_pattern: Option<&AccessPattern>,
    ) -> ImportanceScore {
        let _ = (content, context, memory_id, access_pattern);
        ImportanceScore::not_scored(&self.weights)
    }

    pub fn learn_content(&mut self, content: &str) {
        let _ = content;
    }

    pub fn record_outcome(&self, memory_id: &str, outcome: OutcomeType) {
        self.reward.record_outcome(memory_id, outcome);
    }

    pub fn record_session(&self, session: Session) {
        self.attention.record_session_activity(session);
    }

    pub fn weights(&self) -> &CompositeWeights {
        &self.weights
    }

    pub fn set_weights(&mut self, weights: CompositeWeights) {
        self.weights = weights;
    }
}

/// Weights for composite importance calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositeWeights {
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
}

impl Default for CompositeWeights {
    fn default() -> Self {
        Self {
            novelty: DEFAULT_NOVELTY_WEIGHT,
            arousal: DEFAULT_AROUSAL_WEIGHT,
            reward: DEFAULT_REWARD_WEIGHT,
            attention: DEFAULT_ATTENTION_WEIGHT,
        }
    }
}

impl CompositeWeights {
    pub fn new(novelty: f64, arousal: f64, reward: f64, attention: f64) -> Self {
        let total = novelty + arousal + reward + attention;
        if total.abs() <= f64::EPSILON {
            return Self::default();
        }
        Self {
            novelty: novelty / total,
            arousal: arousal / total,
            reward: reward / total,
            attention: attention / total,
        }
    }

    pub fn is_valid(&self) -> bool {
        let sum = self.novelty + self.arousal + self.reward + self.attention;
        (sum - 1.0).abs() < 0.01
    }

    pub fn normalize(&mut self) {
        let total = self.novelty + self.arousal + self.reward + self.attention;
        if total > 0.0 {
            self.novelty /= total;
            self.arousal /= total;
            self.reward /= total;
            self.attention /= total;
        }
    }
}

/// Composite importance score with channel breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceScore {
    pub composite: f64,
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
    pub encoding_boost: f64,
    pub consolidation_priority: ConsolidationPriority,
    pub weights_used: CompositeWeights,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub novelty_explanation: Option<NoveltyExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arousal_explanation: Option<ArousalExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_explanation: Option<RewardExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_explanation: Option<AttentionExplanation>,
    pub computed_at: DateTime<Utc>,
}

/// Whether this build scores memory content words directly (`false` on Strata).
pub const TEXT_SCORING_COMPILED_IN: bool = false;

impl ImportanceScore {
    pub fn not_scored(weights: &CompositeWeights) -> Self {
        Self {
            composite: 0.0,
            novelty: 0.0,
            arousal: 0.0,
            reward: 0.0,
            attention: 0.0,
            encoding_boost: 1.0,
            consolidation_priority: ConsolidationPriority::Normal,
            weights_used: weights.clone(),
            novelty_explanation: None,
            arousal_explanation: None,
            reward_explanation: None,
            attention_explanation: None,
            computed_at: Utc::now(),
        }
    }

    pub fn summary(&self) -> String {
        let prio = match self.consolidation_priority {
            ConsolidationPriority::Critical => "CRITICAL",
            ConsolidationPriority::High => "High",
            ConsolidationPriority::Normal => "Normal",
            ConsolidationPriority::Low => "Low",
        };
        format!(
            "Importance: {:.2} (N:{:.0}% A:{:.0}% R:{:.0}% At:{:.0}%) - {prio} priority",
            self.composite,
            self.novelty * 100.0,
            self.arousal * 100.0,
            self.reward * 100.0,
            self.attention * 100.0,
        )
    }

    pub fn explain(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref n) = self.novelty_explanation {
            parts.push(format!("Novelty: {}", n.explain()));
        }
        if let Some(ref a) = self.arousal_explanation {
            parts.push(format!("Arousal: {}", a.explain()));
        }
        if let Some(ref r) = self.reward_explanation {
            parts.push(format!("Reward: {}", r.explain()));
        }
        if let Some(ref at) = self.attention_explanation {
            parts.push(format!("Attention: {}", at.explain()));
        }
        parts.join("\n")
    }

    pub fn dominant_signal(&self) -> &'static str {
        [
            (self.novelty * self.weights_used.novelty, "Novelty"),
            (self.arousal * self.weights_used.arousal, "Arousal"),
            (self.reward * self.weights_used.reward, "Reward"),
            (self.attention * self.weights_used.attention, "Attention"),
        ]
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or("Unknown", |(_, name)| name)
    }
}

/// Priority levels for memory consolidation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConsolidationPriority {
    Low,
    Normal,
    High,
    Critical,
}

impl ConsolidationPriority {
    pub const fn decay_modifier(&self) -> f64 {
        match self {
            Self::Critical => 0.5,
            Self::High => 0.75,
            Self::Normal => 1.0,
            Self::Low => 1.25,
        }
    }

    pub const fn retrieval_boost(&self) -> f64 {
        match self {
            Self::Critical => 1.3,
            Self::High => 1.15,
            Self::Normal => 1.0,
            Self::Low => 0.9,
        }
    }
}

/// Configuration for importance-aware encoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceEncodingConfig {
    pub enhanced_encoding_threshold: f64,
    pub max_encoding_boost: f64,
    pub importance_affects_stability: bool,
    pub stability_modifier_per_importance: f64,
}

impl Default for ImportanceEncodingConfig {
    fn default() -> Self {
        Self {
            enhanced_encoding_threshold: 0.6,
            max_encoding_boost: 1.5,
            importance_affects_stability: true,
            stability_modifier_per_importance: 0.5,
        }
    }
}

/// Configuration for importance-aware consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceConsolidationConfig {
    pub prioritize_high_importance: bool,
    pub pruning_protection_threshold: f64,
    pub replay_importance_scaling: bool,
}

impl Default for ImportanceConsolidationConfig {
    fn default() -> Self {
        Self {
            prioritize_high_importance: true,
            pruning_protection_threshold: 0.7,
            replay_importance_scaling: true,
        }
    }
}

/// Configuration for importance-aware retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceRetrievalConfig {
    pub importance_ranking_weight: f64,
    pub apply_priority_boost: bool,
    pub include_importance_breakdown: bool,
}

impl Default for ImportanceRetrievalConfig {
    fn default() -> Self {
        Self {
            importance_ranking_weight: 0.2,
            apply_priority_boost: true,
            include_importance_breakdown: true,
        }
    }
}
