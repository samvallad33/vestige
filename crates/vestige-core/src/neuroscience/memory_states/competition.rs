use super::{
    COMPETITION_SIMILARITY_THRESHOLD, CompetitionEvent, DateTime, Deserialize, Duration,
    MAX_COMPETITION_HISTORY_SIZE, MemoryLifecycle, MemoryState, Serialize, StateDecayConfig,
    StateTransition, StateTransitionReason, Utc, VecDeque,
};

/// Retrieval-induced forgetting (RIF) competition manager.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompetitionManager {
    pub config: CompetitionConfig,
    pub history: VecDeque<CompetitionEvent>,
}

impl Default for CompetitionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CompetitionManager {
    pub fn new() -> Self {
        Self::with_config(CompetitionConfig::default())
    }

    pub fn with_config(config: CompetitionConfig) -> Self {
        Self {
            config,
            history: VecDeque::with_capacity(MAX_COMPETITION_HISTORY_SIZE),
        }
    }

    pub fn run_competition(
        &mut self,
        candidates: &[CompetitionCandidate],
        similarity_threshold: f64,
    ) -> Option<CompetitionResult> {
        if candidates.len() < 2 {
            return None;
        }
        let mut sorted = candidates.to_vec();
        sorted.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));

        let winner = sorted.first()?;
        let mut suppressed_ids = Vec::new();
        let mut suppressed_similarities = Vec::new();

        for loser in sorted.iter().skip(1) {
            let similarity = f64::midpoint(winner.similarity_to_query, loser.similarity_to_query);
            if similarity >= similarity_threshold {
                suppressed_ids.push(loser.memory_id.clone());
                suppressed_similarities.push(similarity);
            }
        }
        if suppressed_ids.is_empty() {
            return None;
        }

        self.history.push_back(CompetitionEvent::new(
            winner.memory_id.clone(),
            suppressed_ids.clone(),
            suppressed_similarities.clone(),
            self.config.suppression_duration,
        ));
        while self.history.len() > MAX_COMPETITION_HISTORY_SIZE {
            self.history.pop_front();
        }

        Some(CompetitionResult {
            winner_id: winner.memory_id.clone(),
            winner_boost: self.config.winner_boost,
            suppressed_ids,
            suppressed_similarities,
            suppression_duration: self.config.suppression_duration,
        })
    }

    pub fn get_suppressed_by(&self, winner_id: &str) -> Vec<&CompetitionEvent> {
        self.history
            .iter()
            .filter(|e| e.winner_id == winner_id)
            .collect()
    }

    pub fn suppression_count(&self, memory_id: &str) -> usize {
        self.history
            .iter()
            .filter(|e| e.loser_ids.iter().any(|id| id == memory_id))
            .count()
    }

    pub fn win_count(&self, memory_id: &str) -> usize {
        self.history
            .iter()
            .filter(|e| e.winner_id == memory_id)
            .count()
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }
}

/// Configuration for retrieval competition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompetitionConfig {
    pub similarity_threshold: f64,
    pub winner_boost: f64,
    pub suppression_duration: Duration,
    pub track_history: bool,
}

impl Default for CompetitionConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: COMPETITION_SIMILARITY_THRESHOLD,
            winner_boost: 0.1,
            suppression_duration: Duration::hours(24),
            track_history: true,
        }
    }
}

/// Candidate in a retrieval competition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompetitionCandidate {
    pub memory_id: String,
    pub relevance_score: f64,
    pub similarity_to_query: f64,
}

/// Result of a retrieval competition.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompetitionResult {
    pub winner_id: String,
    pub winner_boost: f64,
    pub suppressed_ids: Vec<String>,
    pub suppressed_similarities: Vec<f64>,
    pub suppression_duration: Duration,
}

/// Service for updating memory states based on time decay and suppression expiry.
#[derive(Debug, Clone, Default)]
pub struct StateUpdateService {
    pub(super) config: StateDecayConfig,
}

impl StateUpdateService {
    pub fn new() -> Self {
        Self::default()
    }
    pub const fn with_config(config: StateDecayConfig) -> Self {
        Self { config }
    }
    pub const fn config(&self) -> &StateDecayConfig {
        &self.config
    }

    pub fn update_lifecycle(&self, lifecycle: &mut MemoryLifecycle) -> Vec<StateTransition> {
        let mut transitions = Vec::new();
        let mut apply =
            |lc: &mut MemoryLifecycle, to: MemoryState, reason: StateTransitionReason| {
                let from = lc.state;
                lc.transition_to(to, reason.clone());
                transitions.push(StateTransition::new(from, to, reason));
            };

        if lifecycle.state == MemoryState::Unavailable
            && lifecycle.is_suppression_expired()
            && self.config.auto_resolve_suppression
        {
            apply(
                lifecycle,
                MemoryState::Dormant,
                StateTransitionReason::SuppressionExpired,
            );
        }
        if lifecycle.should_decay_to_dormant(&self.config) {
            apply(
                lifecycle,
                MemoryState::Dormant,
                StateTransitionReason::TimeDecay,
            );
        }
        if lifecycle.should_decay_to_silent(&self.config) {
            apply(
                lifecycle,
                MemoryState::Silent,
                StateTransitionReason::TimeDecay,
            );
        }
        transitions
    }

    pub fn batch_update(&self, lifecycles: &mut [MemoryLifecycle]) -> BatchUpdateResult {
        let mut result = BatchUpdateResult::default();
        for lifecycle in lifecycles {
            for t in self.update_lifecycle(lifecycle) {
                match t.to_state {
                    MemoryState::Dormant => {
                        if matches!(t.reason, StateTransitionReason::SuppressionExpired) {
                            result.suppressions_resolved += 1;
                        } else {
                            result.active_to_dormant += 1;
                        }
                    }
                    MemoryState::Silent => result.dormant_to_silent += 1,
                    _ => {}
                }
                result.total_transitions += 1;
            }
        }
        result
    }
}

/// Aggregate counters returned by [`StateUpdateService::batch_update`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchUpdateResult {
    pub total_transitions: usize,
    pub active_to_dormant: usize,
    pub dormant_to_silent: usize,
    pub suppressions_resolved: usize,
}

/// Calculates effective accessibility scores combining state, recency, and frequency.
#[derive(Debug, Clone)]
pub struct AccessibilityCalculator {
    pub recency_weight: f64,
    pub frequency_weight: f64,
    pub recency_half_life_hours: f64,
    pub frequency_saturation_count: u32,
}

impl Default for AccessibilityCalculator {
    fn default() -> Self {
        Self {
            recency_weight: 0.15,
            frequency_weight: 0.1,
            recency_half_life_hours: 24.0,
            frequency_saturation_count: 10,
        }
    }
}

impl AccessibilityCalculator {
    pub fn calculate(&self, lifecycle: &MemoryLifecycle, base_score: f64) -> f64 {
        let state_multiplier = lifecycle.state.accessibility_multiplier();
        let mins = Utc::now()
            .signed_duration_since(lifecycle.last_access)
            .num_minutes()
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX));
        let hours = f64::from(i32::try_from(mins).unwrap_or(0)) / 60.0;
        let recency_boost =
            0.5_f64.powf(hours / self.recency_half_life_hours) * self.recency_weight;
        let freq_boost = (f64::from(lifecycle.access_count.min(self.frequency_saturation_count))
            / f64::from(self.frequency_saturation_count))
            * self.frequency_weight;
        (base_score * state_multiplier + recency_boost + freq_boost).clamp(0.0, 1.0)
    }

    pub fn minimum_similarity_for_state(&self, state: MemoryState, base_threshold: f64) -> f64 {
        match state {
            MemoryState::Active => base_threshold * 0.8,
            MemoryState::Dormant => base_threshold,
            MemoryState::Silent => base_threshold * 1.5,
            MemoryState::Unavailable => 1.1,
        }
    }
}

/// Extended diagnostic view of a memory's accessibility state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryStateInfo {
    pub state: MemoryState,
    pub explanation: String,
    pub accessibility: f64,
    pub access_count: u32,
    pub last_access: DateTime<Utc>,
    pub time_since_access: String,
    pub state_reason: Option<String>,
    pub accessible_after: Option<DateTime<Utc>>,
    pub recent_transitions: Vec<StateTransition>,
    pub recommendations: Vec<String>,
}

impl MemoryStateInfo {
    pub fn from_lifecycle(lifecycle: &MemoryLifecycle) -> Self {
        let now = Utc::now();
        let dur = now.signed_duration_since(lifecycle.last_access);
        let time_since_access = if dur.num_days() > 0 {
            format!("{} days ago", dur.num_days())
        } else if dur.num_hours() > 0 {
            format!("{} hours ago", dur.num_hours())
        } else if dur.num_minutes() > 0 {
            format!("{} minutes ago", dur.num_minutes())
        } else {
            "just now".to_string()
        };

        let mut recommendations = Vec::new();
        match lifecycle.state {
            MemoryState::Silent => recommendations.push(
                "This memory needs a strong, specific cue to be retrieved. Try using more detailed search terms."
                    .to_string(),
            ),
            MemoryState::Unavailable => {
                if let Some(until) = lifecycle.suppression_until
                    && until > now
                {
                    recommendations.push(format!(
                        "This memory is temporarily suppressed. It will become accessible again after {}.",
                        until.format("%Y-%m-%d %H:%M UTC")
                    ));
                }
            }
            MemoryState::Dormant if dur.num_days() > 20 => recommendations.push(
                "Consider accessing this memory soon to prevent it from becoming harder to retrieve."
                    .to_string(),
            ),
            _ => {}
        }

        Self {
            state: lifecycle.state,
            explanation: lifecycle.state.description().to_string(),
            accessibility: lifecycle.accessibility(),
            access_count: lifecycle.access_count,
            last_access: lifecycle.last_access,
            time_since_access,
            state_reason: lifecycle
                .state_history
                .back()
                .map(|t| t.reason.description()),
            accessible_after: (lifecycle.state == MemoryState::Unavailable)
                .then_some(lifecycle.suppression_until)
                .flatten(),
            recent_transitions: lifecycle
                .state_history
                .iter()
                .rev()
                .take(5)
                .cloned()
                .collect(),
            recommendations,
        }
    }
}
