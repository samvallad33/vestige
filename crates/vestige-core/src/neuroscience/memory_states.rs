//! Memory accessibility states continuum (Active, Dormant, Silent, Unavailable) and RIF competition.

use std::collections::VecDeque;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

pub const DEFAULT_ACTIVE_DECAY_HOURS: i64 = 4;
pub const DEFAULT_DORMANT_DECAY_DAYS: i64 = 30;
pub const ACCESSIBILITY_ACTIVE: f64 = 1.0;
pub const ACCESSIBILITY_DORMANT: f64 = 0.7;
pub const ACCESSIBILITY_SILENT: f64 = 0.3;
pub const ACCESSIBILITY_UNAVAILABLE: f64 = 0.05;
pub const COMPETITION_SIMILARITY_THRESHOLD: f64 = 0.6;
pub const COMPETITION_SUPPRESSION_FACTOR: f64 = 0.15;
pub const MAX_STATE_HISTORY_SIZE: usize = 50;
pub const MAX_COMPETITION_HISTORY_SIZE: usize = 100;

/// Accessibility state of a memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MemoryState {
    #[default]
    Active,
    Dormant,
    Silent,
    Unavailable,
}

impl MemoryState {
    #[inline]
    pub const fn accessibility_multiplier(&self) -> f64 {
        match self {
            Self::Active => ACCESSIBILITY_ACTIVE,
            Self::Dormant => ACCESSIBILITY_DORMANT,
            Self::Silent => ACCESSIBILITY_SILENT,
            Self::Unavailable => ACCESSIBILITY_UNAVAILABLE,
        }
    }

    #[inline]
    pub const fn is_retrievable(&self) -> bool {
        matches!(self, Self::Active | Self::Dormant)
    }

    #[inline]
    pub const fn requires_strong_cue(&self) -> bool {
        matches!(self, Self::Silent)
    }

    #[inline]
    pub const fn is_blocked(&self) -> bool {
        matches!(self, Self::Unavailable)
    }

    pub const fn description(&self) -> &'static str {
        match self {
            Self::Active => "Currently in working memory, immediately accessible",
            Self::Dormant => "Well-consolidated, easily retrievable with partial cues",
            Self::Silent => "Exists but requires strong or specific cues to surface",
            Self::Unavailable => "Temporarily blocked due to interference or suppression",
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Dormant => "dormant",
            Self::Silent => "silent",
            Self::Unavailable => "unavailable",
        }
    }

    pub fn parse_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "active" => Self::Active,
            "silent" => Self::Silent,
            "unavailable" => Self::Unavailable,
            _ => Self::Dormant,
        }
    }
}

impl std::fmt::Display for MemoryState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reason for a memory state transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateTransitionReason {
    Access,
    TimeDecay,
    CueReactivation {
        cue_similarity: f64,
    },
    CompetitionLoss {
        winner_id: String,
        similarity: f64,
    },
    InterferenceResolved,
    FeltShift {
        resolved_handle: String,
        carried_forward_id: String,
    },
    UserSuppression {
        reason: Option<String>,
    },
    SuppressionExpired,
    ManualOverride {
        actor: Option<String>,
    },
    SystemInit,
}

impl StateTransitionReason {
    pub fn description(&self) -> String {
        match self {
            Self::Access => "Memory was accessed or created".to_string(),
            Self::TimeDecay => "Natural decay over time".to_string(),
            Self::CueReactivation { cue_similarity } => {
                format!("Reactivated by strong cue (similarity: {cue_similarity:.2})")
            }
            Self::CompetitionLoss {
                winner_id,
                similarity,
            } => {
                format!("Lost retrieval competition to {winner_id} (similarity: {similarity:.2})")
            }
            Self::InterferenceResolved => {
                "Interference from competing memories resolved".to_string()
            }
            Self::FeltShift {
                resolved_handle,
                carried_forward_id,
            } => {
                format!("Felt shift carried {resolved_handle} forward into {carried_forward_id}")
            }
            Self::UserSuppression { reason } => match reason {
                Some(r) => format!("User suppressed: {r}"),
                None => "User suppressed memory".to_string(),
            },
            Self::SuppressionExpired => "Suppression period expired".to_string(),
            Self::ManualOverride { actor } => match actor {
                Some(a) => format!("Manual override by {a}"),
                None => "Manual state override".to_string(),
            },
            Self::SystemInit => "System initialization".to_string(),
        }
    }
}

/// Recorded state transition entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StateTransition {
    pub from_state: MemoryState,
    pub to_state: MemoryState,
    pub timestamp: DateTime<Utc>,
    pub reason: StateTransitionReason,
}

impl StateTransition {
    pub fn new(
        from_state: MemoryState,
        to_state: MemoryState,
        reason: StateTransitionReason,
    ) -> Self {
        Self {
            from_state,
            to_state,
            timestamp: Utc::now(),
            reason,
        }
    }
}

/// Recorded retrieval competition event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompetitionEvent {
    pub query_id: Option<String>,
    pub query_text: Option<String>,
    pub winner_id: String,
    pub loser_ids: Vec<String>,
    pub loser_similarities: Vec<f64>,
    pub timestamp: DateTime<Utc>,
    pub suppression_duration: Duration,
}

impl CompetitionEvent {
    pub fn new(
        winner_id: String,
        loser_ids: Vec<String>,
        loser_similarities: Vec<f64>,
        suppression_duration: Duration,
    ) -> Self {
        Self {
            query_id: None,
            query_text: None,
            winner_id,
            loser_ids,
            loser_similarities,
            timestamp: Utc::now(),
            suppression_duration,
        }
    }

    pub fn with_query(mut self, query_id: Option<String>, query_text: Option<String>) -> Self {
        self.query_id = query_id;
        self.query_text = query_text;
        self
    }
}

/// Complete lifecycle and accessibility state history of one memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryLifecycle {
    pub state: MemoryState,
    pub last_access: DateTime<Utc>,
    pub access_count: u32,
    pub state_history: VecDeque<StateTransition>,
    pub suppression_until: Option<DateTime<Utc>>,
    pub suppressed_by: Vec<String>,
    pub state_entered_at: DateTime<Utc>,
    pub time_in_states: StateTimeAccumulator,
}

impl Default for MemoryLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryLifecycle {
    pub fn new() -> Self {
        let now = Utc::now();
        Self {
            state: MemoryState::Active,
            last_access: now,
            access_count: 1,
            state_history: VecDeque::with_capacity(MAX_STATE_HISTORY_SIZE),
            suppression_until: None,
            suppressed_by: Vec::new(),
            state_entered_at: now,
            time_in_states: StateTimeAccumulator::default(),
        }
    }

    pub fn with_state(state: MemoryState) -> Self {
        let mut lifecycle = Self::new();
        lifecycle.state = state;
        lifecycle.state_history.push_back(StateTransition::new(
            MemoryState::Active,
            state,
            StateTransitionReason::SystemInit,
        ));
        lifecycle
    }

    pub fn record_access(&mut self) -> bool {
        self.last_access = Utc::now();
        self.access_count = self.access_count.saturating_add(1);
        if self.state == MemoryState::Unavailable && !self.is_suppression_expired() {
            return false;
        }
        if self.state == MemoryState::Active {
            false
        } else {
            self.transition_to(MemoryState::Active, StateTransitionReason::Access);
            true
        }
    }

    pub fn transition_to(&mut self, new_state: MemoryState, reason: StateTransitionReason) {
        if self.state == new_state {
            return;
        }
        let now = Utc::now();
        let elapsed = now
            .signed_duration_since(self.state_entered_at)
            .num_seconds()
            .max(0)
            .cast_unsigned();
        self.time_in_states.add(self.state, elapsed);
        self.state_history
            .push_back(StateTransition::new(self.state, new_state, reason));
        while self.state_history.len() > MAX_STATE_HISTORY_SIZE {
            self.state_history.pop_front();
        }
        self.state = new_state;
        self.state_entered_at = now;
        if new_state != MemoryState::Unavailable {
            self.suppression_until = None;
            self.suppressed_by.clear();
        }
    }

    pub fn suppress_from_competition(
        &mut self,
        winner_id: String,
        similarity: f64,
        duration: Duration,
    ) {
        self.transition_to(
            MemoryState::Unavailable,
            StateTransitionReason::CompetitionLoss {
                winner_id: winner_id.clone(),
                similarity,
            },
        );
        self.suppression_until = Some(Utc::now() + duration);
        self.suppressed_by.push(winner_id);
    }

    pub fn suppress_by_user(&mut self, duration: Duration, reason: Option<String>) {
        self.transition_to(
            MemoryState::Unavailable,
            StateTransitionReason::UserSuppression { reason },
        );
        self.suppression_until = Some(Utc::now() + duration);
    }

    pub fn is_suppression_expired(&self) -> bool {
        self.suppression_until
            .is_none_or(|until| Utc::now() >= until)
    }

    pub fn decay_config(&self) -> StateDecayConfig {
        StateDecayConfig::default()
    }

    pub fn should_decay_to_dormant(&self, config: &StateDecayConfig) -> bool {
        self.state == MemoryState::Active
            && Utc::now()
                .signed_duration_since(self.last_access)
                .num_hours()
                >= config.active_decay_hours
    }

    pub fn should_decay_to_silent(&self, config: &StateDecayConfig) -> bool {
        self.state == MemoryState::Dormant
            && Utc::now()
                .signed_duration_since(self.last_access)
                .num_days()
                >= config.dormant_decay_days
    }

    pub fn try_reactivate_with_cue(&mut self, cue_similarity: f64, threshold: f64) -> bool {
        if self.state == MemoryState::Silent && cue_similarity >= threshold {
            self.transition_to(
                MemoryState::Dormant,
                StateTransitionReason::CueReactivation { cue_similarity },
            );
            true
        } else {
            false
        }
    }

    pub const fn accessibility(&self) -> f64 {
        self.state.accessibility_multiplier()
    }

    pub fn summary(&self) -> LifecycleSummary {
        LifecycleSummary {
            state: self.state,
            state_description: self.state.description().to_string(),
            accessibility: self.accessibility(),
            access_count: self.access_count,
            last_access: self.last_access,
            time_in_current_state: Utc::now()
                .signed_duration_since(self.state_entered_at)
                .num_seconds()
                .max(0)
                .cast_unsigned(),
            total_transitions: self.state_history.len(),
            is_suppressed: self.state == MemoryState::Unavailable && !self.is_suppression_expired(),
            suppression_expires: self.suppression_until,
        }
    }
}

/// Accumulates seconds spent in each state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StateTimeAccumulator {
    pub active_seconds: u64,
    pub dormant_seconds: u64,
    pub silent_seconds: u64,
    pub unavailable_seconds: u64,
}

impl StateTimeAccumulator {
    pub fn add(&mut self, state: MemoryState, seconds: u64) {
        match state {
            MemoryState::Active => self.active_seconds += seconds,
            MemoryState::Dormant => self.dormant_seconds += seconds,
            MemoryState::Silent => self.silent_seconds += seconds,
            MemoryState::Unavailable => self.unavailable_seconds += seconds,
        }
    }

    pub const fn total_seconds(&self) -> u64 {
        self.active_seconds + self.dormant_seconds + self.silent_seconds + self.unavailable_seconds
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "duration percentages convert u64 seconds to f64 display ratios"
    )]
    pub fn percentages(&self) -> StatePercentages {
        let total = self.total_seconds().max(1) as f64;
        StatePercentages {
            active: (self.active_seconds as f64 / total) * 100.0,
            dormant: (self.dormant_seconds as f64 / total) * 100.0,
            silent: (self.silent_seconds as f64 / total) * 100.0,
            unavailable: (self.unavailable_seconds as f64 / total) * 100.0,
        }
    }
}

/// Percentage breakdown of time spent in each state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatePercentages {
    pub active: f64,
    pub dormant: f64,
    pub silent: f64,
    pub unavailable: f64,
}

/// Summary of a memory's lifecycle for display/debugging.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LifecycleSummary {
    pub state: MemoryState,
    pub state_description: String,
    pub accessibility: f64,
    pub access_count: u32,
    pub last_access: DateTime<Utc>,
    pub time_in_current_state: u64,
    pub total_transitions: usize,
    pub is_suppressed: bool,
    pub suppression_expires: Option<DateTime<Utc>>,
}

/// Configuration for automatic state decay.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StateDecayConfig {
    pub active_decay_hours: i64,
    pub dormant_decay_days: i64,
    pub reactivation_threshold: f64,
    pub competition_suppression_duration: Duration,
    pub auto_resolve_suppression: bool,
}

impl Default for StateDecayConfig {
    fn default() -> Self {
        Self {
            active_decay_hours: DEFAULT_ACTIVE_DECAY_HOURS,
            dormant_decay_days: DEFAULT_DORMANT_DECAY_DAYS,
            reactivation_threshold: 0.8,
            competition_suppression_duration: Duration::hours(24),
            auto_resolve_suppression: true,
        }
    }
}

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
    config: StateDecayConfig,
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
