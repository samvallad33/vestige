use super::{
    DEFAULT_ACTIVE_DECAY_HOURS, DEFAULT_DORMANT_DECAY_DAYS, DateTime, Deserialize, Duration,
    MAX_STATE_HISTORY_SIZE, MemoryState, Serialize, StateTransition, StateTransitionReason, Utc,
    VecDeque,
};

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
