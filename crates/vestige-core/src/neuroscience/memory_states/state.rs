use super::{
    ACCESSIBILITY_ACTIVE, ACCESSIBILITY_DORMANT, ACCESSIBILITY_SILENT, ACCESSIBILITY_UNAVAILABLE,
    DateTime, Deserialize, Duration, Serialize, Utc,
};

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
