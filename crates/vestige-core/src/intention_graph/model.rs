use super::*;

/// Bounded scalar suitable for exact deterministic evidence comparisons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EvidenceValue {
    Bool(bool),
    Integer(i64),
    Text(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Low,
    #[default]
    Normal,
    High,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventExpectation {
    Occurred,
    Absent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EvidenceCondition {
    Exists,
    Equals { value: EvidenceValue },
    NotEquals { value: EvidenceValue },
}

/// Declarative requirement evaluated without semantic inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Requirement {
    Evidence {
        id: String,
        source_key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_id: Option<String>,
        condition: EvidenceCondition,
    },
    Event {
        id: String,
        source_key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_id: Option<String>,
        event: String,
        expectation: EventExpectation,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_start: Option<DateTime<Utc>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_end: Option<DateTime<Utc>>,
        #[serde(default)]
        grace_seconds: u64,
    },
    PlanFulfilled {
        id: String,
        plan_id: String,
    },
}

impl Requirement {
    pub fn id(&self) -> &str {
        match self {
            Self::Evidence { id, .. } | Self::Event { id, .. } | Self::PlanFulfilled { id, .. } => {
                id
            }
        }
    }

    pub fn source_key(&self) -> Option<&str> {
        match self {
            Self::Evidence { source_key, .. } | Self::Event { source_key, .. } => Some(source_key),
            Self::PlanFulfilled { .. } => None,
        }
    }

    pub fn prerequisite_plan_id(&self) -> Option<&str> {
        match self {
            Self::PlanFulfilled { plan_id, .. } => Some(plan_id),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CompletionBasis {
    UserReport { report: String },
    Evidence { requirement_ids: Vec<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimedCommand {
    pub command: Command,
    pub now: DateTime<Utc>,
}

/// Public command contract internally tagged by `action`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Command {
    Plan {
        id: String,
        description: String,
        #[serde(default)]
        priority: Priority,
        #[serde(default)]
        requirements: Vec<Requirement>,
        #[serde(default = "default_attention_interval_seconds")]
        min_attention_interval_seconds: u64,
        #[serde(default)]
        conflict_keys: Vec<String>,
    },
    Revise {
        id: String,
        expected_version: u32,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        priority: Option<Priority>,
        #[serde(default)]
        requirements: Option<Vec<Requirement>>,
        #[serde(default)]
        min_attention_interval_seconds: Option<u64>,
        #[serde(default)]
        conflict_keys: Option<Vec<String>>,
    },
    Observe {
        event_id: String,
        source_key: String,
        source_revision: u64,
        #[serde(default)]
        value: Option<EvidenceValue>,
        #[serde(default)]
        observed_events: Vec<String>,
        #[serde(default)]
        covered_events: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coverage_start: Option<DateTime<Utc>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coverage_end: Option<DateTime<Utc>>,
    },
    Evaluate {
        #[serde(default)]
        id: Option<String>,
    },
    Explain {
        id: String,
    },
    Portfolio,
    Complete {
        id: String,
        expected_version: u32,
        basis: CompletionBasis,
    },
    Cancel {
        id: String,
        expected_version: u32,
        reason: String,
    },
    Acknowledge {
        queue_id: String,
    },
}
