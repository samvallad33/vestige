//! Multi-channel importance signaling (novelty, arousal, reward, attention).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

#[path = "importance_signals/arousal.rs"]
mod arousal;
#[path = "importance_signals/attention.rs"]
mod attention;
#[path = "importance_signals/composite.rs"]
mod composite;
#[path = "importance_signals/novelty.rs"]
mod novelty;
#[path = "importance_signals/reward.rs"]
mod reward;
pub use arousal::*;
pub use attention::*;
pub use composite::*;
pub use novelty::*;
pub use reward::*;

const DEFAULT_NOVELTY_WEIGHT: f64 = 0.25;
const DEFAULT_AROUSAL_WEIGHT: f64 = 0.30;
const DEFAULT_REWARD_WEIGHT: f64 = 0.25;
const DEFAULT_ATTENTION_WEIGHT: f64 = 0.20;
const MIN_IMPORTANCE: f64 = 0.05;
const MAX_IMPORTANCE: f64 = 1.0;
const DEFAULT_NOVELTY_THRESHOLD: f64 = 0.3;
const MAX_PREDICTION_PATTERNS: usize = 10_000;
const PATTERN_DECAY_RATE: f64 = 0.99;
const MAX_OUTCOME_HISTORY: usize = 5_000;
const LEARNING_MODE_TIMEOUT_MINUTES: i64 = 30;

const NEGATIONS: &[&str] = &[
    "not",
    "no",
    "never",
    "neither",
    "nobody",
    "nothing",
    "nowhere",
    "dont",
    "doesn't",
    "didn't",
    "won't",
    "wouldn't",
    "couldn't",
    "shouldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "cannot",
    "can't",
];

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Environmental context for importance computation.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub session_id: Option<String>,
    pub project: Option<String>,
    pub recent_queries: Vec<String>,
    pub timestamp: Option<DateTime<Utc>>,
    pub learning_session_active: bool,
    pub emotional_context: Option<String>,
    pub context_tags: Vec<String>,
    pub recent_memory_ids: Vec<String>,
}

impl Context {
    pub fn current() -> Self {
        Self {
            timestamp: Some(Utc::now()),
            ..Default::default()
        }
    }

    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.recent_queries.push(query.into());
        self
    }

    pub fn with_learning_session(mut self, active: bool) -> Self {
        self.learning_session_active = active;
        self
    }

    pub fn with_emotional_context(mut self, context: impl Into<String>) -> Self {
        self.emotional_context = Some(context.into());
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.context_tags = tags;
        self
    }
}
