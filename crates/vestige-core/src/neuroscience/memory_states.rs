//! Memory accessibility states continuum (Active, Dormant, Silent, Unavailable) and RIF competition.

use std::collections::VecDeque;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

#[path = "memory_states/competition.rs"]
mod competition;
#[path = "memory_states/lifecycle.rs"]
mod lifecycle;
#[path = "memory_states/state.rs"]
mod state;
pub use competition::*;
pub use lifecycle::*;
pub use state::*;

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
