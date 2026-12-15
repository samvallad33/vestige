//! Active forgetting — top-down inhibitory control and Rac1 cascade decay.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

pub const DEFAULT_SIF_K: f64 = 0.15;
pub const DEFAULT_MAX_PENALTY: f64 = 0.8;
pub const DEFAULT_CASCADE_DECAY: f64 = 0.3;
pub const DEFAULT_LABILE_HOURS: i64 = 24;
pub const DEFAULT_CASCADE_RETRIEVAL_DECREMENT_CAP: f64 = 0.15;

/// Stateless top-down inhibitory control parameters and pure scoring functions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveForgettingSystem {
    pub k: f64,
    pub max_penalty: f64,
    pub cascade_decay: f64,
    pub labile_hours: i64,
}

impl Default for ActiveForgettingSystem {
    fn default() -> Self {
        Self {
            k: DEFAULT_SIF_K,
            max_penalty: DEFAULT_MAX_PENALTY,
            cascade_decay: DEFAULT_CASCADE_DECAY,
            labile_hours: DEFAULT_LABILE_HOURS,
        }
    }
}

impl ActiveForgettingSystem {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn retrieval_penalty(&self, suppression_count: i32) -> f64 {
        if suppression_count <= 0 {
            0.0
        } else {
            (self.k * f64::from(suppression_count)).min(self.max_penalty)
        }
    }

    pub fn is_reversible(&self, suppressed_at: DateTime<Utc>) -> bool {
        Utc::now() - suppressed_at < Duration::hours(self.labile_hours)
    }

    pub fn cascade_stability_factor(&self, edge_strength: f64) -> f64 {
        (1.0 - self.cascade_decay * edge_strength.clamp(0.0, 1.0)).max(0.1)
    }

    pub fn cascade_retrieval_decrement(&self, edge_strength: f64) -> f64 {
        (0.05 * edge_strength.clamp(0.0, 1.0)).min(DEFAULT_CASCADE_RETRIEVAL_DECREMENT_CAP)
    }

    pub fn remaining_labile_time(&self, suppressed_at: DateTime<Utc>) -> Option<Duration> {
        let window = Duration::hours(self.labile_hours);
        let elapsed = Utc::now() - suppressed_at;
        (elapsed < window).then(|| window - elapsed)
    }

    pub fn reversible_until(&self, suppressed_at: DateTime<Utc>) -> DateTime<Utc> {
        suppressed_at + Duration::hours(self.labile_hours)
    }
}

/// Aggregate statistics about active-forgetting state across all memories.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuppressionStats {
    pub total_suppressed: usize,
    pub recently_reversible: usize,
    pub avg_suppression_count: f64,
}
