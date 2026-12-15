//! Bjork & Bjork (1992) dual-strength memory model.

use serde::{Deserialize, Serialize};

/// Maximum storage strength cap.
pub const MAX_STORAGE_STRENGTH: f64 = 10.0;
/// Power-law forgetting curve exponent.
pub const FSRS_DECAY: f64 = 0.5;
/// Power-law forgetting curve factor.
pub const FSRS_FACTOR: f64 = 9.0;

/// Dual-strength memory state (`storage` + `retrieval`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualStrength {
    pub storage: f64,
    pub retrieval: f64,
}

impl Default for DualStrength {
    fn default() -> Self {
        Self {
            storage: 1.0,
            retrieval: 1.0,
        }
    }
}

impl DualStrength {
    pub fn new(storage: f64, retrieval: f64) -> Self {
        Self {
            storage: storage.clamp(0.0, MAX_STORAGE_STRENGTH),
            retrieval: retrieval.clamp(0.0, 1.0),
        }
    }

    pub fn retention(&self) -> f64 {
        (self.retrieval * 0.7) + ((self.storage / MAX_STORAGE_STRENGTH) * 0.3)
    }

    pub fn on_successful_recall(&mut self) {
        self.storage = (self.storage + 0.1).min(MAX_STORAGE_STRENGTH);
        self.retrieval = 1.0;
    }

    pub fn on_lapse(&mut self) {
        self.storage = (self.storage + 0.3).min(MAX_STORAGE_STRENGTH);
        self.retrieval = 1.0;
    }

    pub fn apply_decay(&mut self, days_elapsed: f64, stability: f64) {
        if days_elapsed > 0.0 && stability > 0.0 {
            self.retrieval = (1.0 + days_elapsed / (FSRS_FACTOR * stability))
                .powf(-1.0 / FSRS_DECAY)
                .clamp(0.0, 1.0);
        }
    }
}

/// Stability + sentiment-boosted decay calculator.
pub struct StrengthDecay {
    stability: f64,
    sentiment_boost: f64,
}

impl StrengthDecay {
    pub fn new(stability: f64, sentiment_magnitude: f64) -> Self {
        Self {
            stability,
            sentiment_boost: 1.0 + sentiment_magnitude * 0.5,
        }
    }

    pub fn effective_stability(&self) -> f64 {
        self.stability * self.sentiment_boost
    }

    pub fn retrieval_at(&self, days_elapsed: f64) -> f64 {
        if days_elapsed <= 0.0 {
            return 1.0;
        }
        (1.0 + days_elapsed / (FSRS_FACTOR * self.effective_stability()))
            .powf(-1.0 / FSRS_DECAY)
            .clamp(0.0, 1.0)
    }

    pub fn retention_at(&self, days_elapsed: f64, storage_strength: f64) -> f64 {
        let retrieval = self.retrieval_at(days_elapsed);
        (retrieval * 0.7) + ((storage_strength / MAX_STORAGE_STRENGTH).min(1.0) * 0.3)
    }
}
