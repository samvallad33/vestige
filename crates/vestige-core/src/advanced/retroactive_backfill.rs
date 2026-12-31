//! Retroactive salience backfill — backward-only causal and typed-identity salience promotion.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

#[path = "retroactive_backfill/entities.rs"]
mod entities;
#[path = "retroactive_backfill/salience.rs"]
mod salience;
pub use entities::*;
pub use salience::*;

pub const DEFAULT_SALIENCE_THRESHOLD: f32 = 0.55;
pub const DEFAULT_LOOKBACK_DAYS: i64 = 30;
pub const MIN_SHARED_ENTITIES: usize = 1;
pub const PROMOTION_STABILITY_FACTOR: f64 = 1.5;
pub const MIN_SALIENCE_STABILITY: f64 = 0.01;
pub const MAX_SALIENCE_CANDIDATES: usize = 500;
pub const MAX_SALIENCE_TAGS_PER_MEMORY: usize = 64;
pub const MAX_PLANNED_SALIENCE_CHANGES: usize = 16;
pub const MAX_SALIENCE_CONTENT_BYTES: usize = 64 * 1024;
const MAX_SALIENCE_VALUE_BYTES: usize = 512;

const SALIENCE_IDENTITY_PREFIXES: &[&str] = &[
    "person:",
    "place:",
    "food:",
    "file:",
    "service:",
    "symbol:",
    "endpoint:",
    "table:",
    "env:",
    "flag:",
    "dep:",
    "cve:",
    "pr:",
    "ticket:",
    "agent:",
    "commit:",
];

const PERSONAL_ATTRIBUTE_PREFIXES: &[&str] = &[
    "allergy:",
    "preference:",
    "health:",
    "condition:",
    "medication:",
    "diet:",
];

pub const CHANGE_RECORD_BONUS: f64 = 0.25;

/// Storage-agnostic candidate memory for backward causal backfill.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillCandidate {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    pub age_days_before_failure: f64,
    pub stability: f64,
    #[serde(default)]
    pub via_supersession_of: Option<String>,
    #[serde(default)]
    pub is_change_record: bool,
}

/// Salient failure event triggering backward reach.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureEvent {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub prediction_error: f32,
    pub manual: bool,
}

/// Storage-independent input to the personal salience planner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalienceMemory {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at_ms: i64,
    pub stability: f64,
}

/// Direction of a planned salience mutation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SalienceDirection {
    Raise,
    Lower,
}

/// Reviewable, reversible salience mutation plan item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalienceChange {
    pub memory_id: String,
    pub trigger_id: String,
    pub shared_entity: String,
    pub reason: String,
    pub old_stability: f64,
    pub new_stability: f64,
    pub direction: SalienceDirection,
}

/// Retroactively promoted quiet upstream candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfilledCause {
    pub memory_id: String,
    pub shared_entities: Vec<String>,
    pub age_days: f64,
    pub score: f64,
    pub promoted_stability: f64,
    #[serde(default)]
    pub is_change_record: bool,
    pub reason: String,
}

/// Excluded candidate record with its rejection reason.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RejectedCandidate {
    pub memory_id: String,
    pub reason: String,
    #[serde(default)]
    pub shared_entities: usize,
    #[serde(default)]
    pub age_days: f64,
}

/// Gap report emitted when no upstream cause surfaced.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfillGap {
    pub missing_entities: Vec<String>,
    pub note: String,
}

/// Pre-excluded candidate supplied by the caller for why-not reporting.
#[derive(Debug, Clone)]
pub struct ExcludedCandidate {
    pub candidate: BackfillCandidate,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillResult {
    pub triggered: bool,
    pub failure_id: String,
    pub causes: Vec<BackfilledCause>,
    #[serde(default)]
    pub rejected: Vec<RejectedCandidate>,
    #[serde(default)]
    pub gap: Option<BackfillGap>,
    pub scanned: usize,
}

#[derive(Debug, Clone)]
pub struct RetroactiveBackfill {
    pub salience_threshold: f32,
    pub lookback_days: i64,
    pub min_shared_entities: usize,
    pub max_causes: usize,
    pub max_rejections: usize,
}

impl Default for RetroactiveBackfill {
    fn default() -> Self {
        Self {
            salience_threshold: DEFAULT_SALIENCE_THRESHOLD,
            lookback_days: DEFAULT_LOOKBACK_DAYS,
            min_shared_entities: MIN_SHARED_ENTITIES,
            max_causes: 3,
            max_rejections: 3,
        }
    }
}

impl RetroactiveBackfill {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn run(&self, failure: &FailureEvent, candidates: &[BackfillCandidate]) -> BackfillResult {
        self.run_trail(failure, candidates, &[])
    }

    pub fn run_trail(
        &self,
        failure: &FailureEvent,
        candidates: &[BackfillCandidate],
        excluded: &[ExcludedCandidate],
    ) -> BackfillResult {
        if !failure.is_salient(self.salience_threshold) {
            return BackfillResult {
                triggered: false,
                failure_id: failure.id.clone(),
                causes: Vec::new(),
                rejected: Vec::new(),
                gap: None,
                scanned: 0,
            };
        }

        let failure_entities: HashSet<&str> = failure
            .entities
            .iter()
            .map(String::as_str)
            .filter(|e| {
                !(normalized_tier(e) == IdentifierTier::Word
                    && crate::retrieval::is_closed_class_stopword(e))
            })
            .collect();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );

        let in_window: Vec<&BackfillCandidate> = candidates
            .iter()
            .filter(|c| {
                c.age_days_before_failure > 0.0 && c.age_days_before_failure <= lookback_days_f64
            })
            .collect();
        let n_f = f64::from(u32::try_from(in_window.len()).unwrap_or(u32::MAX));
        let mut df: HashMap<&str, usize> = HashMap::new();
        for c in &in_window {
            for e in &c.entities {
                *df.entry(e.as_str()).or_default() += 1;
            }
        }
        let idf = |e: &str| -> f64 {
            let d = f64::from(u32::try_from(df.get(e).copied().unwrap_or(0)).unwrap_or(u32::MAX));
            ((1.0 + n_f) / (1.0 + d)).ln().max(0.0) * normalized_tier(e).weight()
        };

        let mut rejected: Vec<RejectedCandidate> = Vec::new();
        let mut scored: Vec<BackfilledCause> = candidates
            .iter()
            .filter_map(|c| {
                let shared: Vec<String> = c
                    .entities
                    .iter()
                    .filter(|e| failure_entities.contains(e.as_str()))
                    .cloned()
                    .collect();
                let shared_n = shared.len();
                if c.age_days_before_failure <= 0.0 {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: "record is newer than the failure".into(),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                if c.age_days_before_failure > lookback_days_f64 {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: format!("outside the {}d lookback window", self.lookback_days),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                if shared_n < self.min_shared_entities {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: "shares no entity with the failure".into(),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                let score = self.score(c, &shared, lookback_days_f64, &idf);
                let promoted_stability = raised_stability(c.stability);
                let base_reason = format!(
                    "Reached back {:.1}d to a quiet memory sharing {} entit{} ({}) with the failure; Shared entities support an association, not proof of cause.",
                    c.age_days_before_failure,
                    shared_n,
                    if shared_n == 1 { "y" } else { "ies" },
                    shared.join(", "),
                );
                let reason = match &c.via_supersession_of {
                    Some(orig) => format!("{base_reason} Trail followed the supersession of {orig}."),
                    None => base_reason,
                };
                Some(BackfilledCause {
                    memory_id: c.id.clone(),
                    shared_entities: shared,
                    age_days: c.age_days_before_failure,
                    score,
                    promoted_stability,
                    is_change_record: c.is_change_record,
                    reason,
                })
            })
            .collect();

        for ex in excluded {
            let shared_n = ex
                .candidate
                .entities
                .iter()
                .filter(|e| failure_entities.contains(e.as_str()))
                .count();
            rejected.push(RejectedCandidate {
                memory_id: ex.candidate.id.clone(),
                reason: ex.reason.clone(),
                shared_entities: shared_n,
                age_days: 0.0,
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(b.is_change_record.cmp(&a.is_change_record))
                .then(a.age_days.total_cmp(&b.age_days))
        });
        scored.truncate(self.max_causes);

        rejected.sort_by(|a, b| {
            b.shared_entities
                .cmp(&a.shared_entities)
                .then(a.age_days.total_cmp(&b.age_days))
        });
        let matched_but_excluded = rejected
            .iter()
            .filter(|r| r.shared_entities >= self.min_shared_entities)
            .count();
        rejected.truncate(self.max_rejections);

        let gap = if scored.is_empty() {
            if matched_but_excluded > 0 {
                Some(BackfillGap {
                    missing_entities: Vec::new(),
                    note: format!(
                        "{matched_but_excluded} record(s) share entities with the failure but were all excluded — see rejected. Widen the window/range or ingest the missing link records."
                    ),
                })
            } else {
                let window_entities: HashSet<&str> = in_window
                    .iter()
                    .flat_map(|c| c.entities.iter().map(String::as_str))
                    .collect();
                let missing: Vec<String> = failure
                    .entities
                    .iter()
                    .filter(|e| !window_entities.contains(e.as_str()))
                    .cloned()
                    .collect();
                let shown = missing
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                let shown_label = if shown.is_empty() {
                    "(the failure names no entities)"
                } else {
                    &shown
                };
                Some(BackfillGap {
                    missing_entities: missing,
                    note: format!(
                        "No record within {}d shares any of the failure's entities ({shown_label}). A commit or note touching one of those inside the window would close this trail.",
                        self.lookback_days,
                    ),
                })
            }
        } else {
            None
        };

        BackfillResult {
            triggered: true,
            failure_id: failure.id.clone(),
            causes: scored,
            rejected,
            gap,
            scanned: candidates.len(),
        }
    }

    fn score(
        &self,
        c: &BackfillCandidate,
        shared: &[String],
        lookback_days_f64: f64,
        idf: &impl Fn(&str) -> f64,
    ) -> f64 {
        let _ = self;
        let entity_term: f64 = shared.iter().map(|e| idf(e)).sum();
        let recency_term = 0.3 * (1.0 / (1.0 + c.age_days_before_failure / lookback_days_f64));
        let change_term = if c.is_change_record {
            CHANGE_RECORD_BONUS
        } else {
            0.0
        };
        entity_term + recency_term + change_term
    }
}
