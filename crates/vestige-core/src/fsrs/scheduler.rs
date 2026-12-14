//! High-level FSRS-6 review scheduler and state transitions.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::algorithm::{
    DEFAULT_RETENTION, FSRS6_WEIGHTS, MAX_STABILITY, MAX_STABILITY_DAYS, apply_sentiment_boost,
    fuzz_interval, initial_difficulty, initial_difficulty_with_weights, initial_stability,
    initial_stability_with_weights, next_difficulty_with_weights,
    next_forget_stability_with_weights, next_interval_with_decay,
    next_recall_stability_with_weights, retrievability_with_decay, same_day_stability_with_weights,
};

/// Review ratings (1-4 scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rating {
    Again = 1,
    Hard = 2,
    Good = 3,
    Easy = 4,
}

impl Rating {
    pub fn as_i32(&self) -> i32 {
        *self as i32
    }

    pub fn from_i32(value: i32) -> Option<Self> {
        match value {
            1 => Some(Self::Again),
            2 => Some(Self::Hard),
            3 => Some(Self::Good),
            4 => Some(Self::Easy),
            _ => None,
        }
    }

    pub fn as_index(&self) -> usize {
        (*self as usize) - 1
    }
}

/// Learning states in the FSRS state machine.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LearningState {
    #[default]
    New,
    Learning,
    Review,
    Relearning,
}

/// FSRS-6 card state.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FSRSState {
    pub difficulty: f64,
    pub stability: f64,
    pub state: LearningState,
    pub reps: i32,
    pub lapses: i32,
    pub last_review: DateTime<Utc>,
    pub scheduled_days: i32,
}

impl Default for FSRSState {
    fn default() -> Self {
        Self {
            difficulty: initial_difficulty(Rating::Good),
            stability: initial_stability(Rating::Good),
            state: LearningState::New,
            reps: 0,
            lapses: 0,
            last_review: Utc::now(),
            scheduled_days: 0,
        }
    }
}

/// Result of a review operation.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReviewResult {
    pub state: FSRSState,
    pub retrievability: f64,
    pub interval: i32,
    pub is_lapse: bool,
}

/// Preview results across all four ratings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewResults {
    pub again: ReviewResult,
    pub hard: ReviewResult,
    pub good: ReviewResult,
    pub easy: ReviewResult,
}

/// User-personalizable FSRS parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FSRSParameters {
    pub weights: [f64; 21],
    pub desired_retention: f64,
    pub max_interval: i32,
    pub enable_fuzz: bool,
}

impl Default for FSRSParameters {
    fn default() -> Self {
        Self {
            weights: FSRS6_WEIGHTS,
            desired_retention: DEFAULT_RETENTION,
            max_interval: MAX_STABILITY_DAYS,
            enable_fuzz: true,
        }
    }
}

/// FSRS-6 scheduler.
pub struct FSRSScheduler {
    params: FSRSParameters,
    enable_sentiment_boost: bool,
    max_sentiment_boost: f64,
}

impl Default for FSRSScheduler {
    fn default() -> Self {
        Self::new(FSRSParameters::default())
    }
}

impl FSRSScheduler {
    pub fn new(params: FSRSParameters) -> Self {
        Self {
            params,
            enable_sentiment_boost: true,
            max_sentiment_boost: 2.0,
        }
    }

    pub fn with_sentiment_boost(mut self, enable: bool, max_boost: f64) -> Self {
        self.enable_sentiment_boost = enable;
        self.max_sentiment_boost = max_boost;
        self
    }

    pub fn new_card(&self) -> FSRSState {
        FSRSState::default()
    }

    pub fn review(
        &self,
        state: &FSRSState,
        grade: Rating,
        elapsed_days: f64,
        sentiment_boost: Option<f64>,
    ) -> ReviewResult {
        let w20 = self.get_decay();
        let weights = &self.params.weights;

        let r = if state.state == LearningState::New {
            1.0
        } else {
            retrievability_with_decay(state.stability, elapsed_days.max(0.0), w20)
        };

        let is_same_day = elapsed_days < 1.0 && state.state != LearningState::New;
        let (mut new_state, is_lapse) = if state.state == LearningState::New {
            let next_learning = match grade {
                Rating::Again | Rating::Hard => LearningState::Learning,
                Rating::Good | Rating::Easy => LearningState::Review,
            };
            (
                FSRSState {
                    difficulty: initial_difficulty_with_weights(grade, weights),
                    stability: initial_stability_with_weights(grade, weights),
                    state: next_learning,
                    reps: 1,
                    lapses: i32::from(grade == Rating::Again),
                    last_review: state.last_review,
                    scheduled_days: state.scheduled_days,
                },
                false,
            )
        } else if is_same_day {
            (
                FSRSState {
                    difficulty: next_difficulty_with_weights(state.difficulty, grade, weights),
                    stability: same_day_stability_with_weights(state.stability, grade, weights),
                    state: state.state,
                    reps: state.reps + 1,
                    lapses: state.lapses,
                    last_review: state.last_review,
                    scheduled_days: state.scheduled_days,
                },
                false,
            )
        } else if grade == Rating::Again {
            let is_lapse = matches!(
                state.state,
                LearningState::Review | LearningState::Relearning
            );
            (
                FSRSState {
                    difficulty: next_difficulty_with_weights(
                        state.difficulty,
                        Rating::Again,
                        weights,
                    ),
                    stability: next_forget_stability_with_weights(
                        state.difficulty,
                        state.stability,
                        r,
                        weights,
                    ),
                    state: LearningState::Relearning,
                    reps: state.reps + 1,
                    lapses: state.lapses + 1,
                    last_review: state.last_review,
                    scheduled_days: state.scheduled_days,
                },
                is_lapse,
            )
        } else {
            (
                FSRSState {
                    difficulty: next_difficulty_with_weights(state.difficulty, grade, weights),
                    stability: next_recall_stability_with_weights(
                        state.stability,
                        state.difficulty,
                        r,
                        grade,
                        weights,
                    ),
                    state: LearningState::Review,
                    reps: state.reps + 1,
                    lapses: state.lapses,
                    last_review: state.last_review,
                    scheduled_days: state.scheduled_days,
                },
                false,
            )
        };

        if self.enable_sentiment_boost
            && let Some(sentiment) = sentiment_boost
            && sentiment > 0.0
        {
            new_state.stability =
                apply_sentiment_boost(new_state.stability, sentiment, self.max_sentiment_boost)
                    .min(MAX_STABILITY);
        }

        let mut interval =
            next_interval_with_decay(new_state.stability, self.params.desired_retention, w20)
                .min(self.params.max_interval);
        if self.params.enable_fuzz && interval > 2 {
            interval = fuzz_interval(interval, state.last_review.timestamp().cast_unsigned());
        }

        new_state.scheduled_days = interval;
        new_state.last_review = Utc::now();

        ReviewResult {
            state: new_state,
            retrievability: r,
            interval,
            is_lapse,
        }
    }

    pub fn preview_reviews(&self, state: &FSRSState, elapsed_days: f64) -> PreviewResults {
        PreviewResults {
            again: self.review(state, Rating::Again, elapsed_days, None),
            hard: self.review(state, Rating::Hard, elapsed_days, None),
            good: self.review(state, Rating::Good, elapsed_days, None),
            easy: self.review(state, Rating::Easy, elapsed_days, None),
        }
    }

    pub fn days_since_review(&self, last_review: &DateTime<Utc>) -> f64 {
        let diff = Utc::now().signed_duration_since(*last_review);
        let secs = f64::from(
            i32::try_from(diff.num_seconds().clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );
        (secs / 86400.0).max(0.0)
    }

    pub fn get_decay(&self) -> f64 {
        let [.., w20] = self.params.weights;
        w20
    }

    pub fn set_weights(&mut self, weights: [f64; 21]) {
        self.params.weights = weights;
    }

    pub fn params(&self) -> &FSRSParameters {
        &self.params
    }
}
