//! Bi-temporal validity range and classification.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

/// Time range with optional inclusive start and end bounds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TemporalRange {
    pub start: Option<DateTime<Utc>>,
    pub end: Option<DateTime<Utc>>,
}

impl TemporalRange {
    pub fn between(start: DateTime<Utc>, end: DateTime<Utc>) -> Self {
        Self {
            start: Some(start),
            end: Some(end),
        }
    }

    pub fn from(start: DateTime<Utc>) -> Self {
        Self {
            start: Some(start),
            end: None,
        }
    }

    pub fn until(end: DateTime<Utc>) -> Self {
        Self {
            start: None,
            end: Some(end),
        }
    }

    pub fn all() -> Self {
        Self::default()
    }

    pub fn contains(&self, time: DateTime<Utc>) -> bool {
        self.start.is_none_or(|s| time >= s) && self.end.is_none_or(|e| time <= e)
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        let this_ends_before = matches!((self.end, other.start), (Some(e), Some(s)) if e < s);
        let other_ends_before = matches!((other.end, self.start), (Some(e), Some(s)) if e < s);
        !this_ends_before && !other_ends_before
    }

    pub fn duration(&self) -> Option<Duration> {
        self.start.zip(self.end).map(|(s, e)| e - s)
    }
}

/// Temporal validity state for a knowledge node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TemporalValidity {
    Eternal,
    Current,
    Past,
    Future,
    Bounded,
}

impl TemporalValidity {
    pub fn from_bounds(
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
    ) -> Self {
        Self::from_bounds_at(valid_from, valid_until, Utc::now())
    }

    pub fn from_bounds_at(
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
        at_time: DateTime<Utc>,
    ) -> Self {
        match (valid_from, valid_until) {
            (None, None) => Self::Eternal,
            (Some(from), None) => {
                if at_time >= from {
                    Self::Current
                } else {
                    Self::Future
                }
            }
            (None, Some(until)) => {
                if at_time <= until {
                    Self::Current
                } else {
                    Self::Past
                }
            }
            (Some(from), Some(until)) => {
                if at_time < from {
                    Self::Future
                } else if at_time > until {
                    Self::Past
                } else {
                    Self::Bounded
                }
            }
        }
    }

    pub fn is_valid(&self) -> bool {
        matches!(self, Self::Eternal | Self::Current | Self::Bounded)
    }
}
