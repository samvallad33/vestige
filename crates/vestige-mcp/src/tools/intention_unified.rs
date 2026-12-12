//! Unified Intention Tool
//!
//! A single unified tool that merges all 5 intention operations:
//! - set_intention -> action: "set"
//! - check_intentions -> action: "check"
//! - complete_intention -> action: "update" with status: "complete"
//! - snooze_intention -> action: "update" with status: "snooze"
//! - list_intentions -> action: "list"
//!
//! Triggers are deterministic. A trigger fires on a clock (`time`,
//! `recurring`, a deadline) or on exact, case-sensitive equality between a
//! value stored in the trigger and a handle the caller declares in the check
//! context: an event key, a topic or tag, a file path, a codebase name.
//! Nothing is matched by substring, and a description is never parsed for a
//! time or a condition.

use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::cognitive::CognitiveEngine;
use vestige_core::IntentionRecord;
use vestige_core::Storage;
use vestige_core::neuroscience::{
    ContextPattern, IntentionTrigger as ProspectiveTrigger, ProspectiveContext, RecurrencePattern,
    TriggerPattern,
};

const MAX_TRIGGER_DEPTH: usize = 5;
const MAX_TRIGGER_NODES: usize = 32;
const MAX_TRIGGER_BRANCHES: usize = 16;
const MAX_TRIGGER_TEXT_BYTES: usize = 4_096;
const MAX_ARGUMENT_BYTES: usize = 128 * 1_024;
const MAX_CONTEXT_ITEMS: usize = 32;
const MAX_DURATION_MINUTES: i64 = 10 * 365 * 24 * 60;
const MAX_LIST_LIMIT: i32 = 1_000;
const MAX_ONE_SHOT_REMINDERS: i32 = 5;
const MIN_ONE_SHOT_REMINDER_INTERVAL_MINUTES: i64 = 30;

/// Unified schema for the `intention` tool
pub fn schema() -> Value {
    serde_json::json!({
        "type": "object",
        "description": "Unified intention management tool. Supports setting, checking, updating (complete/snooze/cancel), and listing intentions.",
        "$defs": {
            "trigger": {
                "type": "object",
                "description": "A simple, recurring, activity, or bounded compound trigger. Text fields are exact handles: each fires only on exact, case-sensitive equality with a value declared in the check context. No substring or pattern matching.",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["time", "context", "event", "activity", "recurring", "compound"]
                    },
                    "at": {
                        "type": "string",
                        "format": "date-time",
                        "description": "Absolute RFC3339 trigger or recurrence anchor (UTC-normalized on storage)"
                    },
                    "in_minutes": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_DURATION_MINUTES,
                        "description": "Minutes from creation; zero fires immediately"
                    },
                    "codebase": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Exact codebase name. Fires when context.codebase equals it."
                    },
                    "file_pattern": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Exact file path (the field keeps its old name; it is not a glob or a substring). Fires when context.file equals it."
                    },
                    "topic": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Exact topic or tag. Fires when an entry of context.topics equals it."
                    },
                    "condition": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Event key, e.g. 'build_finished'. Fires when context.event or an entry of context.events equals it exactly (case-sensitive)."
                    },
                    "activity": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Activity key, e.g. 'deploy'. Fires when context.event or an entry of context.events equals it exactly; with a condition set, the condition is the key instead."
                    },
                    "recurrence": {
                        "description": "Named cadence or a bounded absolute interval. Fortnightly is exactly 20,160 minutes.",
                        "oneOf": [
                            {
                                "type": "string",
                                "description": "hourly, daily, weekly, fortnightly, or 'every N minutes/hours/days/weeks/fortnights'"
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "every": { "type": "integer", "minimum": 1 },
                                    "unit": {
                                        "type": "string",
                                        "enum": ["minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "fortnight", "fortnights"]
                                    },
                                    "every_minutes": { "type": "integer", "minimum": 1, "maximum": MAX_DURATION_MINUTES },
                                    "interval_minutes": { "type": "integer", "minimum": 1, "maximum": MAX_DURATION_MINUTES }
                                }
                            }
                        ]
                    },
                    "base": { "$ref": "#/$defs/trigger" },
                    "all_of": {
                        "type": "array",
                        "maxItems": MAX_TRIGGER_BRANCHES,
                        "items": { "$ref": "#/$defs/trigger" }
                    },
                    "any_of": {
                        "type": "array",
                        "maxItems": MAX_TRIGGER_BRANCHES,
                        "items": { "$ref": "#/$defs/trigger" }
                    }
                }
            }
        },
        "properties": {
            "action": {
                "type": "string",
                "enum": ["set", "check", "update", "list"],
                "description": "'set' creates, 'check' finds triggered, 'update' changes status, 'list' shows."
            },
            // SET action parameters
            "description": {
                "type": "string",
                "description": "[set] What to remember to do. Stored as written; never parsed for a time, a condition or a priority. Pass trigger, deadline and priority explicitly."
            },
            "trigger": {
                "$ref": "#/$defs/trigger",
                "description": "[set] When to trigger this intention"
            },
            "priority": {
                "type": "string",
                "enum": ["low", "normal", "high", "critical"],
                "default": "normal",
                "description": "[set] Priority level"
            },
            "deadline": {
                "type": "string",
                "description": "[set] Optional deadline (ISO timestamp)"
            },
            // UPDATE action parameters
            "id": {
                "type": "string",
                "description": "[update] ID of the intention to update"
            },
            "status": {
                "type": "string",
                "enum": ["complete", "snooze", "cancel"],
                "description": "[update] 'complete', 'snooze' (delay) or 'cancel'."
            },
            "snooze_minutes": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_DURATION_MINUTES,
                "default": 30,
                "description": "[update] Minutes to snooze for (when status is 'snooze')"
            },
            // CHECK action parameters
            "context": {
                "type": "object",
                "description": "[check] Declared handles for this check. A trigger fires only when one of them equals its stored value exactly (case-sensitive).",
                "properties": {
                    "event": {"type": "string", "description": "Observed event or activity key; fires an event or activity trigger whose key equals it exactly"},
                    "current_time": {
                        "type": "string",
                        "format": "date-time",
                        "description": "Current RFC3339 timestamp (defaults to now)"
                    },
                    "codebase": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Current codebase name; fires a codebase trigger whose name equals it"
                    },
                    "file": {
                        "type": "string",
                        "maxLength": MAX_TRIGGER_TEXT_BYTES,
                        "description": "Current file path; fires a file trigger whose path equals it"
                    },
                    "topics": {
                        "type": "array",
                        "maxItems": MAX_CONTEXT_ITEMS,
                        "items": { "type": "string", "maxLength": MAX_TRIGGER_TEXT_BYTES },
                        "description": "Current topics or tags; each fires a topic trigger whose value equals it"
                    },
                    "events": {
                        "type": "array",
                        "maxItems": MAX_CONTEXT_ITEMS,
                        "items": { "type": "string", "maxLength": MAX_TRIGGER_TEXT_BYTES },
                        "description": "Recent event or activity keys; each fires an event or activity trigger whose key equals it. Descriptions in prose never match."
                    }
                }
            },
            "include_snoozed": {
                "type": "boolean",
                "default": false,
                "description": "[check] Include snoozed intentions"
            },
            // LIST action parameters
            "filter_status": {
                "type": "string",
                "enum": ["active", "fulfilled", "cancelled", "snoozed", "all"],
                "default": "active",
                "description": "[list] Filter by status"
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_LIST_LIMIT,
                "default": 20,
                "description": "[list] Maximum number to return"
            },
            "scope": {
                "type": "string",
                "maxLength": 200,
                "description": "[set] Project namespace for the intention (default 'user'). [list/check] Restrict to one namespace; omit for all namespaces. Prospective resurfacing in recall never crosses scopes."
            }
        },
        "required": ["action"]
    })
}

// ============================================================================
// ARGUMENT STRUCTS
// ============================================================================

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
struct TriggerSpec {
    #[serde(rename = "type")]
    trigger_type: Option<String>,
    at: Option<String>,
    #[serde(alias = "inMinutes")]
    in_minutes: Option<i64>,
    codebase: Option<String>,
    #[serde(alias = "filePattern")]
    file_pattern: Option<String>,
    topic: Option<String>,
    condition: Option<String>,
    activity: Option<String>,
    recurrence: Option<Value>,
    base: Option<Box<TriggerSpec>>,
    #[serde(default, alias = "allOf")]
    all_of: Vec<TriggerSpec>,
    #[serde(default, alias = "anyOf")]
    any_of: Vec<TriggerSpec>,
    #[serde(alias = "nextOccurrence")]
    next_occurrence: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
struct ContextSpec {
    #[serde(alias = "currentTime", alias = "current_time")]
    current_time: Option<String>,
    event: Option<String>,
    codebase: Option<String>,
    file: Option<String>,
    topics: Option<Vec<String>>,
    #[serde(default, alias = "recentEvents", alias = "recent_events")]
    events: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct UnifiedIntentionArgs {
    action: String,
    // SET parameters
    description: Option<String>,
    trigger: Option<TriggerSpec>,
    priority: Option<String>,
    deadline: Option<String>,
    // UPDATE parameters
    id: Option<String>,
    status: Option<String>,
    #[serde(alias = "snoozeMinutes")]
    snooze_minutes: Option<i64>,
    // CHECK parameters
    context: Option<ContextSpec>,
    #[serde(alias = "includeSnoozed")]
    include_snoozed: Option<bool>,
    // LIST parameters
    #[serde(alias = "filterStatus")]
    filter_status: Option<String>,
    limit: Option<i32>,
    /// Project namespace. Applied by `set`; a blank value stores as the `user`
    /// namespace. Prospective surfacing in recall only reads intentions whose
    /// effective scope equals the query scope, so this is the isolation wall.
    #[serde(alias = "scope")]
    scope: Option<String>,
}

fn parse_rfc3339(value: &str, field: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(value)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|_| format!("'{field}' must be a valid RFC3339 timestamp"))
}

fn checked_minutes(amount: i64, multiplier: i64) -> Result<i64, String> {
    let minutes = amount
        .checked_mul(multiplier)
        .ok_or_else(|| "Recurrence interval is too large".to_string())?;
    if !(1..=MAX_DURATION_MINUTES).contains(&minutes) {
        return Err(format!(
            "Recurrence interval must be between 1 and {MAX_DURATION_MINUTES} minutes"
        ));
    }
    Ok(minutes)
}

fn recurrence_minutes(value: &Value) -> Result<i64, String> {
    if let Some(name) = value.as_str() {
        let normalized = name.trim().to_ascii_lowercase();
        let named = match normalized.as_str() {
            "hourly" | "every hour" => Some(60),
            "daily" | "every day" => Some(1_440),
            "weekly" | "every week" => Some(10_080),
            "fortnightly" | "fortnight" | "every fortnight" | "every two weeks"
            | "every other week" | "every 2 weeks" => Some(20_160),
            _ => None,
        };
        if let Some(minutes) = named {
            return Ok(minutes);
        }

        let words: Vec<&str> = normalized.split_whitespace().collect();
        if let ["every", amount_str, unit] = words.as_slice() {
            let amount = amount_str
                .parse::<i64>()
                .map_err(|_| "Recurrence must use a positive integer amount".to_string())?;
            let multiplier = match *unit {
                "minute" | "minutes" => 1,
                "hour" | "hours" => 60,
                "day" | "days" => 1_440,
                "week" | "weeks" => 10_080,
                "fortnight" | "fortnights" => 20_160,
                _ => {
                    return Err(
                        "Unsupported recurrence unit; use minutes, hours, days, weeks, or fortnights"
                            .to_string(),
                    );
                }
            };
            return checked_minutes(amount, multiplier);
        }
        return Err(
            "Unsupported recurrence; use hourly, daily, weekly, fortnightly, or 'every N <unit>'"
                .to_string(),
        );
    }

    let object = value
        .as_object()
        .ok_or_else(|| "'recurrence' must be a string or object".to_string())?;
    for key in [
        "every_minutes",
        "everyMinutes",
        "interval_minutes",
        "intervalMinutes",
    ] {
        if let Some(raw) = object.get(key) {
            let minutes = raw
                .as_i64()
                .ok_or_else(|| format!("'{key}' must be an integer"))?;
            return checked_minutes(minutes, 1);
        }
    }

    let amount = object.get("every").and_then(Value::as_i64).ok_or_else(|| {
        "Recurrence object requires 'every' with 'unit', or 'every_minutes'".to_string()
    })?;
    let unit = object
        .get("unit")
        .and_then(Value::as_str)
        .ok_or_else(|| "Recurrence object with 'every' requires string 'unit'".to_string())?
        .to_ascii_lowercase();
    let multiplier = match unit.as_str() {
        "minute" | "minutes" => 1,
        "hour" | "hours" => 60,
        "day" | "days" => 1_440,
        "week" | "weeks" => 10_080,
        "fortnight" | "fortnights" => 20_160,
        _ => {
            return Err(
                "Unsupported recurrence unit; use minutes, hours, days, weeks, or fortnights"
                    .to_string(),
            );
        }
    };
    checked_minutes(amount, multiplier)
}

fn normalize_text(value: &mut Option<String>, field: &str) -> Result<(), String> {
    let Some(text) = value else {
        return Ok(());
    };
    *text = text.trim().to_string();
    if text.is_empty() {
        return Err(format!("'{field}' cannot be empty"));
    }
    if text.len() > MAX_TRIGGER_TEXT_BYTES {
        return Err(format!(
            "'{field}' is too large (max {MAX_TRIGGER_TEXT_BYTES} bytes)"
        ));
    }
    Ok(())
}

impl TriggerSpec {
    fn inferred_type(&self) -> &str {
        if self.recurrence.is_some() {
            "recurring"
        } else if !self.all_of.is_empty() || !self.any_of.is_empty() {
            "compound"
        } else if self.activity.is_some() {
            "activity"
        } else if self.condition.is_some() {
            "event"
        } else if self.codebase.is_some() || self.file_pattern.is_some() || self.topic.is_some() {
            "context"
        } else {
            "time"
        }
    }

    fn normalize(
        &mut self,
        now: DateTime<Utc>,
        depth: usize,
        nodes: &mut usize,
    ) -> Result<(), String> {
        if depth > MAX_TRIGGER_DEPTH {
            return Err(format!(
                "Trigger nesting exceeds maximum depth {MAX_TRIGGER_DEPTH}"
            ));
        }
        *nodes += 1;
        if *nodes > MAX_TRIGGER_NODES {
            return Err(format!(
                "Trigger contains more than {MAX_TRIGGER_NODES} total nodes"
            ));
        }

        for (value, field) in [
            (&mut self.codebase, "codebase"),
            (&mut self.file_pattern, "file_pattern"),
            (&mut self.topic, "topic"),
            (&mut self.condition, "condition"),
            (&mut self.activity, "activity"),
        ] {
            normalize_text(value, field)?;
        }

        let trigger_type = self
            .trigger_type
            .as_deref()
            .unwrap_or_else(|| self.inferred_type())
            .trim()
            .to_ascii_lowercase();
        self.trigger_type = Some(trigger_type.clone());

        match trigger_type.as_str() {
            "time" => {
                if self.at.is_some() == self.in_minutes.is_some() {
                    return Err("Time trigger requires exactly one of 'at' or 'in_minutes'".into());
                }
                if let Some(at) = &self.at {
                    self.at = Some(parse_rfc3339(at, "trigger.at")?.to_rfc3339());
                }
                if let Some(minutes) = self.in_minutes
                    && !(0..=MAX_DURATION_MINUTES).contains(&minutes)
                {
                    return Err(format!(
                        "'in_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                    ));
                }
            }
            "context" => {
                if self.codebase.is_none() && self.file_pattern.is_none() && self.topic.is_none() {
                    return Err(
                        "Context trigger requires at least one of 'codebase', 'file_pattern', or 'topic'"
                            .into(),
                    );
                }
            }
            "event" => {
                if self.condition.is_none() {
                    return Err("Event trigger requires 'condition'".into());
                }
            }
            "activity" => {
                if self.activity.is_none() {
                    return Err("Activity trigger requires 'activity'".into());
                }
            }
            "recurring" => {
                let recurrence = self
                    .recurrence
                    .as_ref()
                    .ok_or("Recurring trigger requires 'recurrence'")?;
                let minutes = recurrence_minutes(recurrence)?;
                self.recurrence = Some(serde_json::json!({ "every_minutes": minutes }));

                let next = if let Some(value) = &self.next_occurrence {
                    parse_rfc3339(value, "trigger.next_occurrence")?
                } else if let Some(value) = &self.at {
                    parse_rfc3339(value, "trigger.at")?
                } else if let Some(delay) = self.in_minutes {
                    if !(1..=MAX_DURATION_MINUTES).contains(&delay) {
                        return Err(format!(
                            "'in_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                        ));
                    }
                    now + Duration::minutes(delay)
                } else {
                    now + Duration::minutes(minutes)
                };
                self.next_occurrence = Some(next.to_rfc3339());
                if let Some(at) = &self.at {
                    self.at = Some(parse_rfc3339(at, "trigger.at")?.to_rfc3339());
                }

                if let Some(base) = &mut self.base {
                    base.normalize(now, depth + 1, nodes)?;
                } else {
                    *nodes += 1;
                    if *nodes > MAX_TRIGGER_NODES {
                        return Err(format!(
                            "Trigger contains more than {MAX_TRIGGER_NODES} total nodes"
                        ));
                    }
                    self.base = Some(Box::new(Self {
                        trigger_type: Some("time".to_string()),
                        at: Some(next.to_rfc3339()),
                        in_minutes: None,
                        codebase: None,
                        file_pattern: None,
                        topic: None,
                        condition: None,
                        activity: None,
                        recurrence: None,
                        base: None,
                        all_of: Vec::new(),
                        any_of: Vec::new(),
                        next_occurrence: None,
                    }));
                }
            }
            "compound" => {
                if self.all_of.is_empty() && self.any_of.is_empty() {
                    return Err("Compound trigger requires non-empty 'all_of' or 'any_of'".into());
                }
                if self.all_of.len() > MAX_TRIGGER_BRANCHES
                    || self.any_of.len() > MAX_TRIGGER_BRANCHES
                {
                    return Err(format!(
                        "Each compound branch list is limited to {MAX_TRIGGER_BRANCHES} triggers"
                    ));
                }
                for child in self.all_of.iter_mut().chain(self.any_of.iter_mut()) {
                    child.normalize(now, depth + 1, nodes)?;
                }
            }
            other => {
                return Err(format!(
                    "Unknown trigger type '{other}'. Valid types: time, context, event, activity, recurring, compound"
                ));
            }
        }
        Ok(())
    }

    fn to_prospective(&self, created_at: DateTime<Utc>) -> Result<ProspectiveTrigger, String> {
        match self.trigger_type.as_deref().unwrap_or("time") {
            "time" => {
                if let Some(at) = &self.at {
                    Ok(ProspectiveTrigger::TimeBased {
                        at: parse_rfc3339(at, "trigger.at")?,
                    })
                } else if let Some(minutes) = self.in_minutes {
                    Ok(ProspectiveTrigger::DurationBased {
                        after: Duration::minutes(minutes),
                        trigger_at: Some(created_at + Duration::minutes(minutes)),
                    })
                } else {
                    Err("Stored time trigger has no time".into())
                }
            }
            "context" => {
                let mut all = Vec::new();
                if let Some(value) = &self.codebase {
                    all.push(ContextPattern::InCodebase(value.clone()));
                }
                if let Some(value) = &self.file_pattern {
                    all.push(ContextPattern::FilePattern(value.clone()));
                }
                if let Some(value) = &self.topic {
                    all.push(ContextPattern::TopicActive(value.clone()));
                }
                let context_match = if all.len() == 1
                    && let Some(single) = all.pop()
                {
                    single
                } else {
                    ContextPattern::Composite {
                        all,
                        any: Vec::new(),
                    }
                };
                Ok(ProspectiveTrigger::ContextBased { context_match })
            }
            "event" => {
                let condition = self
                    .condition
                    .clone()
                    .ok_or("Stored event has no condition")?;
                Ok(ProspectiveTrigger::EventBased {
                    pattern: TriggerPattern::exact(condition.trim()),
                    condition,
                })
            }
            "activity" => {
                let activity = self
                    .activity
                    .clone()
                    .ok_or("Stored activity has no activity")?;
                // The key a check must declare: the condition when one is
                // stored, else the activity itself. Exact, like an event.
                let key = self.condition.clone().unwrap_or_else(|| activity.clone());
                Ok(ProspectiveTrigger::ActivityBased {
                    activity,
                    completion_pattern: TriggerPattern::exact(key.trim()),
                })
            }
            "recurring" => {
                let minutes = recurrence_minutes(
                    self.recurrence
                        .as_ref()
                        .ok_or("Stored recurrence has no cadence")?,
                )?;
                let next = self
                    .next_occurrence
                    .as_deref()
                    .ok_or("Stored recurrence has no next occurrence")?;
                Ok(ProspectiveTrigger::Recurring {
                    base: Box::new(
                        self.base
                            .as_ref()
                            .ok_or("Stored recurrence has no base")?
                            .to_prospective(created_at)?,
                    ),
                    recurrence: RecurrencePattern::EveryMinutes(minutes),
                    next_occurrence: Some(parse_rfc3339(next, "trigger.next_occurrence")?),
                })
            }
            "compound" => Ok(ProspectiveTrigger::Compound {
                all_of: self
                    .all_of
                    .iter()
                    .map(|trigger| trigger.to_prospective(created_at))
                    .collect::<Result<Vec<_>, _>>()?,
                any_of: self
                    .any_of
                    .iter()
                    .map(|trigger| trigger.to_prospective(created_at))
                    .collect::<Result<Vec<_>, _>>()?,
            }),
            other => Err(format!("Unsupported stored trigger type '{other}'")),
        }
    }

    fn from_prospective(trigger: &ProspectiveTrigger) -> Self {
        match trigger {
            ProspectiveTrigger::TimeBased { at } => Self::time_at(*at),
            ProspectiveTrigger::DurationBased { after, .. } => Self {
                trigger_type: Some("time".into()),
                in_minutes: Some(after.num_minutes().max(1)),
                ..Self::empty()
            },
            ProspectiveTrigger::EventBased { condition, .. } => Self {
                trigger_type: Some("event".into()),
                condition: Some(condition.clone()),
                ..Self::empty()
            },
            ProspectiveTrigger::ContextBased { context_match } => {
                Self::from_context_pattern(context_match)
            }
            ProspectiveTrigger::ActivityBased {
                activity,
                completion_pattern,
            } => Self {
                trigger_type: Some("activity".into()),
                activity: Some(activity.clone()),
                // Keep a key that differs from the activity, so a re-armed
                // recurrence still fires on the same declared key.
                condition: match completion_pattern {
                    TriggerPattern::Exact(key) if key != activity => Some(key.clone()),
                    _ => None,
                },
                ..Self::empty()
            },
            ProspectiveTrigger::Recurring {
                base,
                recurrence,
                next_occurrence,
            } => {
                let minutes = match recurrence {
                    RecurrencePattern::EveryMinutes(value) => *value,
                    RecurrencePattern::EveryHours(value) => value.saturating_mul(60),
                    RecurrencePattern::Daily { .. } => 1_440,
                    RecurrencePattern::Weekly { .. } => 10_080,
                    RecurrencePattern::Monthly { .. } => 43_200,
                    RecurrencePattern::Custom { interval } => interval.num_minutes(),
                };
                Self {
                    trigger_type: Some("recurring".into()),
                    recurrence: Some(serde_json::json!({ "every_minutes": minutes.max(1) })),
                    base: Some(Box::new(Self::from_prospective(base))),
                    next_occurrence: next_occurrence.map(|value| value.to_rfc3339()),
                    ..Self::empty()
                }
            }
            ProspectiveTrigger::Compound { all_of, any_of } => Self {
                trigger_type: Some("compound".into()),
                all_of: all_of.iter().map(Self::from_prospective).collect(),
                any_of: any_of.iter().map(Self::from_prospective).collect(),
                ..Self::empty()
            },
        }
    }

    fn from_context_pattern(pattern: &ContextPattern) -> Self {
        match pattern {
            ContextPattern::InCodebase(value) => Self {
                trigger_type: Some("context".into()),
                codebase: Some(value.clone()),
                ..Self::empty()
            },
            ContextPattern::FilePattern(value) => Self {
                trigger_type: Some("context".into()),
                file_pattern: Some(value.clone()),
                ..Self::empty()
            },
            ContextPattern::TopicActive(value) => Self {
                trigger_type: Some("context".into()),
                topic: Some(value.clone()),
                ..Self::empty()
            },
            ContextPattern::UserMode(value) => Self {
                trigger_type: Some("event".into()),
                condition: Some(value.clone()),
                ..Self::empty()
            },
            ContextPattern::Composite { all, any } => Self {
                trigger_type: Some("compound".into()),
                all_of: all.iter().map(Self::from_context_pattern).collect(),
                any_of: any.iter().map(Self::from_context_pattern).collect(),
                ..Self::empty()
            },
        }
    }

    fn empty() -> Self {
        Self {
            trigger_type: None,
            at: None,
            in_minutes: None,
            codebase: None,
            file_pattern: None,
            topic: None,
            condition: None,
            activity: None,
            recurrence: None,
            base: None,
            all_of: Vec::new(),
            any_of: Vec::new(),
            next_occurrence: None,
        }
    }

    fn time_at(at: DateTime<Utc>) -> Self {
        Self {
            trigger_type: Some("time".into()),
            at: Some(at.to_rfc3339()),
            ..Self::empty()
        }
    }

    /// The exact handles this trigger fires on: one row per text-keyed leaf,
    /// in stored order, naming the check-context field and the value it must
    /// equal. Clock leaves add no row.
    fn exact_handles(&self, rows: &mut Vec<Value>) {
        let mut row = |field: &str, value: &str| {
            rows.push(serde_json::json!({ "field": field, "equals": value.trim() }));
        };
        let kind = self
            .trigger_type
            .as_deref()
            .unwrap_or_else(|| self.inferred_type());
        match kind {
            "event" => {
                if let Some(key) = &self.condition {
                    row(EVENT_FIELDS, key);
                }
            }
            "activity" => {
                if let Some(key) = self.condition.as_ref().or(self.activity.as_ref()) {
                    row(EVENT_FIELDS, key);
                }
            }
            "context" => {
                if let Some(name) = &self.codebase {
                    row("context.codebase", name);
                }
                if let Some(path) = &self.file_pattern {
                    row("context.file", path);
                }
                if let Some(topic) = &self.topic {
                    row("context.topics[]", topic);
                }
            }
            "recurring" => {
                if let Some(base) = &self.base {
                    base.exact_handles(rows);
                }
            }
            "compound" => {
                for child in self.all_of.iter().chain(self.any_of.iter()) {
                    child.exact_handles(rows);
                }
            }
            _ => {}
        }
    }
}

/// Where a check declares an event or activity key.
const EVENT_FIELDS: &str = "context.event or context.events[]";

/// Shown beside every text-keyed trigger a `list` or `check` returns.
const EXACT_MATCH_NOTE: &str = "Fires only when a field in firesOn equals its value exactly (case-sensitive) in an intention check context. Since 4.2.0 a trigger no longer fires on a substring or on a different case, so one written for that will not fire until the check passes the value exactly as shown.";

/// Shown beside an intention whose trigger the removed text parser inferred.
const INFERRED_TRIGGER_NOTE: &str = "This trigger was inferred from the description by the text parser removed in 4.2.0. It is kept as stored. Replace it with an explicit trigger if the stored one is not what you meant.";

/// How a stored intention's trigger fires, for `list` and `check`. `None` when
/// there is nothing to explain: a manual intention, or a clock-only trigger
/// the caller set explicitly. An unreadable trigger is reported separately,
/// as `invalid_trigger`.
fn trigger_matching(intention: &IntentionRecord) -> Option<Value> {
    if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
        return None;
    }
    let spec: TriggerSpec = serde_json::from_str(&intention.trigger_data).ok()?;
    let mut rows = Vec::new();
    spec.exact_handles(&mut rows);
    let inferred = intention.source_type == "nlp";
    if rows.is_empty() && !inferred {
        return None;
    }
    let mut out = serde_json::Map::new();
    if !rows.is_empty() {
        out.insert("rule".into(), Value::String("exact".into()));
        out.insert("firesOn".into(), Value::Array(rows));
        out.insert("note".into(), Value::String(EXACT_MATCH_NOTE.into()));
    }
    if inferred {
        out.insert("inferredFromText".into(), Value::Bool(true));
        out.insert(
            "inferredNote".into(),
            Value::String(INFERRED_TRIGGER_NOTE.into()),
        );
    }
    Some(Value::Object(out))
}

// ============================================================================
// MAIN EXECUTE FUNCTION
// ============================================================================

/// Execute the unified intention tool.
///
/// The cognitive engine is accepted for the shared tool signature and not
/// read: no intention action consults in-process state, so the same store and
/// the same call give the same answer.
#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    _cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: UnifiedIntentionArgs = match args {
        Some(v) => {
            let encoded_size = serde_json::to_vec(&v)
                .map_err(|error| format!("Invalid arguments: {error}"))?
                .len();
            if encoded_size > MAX_ARGUMENT_BYTES {
                return Err(format!(
                    "Arguments exceed the {MAX_ARGUMENT_BYTES}-byte limit"
                ));
            }
            serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?
        }
        None => return Err("Missing arguments".to_string()),
    };

    validate_inputs(&args)?;
    match args.action.as_str() {
        "set" => execute_set(storage, &args),
        "check" => execute_check(storage, &args),
        "update" => execute_update(storage, &args),
        "list" => execute_list(storage, &args),
        _ => Err(format!(
            "Unknown action: '{}'. Valid actions are: set, check, update, list",
            args.action
        )),
    }
}

/// Requested namespace for `list` and `check`. `None` keeps the compatible
/// all-namespaces view when the caller names no scope.
fn requested_scope(args: &UnifiedIntentionArgs) -> Option<&str> {
    args.scope
        .as_deref()
        .map(str::trim)
        .filter(|scope| !scope.is_empty())
}

fn in_requested_scope(intention: &IntentionRecord, scope: Option<&str>) -> bool {
    scope.is_none_or(|scope| intention.effective_scope() == scope)
}

fn timestamp(value: &str, field: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(value)
        .map(|time| time.with_timezone(&Utc))
        .map_err(|_| format!("{field} must be an RFC3339 timestamp with timezone"))
}

fn validate_inputs(args: &UnifiedIntentionArgs) -> Result<(), String> {
    if let Some(scope) = args.scope.as_deref() {
        let trimmed = scope.trim();
        if trimmed.is_empty() || trimmed.len() > 200 || trimmed.chars().any(char::is_control) {
            return Err(
                "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                    .to_string(),
            );
        }
    }
    if args
        .limit
        .is_some_and(|limit| !(1..=MAX_LIST_LIMIT).contains(&limit))
    {
        return Err(format!("limit must be between 1 and {MAX_LIST_LIMIT}"));
    }
    if args
        .snooze_minutes
        .is_some_and(|minutes| !(1..=MAX_DURATION_MINUTES).contains(&minutes))
    {
        return Err(format!(
            "snooze_minutes must be between 1 and {MAX_DURATION_MINUTES}"
        ));
    }
    if args
        .priority
        .as_deref()
        .is_some_and(|p| !["low", "normal", "high", "critical"].contains(&p))
    {
        return Err("Unknown priority; use low|normal|high|critical".into());
    }
    if args
        .filter_status
        .as_deref()
        .is_some_and(|p| !["active", "fulfilled", "cancelled", "snoozed", "all"].contains(&p))
    {
        return Err("Unknown filter_status; use active|fulfilled|cancelled|snoozed|all".into());
    }
    if let Some(deadline) = &args.deadline {
        timestamp(deadline, "deadline")?;
    }
    if let Some(time) = args
        .context
        .as_ref()
        .and_then(|c| c.current_time.as_deref())
    {
        timestamp(time, "context.current_time")?;
    }
    if let Some(trigger) = &args.trigger {
        if trigger.at.is_some() && trigger.in_minutes.is_some() {
            return Err("Specify only one of trigger.at and trigger.in_minutes".into());
        }
        if let Some(at) = &trigger.at {
            timestamp(at, "trigger.at")?;
        }
        if trigger
            .in_minutes
            .is_some_and(|minutes| !(0..=MAX_DURATION_MINUTES).contains(&minutes))
        {
            return Err(format!(
                "trigger.in_minutes must be between 0 and {MAX_DURATION_MINUTES}"
            ));
        }
        for text in [
            &trigger.codebase,
            &trigger.file_pattern,
            &trigger.topic,
            &trigger.condition,
        ]
        .into_iter()
        .flatten()
        {
            if text.trim().is_empty() {
                return Err("Trigger constraints must not be empty".into());
            }
        }
        let mut normalized = trigger.clone();
        let mut nodes = 0;
        normalized.normalize(Utc::now(), 1, &mut nodes)?;
    }
    Ok(())
}

// ============================================================================
// ACTION IMPLEMENTATIONS
// ============================================================================

fn attach_write_receipt(storage: &Arc<Storage>, body: &mut Value, id: &str) {
    let Ok(Some(receipt)) = storage.get_receipt(id) else {
        return;
    };
    body["receiptId"] = Value::String(receipt.receipt_id.clone());
    body["receipt"] = serde_json::to_value(receipt).unwrap_or(Value::Null);
}

/// Execute "set" action - create a new intention
fn execute_set(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let description = args
        .description
        .as_ref()
        .ok_or("Missing 'description' for set action")?;

    if description.trim().is_empty() {
        return Err("Description cannot be empty".to_string());
    }

    if description.len() > 100_000 {
        return Err("Description too large (max 100KB)".to_string());
    }

    let concealed = crate::tools::bot_fleet::scan_concealed_unicode(description);
    if let Some(first) = concealed.first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in intention description at char offset {}",
            first.kind, first.codepoint, first.char_offset
        ));
    }

    let now = Utc::now();
    let id = Uuid::new_v4().to_string();

    // The description is stored as written. It is never parsed for a time, a
    // condition or a priority, and no tag is inferred for it: the trigger,
    // deadline and priority are what the caller passed, and nothing else.
    // An intention with no trigger keeps the non-triggering `{}` shape.
    let mut normalized_trigger = args.trigger.clone();
    let (trigger_type, trigger_data, trigger_at, next_occurrence) =
        if let Some(trigger) = &mut normalized_trigger {
            let mut nodes = 0;
            trigger.normalize(now, 1, &mut nodes)?;
            let trigger_type = trigger
                .trigger_type
                .clone()
                .ok_or_else(|| "normalization did not assign trigger type".to_string())?;
            let trigger_at = if trigger_type == "time" {
                if let Some(at) = &trigger.at {
                    Some(parse_rfc3339(at, "trigger.at")?)
                } else {
                    trigger
                        .in_minutes
                        .map(|minutes| now + Duration::minutes(minutes))
                }
            } else {
                None
            };
            let next_occurrence = trigger
                .next_occurrence
                .as_deref()
                .map(|value| parse_rfc3339(value, "trigger.next_occurrence"))
                .transpose()?;
            let data = serde_json::to_string(trigger)
                .map_err(|error| format!("Failed to encode trigger: {error}"))?;
            (trigger_type, data, trigger_at, next_occurrence)
        } else {
            ("manual".to_string(), "{}".to_string(), None, None)
        };

    // Priority is the declared one, or normal.
    let priority = match args.priority.as_deref() {
        Some("low") => 1,
        Some("high") => 3,
        Some("critical") => 4,
        _ => 2,
    };

    // Parse deadline
    let deadline = args
        .deadline
        .as_deref()
        .map(|value| parse_rfc3339(value, "deadline"))
        .transpose()?;

    // Store the declared namespace verbatim (trimmed); blank -> NULL, which
    // `effective_scope` resolves to `user` exactly like the scoped node reads.
    let scope = args
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|scope| !scope.is_empty())
        .map(str::to_string);

    let record = IntentionRecord {
        id: id.clone(),
        content: description.clone(),
        trigger_type,
        trigger_data,
        priority,
        status: "active".to_string(),
        created_at: now,
        deadline,
        fulfilled_at: None,
        reminder_count: 0,
        last_reminded_at: None,
        notes: None,
        tags: Vec::new(),
        related_memories: vec![],
        snoozed_until: None,
        source_type: "mcp".to_string(),
        source_data: None,
        scope,
    };

    storage.save_intention(&record).map_err(|e| e.to_string())?;

    let mut response = serde_json::json!({
        "success": true,
        "action": "set",
        "intentionId": id,
        "message": format!("Intention created: {}", description),
        "priority": priority,
        "triggerAt": trigger_at.map(|dt| dt.to_rfc3339()),
        "triggerType": record.trigger_type,
        "trigger": serde_json::from_str::<Value>(&record.trigger_data).unwrap_or(Value::Null),
        "nextOccurrence": next_occurrence.map(|dt| dt.to_rfc3339()),
        "deadline": deadline.map(|dt| dt.to_rfc3339()),
        "scope": record.effective_scope(),
    });
    if let Some(matching) = trigger_matching(&record)
        && let Some(obj) = response.as_object_mut()
    {
        obj.insert("triggerMatching".to_string(), matching);
    }
    if record.trigger_type == "manual"
        && deadline.is_none()
        && let Some(obj) = response.as_object_mut()
    {
        // Said plainly, because a description such as "in 30 minutes" used to
        // become a time trigger and no longer does.
        obj.insert("note".to_string(), Value::String(NO_TRIGGER_NOTE.into()));
    }
    attach_write_receipt(storage, &mut response, &id);
    Ok(response)
}

/// Returned by `set` when neither a trigger nor a deadline was passed.
const NO_TRIGGER_NOTE: &str = "No trigger and no deadline were passed, so this intention never fires on its own; it stays in the list until it is completed or cancelled. The description is not parsed for a time or a condition: pass trigger (for example {\"type\":\"time\",\"in_minutes\":30}) or deadline.";

/// Execute "check" action - find triggered intentions
fn execute_check(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    use std::collections::HashSet;

    let now = args
        .context
        .as_ref()
        .and_then(|context| context.current_time.as_deref())
        .map(|value| parse_rfc3339(value, "context.current_time"))
        .transpose()?
        .unwrap_or_else(Utc::now);

    let mut prospective_ctx = ProspectiveContext::new();
    prospective_ctx.timestamp = now;
    if let Some(ctx) = &args.context {
        for (value, field) in [(&ctx.codebase, "codebase"), (&ctx.file, "file")] {
            if let Some(value) = value
                && value.len() > MAX_TRIGGER_TEXT_BYTES
            {
                return Err(format!(
                    "'context.{field}' is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
        }
        if ctx.topics.as_ref().map_or(0, Vec::len) > MAX_CONTEXT_ITEMS {
            return Err(format!(
                "'context.topics' is limited to {MAX_CONTEXT_ITEMS} items"
            ));
        }
        if let Some(topics) = &ctx.topics {
            for topic in topics {
                if topic.len() > MAX_TRIGGER_TEXT_BYTES {
                    return Err(format!(
                        "Each context topic is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                    ));
                }
            }
        }
        if ctx.events.len() > MAX_CONTEXT_ITEMS {
            return Err(format!(
                "'context.events' is limited to {MAX_CONTEXT_ITEMS} items"
            ));
        }
        for event in &ctx.events {
            if event.len() > MAX_TRIGGER_TEXT_BYTES {
                return Err(format!(
                    "Each context event is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
        }
        if let Some(codebase) = &ctx.codebase {
            prospective_ctx.project_name = Some(codebase.clone());
        }
        if let Some(file) = &ctx.file {
            prospective_ctx.active_files = vec![file.clone()];
        }
        if let Some(topics) = &ctx.topics {
            prospective_ctx.active_topics.clone_from(topics);
        }
        prospective_ctx.recent_events.clone_from(&ctx.events);
        if let Some(event) = &ctx.event {
            if event.len() > MAX_TRIGGER_TEXT_BYTES {
                return Err("context.event is too long".into());
            }
            prospective_ctx.recent_events.push(event.trim().to_string());
        }
    }

    // Always inspect snoozed records so an expired snooze can wake on this
    // check. `include_snoozed` controls only whether records whose snooze is
    // still in force are returned as pending.
    let scope = requested_scope(args);
    // Active first, then snoozed, each in `intention_order`: the order rows
    // are evaluated, claimed and returned in.
    let mut intentions = storage.get_active_intentions().map_err(|e| e.to_string())?;
    intentions.retain(|intention| in_requested_scope(intention, scope));
    intentions.sort_by(intention_order);
    let mut snoozed = storage
        .get_intentions_by_status("snoozed")
        .map_err(|e| e.to_string())?;
    snoozed.sort_by(intention_order);
    let seen: HashSet<String> = intentions.iter().map(|i| i.id.clone()).collect();
    for intention in snoozed
        .into_iter()
        .filter(|intention| in_requested_scope(intention, scope))
    {
        let expired = intention.snoozed_until.is_none_or(|until| now >= until);
        if (expired || args.include_snoozed.unwrap_or(false)) && !seen.contains(&intention.id) {
            intentions.push(intention);
        }
    }

    let mut triggered = Vec::new();
    let mut pending = Vec::new();
    let mut changes = Vec::new();

    for mut intention in intentions {
        let original = intention.clone();
        let mut changed = false;
        let snooze_in_force = intention.snoozed_until.is_some_and(|until| now < until)
            && intention.status == "snoozed";
        if intention.status == "snoozed" && !snooze_in_force {
            intention.status = "active".to_string();
            intention.snoozed_until = None;
            changed = true;
        }

        let (mut trigger, prospective_trigger, invalid_trigger) =
            if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
                (None, None, None)
            } else {
                match serde_json::from_str::<TriggerSpec>(&intention.trigger_data) {
                    Ok(mut spec) => {
                        let mut nodes = 0;
                        match spec
                            .normalize(intention.created_at, 1, &mut nodes)
                            .and_then(|()| spec.to_prospective(intention.created_at))
                        {
                            Ok(prospective) => (Some(spec), Some(prospective), None),
                            Err(error) => (Some(spec), None, Some(error)),
                        }
                    }
                    Err(error) => (
                        None,
                        None,
                        Some(format!("Stored trigger JSON is invalid: {error}")),
                    ),
                }
            };
        let trigger_matched = !snooze_in_force
            && prospective_trigger.as_ref().is_some_and(|value| {
                value.is_triggered_at(&prospective_ctx, &prospective_ctx.recent_events, now)
            });

        // Snooze suppresses both trigger and overdue delivery until it expires.
        let is_overdue =
            !snooze_in_force && intention.deadline.is_some_and(|deadline| deadline < now);
        // Determine whether a recurring branch actually fired by advancing a
        // clone. Tree membership alone is insufficient: an `any_of` may match
        // its event branch while a sibling recurrence is still in the future.
        let mut advanced_trigger = prospective_trigger;
        let scheduled_recurrence = trigger_matched
            && advanced_trigger.as_mut().is_some_and(|value| {
                value.re_arm_triggered(&prospective_ctx, &prospective_ctx.recent_events, now)
            });
        let within_one_shot_limits = intention.reminder_count < MAX_ONE_SHOT_REMINDERS
            && intention.last_reminded_at.is_none_or(|last| {
                now - last >= Duration::minutes(MIN_ONE_SHOT_REMINDER_INTERVAL_MINUTES)
            });
        let should_deliver =
            (trigger_matched || is_overdue) && (scheduled_recurrence || within_one_shot_limits);

        if should_deliver {
            intention.reminder_count = intention.reminder_count.saturating_add(1);
            intention.last_reminded_at = Some(now);
            changed = true;

            if scheduled_recurrence && let Some(value) = &advanced_trigger {
                let advanced = TriggerSpec::from_prospective(value);
                intention.trigger_type = advanced
                    .trigger_type
                    .clone()
                    .unwrap_or_else(|| intention.trigger_type.clone());
                intention.trigger_data = serde_json::to_string(&advanced)
                    .map_err(|error| format!("Failed to persist recurrence: {error}"))?;
                trigger = Some(advanced);
            }
        }

        let next_occurrence = trigger
            .as_ref()
            .and_then(|value| value.next_occurrence.clone());

        let mut item = serde_json::json!({
            "id": intention.id,
            "description": intention.content,
            "status": intention.status,
            "priority": match intention.priority {
                1 => "low",
                3 => "high",
                4 => "critical",
                _ => "normal",
            },
            "createdAt": intention.created_at.to_rfc3339(),
            "deadline": intention.deadline.map(|d| d.to_rfc3339()),
            "snoozedUntil": intention.snoozed_until.map(|d| d.to_rfc3339()),
            "isOverdue": is_overdue,
            "triggerType": intention.trigger_type,
            "trigger": serde_json::from_str::<Value>(&intention.trigger_data).unwrap_or(Value::Null),
            "reminderCount": intention.reminder_count,
            "nextOccurrence": next_occurrence,
            "invalid_trigger": invalid_trigger,
        });
        // The exact handles this trigger fires on, so a pending intention
        // shows what the next check has to declare.
        if let Some(matching) = trigger_matching(&intention)
            && let Some(obj) = item.as_object_mut()
        {
            obj.insert("triggerMatching".to_string(), matching);
        }

        if should_deliver {
            triggered.push(item);
        } else {
            pending.push(item);
        }

        if changed {
            changes.push((original, intention));
        }
    }

    // Claim every due occurrence and wake every expired snooze in one
    // compare-and-swap transaction. A concurrent check that read the same old
    // state loses the CAS and returns an error instead of duplicating delivery;
    // a conflict also rolls back the whole batch so no prefix is consumed.
    if !changes.is_empty() {
        storage.commit_intention_check(&changes)?;
    }

    let mut response = serde_json::json!({
        "action": "check",
        "triggered": triggered,
        "pending": pending,
        "checkedAt": now.to_rfc3339(),
    });
    if let Some((_, updated)) = changes.first() {
        attach_write_receipt(storage, &mut response, &updated.id);
    }
    Ok(response)
}

/// Execute "update" action - complete, snooze, or cancel an intention
fn execute_update(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let intention_id = args.id.as_ref().ok_or("Missing 'id' for update action")?;

    let status = args
        .status
        .as_ref()
        .ok_or("Missing 'status' for update action")?;

    if let Some(req_scope) = requested_scope(args) {
        let Some(current) = storage
            .get_intention(intention_id)
            .map_err(|e| e.to_string())?
        else {
            return Err(format!("Intention not found: {intention_id}"));
        };
        if current.effective_scope() != req_scope {
            return Err(format!(
                "Intention not found in scope '{req_scope}': {intention_id}"
            ));
        }
    }

    match status.as_str() {
        "complete" => {
            let updated = storage
                .update_intention_status(intention_id, "fulfilled")
                .map_err(|e| e.to_string())?;

            if updated {
                let mut response = serde_json::json!({
                    "success": true,
                    "action": "update",
                    "status": "complete",
                    "message": "Intention marked as complete",
                    "intentionId": intention_id,
                });
                attach_write_receipt(storage, &mut response, intention_id);
                Ok(response)
            } else {
                Err(format!("Intention not found: {intention_id}"))
            }
        }
        "snooze" => {
            let minutes = args.snooze_minutes.unwrap_or(30);
            if !(1..=MAX_DURATION_MINUTES).contains(&minutes) {
                return Err(format!(
                    "'snooze_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                ));
            }
            let snooze_until = Utc::now() + Duration::minutes(minutes);

            // Only a live intention can be snoozed; a finished one stays finished.
            if let Some(current) = storage
                .get_intention(intention_id)
                .map_err(|e| e.to_string())?
                && matches!(current.status.as_str(), "fulfilled" | "cancelled")
            {
                return Err(format!(
                    "Intention {} is already {} and cannot be snoozed",
                    intention_id, current.status
                ));
            }

            let updated = storage
                .snooze_intention(intention_id, snooze_until)
                .map_err(|e| e.to_string())?;

            if updated {
                let mut response = serde_json::json!({
                    "success": true,
                    "action": "update",
                    "status": "snooze",
                    "message": format!("Intention snoozed for {} minutes", minutes),
                    "intentionId": intention_id,
                    "snoozedUntil": snooze_until.to_rfc3339(),
                });
                attach_write_receipt(storage, &mut response, intention_id);
                Ok(response)
            } else {
                Err(format!("Intention not found: {intention_id}"))
            }
        }
        "cancel" => {
            let updated = storage
                .update_intention_status(intention_id, "cancelled")
                .map_err(|e| e.to_string())?;

            if updated {
                let mut response = serde_json::json!({
                    "success": true,
                    "action": "update",
                    "status": "cancel",
                    "message": "Intention cancelled",
                    "intentionId": intention_id,
                });
                attach_write_receipt(storage, &mut response, intention_id);
                Ok(response)
            } else {
                Err(format!("Intention not found: {intention_id}"))
            }
        }
        _ => Err(format!(
            "Unknown status: '{status}'. Valid statuses are: complete, snooze, cancel"
        )),
    }
}

/// Execute "list" action - list intentions with optional filtering
fn execute_list(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let filter_status = args.filter_status.as_deref().unwrap_or("active");

    // Every group is put in one total order here, whatever order the store
    // returned it in, so the same store lists the same way every time.
    let group = |status: &str| -> Result<Vec<IntentionRecord>, String> {
        let mut rows = if status == "active" {
            storage.get_active_intentions()
        } else {
            storage.get_intentions_by_status(status)
        }
        .map_err(|e| e.to_string())?;
        rows.sort_by(intention_order);
        Ok(rows)
    };
    let intentions = if filter_status == "all" {
        let mut all = group("active")?;
        for status in ["fulfilled", "cancelled", "snoozed"] {
            all.extend(group(status)?);
        }
        all
    } else {
        group(filter_status)?
    };

    let scope = requested_scope(args);
    let requested_limit = args.limit.unwrap_or(20);
    let Ok(limit) = usize::try_from(requested_limit) else {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    };
    if !(1..=MAX_LIST_LIMIT).contains(&requested_limit) {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    }
    let now = Utc::now();

    let items: Vec<Value> = intentions
        .into_iter()
        .filter(|intention| in_requested_scope(intention, scope))
        .take(limit)
        .map(|i| {
            let is_overdue = i.deadline.is_some_and(|d| d < now);
            let mut item = serde_json::json!({
                "id": i.id,
                "description": i.content,
                "status": i.status,
                "triggerType": i.trigger_type,
                "trigger": serde_json::from_str::<Value>(&i.trigger_data).unwrap_or(Value::Null),
                "priority": match i.priority {
                    1 => "low",
                    3 => "high",
                    4 => "critical",
                    _ => "normal",
                },
                "createdAt": i.created_at.to_rfc3339(),
                "deadline": i.deadline.map(|d| d.to_rfc3339()),
                "isOverdue": is_overdue,
                "snoozedUntil": i.snoozed_until.map(|d| d.to_rfc3339()),
            });
            // A stored trigger is never dropped from the list. One that
            // cannot be evaluated says why; one keyed on text says exactly
            // what a check has to declare for it to fire.
            if let Err(reason) = stored_prospective_trigger(&i)
                && let Some(obj) = item.as_object_mut()
            {
                obj.insert("invalid_trigger".to_string(), Value::String(reason));
            }
            if let Some(matching) = trigger_matching(&i)
                && let Some(obj) = item.as_object_mut()
            {
                obj.insert("triggerMatching".to_string(), matching);
            }
            item
        })
        .collect();

    Ok(serde_json::json!({
        "action": "list",
        "intentions": items,
        "total": items.len(),
        "status": filter_status,
        "order": if filter_status == "all" {
            "status group (active, fulfilled, cancelled, snoozed), then priority desc, createdAt asc, id asc"
        } else {
            "priority desc, createdAt asc, id asc"
        },
    }))
}

/// The one order intentions are listed and checked in: priority high to low,
/// then creation time old to new, then id as the tiebreak.
fn intention_order(a: &IntentionRecord, b: &IntentionRecord) -> std::cmp::Ordering {
    b.priority
        .cmp(&a.priority)
        .then(a.created_at.cmp(&b.created_at))
        .then(a.id.cmp(&b.id))
}

// ============================================================================
// PROSPECTIVE RESURFACING (shared by recall and session_start)
// ============================================================================
//
// The `check` action is a polled surface: an agent that never calls it never
// sees a fired intention. These helpers let retrieval paths (search_unified,
// session_context) evaluate the SAME stored trigger semantics — the verdict
// always comes from `IntentionTrigger::is_triggered_at`, never from a
// reimplementation — and attach high-confidence matches to a response as a
// distinct `prospective` section. Surfacing is a delivery: it claims the
// occurrence through the same compare-and-swap and one-shot limits the check
// action uses, so a reminder resurfaced in recall cannot spam on every query.

/// Parse an intention's stored trigger into the canonical prospective form.
/// `Ok(None)` for manual intentions (no trigger semantics — never resurface
/// those: they would match every query and bury the real cues).
pub(crate) fn stored_prospective_trigger(
    intention: &IntentionRecord,
) -> Result<Option<ProspectiveTrigger>, String> {
    if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
        return Ok(None);
    }
    let mut spec: TriggerSpec = serde_json::from_str(&intention.trigger_data)
        .map_err(|error| format!("Stored trigger JSON is invalid: {error}"))?;
    let mut nodes = 0;
    spec.normalize(intention.created_at, 1, &mut nodes)?;
    spec.to_prospective(intention.created_at)
        .map(Some)
        .map_err(|error| format!("Stored trigger is not evaluable: {error}"))
}

// ============================================================================
// TESTS
// ============================================================================

// Exact, deterministic triggers on a Strata log (the default build's store).
