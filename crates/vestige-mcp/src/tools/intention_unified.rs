//! Unified Intention Tool (`set`, `check`, `update`, `list`).

use std::collections::HashSet;
use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::cognitive::CognitiveEngine;
use vestige_core::neuroscience::{
    ContextPattern, IntentionTrigger as ProspectiveTrigger, ProspectiveContext, RecurrencePattern,
    TriggerPattern,
};
use vestige_core::{IntentionRecord, Storage};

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
const EVENT_FIELDS: &str = "context.event or context.events[]";
const EXACT_MATCH_NOTE: &str = "Fires only when a field in firesOn equals its value exactly (case-sensitive) in an intention check context. Since 4.2.0 a trigger no longer fires on a substring or on a different case, so one written for that will not fire until the check passes the value exactly as shown.";
const INFERRED_TRIGGER_NOTE: &str = "This trigger was inferred from the description by the text parser removed in 4.2.0. It is kept as stored. Replace it with an explicit trigger if the stored one is not what you meant.";
const NO_TRIGGER_NOTE: &str = "No trigger and no deadline were passed, so this intention never fires on its own; it stays in the list until it is completed or cancelled. The description is not parsed for a time or a condition: pass trigger (for example {\"type\":\"time\",\"in_minutes\":30}) or deadline.";

pub fn schema() -> Value {
    let s_bounded = |desc: &str| json!({ "type": "string", "maxLength": MAX_TRIGGER_TEXT_BYTES, "description": desc });
    let s_list = |desc: &str| {
        json!({
            "type": "array",
            "maxItems": MAX_CONTEXT_ITEMS,
            "items": { "type": "string", "maxLength": MAX_TRIGGER_TEXT_BYTES },
            "description": desc
        })
    };
    let trigger_ref_list = || {
        json!({
            "type": "array",
            "maxItems": MAX_TRIGGER_BRANCHES,
            "items": { "$ref": "#/$defs/trigger" }
        })
    };
    json!({
        "type": "object",
        "description": "Unified intention management tool. Supports setting, checking, updating (complete/snooze/cancel), and listing intentions.",
        "$defs": {
            "trigger": {
                "type": "object",
                "description": "A simple, recurring, activity, or bounded compound trigger. Text fields are exact handles: each fires only on exact, case-sensitive equality with a value declared in the check context. No substring or pattern matching.",
                "properties": {
                    "type": { "type": "string", "enum": ["time", "context", "event", "activity", "recurring", "compound"] },
                    "at": { "type": "string", "format": "date-time", "description": "Absolute RFC3339 trigger or recurrence anchor (UTC-normalized on storage)" },
                    "in_minutes": { "type": "integer", "minimum": 0, "maximum": MAX_DURATION_MINUTES, "description": "Minutes from creation; zero fires immediately" },
                    "codebase": s_bounded("Exact codebase name. Fires when context.codebase equals it."),
                    "file_pattern": s_bounded("Exact file path (the field keeps its old name; it is not a glob or a substring). Fires when context.file equals it."),
                    "topic": s_bounded("Exact topic or tag. Fires when an entry of context.topics equals it."),
                    "condition": s_bounded("Event key, e.g. 'build_finished'. Fires when context.event or an entry of context.events equals it exactly (case-sensitive)."),
                    "activity": s_bounded("Activity key, e.g. 'deploy'. Fires when context.event or an entry of context.events equals it exactly; with a condition set, the condition is the key instead."),
                    "recurrence": {
                        "description": "Named cadence or a bounded absolute interval. Fortnightly is exactly 20,160 minutes.",
                        "oneOf": [
                            { "type": "string", "description": "hourly, daily, weekly, fortnightly, or 'every N minutes/hours/days/weeks/fortnights'" },
                            {
                                "type": "object",
                                "properties": {
                                    "every": { "type": "integer", "minimum": 1 },
                                    "unit": { "type": "string", "enum": ["minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "fortnight", "fortnights"] },
                                    "every_minutes": { "type": "integer", "minimum": 1, "maximum": MAX_DURATION_MINUTES },
                                    "interval_minutes": { "type": "integer", "minimum": 1, "maximum": MAX_DURATION_MINUTES }
                                }
                            }
                        ]
                    },
                    "base": { "$ref": "#/$defs/trigger" },
                    "all_of": trigger_ref_list(),
                    "any_of": trigger_ref_list()
                }
            }
        },
        "properties": {
            "action": { "type": "string", "enum": ["set", "check", "update", "list"], "description": "'set' creates, 'check' finds triggered, 'update' changes status, 'list' shows." },
            "description": { "type": "string", "description": "[set] What to remember to do. Stored as written; never parsed for a time, a condition or a priority. Pass trigger, deadline and priority explicitly." },
            "trigger": { "$ref": "#/$defs/trigger", "description": "[set] When to trigger this intention" },
            "priority": { "type": "string", "enum": ["low", "normal", "high", "critical"], "default": "normal", "description": "[set] Priority level" },
            "deadline": { "type": "string", "description": "[set] Optional deadline (ISO timestamp)" },
            "id": { "type": "string", "description": "[update] ID of the intention to update" },
            "status": { "type": "string", "enum": ["complete", "snooze", "cancel"], "description": "[update] 'complete', 'snooze' (delay) or 'cancel'." },
            "snooze_minutes": { "type": "integer", "minimum": 1, "maximum": MAX_DURATION_MINUTES, "default": 30, "description": "[update] Minutes to snooze for (when status is 'snooze')" },
            "context": {
                "type": "object",
                "description": "[check] Declared handles for this check. A trigger fires only when one of them equals its stored value exactly (case-sensitive).",
                "properties": {
                    "event": { "type": "string", "description": "Observed event or activity key; fires an event or activity trigger whose key equals it exactly" },
                    "current_time": { "type": "string", "format": "date-time", "description": "Current RFC3339 timestamp (defaults to now)" },
                    "codebase": s_bounded("Current codebase name; fires a codebase trigger whose name equals it"),
                    "file": s_bounded("Current file path; fires a file trigger whose path equals it"),
                    "topics": s_list("Current topics or tags; each fires a topic trigger whose value equals it"),
                    "events": s_list("Recent event or activity keys; each fires an event or activity trigger whose key equals it. Descriptions in prose never match.")
                }
            },
            "include_snoozed": { "type": "boolean", "default": false, "description": "[check] Include snoozed intentions" },
            "filter_status": { "type": "string", "enum": ["active", "fulfilled", "cancelled", "snoozed", "all"], "default": "active", "description": "[list] Filter by status" },
            "limit": { "type": "integer", "minimum": 1, "maximum": MAX_LIST_LIMIT, "default": 20, "description": "[list] Maximum number to return" },
            "scope": { "type": "string", "maxLength": 200, "description": "[set] Project namespace for the intention (default 'user'). [list/check] Restrict to one namespace; omit for all namespaces. Prospective resurfacing in recall never crosses scopes." }
        },
        "required": ["action"]
    })
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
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
    description: Option<String>,
    trigger: Option<TriggerSpec>,
    priority: Option<String>,
    deadline: Option<String>,
    id: Option<String>,
    status: Option<String>,
    #[serde(alias = "snoozeMinutes")]
    snooze_minutes: Option<i64>,
    context: Option<ContextSpec>,
    #[serde(alias = "includeSnoozed")]
    include_snoozed: Option<bool>,
    #[serde(alias = "filterStatus")]
    filter_status: Option<String>,
    limit: Option<i32>,
    #[serde(alias = "scope")]
    scope: Option<String>,
}

fn parse_rfc3339(value: &str, field: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(value)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|_| format!("'{field}' must be a valid RFC3339 timestamp"))
}

fn timestamp(value: &str, field: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(value)
        .map(|t| t.with_timezone(&Utc))
        .map_err(|_| format!("{field} must be an RFC3339 timestamp with timezone"))
}

fn unit_multiplier(unit: &str) -> Result<i64, String> {
    match unit {
        "minute" | "minutes" => Ok(1),
        "hour" | "hours" => Ok(60),
        "day" | "days" => Ok(1_440),
        "week" | "weeks" => Ok(10_080),
        "fortnight" | "fortnights" => Ok(20_160),
        _ => Err(
            "Unsupported recurrence unit; use minutes, hours, days, weeks, or fortnights".into(),
        ),
    }
}

fn checked_minutes(amount: i64, multiplier: i64) -> Result<i64, String> {
    let minutes = amount
        .checked_mul(multiplier)
        .ok_or("Recurrence interval is too large")?;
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
            return checked_minutes(amount, unit_multiplier(unit)?);
        }
        return Err(
            "Unsupported recurrence; use hourly, daily, weekly, fortnightly, or 'every N <unit>'"
                .into(),
        );
    }
    let object = value
        .as_object()
        .ok_or("'recurrence' must be a string or object")?;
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
    let amount = object
        .get("every")
        .and_then(Value::as_i64)
        .ok_or("Recurrence object requires 'every' with 'unit', or 'every_minutes'")?;
    let unit = object
        .get("unit")
        .and_then(Value::as_str)
        .ok_or("Recurrence object with 'every' requires string 'unit'")?
        .to_ascii_lowercase();
    checked_minutes(amount, unit_multiplier(&unit)?)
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
                if self
                    .in_minutes
                    .is_some_and(|m| !(0..=MAX_DURATION_MINUTES).contains(&m))
                {
                    return Err(format!(
                        "'in_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                    ));
                }
            }
            "context" => {
                if self.codebase.is_none() && self.file_pattern.is_none() && self.topic.is_none() {
                    return Err(
                        "Context trigger requires at least one of 'codebase', 'file_pattern', or 'topic'".into(),
                    );
                }
            }
            "event" if self.condition.is_none() => {
                return Err("Event trigger requires 'condition'".into());
            }
            "activity" if self.activity.is_none() => {
                return Err("Activity trigger requires 'activity'".into());
            }
            "event" | "activity" => {}
            "recurring" => {
                let minutes = recurrence_minutes(
                    self.recurrence
                        .as_ref()
                        .ok_or("Recurring trigger requires 'recurrence'")?,
                )?;
                self.recurrence = Some(json!({ "every_minutes": minutes }));
                let next = if let Some(v) = &self.next_occurrence {
                    parse_rfc3339(v, "trigger.next_occurrence")?
                } else if let Some(v) = &self.at {
                    parse_rfc3339(v, "trigger.at")?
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
                    self.base = Some(Box::new(Self::time_at(next)));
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
                if let Some(v) = &self.codebase {
                    all.push(ContextPattern::InCodebase(v.clone()));
                }
                if let Some(v) = &self.file_pattern {
                    all.push(ContextPattern::FilePattern(v.clone()));
                }
                if let Some(v) = &self.topic {
                    all.push(ContextPattern::TopicActive(v.clone()));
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
                    .map(|t| t.to_prospective(created_at))
                    .collect::<Result<_, _>>()?,
                any_of: self
                    .any_of
                    .iter()
                    .map(|t| t.to_prospective(created_at))
                    .collect::<Result<_, _>>()?,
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
                ..Self::default()
            },
            ProspectiveTrigger::EventBased { condition, .. } => Self {
                trigger_type: Some("event".into()),
                condition: Some(condition.clone()),
                ..Self::default()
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
                condition: match completion_pattern {
                    TriggerPattern::Exact(key) if key != activity => Some(key.clone()),
                    _ => None,
                },
                ..Self::default()
            },
            ProspectiveTrigger::Recurring {
                base,
                recurrence,
                next_occurrence,
            } => {
                let minutes = match recurrence {
                    RecurrencePattern::EveryMinutes(v) => *v,
                    RecurrencePattern::EveryHours(v) => v.saturating_mul(60),
                    RecurrencePattern::Daily { .. } => 1_440,
                    RecurrencePattern::Weekly { .. } => 10_080,
                    RecurrencePattern::Monthly { .. } => 43_200,
                    RecurrencePattern::Custom { interval } => interval.num_minutes(),
                };
                Self {
                    trigger_type: Some("recurring".into()),
                    recurrence: Some(json!({ "every_minutes": minutes.max(1) })),
                    base: Some(Box::new(Self::from_prospective(base))),
                    next_occurrence: next_occurrence.map(|v| v.to_rfc3339()),
                    ..Self::default()
                }
            }
            ProspectiveTrigger::Compound { all_of, any_of } => Self {
                trigger_type: Some("compound".into()),
                all_of: all_of.iter().map(Self::from_prospective).collect(),
                any_of: any_of.iter().map(Self::from_prospective).collect(),
                ..Self::default()
            },
        }
    }

    fn from_context_pattern(pattern: &ContextPattern) -> Self {
        match pattern {
            ContextPattern::InCodebase(v) => Self {
                trigger_type: Some("context".into()),
                codebase: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::FilePattern(v) => Self {
                trigger_type: Some("context".into()),
                file_pattern: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::TopicActive(v) => Self {
                trigger_type: Some("context".into()),
                topic: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::UserMode(v) => Self {
                trigger_type: Some("event".into()),
                condition: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::Composite { all, any } => Self {
                trigger_type: Some("compound".into()),
                all_of: all.iter().map(Self::from_context_pattern).collect(),
                any_of: any.iter().map(Self::from_context_pattern).collect(),
                ..Self::default()
            },
        }
    }

    fn time_at(at: DateTime<Utc>) -> Self {
        Self {
            trigger_type: Some("time".into()),
            at: Some(at.to_rfc3339()),
            ..Self::default()
        }
    }

    fn exact_handles(&self, rows: &mut Vec<Value>) {
        let mut row =
            |field: &str, value: &str| rows.push(json!({ "field": field, "equals": value.trim() }));
        match self
            .trigger_type
            .as_deref()
            .unwrap_or_else(|| self.inferred_type())
        {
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

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    _cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let v = args.ok_or("Missing arguments")?;
    let encoded_size = serde_json::to_vec(&v)
        .map_err(|e| format!("Invalid arguments: {e}"))?
        .len();
    if encoded_size > MAX_ARGUMENT_BYTES {
        return Err(format!(
            "Arguments exceed the {MAX_ARGUMENT_BYTES}-byte limit"
        ));
    }
    let args: UnifiedIntentionArgs =
        serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?;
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

fn requested_scope(args: &UnifiedIntentionArgs) -> Option<&str> {
    args.scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn in_requested_scope(intention: &IntentionRecord, scope: Option<&str>) -> bool {
    scope.is_none_or(|s| intention.effective_scope() == s)
}

fn priority_label(p: i32) -> &'static str {
    match p {
        1 => "low",
        3 => "high",
        4 => "critical",
        _ => "normal",
    }
}

fn validate_inputs(args: &UnifiedIntentionArgs) -> Result<(), String> {
    if let Some(scope) = args.scope.as_deref() {
        let trimmed = scope.trim();
        if trimmed.is_empty() || trimmed.len() > 200 || trimmed.chars().any(char::is_control) {
            return Err(
                "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                    .into(),
            );
        }
    }
    if args
        .limit
        .is_some_and(|l| !(1..=MAX_LIST_LIMIT).contains(&l))
    {
        return Err(format!("limit must be between 1 and {MAX_LIST_LIMIT}"));
    }
    if args
        .snooze_minutes
        .is_some_and(|m| !(1..=MAX_DURATION_MINUTES).contains(&m))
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
            .is_some_and(|m| !(0..=MAX_DURATION_MINUTES).contains(&m))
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

fn attach_write_receipt(storage: &Arc<Storage>, body: &mut Value, id: &str) {
    if let Ok(Some(receipt)) = storage.get_receipt(id)
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert(
            "receiptId".into(),
            Value::String(receipt.receipt_id.clone()),
        );
        obj.insert(
            "receipt".into(),
            serde_json::to_value(receipt).unwrap_or(Value::Null),
        );
    }
}

fn execute_set(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let description = args
        .description
        .as_ref()
        .ok_or("Missing 'description' for set action")?;
    if description.trim().is_empty() {
        return Err("Description cannot be empty".into());
    }
    if description.len() > 100_000 {
        return Err("Description too large (max 100KB)".into());
    }
    if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(description).first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in intention description at char offset {}",
            first.kind, first.codepoint, first.char_offset
        ));
    }

    let now = Utc::now();
    let id = Uuid::new_v4().to_string();
    let mut normalized_trigger = args.trigger.clone();
    let (trigger_type, trigger_data, trigger_at, next_occurrence) =
        if let Some(trigger) = &mut normalized_trigger {
            let mut nodes = 0;
            trigger.normalize(now, 1, &mut nodes)?;
            let trigger_type = trigger
                .trigger_type
                .clone()
                .ok_or("normalization did not assign trigger type")?;
            let trigger_at = if trigger_type == "time" {
                if let Some(at) = &trigger.at {
                    Some(parse_rfc3339(at, "trigger.at")?)
                } else {
                    trigger.in_minutes.map(|m| now + Duration::minutes(m))
                }
            } else {
                None
            };
            let next_occurrence = trigger
                .next_occurrence
                .as_deref()
                .map(|v| parse_rfc3339(v, "trigger.next_occurrence"))
                .transpose()?;
            let data = serde_json::to_string(trigger)
                .map_err(|e| format!("Failed to encode trigger: {e}"))?;
            (trigger_type, data, trigger_at, next_occurrence)
        } else {
            ("manual".to_string(), "{}".to_string(), None, None)
        };

    let priority = match args.priority.as_deref() {
        Some("low") => 1,
        Some("high") => 3,
        Some("critical") => 4,
        _ => 2,
    };
    let deadline = args
        .deadline
        .as_deref()
        .map(|v| parse_rfc3339(v, "deadline"))
        .transpose()?;
    let scope = requested_scope(args).map(str::to_string);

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
        related_memories: Vec::new(),
        snoozed_until: None,
        source_type: "mcp".to_string(),
        source_data: None,
        scope,
    };
    storage.save_intention(&record).map_err(|e| e.to_string())?;

    let mut response = json!({
        "success": true,
        "action": "set",
        "intentionId": id,
        "message": format!("Intention created: {description}"),
        "priority": priority,
        "triggerAt": trigger_at.map(|dt| dt.to_rfc3339()),
        "triggerType": record.trigger_type,
        "trigger": serde_json::from_str::<Value>(&record.trigger_data).unwrap_or(Value::Null),
        "nextOccurrence": next_occurrence.map(|dt| dt.to_rfc3339()),
        "deadline": deadline.map(|dt| dt.to_rfc3339()),
        "scope": record.effective_scope(),
    });
    if let Some(obj) = response.as_object_mut() {
        if let Some(matching) = trigger_matching(&record) {
            obj.insert("triggerMatching".into(), matching);
        }
        if record.trigger_type == "manual" && deadline.is_none() {
            obj.insert("note".into(), Value::String(NO_TRIGGER_NOTE.into()));
        }
    }
    attach_write_receipt(storage, &mut response, &id);
    Ok(response)
}

fn execute_check(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let now = args
        .context
        .as_ref()
        .and_then(|c| c.current_time.as_deref())
        .map(|v| parse_rfc3339(v, "context.current_time"))
        .transpose()?
        .unwrap_or_else(Utc::now);

    let mut prospective_ctx = ProspectiveContext::new();
    prospective_ctx.timestamp = now;
    if let Some(ctx) = &args.context {
        for (value, field) in [(&ctx.codebase, "codebase"), (&ctx.file, "file")] {
            if value
                .as_ref()
                .is_some_and(|v| v.len() > MAX_TRIGGER_TEXT_BYTES)
            {
                return Err(format!(
                    "'context.{field}' is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
        }
        if let Some(topics) = &ctx.topics {
            if topics.len() > MAX_CONTEXT_ITEMS {
                return Err(format!(
                    "'context.topics' is limited to {MAX_CONTEXT_ITEMS} items"
                ));
            }
            if topics.iter().any(|t| t.len() > MAX_TRIGGER_TEXT_BYTES) {
                return Err(format!(
                    "Each context topic is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
            prospective_ctx.active_topics.clone_from(topics);
        }
        if ctx.events.len() > MAX_CONTEXT_ITEMS {
            return Err(format!(
                "'context.events' is limited to {MAX_CONTEXT_ITEMS} items"
            ));
        }
        if ctx.events.iter().any(|e| e.len() > MAX_TRIGGER_TEXT_BYTES) {
            return Err(format!(
                "Each context event is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
            ));
        }
        if let Some(codebase) = &ctx.codebase {
            prospective_ctx.project_name = Some(codebase.clone());
        }
        if let Some(file) = &ctx.file {
            prospective_ctx.active_files = vec![file.clone()];
        }
        prospective_ctx.recent_events.clone_from(&ctx.events);
        if let Some(event) = &ctx.event {
            if event.len() > MAX_TRIGGER_TEXT_BYTES {
                return Err("context.event is too long".into());
            }
            prospective_ctx.recent_events.push(event.trim().to_string());
        }
    }

    let scope = requested_scope(args);
    let mut intentions = storage.get_active_intentions().map_err(|e| e.to_string())?;
    intentions.retain(|i| in_requested_scope(i, scope));
    intentions.sort_by(intention_order);
    let mut snoozed = storage
        .get_intentions_by_status("snoozed")
        .map_err(|e| e.to_string())?;
    snoozed.sort_by(intention_order);
    let seen: HashSet<String> = intentions.iter().map(|i| i.id.clone()).collect();
    for intention in snoozed.into_iter().filter(|i| in_requested_scope(i, scope)) {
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
                            Err(err) => (Some(spec), None, Some(err)),
                        }
                    }
                    Err(err) => (
                        None,
                        None,
                        Some(format!("Stored trigger JSON is invalid: {err}")),
                    ),
                }
            };
        let trigger_matched = !snooze_in_force
            && prospective_trigger.as_ref().is_some_and(|v| {
                v.is_triggered_at(&prospective_ctx, &prospective_ctx.recent_events, now)
            });
        let is_overdue = !snooze_in_force && intention.deadline.is_some_and(|d| d < now);
        let mut advanced_trigger = prospective_trigger;
        let scheduled_recurrence = trigger_matched
            && advanced_trigger.as_mut().is_some_and(|v| {
                v.re_arm_triggered(&prospective_ctx, &prospective_ctx.recent_events, now)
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
                    .map_err(|e| format!("Failed to persist recurrence: {e}"))?;
                trigger = Some(advanced);
            }
        }

        let mut item = json!({
            "id": intention.id,
            "description": intention.content,
            "status": intention.status,
            "priority": priority_label(intention.priority),
            "createdAt": intention.created_at.to_rfc3339(),
            "deadline": intention.deadline.map(|d| d.to_rfc3339()),
            "snoozedUntil": intention.snoozed_until.map(|d| d.to_rfc3339()),
            "isOverdue": is_overdue,
            "triggerType": intention.trigger_type,
            "trigger": serde_json::from_str::<Value>(&intention.trigger_data).unwrap_or(Value::Null),
            "reminderCount": intention.reminder_count,
            "nextOccurrence": trigger.as_ref().and_then(|v| v.next_occurrence.clone()),
            "invalid_trigger": invalid_trigger,
        });
        if let Some(matching) = trigger_matching(&intention)
            && let Some(obj) = item.as_object_mut()
        {
            obj.insert("triggerMatching".into(), matching);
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

    if !changes.is_empty() {
        storage.commit_intention_check(&changes)?;
    }

    let mut response = json!({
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
        "complete" | "cancel" => {
            let (stored, msg) = if status == "complete" {
                ("fulfilled", "Intention marked as complete")
            } else {
                ("cancelled", "Intention cancelled")
            };
            if !storage
                .update_intention_status(intention_id, stored)
                .map_err(|e| e.to_string())?
            {
                return Err(format!("Intention not found: {intention_id}"));
            }
            let mut response = json!({
                "success": true,
                "action": "update",
                "status": status,
                "message": msg,
                "intentionId": intention_id,
            });
            attach_write_receipt(storage, &mut response, intention_id);
            Ok(response)
        }
        "snooze" => {
            let minutes = args.snooze_minutes.unwrap_or(30);
            if !(1..=MAX_DURATION_MINUTES).contains(&minutes) {
                return Err(format!(
                    "'snooze_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                ));
            }
            let snooze_until = Utc::now() + Duration::minutes(minutes);
            if let Some(current) = storage
                .get_intention(intention_id)
                .map_err(|e| e.to_string())?
                && matches!(current.status.as_str(), "fulfilled" | "cancelled")
            {
                return Err(format!(
                    "Intention {intention_id} is already {} and cannot be snoozed",
                    current.status
                ));
            }
            if !storage
                .snooze_intention(intention_id, snooze_until)
                .map_err(|e| e.to_string())?
            {
                return Err(format!("Intention not found: {intention_id}"));
            }
            let mut response = json!({
                "success": true,
                "action": "update",
                "status": "snooze",
                "message": format!("Intention snoozed for {minutes} minutes"),
                "intentionId": intention_id,
                "snoozedUntil": snooze_until.to_rfc3339(),
            });
            attach_write_receipt(storage, &mut response, intention_id);
            Ok(response)
        }
        _ => Err(format!(
            "Unknown status: '{status}'. Valid statuses are: complete, snooze, cancel"
        )),
    }
}

fn execute_list(storage: &Arc<Storage>, args: &UnifiedIntentionArgs) -> Result<Value, String> {
    let filter_status = args.filter_status.as_deref().unwrap_or("active");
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
    if !(1..=MAX_LIST_LIMIT).contains(&requested_limit) {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    }
    let Ok(limit) = usize::try_from(requested_limit) else {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    };
    let now = Utc::now();

    let items: Vec<Value> = intentions
        .into_iter()
        .filter(|i| in_requested_scope(i, scope))
        .take(limit)
        .map(|i| {
            let mut item = json!({
                "id": i.id,
                "description": i.content,
                "status": i.status,
                "triggerType": i.trigger_type,
                "trigger": serde_json::from_str::<Value>(&i.trigger_data).unwrap_or(Value::Null),
                "priority": priority_label(i.priority),
                "createdAt": i.created_at.to_rfc3339(),
                "deadline": i.deadline.map(|d| d.to_rfc3339()),
                "isOverdue": i.deadline.is_some_and(|d| d < now),
                "snoozedUntil": i.snoozed_until.map(|d| d.to_rfc3339()),
            });
            if let Some(obj) = item.as_object_mut() {
                if let Err(reason) = stored_prospective_trigger(&i) {
                    obj.insert("invalid_trigger".into(), Value::String(reason));
                }
                if let Some(matching) = trigger_matching(&i) {
                    obj.insert("triggerMatching".into(), matching);
                }
            }
            item
        })
        .collect();

    Ok(json!({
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

fn intention_order(a: &IntentionRecord, b: &IntentionRecord) -> std::cmp::Ordering {
    b.priority
        .cmp(&a.priority)
        .then(a.created_at.cmp(&b.created_at))
        .then(a.id.cmp(&b.id))
}

pub(crate) fn stored_prospective_trigger(
    intention: &IntentionRecord,
) -> Result<Option<ProspectiveTrigger>, String> {
    if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
        return Ok(None);
    }
    let mut spec: TriggerSpec = serde_json::from_str(&intention.trigger_data)
        .map_err(|e| format!("Stored trigger JSON is invalid: {e}"))?;
    let mut nodes = 0;
    spec.normalize(intention.created_at, 1, &mut nodes)?;
    spec.to_prospective(intention.created_at)
        .map(Some)
        .map_err(|e| format!("Stored trigger is not evaluable: {e}"))
}
