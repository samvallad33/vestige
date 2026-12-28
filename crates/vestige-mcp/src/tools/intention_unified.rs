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

#[path = "intention_unified/set_check.rs"]
mod set_check;
#[path = "intention_unified/trigger.rs"]
mod trigger;
#[path = "intention_unified/update_list.rs"]
mod update_list;
use set_check::{attach_write_receipt, execute_check, execute_set, validate_inputs};
pub(crate) use update_list::*;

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
