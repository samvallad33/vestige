//! Memory Timeline Tool — browse memories chronologically grouped by day.

use chrono::{DateTime, NaiveDate, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

use vestige_core::{OutputConfig, Storage};

use super::search_unified::{apply_output_masks, format_node};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "start": { "type": "string", "description": "Start of time range (ISO 8601 date or datetime). Default: 7 days ago." },
            "end": { "type": "string", "description": "End of time range (ISO 8601 date or datetime). Default: now." },
            "node_type": { "type": "string", "description": "Filter by node type (e.g. 'fact', 'concept', 'decision')" },
            "tags": { "type": "array", "items": { "type": "string" }, "description": "Filter by tags (ANY match)" },
            "limit": {
                "type": "integer",
                "description": "Maximum number of memories to return (default: 50, max: 200)",
                "default": 50,
                "minimum": 1,
                "maximum": 200
            },
            "detail_level": {
                "type": "string",
                "description": "Level of detail: 'brief', 'summary' (default), or 'full'",
                "enum": ["brief", "summary", "full"],
                "default": "summary"
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TimelineArgs {
    start: Option<String>,
    end: Option<String>,
    #[serde(alias = "node_type")]
    node_type: Option<String>,
    tags: Option<Vec<String>>,
    limit: Option<i32>,
    #[serde(alias = "detail_level")]
    detail_level: Option<String>,
}

fn parse_datetime(s: &str) -> Result<DateTime<Utc>, String> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        return date
            .and_hms_opt(0, 0, 0)
            .map(|dt| dt.and_utc())
            .ok_or_else(|| format!("Invalid date: {s}"));
    }
    Err(format!(
        "Invalid date/datetime '{s}'. Use ISO 8601 format: YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ"
    ))
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    output_config: &OutputConfig,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: TimelineArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => TimelineArgs::default(),
    };

    let detail_level_owned = output_config.resolve_detail_level(args.detail_level.as_deref());
    let detail_level = match detail_level_owned.as_str() {
        "brief" => "brief",
        "full" => "full",
        "summary" => "summary",
        invalid => {
            return Err(format!(
                "Invalid detail_level '{invalid}'. Must be 'brief', 'summary', or 'full'."
            ));
        }
    };

    let now = Utc::now();
    let start = Some(match &args.start {
        Some(s) => parse_datetime(s)?,
        None => now - chrono::Duration::days(7),
    });
    let end = Some(match &args.end {
        Some(e) => parse_datetime(e)?,
        None => now,
    });
    let limit = output_config.resolve_limit(args.limit, 50).clamp(1, 200);

    let results = storage
        .query_time_range(
            start,
            end,
            limit,
            args.node_type.as_deref(),
            args.tags.as_deref(),
        )
        .map_err(|e| e.to_string())?;

    let mut by_day: BTreeMap<NaiveDate, Vec<Value>> = BTreeMap::new();
    for node in &results {
        let mut formatted = [format_node(node, detail_level)];
        apply_output_masks(&mut formatted, output_config);
        let [formatted] = formatted;
        by_day
            .entry(node.created_at.date_naive())
            .or_default()
            .push(formatted);
    }

    let timeline: Vec<Value> = by_day
        .into_iter()
        .rev()
        .map(|(date, memories)| json!({ "date": date.to_string(), "count": memories.len(), "memories": memories }))
        .collect();
    let total = results.len();

    Ok(json!({
        "tool": "memory_timeline",
        "range": {
            "start": start.map(|dt| dt.to_rfc3339()),
            "end": end.map(|dt| dt.to_rfc3339()),
        },
        "detailLevel": detail_level,
        "profile": output_config.profile.as_str(),
        "totalMemories": total,
        "returned": total,
        "truncated": total >= usize::try_from(limit).unwrap_or(0),
        "days": timeline.len(),
        "timeline": timeline,
    }))
}
