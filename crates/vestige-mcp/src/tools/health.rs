//! `memory_health` tool — retention dashboard for memory quality monitoring.

use serde_json::{Value, json};
use std::sync::Arc;
use vestige_core::Storage;

pub fn schema() -> Value {
    json!({ "type": "object", "properties": {} })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, _args: Option<Value>) -> Result<Value, String> {
    let avg_retention = storage
        .get_avg_retention()
        .map_err(|e| format!("Failed to get avg retention: {e}"))?;
    let distribution_json: Value = storage
        .get_retention_distribution()
        .map_err(|e| format!("Failed to get retention distribution: {e}"))?
        .iter()
        .map(|(bucket, count)| json!({ "bucket": bucket, "count": count }))
        .collect();
    let trend = storage
        .get_retention_trend()
        .unwrap_or_else(|_| "unknown".to_string());
    let stats = storage
        .get_stats()
        .map_err(|e| format!("Failed to get stats: {e}"))?;

    let retention_target: f64 = std::env::var("VESTIGE_RETENTION_TARGET")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.8);

    let recommendation = if avg_retention >= 0.8 {
        "Excellent memory health. Retention is strong across the board."
    } else if avg_retention >= 0.6 {
        "Good memory health. Consider reviewing memories in the 0-40% range."
    } else if avg_retention >= 0.4 {
        "Fair memory health. Many memories are decaying; promote the ones still needed."
    } else {
        "Poor memory health. Urgent: promote the memories still needed; review those below 0.3 retention."
    };

    Ok(json!({
        "avgRetention": format!("{:.1}%", avg_retention * 100.0),
        "avgRetentionRaw": avg_retention,
        "retentionTarget": retention_target,
        "meetsTarget": avg_retention >= retention_target,
        "totalMemories": stats.total_nodes,
        "distribution": distribution_json,
        "trend": trend,
        "memoriesBelow30pct": storage.count_memories_below_retention(0.3).unwrap_or(0),
        "memoriesBelow50pct": storage.count_memories_below_retention(0.5).unwrap_or(0),
        "recommendation": recommendation,
    }))
}
