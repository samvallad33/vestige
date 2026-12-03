//! Synaptic Tagging Tool (Deprecated)
//!
//! Retroactive importance assignment based on Synaptic Tagging & Capture theory.
//! Frey & Morris (1997), Redondo & Morris (2011).

use serde_json::Value;
use std::sync::Arc;

use vestige_core::Storage;

/// Input schema for trigger_importance tool
pub fn trigger_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "event_type": {
                "type": "string",
                "enum": ["user_flag", "emotional", "novelty", "repeated_access", "cross_reference"],
                "description": "Type of importance event"
            },
            "memory_id": {
                "type": "string",
                "description": "The memory that triggered the importance signal"
            },
            "description": {
                "type": "string",
                "description": "Description of why this is important (optional)"
            },
            "hours_back": {
                "type": "number",
                "description": "How many hours back to look for related memories (default: 9)"
            },
            "hours_forward": {
                "type": "number",
                "description": "How many hours forward to capture (default: 2)"
            }
        },
        "required": ["event_type", "memory_id"]
    })
}

/// Input schema for find_tagged tool
pub fn find_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "min_strength": {
                "type": "number",
                "description": "Minimum tag strength (0.0-1.0, default: 0.3)"
            },
            "limit": {
                "type": "integer",
                "description": "Maximum results (default: 20)"
            }
        },
        "required": []
    })
}

/// Input schema for tag_stats tool
pub fn stats_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {},
    })
}

/// Legacy trigger endpoint deliberately disabled.
///
/// It previously built a temporary in-memory tagging system, reported captures
/// that never reached SQLite, and then dropped that system. V22 capture is a
/// storage transaction that records the event, candidates, mutation, and
/// receipt together. Until this legacy endpoint can provide that same durable
/// contract, failing closed is safer than returning an unaudited capture claim.
#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_trigger(
    _storage: &Arc<Storage>,
    _args: Option<Value>,
) -> Result<Value, String> {
    Err(
        "trigger_importance is disabled because its legacy in-memory capture path cannot produce a durable V22 decision receipt. Use smart_ingest; qualifying high-salience ingests run the auditable capture transaction."
            .to_string(),
    )
}

/// Find memories with active synaptic tags
#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_find(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args = args.unwrap_or_else(|| serde_json::json!({}));

    let min_strength = args
        .get("min_strength")
        .and_then(Value::as_f64)
        .unwrap_or(0.3);
    let limit = usize::try_from(
        args.get("limit")
            .and_then(Value::as_i64)
            .unwrap_or(20)
            .max(0),
    )
    .unwrap_or(20);

    // Get memories with high retention (proxy for "tagged")
    let memories = storage.get_all_nodes(200, 0).map_err(|e| e.to_string())?;

    // Filter by retention strength (tagged memories have higher retention)
    let tagged: Vec<Value> = memories
        .into_iter()
        .filter(|m| m.retention_strength >= min_strength)
        .take(limit)
        .map(|m| {
            serde_json::json!({
                "id": m.id,
                "content": m.content,
                "retentionStrength": m.retention_strength,
                "storageStrength": m.storage_strength,
                "lastAccessed": m.last_accessed.to_rfc3339(),
                "tags": m.tags
            })
        })
        .collect();

    Ok(serde_json::json!({
        "success": true,
        "minStrength": min_strength,
        "taggedCount": tagged.len(),
        "memories": tagged
    }))
}

fn count_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Get synaptic tagging statistics
#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_stats(storage: &Arc<Storage>) -> Result<Value, String> {
    let memories = storage.get_all_nodes(500, 0).map_err(|e| e.to_string())?;

    let total = memories.len();
    let total_f64 = count_f64(total);
    let high_retention = memories
        .iter()
        .filter(|m| m.retention_strength >= 0.7)
        .count();
    let medium_retention = memories
        .iter()
        .filter(|m| m.retention_strength >= 0.4 && m.retention_strength < 0.7)
        .count();
    let low_retention = memories
        .iter()
        .filter(|m| m.retention_strength < 0.4)
        .count();

    let avg_retention = if total > 0 {
        memories.iter().map(|m| m.retention_strength).sum::<f64>() / total_f64
    } else {
        0.0
    };

    let avg_storage = if total > 0 {
        memories.iter().map(|m| m.storage_strength).sum::<f64>() / total_f64
    } else {
        0.0
    };

    Ok(serde_json::json!({
        "totalMemories": total,
        "averageRetention": avg_retention,
        "averageStorage": avg_storage,
        "distribution": {
            "highRetention": {
                "count": high_retention,
                "threshold": 0.7,
                "percentage": if total > 0 { (count_f64(high_retention) / total_f64) * 100.0 } else { 0.0 }
            },
            "mediumRetention": {
                "count": medium_retention,
                "threshold": "0.4-0.7",
                "percentage": if total > 0 { (count_f64(medium_retention) / total_f64) * 100.0 } else { 0.0 }
            },
            "lowRetention": {
                "count": low_retention,
                "threshold": "<0.4",
                "percentage": if total > 0 { (count_f64(low_retention) / total_f64) * 100.0 } else { 0.0 }
            }
        },
        "science": {
            "theory": "Synaptic Tagging and Capture (Frey & Morris 1997)",
            "principle": "Weak memories can be retroactively strengthened when important events occur within a temporal window",
            "captureWindow": "Up to 9 hours in biological systems"
        }
    }))
}
