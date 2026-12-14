//! Synaptic Tagging Tool (Deprecated)

use serde_json::{Value, json};
use std::sync::Arc;

use vestige_core::Storage;

pub fn trigger_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "event_type": {
                "type": "string",
                "enum": ["user_flag", "emotional", "novelty", "repeated_access", "cross_reference"],
                "description": "Type of importance event"
            },
            "memory_id": { "type": "string", "description": "The memory that triggered the importance signal" },
            "description": { "type": "string", "description": "Description of why this is important (optional)" },
            "hours_back": { "type": "number", "description": "How many hours back to look for related memories (default: 9)" },
            "hours_forward": { "type": "number", "description": "How many hours forward to capture (default: 2)" }
        },
        "required": ["event_type", "memory_id"]
    })
}

pub fn find_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "min_strength": { "type": "number", "description": "Minimum tag strength (0.0-1.0, default: 0.3)" },
            "limit": { "type": "integer", "description": "Maximum results (default: 20)" }
        },
        "required": []
    })
}

pub fn stats_schema() -> Value {
    json!({ "type": "object", "properties": {} })
}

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

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_find(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args = args.unwrap_or_else(|| json!({}));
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

    let tagged: Vec<Value> = storage
        .get_all_nodes(200, 0)
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|m| m.retention_strength >= min_strength)
        .take(limit)
        .map(|m| {
            json!({
                "id": m.id,
                "content": m.content,
                "retentionStrength": m.retention_strength,
                "storageStrength": m.storage_strength,
                "lastAccessed": m.last_accessed.to_rfc3339(),
                "tags": m.tags
            })
        })
        .collect();

    Ok(json!({
        "success": true,
        "minStrength": min_strength,
        "taggedCount": tagged.len(),
        "memories": tagged
    }))
}

fn count_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_stats(storage: &Arc<Storage>) -> Result<Value, String> {
    let memories = storage.get_all_nodes(500, 0).map_err(|e| e.to_string())?;
    let total = memories.len();
    let total_f64 = count_f64(total);
    let (mut high, mut medium, mut low) = (0_usize, 0_usize, 0_usize);
    let (mut retention_sum, mut storage_sum) = (0.0, 0.0);

    for m in &memories {
        retention_sum += m.retention_strength;
        storage_sum += m.storage_strength;
        if m.retention_strength >= 0.7 {
            high += 1;
        } else if m.retention_strength >= 0.4 {
            medium += 1;
        } else {
            low += 1;
        }
    }

    let bucket = |count: usize, threshold: Value| {
        json!({
            "count": count,
            "threshold": threshold,
            "percentage": if total > 0 { (count_f64(count) / total_f64) * 100.0 } else { 0.0 }
        })
    };

    Ok(json!({
        "totalMemories": total,
        "averageRetention": if total > 0 { retention_sum / total_f64 } else { 0.0 },
        "averageStorage": if total > 0 { storage_sum / total_f64 } else { 0.0 },
        "distribution": {
            "highRetention": bucket(high, json!(0.7)),
            "mediumRetention": bucket(medium, json!("0.4-0.7")),
            "lowRetention": bucket(low, json!("<0.4"))
        },
        "science": {
            "theory": "Synaptic Tagging and Capture (Frey & Morris 1997)",
            "principle": "Weak memories can be retroactively strengthened when important events occur within a temporal window",
            "captureWindow": "Up to 9 hours in biological systems"
        }
    }))
}
