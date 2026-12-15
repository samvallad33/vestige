//! Memory States Tool (Deprecated - use memory_unified instead)

use serde_json::{Value, json};
use std::sync::Arc;

use vestige_core::{MemoryState, Storage};

const ACCESSIBILITY_ACTIVE: f64 = 0.7;
const ACCESSIBILITY_DORMANT: f64 = 0.4;
const ACCESSIBILITY_SILENT: f64 = 0.1;

fn compute_accessibility(retention: f64, retrieval: f64, storage: f64) -> f64 {
    retention * 0.5 + retrieval * 0.3 + storage * 0.2
}

fn state_from_accessibility(accessibility: f64) -> MemoryState {
    if accessibility >= ACCESSIBILITY_ACTIVE {
        MemoryState::Active
    } else if accessibility >= ACCESSIBILITY_DORMANT {
        MemoryState::Dormant
    } else if accessibility >= ACCESSIBILITY_SILENT {
        MemoryState::Silent
    } else {
        MemoryState::Unavailable
    }
}

pub fn get_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "memory_id": { "type": "string", "description": "The memory ID to check state for" }
        },
        "required": ["memory_id"]
    })
}

pub fn list_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "state": {
                "type": "string",
                "enum": ["active", "dormant", "silent", "unavailable"],
                "description": "Filter memories by state"
            },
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
pub async fn execute_get(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args = args.ok_or("Missing arguments")?;
    let memory_id = args
        .get("memory_id")
        .and_then(Value::as_str)
        .ok_or("memory_id is required")?;

    let memory = storage
        .get_node(memory_id)
        .map_err(|e| format!("Error: {e}"))?
        .ok_or("Memory not found")?;

    let accessibility = compute_accessibility(
        memory.retention_strength,
        memory.retrieval_strength,
        memory.storage_strength,
    );
    let state = state_from_accessibility(accessibility);
    let state_description = match state {
        MemoryState::Active => "Easily retrievable - this memory is fresh and accessible",
        MemoryState::Dormant => "Retrievable with effort - may need cues to recall",
        MemoryState::Silent => "Difficult to retrieve - exists but hard to access",
        MemoryState::Unavailable => "Cannot be retrieved - needs significant reinforcement",
    };

    Ok(json!({
        "memoryId": memory_id,
        "content": memory.content,
        "state": format!("{state:?}"),
        "accessibility": accessibility,
        "description": state_description,
        "components": {
            "retentionStrength": memory.retention_strength,
            "retrievalStrength": memory.retrieval_strength,
            "storageStrength": memory.storage_strength
        },
        "thresholds": {
            "active": ACCESSIBILITY_ACTIVE,
            "dormant": ACCESSIBILITY_DORMANT,
            "silent": ACCESSIBILITY_SILENT
        }
    }))
}

fn state_bucket(items: Vec<Value>, limit: usize) -> Value {
    let count = items.len();
    json!({
        "count": count,
        "memories": items.into_iter().take(limit).collect::<Vec<_>>()
    })
}

fn named_state_bucket(name: &str, items: Vec<Value>, limit: usize) -> Value {
    let count = items.len();
    json!({
        "state": name,
        "count": count,
        "memories": items.into_iter().take(limit).collect::<Vec<_>>()
    })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_list(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args = args.unwrap_or_else(|| json!({}));
    let state_filter = args.get("state").and_then(Value::as_str);
    let limit = usize::try_from(
        args.get("limit")
            .and_then(Value::as_i64)
            .unwrap_or(20)
            .max(0),
    )
    .unwrap_or(20);

    let memories = storage.get_all_nodes(500, 0).map_err(|e| e.to_string())?;
    let (mut active, mut dormant, mut silent, mut unavailable) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for memory in memories {
        let accessibility = compute_accessibility(
            memory.retention_strength,
            memory.retrieval_strength,
            memory.storage_strength,
        );
        let entry = json!({
            "id": memory.id,
            "content": memory.content,
            "accessibility": accessibility,
            "retentionStrength": memory.retention_strength
        });
        match state_from_accessibility(accessibility) {
            MemoryState::Active => active.push(entry),
            MemoryState::Dormant => dormant.push(entry),
            MemoryState::Silent => silent.push(entry),
            MemoryState::Unavailable => unavailable.push(entry),
        }
    }

    Ok(match state_filter {
        Some("active") => named_state_bucket("active", active, limit),
        Some("dormant") => named_state_bucket("dormant", dormant, limit),
        Some("silent") => named_state_bucket("silent", silent, limit),
        Some("unavailable") => named_state_bucket("unavailable", unavailable, limit),
        _ => json!({
            "all": true,
            "active": state_bucket(active, limit),
            "dormant": state_bucket(dormant, limit),
            "silent": state_bucket(silent, limit),
            "unavailable": state_bucket(unavailable, limit)
        }),
    })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_stats(storage: &Arc<Storage>) -> Result<Value, String> {
    let memories = storage.get_all_nodes(1000, 0).map_err(|e| e.to_string())?;
    let total = memories.len();
    let total_f64 = f64::from(u32::try_from(total).unwrap_or(u32::MAX));
    let (mut active, mut dormant, mut silent, mut unavailable) = (0_u32, 0_u32, 0_u32, 0_u32);
    let mut total_accessibility = 0.0;

    for memory in &memories {
        let accessibility = compute_accessibility(
            memory.retention_strength,
            memory.retrieval_strength,
            memory.storage_strength,
        );
        total_accessibility += accessibility;
        match state_from_accessibility(accessibility) {
            MemoryState::Active => active += 1,
            MemoryState::Dormant => dormant += 1,
            MemoryState::Silent => silent += 1,
            MemoryState::Unavailable => unavailable += 1,
        }
    }

    let pct = |count: u32| {
        json!({
            "count": count,
            "percentage": if total > 0 { (f64::from(count) / total_f64) * 100.0 } else { 0.0 }
        })
    };

    Ok(json!({
        "totalMemories": total,
        "averageAccessibility": if total > 0 { total_accessibility / total_f64 } else { 0.0 },
        "stateDistribution": {
            "active": pct(active),
            "dormant": pct(dormant),
            "silent": pct(silent),
            "unavailable": pct(unavailable)
        },
        "thresholds": {
            "active": ACCESSIBILITY_ACTIVE,
            "dormant": ACCESSIBILITY_DORMANT,
            "silent": ACCESSIBILITY_SILENT
        },
        "science": {
            "theory": "Accessibility Continuum (Tulving, 1983)",
            "principle": "Memories exist on a continuum from highly accessible to completely inaccessible"
        }
    }))
}
