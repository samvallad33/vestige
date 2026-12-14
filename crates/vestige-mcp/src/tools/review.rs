//! Review Tool (Deprecated) — mark memories as reviewed using FSRS-6.

use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

use vestige_core::{Rating, Storage};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": { "type": "string", "description": "The ID of the memory to review" },
            "rating": {
                "type": "integer",
                "description": "Review rating: 1=Again (forgot), 2=Hard, 3=Good, 4=Easy",
                "minimum": 1,
                "maximum": 4,
                "default": 3
            }
        },
        "required": ["id"]
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReviewArgs {
    id: String,
    rating: Option<i32>,
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let v = args.ok_or_else(|| "Missing arguments".to_string())?;
    let args: ReviewArgs =
        serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?;

    if uuid::Uuid::parse_str(&args.id).is_err() && !is_strata_memory_id(&args.id) {
        return Err("Invalid node ID format".to_string());
    }
    let rating_value = args.rating.unwrap_or(3);
    if !(1..=4).contains(&rating_value) {
        return Err("Rating must be between 1 and 4".to_string());
    }
    let rating =
        Rating::from_i32(rating_value).ok_or_else(|| "Invalid rating value".to_string())?;

    let before = storage
        .get_node(&args.id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {}", args.id))?;
    let node = storage
        .mark_reviewed(&args.id, rating)
        .map_err(|e| e.to_string())?;

    let rating_name = match rating {
        Rating::Again => "Again",
        Rating::Hard => "Hard",
        Rating::Good => "Good",
        Rating::Easy => "Easy",
    };

    Ok(json!({
        "success": true,
        "nodeId": node.id,
        "rating": rating_name,
        "fsrs": {
            "previousRetention": before.retention_strength,
            "newRetention": node.retention_strength,
            "previousStability": before.stability,
            "newStability": node.stability,
            "difficulty": node.difficulty,
            "reps": node.reps,
            "lapses": node.lapses,
        },
        "nextReview": node.next_review.map(|d| d.to_rfc3339()),
        "message": format!(
            "Memory reviewed with rating '{rating_name}'. Retention: {:.2} -> {:.2}",
            before.retention_strength, node.retention_strength
        ),
    }))
}

pub(crate) fn is_strata_memory_id(id: &str) -> bool {
    id.strip_prefix("mem-")
        .is_some_and(|rest| rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()))
}
