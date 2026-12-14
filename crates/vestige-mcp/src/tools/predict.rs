//! Predict tool — proactive memory prediction from exact code anchors.

use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::Storage;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "context": {
                "type": "object",
                "description": "Current context for prediction",
                "properties": {
                    "current_file": { "type": "string" },
                    "current_topics": { "type": "array", "items": { "type": "string" } },
                    "codebase": { "type": "string" }
                }
            }
        }
    })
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
    let context = args.as_ref().and_then(|a| a.get("context"));
    let mut base = crate::strata_memory::ghostlink::predict(storage.as_ref(), context)?;
    if let Some(file) = context
        .and_then(|c| c.get("current_file"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        && let Some(obj) = base.as_object_mut()
    {
        let report = crate::cognitive_kernel::simulate_edit_blast_radius(
            storage.as_ref(),
            file,
            std::env::current_dir().ok().as_deref(),
        );
        obj.insert(
            "blastRadius".to_string(),
            serde_json::to_value(report).unwrap_or(Value::Null),
        );
    }
    Ok(base)
}
