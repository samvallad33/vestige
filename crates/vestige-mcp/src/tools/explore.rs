//! Explore connections tool — graph exploration, chain building, bridge discovery.

use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::Storage;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["chain", "associations", "bridges"],
                "description": "Type of exploration: 'chain' builds reasoning path, 'associations' finds related memories, 'bridges' finds connecting memories"
            },
            "from": { "type": "string", "description": "Source memory ID" },
            "to": { "type": "string", "description": "Target memory ID (required for 'chain' and 'bridges')" },
            "limit": { "type": "integer", "description": "Maximum results (default: 10)", "default": 10 }
        },
        "required": ["action", "from"]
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
    let args = args.ok_or("Missing arguments")?;
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .ok_or("Missing 'action'")?;
    let from = args
        .get("from")
        .and_then(Value::as_str)
        .ok_or("Missing 'from'")?;
    let to = args.get("to").and_then(Value::as_str);
    let limit = usize::try_from(
        args.get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(10)
            .clamp(1, 100),
    )
    .unwrap_or(10);

    crate::strata_memory::ghostlink::explore(storage.as_ref(), action, from, to, limit)
}
