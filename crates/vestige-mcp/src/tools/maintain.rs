//! Unified `maintain` Tool — action-dispatched maintenance/lifecycle facade.

use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::Storage;

const ACTIONS: [&str; 10] = [
    "consolidate",
    "dream",
    "dream_compile",
    "gc",
    "importance_score",
    "backup",
    "export",
    "restore",
    "mesh_status",
    "mesh_sync",
];

fn action_schema(action: &str) -> Option<Value> {
    Some(match action {
        "consolidate" => super::maintenance::consolidate_schema(),
        "dream" => super::dream::schema(),
        "dream_compile" => super::dream_compile::schema(),
        "gc" => super::maintenance::gc_schema(),
        "importance_score" => super::importance::schema(),
        "backup" => super::maintenance::backup_schema(),
        "export" => super::maintenance::export_schema(),
        "restore" => super::restore::schema(),
        "mesh_status" => json!({"type": "object", "properties": {}}),
        "mesh_sync" => json!({
            "type": "object",
            "properties": {
                "listen": { "type": "boolean", "description": "Accept a paired peer instead of dialing." },
                "once": { "type": "boolean", "description": "Accept one connection, then return." },
                "handle": { "type": "string", "description": "Qualified handle to count as demand. Does not change what is admitted." }
            }
        }),
        _ => return None,
    })
}

pub fn schema() -> Value {
    let mut properties = serde_json::Map::new();
    let mut branches = Vec::new();
    for action in ACTIONS {
        let Some(mut branch) = action_schema(action) else {
            continue;
        };
        if let Some(fields) = branch.get("properties").and_then(Value::as_object) {
            let label = if matches!(action, "consolidate" | "restore") {
                format!("{action}; legacy engine only")
            } else {
                action.to_string()
            };
            for (name, field) in fields {
                let mut field = field.clone();
                if let Some(desc) = field
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    && let Some(field_obj) = field.as_object_mut()
                {
                    field_obj.insert(
                        "description".to_string(),
                        format!("[{label}] {desc}").into(),
                    );
                }
                properties.insert(name.clone(), field);
            }
        }
        if let Some(branch_obj) = branch.as_object_mut() {
            if let Some(branch_props) = branch_obj
                .get_mut("properties")
                .and_then(Value::as_object_mut)
            {
                branch_props.insert("action".to_string(), json!({"const": action}));
            }
            let mut required = branch_obj
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            required.push("action".into());
            branch_obj.insert("required".to_string(), required.into());
        }
        branches.push(branch);
    }
    properties.insert(
        "action".into(),
        json!({
            "type": "string",
            "enum": ACTIONS,
            "description": "Store-wide maintenance: dream, dream_compile (replays recorded edges; the legacy engine also files reviewable PRs), gc (preview by default), importance_score, backup, export, mesh_status, mesh_sync; legacy engine only: consolidate, restore. mesh_sync reaches already-paired peers and does not pair. Inspect the selected action's schema. Export uses since; start/end are unsupported."
        }),
    );
    if let Some(path_prop) = properties.get_mut("path").and_then(Value::as_object_mut) {
        path_prop.insert(
            "description".to_string(),
            "[export] Confined filename inside exports/. [restore; legacy engine only] JSON archive path, confined unless allowAnyPath=true for a trusted file.".into(),
        );
    }
    json!({"type": "object", "properties": properties, "required": ["action"], "oneOf": branches})
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let action = args
        .as_ref()
        .and_then(|a| a.get("action"))
        .and_then(Value::as_str)
        .ok_or(
            "Missing 'action'. Use consolidate|dream|dream_compile|gc|importance_score|backup|export|restore|mesh_status|mesh_sync.",
        )?
        .to_string();

    if let Some(schema) = action_schema(&action)
        && let Some(fields) = args.as_ref().and_then(Value::as_object)
    {
        for key in fields.keys() {
            let canonical = match key.as_str() {
                "minRetention" => "min_retention",
                "maxAgeDays" => "max_age_days",
                "dryRun" => "dry_run",
                "contextTopics" => "context_topics",
                other => other,
            };
            if canonical != "action"
                && canonical != "runId"
                && schema
                    .get("properties")
                    .and_then(|p| p.get(canonical))
                    .is_none()
            {
                return Err(format!(
                    "maintain action '{action}' does not support '{key}'; inspect memory_status(view='tools', tool='maintain')"
                ));
            }
        }
    }

    match action.as_str() {
        "consolidate" => super::maintenance::execute_consolidate(storage, args).await,
        "dream" => super::dream::execute(storage, cognitive, args).await,
        "dream_compile" => super::dream_compile::execute(storage, args).await,
        "gc" => super::maintenance::execute_gc(storage, args).await,
        "importance_score" => super::importance::execute(storage, cognitive, args).await,
        "backup" => super::maintenance::execute_backup(storage, args).await,
        "export" => super::maintenance::execute_export(storage, args).await,
        "restore" => super::restore::execute(storage, args).await,
        "mesh_status" => crate::mesh::status(storage).await,
        "mesh_sync" => {
            let obj = args.as_ref();
            let listen = obj
                .and_then(|v| v.get("listen"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let once = obj
                .and_then(|v| v.get("once"))
                .and_then(Value::as_bool)
                .unwrap_or(listen);
            let handle = obj.and_then(|v| v.get("handle")).and_then(Value::as_str);
            crate::mesh::sync(storage, listen, once, handle).await
        }
        other => Err(format!(
            "Unknown maintain action '{other}'. Use consolidate|dream|dream_compile|gc|importance_score|backup|export|restore|mesh_status|mesh_sync."
        )),
    }
}
