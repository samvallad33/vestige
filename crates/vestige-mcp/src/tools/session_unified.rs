//! `session` MCP tool — Boot, Intentions, Status & Projection.
//!
//! Absorbs: `session_start`, `intention`, `memory_status(stats|health)`, `project`.
//! Actions: "start" | "status" | "set_intention" | "check_intentions" | "complete_intention" | "project".

use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;
use vestige_core::Storage;

use crate::cognitive::CognitiveEngine;
use crate::tools;

/// Native schemas are embedded below the six-tool envelope. JSON Pointer refs
/// are document-root-relative, so retain their definitions and rebase the refs
/// to the embedded location (including recursive refs) rather than inlining.
pub(crate) fn embedded_schema(mut schema: Value, pointer: &str) -> Value {
    fn visit(value: &mut Value, pointer: &str) {
        match value {
            Value::Object(object) => {
                if let Some(Value::String(reference)) = object.get_mut("$ref")
                    && (reference == "#" || reference.starts_with("#/"))
                {
                    *reference = format!("#{pointer}{}", &reference[1..]);
                }
                for child in object.values_mut() {
                    visit(child, pointer);
                }
            }
            Value::Array(values) => {
                for child in values {
                    visit(child, pointer);
                }
            }
            _ => {}
        }
    }
    visit(&mut schema, pointer);
    schema
}

pub(crate) fn action_param_rule(action: &str, params_schema: Value, index: usize) -> Value {
    let ptr = format!("/allOf/{index}/then/properties/params");
    json!({
        "if": { "properties": { "action": { "const": action } }, "required": ["action"] },
        "then": { "properties": { "params": embedded_schema(params_schema, &ptr) }, "required": ["params"] }
    })
}

pub fn schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "status", "reflex", "intention", "codebase", "set_intention", "check_intentions", "complete_intention", "project"],
                "default": "status",
                "description": "'start': session boot context; 'status': memory graph health & stats; 'set_intention'/'check_intentions'/'complete_intention': manage session intentions; 'project': write CLAUDE.md / AGENTS.md fences directly."
            },
            "params": {"type":"object", "description":"For reflex, intention, or codebase: the complete operation payload, including its own action. Full per-action schemas are available through session status view=tools tool=session."},
            "cwd": { "type": "string", "description": "Current working directory for session start or projection." },
            "root": { "type": "string", "description": "For 'project': repository root directory." },
            "repo_tag": { "type": "boolean", "default": false, "description": "For 'start': also resolve repository name tag." },
            "view": { "type": "string", "enum": ["system", "health", "tools", "provenance", "changelog"], "description": "For 'status': detail view to return (default: system)." },
            "tool": { "type": "string", "description": "For status view tools: exact advertised tool whose full schema to inspect." },
            "intention": { "type": "string", "description": "For 'set_intention': what you intend to do." },
            "id": { "type": "string", "description": "For 'complete_intention': intention id." },
            "format": { "type": "string", "enum": ["claude-md", "memory-md"], "default": "claude-md", "description": "For 'project': format of rule fence." },
            "path": { "type": "string", "description": "For 'project': target rule file path (e.g. CLAUDE.md)." },
            "write": { "type": "boolean", "default": false, "description": "For 'project': apply write directly if true, preview if false." },
            "confirm": { "type": "boolean", "default": true, "description": "For 'project' write: confirm changes." },
            "min_retention": { "type": "number", "default": 0.3, "description": "For 'project': min retention threshold." },
            "max_items": { "type": "integer", "default": 60, "description": "Max items to project or return." }
        }
    });
    // Keep the boot and hook contract discoverable without changing the cwd
    // rules/projection route. The compact catalog retains these root fields.
    let context_schema = tools::session_context::schema();
    let status_schema = tools::memory_status::schema();
    if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut) {
        if let Some(ctx_props) = context_schema.get("properties").and_then(Value::as_object) {
            for (name, value) in ctx_props {
                if name == "format" {
                    props.insert(
                        "format".to_string(),
                        json!({
                            "type": "string",
                            "enum": ["claude-md", "memory-md", "full", "capsule"],
                            "description": "For 'project': rule fence format ('claude-md' default, or 'memory-md'). For 'start': context packet format ('full' or 'capsule')."
                        }),
                    );
                } else {
                    props.insert(name.clone(), value.clone());
                }
            }
        }
        if let Some(st_props) = status_schema.get("properties").and_then(Value::as_object) {
            for (name, value) in st_props {
                if !props.contains_key(name) || name == "view" {
                    props.insert(name.clone(), value.clone());
                }
            }
        }
        if let Some(views) = props
            .get_mut("view")
            .and_then(Value::as_object_mut)
            .and_then(|v| v.get_mut("enum"))
            .and_then(Value::as_array_mut)
        {
            for view in ["system", "memory_prs"] {
                if !views.iter().any(|existing| existing.as_str() == Some(view)) {
                    views.push(json!(view));
                }
            }
        }
        props.insert(
            "status".to_string(),
            json!({"type":"string", "description":"For memory_prs: native review status filter."}),
        );
        props.insert(
            "limit".to_string(),
            json!({"type":"integer", "minimum":1, "maximum":500, "description":"For status views: memory_prs max rows (default 100, max 500), focusing titration cap (default 8, max 50), timeline/stats (default 50, max 200), changelog (default 20, max 100)."}),
        );
        if let Some(hook_props) = props
            .get_mut("memory_hook")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            for field in ["session", "host", "event", "source"] {
                hook_props.insert(field.to_string(), json!({"type":"string"}));
            }
        }
    }
    // hardcode-scan: protocol (JSON-RPC / JSON-schema keys)
    if let Some(root) = schema.as_object_mut() {
        let rules = [
            ("reflex", tools::reflex::schema()),
            ("intention", tools::intention_graph::schema()),
            ("codebase", tools::codebase_unified::schema()),
        ]
        .into_iter()
        .enumerate()
        .map(|(idx, (action, sub))| action_param_rule(action, sub, idx))
        .collect::<Vec<_>>();
        root.insert("allOf".to_string(), Value::Array(rules));
    }
    schema
}

/// The cwd/rule start remains compatible; explicit boot fields select the
/// context packet, which is also the memory hook's native implementation.
pub(crate) fn uses_context_packet(args: &Value) -> bool {
    let explicit_boot_field = [
        "memory_hook",
        "context",
        "include_status",
        "include_intentions",
        "include_predictions",
        "queries",
        "token_budget",
        "scope",
        "changed_files",
        "changedFiles",
    ]
    .iter()
    .any(|field| args.get(*field).is_some());
    if explicit_boot_field {
        return true;
    }
    let is_start = args
        .get("action")
        .is_none_or(|v| v.is_null() || v.as_str() == Some("start"));
    is_start
        && args
            .get("format")
            .and_then(Value::as_str)
            .is_some_and(|f| matches!(f, "capsule" | "full"))
}

/// Same queue contract as the local dashboard. Strata explicitly reports
/// unavailability; it must never be mistaken for a successfully empty queue.
pub(crate) fn memory_prs(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return Ok(json!({
            "total":0, "pendingCount":0, "mode":vestige_core::ReviewMode::Fast.as_str(),
            "prs":[], "available":false,
            "reason":"Memory PR review is not available on a Strata log in Vestige 4.0. Every write passes the log's gate and leaves a receipt instead."
        }));
    }
    let limit = args["limit"].as_u64().unwrap_or(100).clamp(1, 500) as usize;
    let status = args
        .get("status")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let prs = storage
        .list_memory_prs(status, limit)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "total":prs.len(), "pendingCount":storage.count_pending_memory_prs().unwrap_or(0),
        "mode":crate::trace_recorder::read_review_mode(storage).as_str(), "prs":prs
    }))
}

#[derive(Debug, Deserialize)]
struct SessionArgs {
    #[serde(default = "default_action")]
    action: String,
    cwd: Option<String>,
    root: Option<String>,
    #[serde(default)]
    repo_tag: bool,
    view: Option<String>,
    intention: Option<String>,
    id: Option<String>,
    format: Option<String>,
    path: Option<String>,
    #[serde(default)]
    write: bool,
    #[serde(default = "default_confirm")]
    confirm: bool,
    min_retention: Option<f64>,
    max_items: Option<usize>,
}

fn default_action() -> String {
    "status".to_string()
}

fn default_confirm() -> bool {
    true
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let raw_args = args.clone();
    let args: SessionArgs = match args {
        Some(v) => {
            serde_json::from_value(v).map_err(|e| format!("Invalid session arguments: {e}"))?
        }
        None => SessionArgs {
            action: default_action(),
            cwd: None,
            root: None,
            repo_tag: false,
            view: None,
            intention: None,
            id: None,
            format: None,
            path: None,
            write: false,
            confirm: true,
            min_retention: None,
            max_items: None,
        },
    };

    match args.action.as_str() {
        "start" => {
            let cwd_path = args.cwd.as_deref().map(std::path::Path::new);
            let fallback = std::env::current_dir().ok();
            let effective_cwd = cwd_path
                .or(fallback.as_deref())
                .unwrap_or_else(|| std::path::Path::new("."));
            let tags = crate::rules_hook::rule_tags(effective_cwd, args.repo_tag);
            let mut resolved = Vec::new();
            for tag in &tags {
                let val = tools::recall::execute(
                    storage,
                    cognitive,
                    &vestige_core::OutputConfig::default(),
                    Some(json!({ "handle": tag })),
                )
                .await
                .unwrap_or_default();
                resolved.push((tag.clone(), crate::rules_hook::nodes_from_recall(&val)));
            }
            let limits = crate::rules_hook::Limits {
                max_items: args
                    .max_items
                    .unwrap_or(crate::rules_hook::DEFAULT_MAX_ITEMS),
                max_bytes: crate::rules_hook::DEFAULT_MAX_BYTES,
            };
            let context = crate::rules_hook::render_context(&resolved, "startup", limits);
            let start_scope = raw_args
                .as_ref()
                .and_then(|v| v.get("scope"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let focusing_space =
                crate::cognitive_kernel::build_focusing_inventory(storage.as_ref(), start_scope, 4)
                    .ok()
                    .map(|inv| {
                        json!({
                            "clear_space_ratio_bps": inv
                                .pointer("/clearingSpace/clear_space_ratio_bps")
                                .cloned()
                                .unwrap_or_else(|| json!(10000)),
                            "space_saturated": inv
                                .pointer("/clearingSpace/space_saturated")
                                .cloned()
                                .unwrap_or(Value::Bool(false)),
                            "total_unresolved": inv
                                .pointer("/clearingSpace/total_unresolved")
                                .cloned()
                                .unwrap_or_else(|| json!(0)),
                            "lead_crux": inv
                                .pointer("/clearingSpace/lead_crux")
                                .cloned()
                                .unwrap_or(Value::Null),
                        })
                    });
            let mut out = json!({
                "action": "start",
                "cwd": effective_cwd.display().to_string(),
                "resolved_tags": tags,
                "context": context,
            });
            if let (Some(obj), Some(fs)) = (out.as_object_mut(), focusing_space) {
                obj.insert("focusing_space".to_string(), fs);
            }
            Ok(out)
        }
        "status" => {
            let view = args
                .view
                .filter(|v| v != "system")
                .unwrap_or_else(|| "health".to_string());
            let mut forwarded = match raw_args {
                Some(Value::Object(map)) => map,
                _ => serde_json::Map::new(),
            };
            forwarded.remove("action");
            forwarded.insert("view".to_string(), Value::String(view));
            tools::memory_status::execute(
                storage,
                cognitive,
                &vestige_core::OutputConfig::default(),
                Some(Value::Object(forwarded)),
            )
            .await
        }
        "set_intention" => {
            let desc = args.intention.ok_or("set_intention requires 'intention'")?;
            tools::intention_unified::execute(
                storage,
                cognitive,
                Some(json!({ "action": "set", "description": desc })),
            )
            .await
        }
        "check_intentions" => {
            tools::intention_unified::execute(
                storage,
                cognitive,
                Some(json!({ "action": "check" })),
            )
            .await
        }
        "complete_intention" => {
            let id = args.id.ok_or("complete_intention requires 'id'")?;
            tools::intention_unified::execute(
                storage,
                cognitive,
                Some(json!({ "action": "update", "status": "complete", "id": id })),
            )
            .await
        }
        "intention" => {
            let params = raw_args
                .as_ref()
                .and_then(|v| v.get("params"))
                .cloned()
                .or(raw_args);
            tools::intention_unified::execute(storage, cognitive, params).await
        }
        "codebase" => {
            let params = raw_args
                .as_ref()
                .and_then(|v| v.get("params"))
                .cloned()
                .or(raw_args);
            tools::codebase_unified::execute(
                storage,
                cognitive,
                &vestige_core::OutputConfig::default(),
                params,
            )
            .await
        }
        "project" => {
            let action = if args.write { "write" } else { "preview" };
            let format = args.format.unwrap_or_else(|| "claude-md".to_string());
            let target_path = args.path.unwrap_or_else(|| "CLAUDE.md".to_string());
            let mut payload = json!({
                "action": action,
                "format": format,
                "path": target_path,
                "confirm": args.confirm,
                "min_retention": args.min_retention,
                "max_items": args.max_items,
            });
            if let Some(root) = args.root.or(args.cwd)
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("root".to_string(), Value::String(root));
            }
            tools::project::execute(storage, Some(payload)).await
        }
        other => Err(format!(
            "unknown session action '{other}'; use start, status, set_intention, check_intentions, complete_intention, or project"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn status_action_forwards_scope_all_scopes_and_limit_to_focusing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage = crate::strata_memory::open(dir.path()).expect("open strata store");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));

        let scoped = execute(
            &storage,
            &cognitive,
            Some(json!({
                "action": "status",
                "view": "focusing",
                "scope": "direct-caller-scope",
                "limit": 3
            })),
        )
        .await
        .expect("scoped focusing status succeeds");
        assert_eq!(scoped["view"], "focusing");
        assert_eq!(scoped["scope"], "direct-caller-scope");

        let all = execute(
            &storage,
            &cognitive,
            Some(json!({
                "action": "status",
                "view": "focusing",
                "all_scopes": true,
                "limit": 2
            })),
        )
        .await
        .expect("all_scopes focusing status succeeds");
        assert_eq!(all["view"], "focusing");
        assert!(all["scope"].is_null());
    }

    #[tokio::test]
    async fn project_action_forwards_root_and_cwd_to_project_tool() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = tempfile::tempdir().expect("repo tempdir");
        let storage = crate::strata_memory::open(dir.path()).expect("open strata store");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));

        let via_root = execute(
            &storage,
            &cognitive,
            Some(json!({
                "action": "project",
                "format": "claude-md",
                "root": repo.path().display().to_string(),
                "write": false
            })),
        )
        .await
        .expect("project with explicit root succeeds");
        assert!(via_root.is_object(), "{via_root}");

        let via_cwd = execute(
            &storage,
            &cognitive,
            Some(json!({
                "action": "project",
                "format": "claude-md",
                "cwd": repo.path().display().to_string(),
                "write": false
            })),
        )
        .await
        .expect("project with cwd fallback succeeds");
        assert!(via_cwd.is_object(), "{via_cwd}");
    }
}
