//! `session` MCP tool — Boot, Intentions, Status & Projection.

use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;

use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::{OutputConfig, ReviewMode, Storage};

use crate::cognitive::CognitiveEngine;
use crate::tools;

pub(crate) fn embedded_schema(mut schema: Value, pointer: &str) -> Value {
    fn visit(value: &mut Value, pointer: &str) {
        match value {
            Value::Object(object) => {
                if let Some(Value::String(reference)) = object.get_mut("$ref")
                    && let Some(rest) = reference.strip_prefix('#')
                    && (rest.is_empty() || rest.starts_with('/'))
                {
                    *reference = format!("#{pointer}{rest}");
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
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"params": embedded_schema(params_schema, &ptr)}, "required": ["params"]}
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
            "params": {"type": "object", "description": "For reflex, intention, or codebase: the complete operation payload, including its own action. Full per-action schemas are available through session status view=tools tool=session."},
            "cwd": {"type": "string", "description": "Current working directory for session start or projection."},
            "root": {"type": "string", "description": "For 'project': repository root directory."},
            "repo_tag": {"type": "boolean", "default": false, "description": "For 'start': also resolve repository name tag."},
            "view": {"type": "string", "enum": ["system", "health", "tools", "provenance", "changelog"], "description": "For 'status': detail view to return (default: system)."},
            "tool": {"type": "string", "description": "For status view tools: exact advertised tool whose full schema to inspect."},
            "intention": {"type": "string", "description": "For 'set_intention': what you intend to do."},
            "id": {"type": "string", "description": "For 'complete_intention': intention id."},
            "format": {"type": "string", "enum": ["claude-md", "memory-md"], "default": "claude-md", "description": "For 'project': format of rule fence."},
            "path": {"type": "string", "description": "For 'project': target rule file path (e.g. CLAUDE.md)."},
            "write": {"type": "boolean", "default": false, "description": "For 'project': apply write directly if true, preview if false."},
            "confirm": {"type": "boolean", "default": true, "description": "For 'project' write: confirm changes."},
            "min_retention": {"type": "number", "default": 0.3, "description": "For 'project': min retention threshold."},
            "max_items": {"type": "integer", "default": 60, "description": "Max items to project or return."}
        }
    });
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
            json!({"type": "string", "description": "For memory_prs: native review status filter."}),
        );
        props.insert(
            "limit".to_string(),
            json!({"type": "integer", "minimum": 1, "maximum": 500, "description": "For status views: memory_prs max rows (default 100, max 500), focusing titration cap (default 8, max 50), timeline/stats (default 50, max 200), changelog (default 20, max 100)."}),
        );
        if let Some(hook_props) = props
            .get_mut("memory_hook")
            .and_then(Value::as_object_mut)
            .and_then(|m| m.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            for field in ["session", "host", "event", "source", "cwd"] {
                hook_props.insert(field.to_string(), json!({"type": "string"}));
            }
        }
    }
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

pub(crate) fn uses_context_packet(args: &Value) -> bool {
    if [
        "memory_hook",
        "context",
        "include_status",
        "include_intentions",
        "include_predictions",
        "queries",
        "token_budget",
        "changed_files",
        "changedFiles",
    ]
    .iter()
    .any(|field| args.get(*field).is_some())
    {
        return true;
    }
    args.get("action")
        .is_none_or(|v| v.is_null() || v.as_str() == Some("start"))
        && args
            .get("format")
            .and_then(Value::as_str)
            .is_some_and(|f| matches!(f, "capsule" | "full"))
}

#[allow(dead_code, reason = "retired session MCP view")]
#[allow(dead_code, reason = "retired session MCP view")]
pub(crate) fn memory_prs(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return Ok(json!({
            "total": 0,
            "pendingCount": 0,
            "mode": ReviewMode::Fast.as_str(),
            "prs": [],
            "available": false,
            "reason": "Memory PR review is not available on a Strata log in Vestige 4.0. Every write passes the log's gate and leaves a receipt instead."
        }));
    }
    let raw_limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(100)
        .clamp(1, 500);
    let limit = usize::try_from(raw_limit).unwrap_or(100);
    let status = args
        .get("status")
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    let prs = storage
        .list_memory_prs(status, limit)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "total": prs.len(),
        "pendingCount": storage.count_pending_memory_prs().unwrap_or(0),
        "mode": crate::trace_recorder::read_review_mode(storage).as_str(),
        "prs": prs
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

impl Default for SessionArgs {
    fn default() -> Self {
        Self {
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
        }
    }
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
        None => SessionArgs::default(),
    };

    match args.action.as_str() {
        "start" => {
            let cwd_path = args.cwd.as_deref().map(Path::new);
            let fallback = std::env::current_dir().ok();
            let effective_cwd = cwd_path
                .or(fallback.as_deref())
                .unwrap_or_else(|| Path::new("."));
            let start_scope = raw_args
                .as_ref()
                .and_then(|v| v.get("scope"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut tags = crate::rules_hook::rule_tags(effective_cwd, args.repo_tag);
            let mut resolved = Vec::with_capacity(tags.len());
            for tag in &tags {
                let mut recall_args = json!({"handle": tag});
                if let Some(sc) = start_scope
                    && let Some(obj) = recall_args.as_object_mut()
                {
                    obj.insert("scope".to_string(), json!(sc));
                }
                let val = tools::recall::execute(
                    storage,
                    cognitive,
                    &OutputConfig::default(),
                    Some(recall_args),
                )
                .await
                .unwrap_or_default();
                resolved.push((tag.clone(), crate::rules_hook::nodes_from_recall(&val)));
            }
            for extra in crate::rules_hook::EXTRA_AUTHORITY_TAGS {
                if tags.iter().any(|t| t == extra) {
                    continue;
                }
                let mut recall_args = json!({"handle": extra});
                if let Some(sc) = start_scope
                    && let Some(obj) = recall_args.as_object_mut()
                {
                    obj.insert("scope".to_string(), json!(sc));
                }
                let val = tools::recall::execute(
                    storage,
                    cognitive,
                    &OutputConfig::default(),
                    Some(recall_args),
                )
                .await
                .unwrap_or_default();
                let nodes = crate::rules_hook::nodes_from_recall(&val);
                if !nodes.is_empty() {
                    tags.push((*extra).to_string());
                    resolved.push(((*extra).to_string(), nodes));
                }
            }
            let context = crate::rules_hook::render_context_with_data_dir(
                &resolved,
                "startup",
                crate::rules_hook::Limits {
                    max_items: args
                        .max_items
                        .unwrap_or(crate::rules_hook::DEFAULT_MAX_ITEMS),
                    max_bytes: crate::rules_hook::DEFAULT_MAX_BYTES,
                },
                Some(storage.data_dir()),
            );
            let mut out = json!({
                "action": "start",
                "cwd": effective_cwd.display().to_string(),
                "resolved_tags": tags,
                "context": context,
            });
            if let Ok(inv) =
                crate::cognitive_kernel::build_focusing_inventory(storage.as_ref(), start_scope, 4)
                && let Some(obj) = out.as_object_mut()
            {
                obj.insert(
                    "focusing_space".to_string(),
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
                    }),
                );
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
                &OutputConfig::default(),
                Some(Value::Object(forwarded)),
            )
            .await
        }
        "set_intention" => {
            let desc = args.intention.ok_or("set_intention requires 'intention'")?;
            tools::intention_unified::execute(
                storage,
                cognitive,
                Some(json!({"action": "set", "description": desc})),
            )
            .await
        }
        "check_intentions" => {
            tools::intention_unified::execute(storage, cognitive, Some(json!({"action": "check"})))
                .await
        }
        "complete_intention" => {
            let id = args.id.ok_or("complete_intention requires 'id'")?;
            tools::intention_unified::execute(
                storage,
                cognitive,
                Some(json!({"action": "update", "status": "complete", "id": id})),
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
            tools::codebase_unified::execute(storage, cognitive, &OutputConfig::default(), params)
                .await
        }
        "project" => {
            let mut payload = json!({
                "action": if args.write { "write" } else { "preview" },
                "format": args.format.unwrap_or_else(|| "claude-md".to_string()),
                "path": args.path.unwrap_or_else(|| "CLAUDE.md".to_string()),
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
