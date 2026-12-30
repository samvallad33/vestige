use super::{
    CallToolRequest, JsonRpcError, STRATA_WITHHELD_ACTIONS, STRATA_WITHHELD_TOOLS, ToolAnnotations,
    ToolDescription, Value, json, tools,
};

pub(super) fn is_hook_scoped_request(request: &CallToolRequest) -> bool {
    let args = request.arguments.as_ref();
    let action = args
        .and_then(|a| a.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("");
    match (request.name.as_str(), action) {
        ("session", "start") => args.is_some_and(tools::session_unified::uses_context_packet),
        ("session_start", _) => args.is_some_and(|a| {
            a.get("memory_hook").is_some()
                || a.get("format").and_then(Value::as_str) == Some("capsule")
        }),
        ("curate", "maintain") => {
            args.and_then(|a| a.pointer("/params/action"))
                .and_then(Value::as_str)
                == Some("backup")
        }
        ("recall", _) | ("session", "reflex") | ("maintain", "backup") => true,
        _ => false,
    }
}

pub(super) fn is_hook_scoped_operation(operation: &CallToolRequest) -> bool {
    let args = operation.arguments.as_ref();
    match operation.name.as_str() {
        "recall" | "reflex" => true,
        "session_start" => args.is_some_and(|a| {
            a.get("memory_hook").is_some()
                || a.get("format").and_then(Value::as_str) == Some("capsule")
        }),
        "maintain" => args.and_then(|a| a.get("action")).and_then(Value::as_str) == Some("backup"),
        _ => false,
    }
}

pub(super) fn graph_family_action(tool: &str, arguments: Option<&Value>) -> Option<String> {
    match tool {
        "ghostlink" => tools::ghostlink::graph_action_for(arguments),
        "graph" | "composed_graph" => arguments
            .and_then(|a| a.get("action"))
            .and_then(Value::as_str)
            .map(str::to_string),
        _ => None,
    }
}

pub(super) fn withheld_call_in(
    table: &[(&str, &str, Option<&str>)],
    tool: &str,
    arguments: Option<&Value>,
) -> Option<String> {
    let field = |name: &str| arguments.and_then(|a| a.get(name)).and_then(Value::as_str);
    if let Some(action) = graph_family_action(tool, arguments) {
        let (_, _, why) = table
            .iter()
            .find(|(n, w, _)| *n == "graph" && *w == action)?;
        return Some(match why {
            None => crate::strata_memory::withheld_message(&format!("{tool} '{action}'")),
            Some(why) => tools::unavailable::withheld_in_4_0(&format!("{tool} '{action}'"), why),
        });
    }
    if STRATA_WITHHELD_TOOLS.contains(&tool) {
        return Some(crate::strata_memory::withheld_message(tool));
    }
    if tool == "memory_status"
        && field("view") == Some("changelog")
        && arguments.and_then(|a| a.get("memory_id")).is_some()
    {
        return Some(
            "unavailable_in_4_0: memory_status changelog for one memory_id is not available on Strata in Vestige 4.0: a Strata log does not record per-memory state transitions. Use memory_status view='provenance' with memoryId, or receipt get, for that memory's recorded history.".to_string(),
        );
    }
    let action = field("action")?;
    if tool == "maintain" && action == "export" && field("format") == Some("portable") {
        return Some(
            "unavailable_in_4_0: maintain export format 'portable' is not written from a Strata log yet; use format 'json' or 'jsonl'.".to_string(),
        );
    }
    let (_, _, why) = table.iter().find(|(n, w, _)| *n == tool && *w == action)?;
    Some(match why {
        None => crate::strata_memory::withheld_message(&format!("{tool} action '{action}'")),
        Some(why) => tools::unavailable::withheld_in_4_0(&format!("{tool} action '{action}'"), why),
    })
}

pub(super) fn withhold_on_strata(tools: &mut Vec<ToolDescription>) {
    tools.retain(|t| !STRATA_WITHHELD_TOOLS.contains(&t.name.as_str()));
    for tool in tools.iter_mut() {
        let removed = strip_withheld_actions(&tool.name, &mut tool.input_schema);
        if tool.name == "recall" {
            tool.description = Some(
                "Requires an exact id or handle (full memory id, unique 8+ char prefix, or exact tag such as file:<path> or op-receipt-<digest>). Free-text search is not supported.".to_string(),
            );
            if let Some(props) = tool
                .input_schema
                .pointer_mut("/properties")
                .and_then(Value::as_object_mut)
            {
                for f in [
                    "source",
                    "filters",
                    "context_topics",
                    "depth",
                    "topic",
                    "since",
                    "min_trust",
                ] {
                    props.remove(f);
                }
            }
        } else if !removed.is_empty() {
            let note = format!(" Withheld on Strata in 4.0: {}.", removed.join(", "));
            tool.description = tool.description.take().map(|text| text + &note);
        }
    }
}

pub(super) fn strip_withheld_actions(tool: &str, schema: &mut Value) -> Vec<&'static str> {
    strip_withheld_in(STRATA_WITHHELD_ACTIONS, tool, schema)
}

pub(super) fn strip_withheld_in(
    table: &[(&str, &'static str, Option<&str>)],
    tool: &str,
    schema: &mut Value,
) -> Vec<&'static str> {
    if tool == "ghostlink" {
        let withheld: Vec<&'static str> = table
            .iter()
            .filter(|(n, _, _)| *n == "graph")
            .map(|(_, a, _)| *a)
            .collect();
        let mut removed = Vec::new();
        for (selector, pointer) in [
            ("mode", "/properties/mode/enum"),
            ("view", "/properties/view/enum"),
            ("kind", "/properties/kind/enum"),
        ] {
            if let Some(values) = schema.pointer_mut(pointer).and_then(Value::as_array_mut) {
                values.retain(|value| {
                    let Some(v) = value.as_str() else { return true };
                    let action = if selector == "mode" {
                        tools::ghostlink::graph_action_for(Some(&json!({ "mode": v })))
                    } else {
                        Some(v.to_string())
                    };
                    match action.and_then(|a| withheld.iter().find(|w| **w == a).copied()) {
                        Some(hit) => {
                            removed.push(hit);
                            false
                        }
                        None => true,
                    }
                });
            }
        }
        return removed;
    }
    let withheld: Vec<&'static str> = table
        .iter()
        .filter(|(n, _, _)| *n == tool)
        .map(|(_, a, _)| *a)
        .collect();
    if let Some(values) = schema
        .pointer_mut("/properties/action/enum")
        .and_then(Value::as_array_mut)
    {
        values.retain(|v| v.as_str().is_none_or(|s| !withheld.contains(&s)));
    }
    if tool == "memory"
        && let Some(desc) = schema.pointer_mut("/properties/action/description")
    {
        *desc = json!(
            "'get', 'get_batch' (ids), 'state', 'promote' / 'demote' (demote never deletes), 'edit' (admit a successor, retire the previous node). Erasure is withheld on Strata in 4.0."
        );
    }
    if tool == "recall"
        && let Some(desc) = schema.pointer_mut("/properties/mode/description")
    {
        *desc = json!("'lookup' (default). 'reason'/'contradictions': similarity_disabled.");
    }
    if tool == "maintain"
        && let Some(formats) = schema
            .pointer_mut("/properties/format/enum")
            .and_then(Value::as_array_mut)
    {
        formats.retain(|v| v != "portable");
    }
    withheld
}

pub(super) fn describe_full_schema_for_strata(tool: &str, schema: &mut Value) {
    let text = match tool {
        "maintain" => {
            "Store-wide maintenance: dream and dream_compile (replay recorded edges; no memory row is rewritten), gc (lists nothing and deletes nothing on Strata), importance_score (id: a count of recorded edges and reviews, never a text score), backup, export. Inspect the selected action's schema. Export uses since; start/end are unsupported."
        }
        "dedup" => {
            "'scan' (default, read-only): exact-equality duplicate clusters. 'undo': reverse an operation_id, or list the reflog. 'tag_rename' / 'tag_merge': preview-token gated. 'policy': thresholds."
        }
        _ => return,
    };
    if let Some(description) = schema.pointer_mut("/properties/action/description") {
        *description = json!(text);
    }
}

pub(super) fn reject_unknown_cursor(params: Option<&Value>) -> Result<(), JsonRpcError> {
    match params.and_then(|p| p.get("cursor")) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s.is_empty() => Ok(()),
        Some(_) => Err(JsonRpcError::invalid_params(
            "unknown pagination cursor: this server returns a single page and never issues one",
        )),
    }
}

pub(super) fn trace_enabled() -> bool {
    static TRACE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE_ENABLED.get_or_init(|| {
        std::env::var("VESTIGE_TRACE")
            .ok()
            .as_deref()
            .is_none_or(|v| {
                let v = v.trim();
                !(v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
                    || v.eq_ignore_ascii_case("no")
                    || v == "0")
            })
    })
}

pub(super) fn log_level_rank(level: &str) -> Option<usize> {
    [
        "debug",
        "info",
        "notice",
        "warning",
        "error",
        "critical",
        "alert",
        "emergency",
    ]
    .iter()
    .position(|item| *item == level)
}

pub(super) fn build_tool(
    name: &str,
    title: &str,
    hints: (bool, bool, bool, bool),
    description: &str,
    schema: &Value,
) -> ToolDescription {
    let mut input_schema = tools::compact::of(schema);
    if matches!(name, "remember" | "recall" | "causal_walk")
        && let Some(src_props) = schema.get("properties").and_then(Value::as_object)
        && let Some(dst_props) = input_schema
            .pointer_mut("/properties")
            .and_then(Value::as_object_mut)
    {
        for (prop_name, prop_val) in src_props {
            if let Some(desc) = prop_val.get("description").and_then(Value::as_str)
                && let Some(dst_obj) = dst_props.get_mut(prop_name).and_then(Value::as_object_mut)
                && !dst_obj.contains_key("description")
            {
                let clipped: String = desc.chars().take(160).collect();
                dst_obj.insert("description".to_string(), Value::String(clipped));
            }
        }
        if name == "causal_walk" {
            for hidden in ["expected_id", "oracle_cmd", "max_hunks"] {
                dst_props.remove(hidden);
            }
        }
    }
    if name == "remember"
        && let Some(content_desc) = schema.pointer("/properties/content/description").cloned()
        && let Some(target_content) = input_schema
            .pointer_mut("/properties/content")
            .and_then(Value::as_object_mut)
    {
        target_content.insert("description".to_string(), content_desc);
    }
    if name == "recall"
        && let Some(root_desc) = schema.get("description").cloned()
        && let Some(target_root) = input_schema.as_object_mut()
    {
        target_root.insert("description".to_string(), root_desc);
    }
    let mut td = ToolDescription {
        name: name.to_string(),
        title: Some(title.to_string()),
        annotations: Some(ToolAnnotations {
            read_only_hint: hints.0,
            destructive_hint: hints.1,
            idempotent_hint: hints.2,
            open_world_hint: hints.3,
        }),
        description: Some(description.to_string()),
        input_schema,
        ..Default::default()
    };
    if name == "recall" {
        td.output_schema = Some(json!({
            "type": "object",
            "properties": {
                "handle": {"type": "string"},
                "kind": {"type": "string"},
                "exact": {"type": "boolean"},
                "nodes": {"type": "array"},
                "neighbors": {"type": "array"},
                "candidates": {"type": "array"},
                "results": {"type": "array"},
                "query": {"type": "string"},
                "discovered_handles": {"type": "array"}
            }
        }));
        td.meta = Some(json!({ "ui": { "resourceUri": "ui://vestige/receipt/{id}" } }));
    }
    td
}
