use super::{
    CallToolRequest, CallToolResult, JsonRpcError, JsonRpcRequest, LEGACY_PROTOCOL_VERSIONS,
    SUPPORTED_PROTOCOL_VERSIONS, ToolResultContent, Value, json, tools, withheld_call_in,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Era {
    LegacyHandshake,
    LegacyDeclared,
    Modern,
}

pub(super) const META_PROTOCOL_VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";

pub(super) const META_CLIENT_CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";

pub(super) const META_SERVER_INFO_KEY: &str = "io.modelcontextprotocol/serverInfo";

pub(super) const DISCOVER_TTL_MS: u64 = 3_600_000;

pub(super) fn request_era(request: &JsonRpcRequest) -> Era {
    if request.method == "initialize" {
        return Era::LegacyHandshake;
    }
    let meta = request.params.as_ref().and_then(|p| p.get("_meta"));
    match meta
        .and_then(|m| m.get(META_PROTOCOL_VERSION_KEY))
        .and_then(Value::as_str)
    {
        None if meta.is_some_and(|m| m.get(META_CLIENT_CAPABILITIES_KEY).is_some()) => Era::Modern,
        None => Era::LegacyHandshake,
        Some(v) if LEGACY_PROTOCOL_VERSIONS.contains(&v) => Era::LegacyDeclared,
        Some(_) => Era::Modern,
    }
}

pub(super) fn validate_modern_meta(request: &JsonRpcRequest) -> Result<String, JsonRpcError> {
    let meta = request
        .params
        .as_ref()
        .and_then(|p| p.get("_meta"))
        .unwrap_or(&Value::Null);
    let version = meta
        .get(META_PROTOCOL_VERSION_KEY)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            JsonRpcError::invalid_params(
                "modern requests must carry a string _meta['io.modelcontextprotocol/protocolVersion']",
            )
        })?;
    if request.method != "server/discover" && meta.get(META_CLIENT_CAPABILITIES_KEY).is_none() {
        return Err(JsonRpcError::invalid_params(
            "modern requests must carry _meta['io.modelcontextprotocol/clientCapabilities']",
        ));
    }
    if !SUPPORTED_PROTOCOL_VERSIONS.contains(&version) {
        return Err(JsonRpcError::unsupported_protocol_version(version));
    }
    Ok(version.to_string())
}

pub(super) fn decorate_modern_result(result: &mut Value) {
    let receipt_id = result
        .get("structuredContent")
        .and_then(|sc| sc.get("receiptId"))
        .and_then(Value::as_str)
        .map(String::from);
    let Some(object) = result.as_object_mut() else {
        return;
    };
    object
        .entry("resultType".to_string())
        .or_insert_with(|| json!("complete"));
    let meta = object
        .entry("_meta".to_string())
        .or_insert_with(|| json!({}));
    if let Some(meta_object) = meta.as_object_mut() {
        meta_object
            .entry(META_SERVER_INFO_KEY.to_string())
            .or_insert_with(|| json!({"name": "vestige", "version": env!("CARGO_PKG_VERSION")}));
        if let Some(receipt_id) = receipt_id {
            meta_object
                .entry("ui".to_string())
                .or_insert_with(|| json!({"resourceUri": crate::resources::receipt_card::resource_uri(&receipt_id)}));
        }
    }
}

pub(super) fn attach_cache_hints(value: &mut Value, era: Era, ttl_ms: u64) {
    if era != Era::LegacyDeclared
        && let Some(object) = value.as_object_mut()
    {
        object.insert("ttlMs".to_string(), json!(ttl_ms));
        object.insert("cacheScope".to_string(), json!("private"));
    }
}

pub(super) fn call_tool_json(
    content: Value,
    is_error: bool,
    extra_text: Option<String>,
) -> Result<Value, JsonRpcError> {
    let mut items = vec![ToolResultContent {
        content_type: "text".to_string(),
        text: content.to_string(),
    }];
    if let Some(badge) = extra_text {
        items.push(ToolResultContent {
            content_type: "text".to_string(),
            text: badge,
        });
    }
    serde_json::to_value(CallToolResult {
        content: items,
        structured_content: Some(content),
        is_error: Some(is_error),
    })
    .map_err(|e| JsonRpcError::internal_error(&e.to_string()))
}

pub(super) fn call_tool_error(msg: impl Into<Value>) -> Result<Value, JsonRpcError> {
    call_tool_json(json!({ "error": msg.into() }), true, None)
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "tool execute handlers accept Option<Value> directly"
)]
pub(super) fn with_action(args: Option<Value>, action: &str) -> Option<Value> {
    match args {
        Some(mut new_args) => {
            if let Some(obj) = new_args.as_object_mut() {
                obj.insert("action".to_string(), json!(action));
            }
            Some(new_args)
        }
        None => Some(json!({ "action": action })),
    }
}

pub(super) const STRATA_WITHHELD_TOOLS: &[&str] = &["purge", "delete_knowledge"];

pub(super) const STRATA_WITHHELD_ACTIONS: &[(&str, &str, Option<&str>)] = &[
    ("memory", "purge", None),
    ("memory", "delete", None),
    ("blast_radius", "retire", None),
    (
        "dedup",
        "plan_merge",
        Some("merge planning needs embeddings, which 4.0 removed"),
    ),
    (
        "dedup",
        "plan_supersede",
        Some("supersede planning needs embeddings, which 4.0 removed"),
    ),
    (
        "dedup",
        "apply",
        Some("there are no merge or supersede plans without embeddings"),
    ),
    (
        "dedup",
        "verdict",
        Some("reconsolidation verdicts need embeddings, which 4.0 removed"),
    ),
    (
        "dedup",
        "protect",
        Some("the Strata log has no protect flag yet"),
    ),
    (
        "receipt",
        "save_walk",
        Some("walk receipts are not recorded on a Strata log yet"),
    ),
    (
        "maintain",
        "consolidate",
        Some(tools::unavailable::CONSOLIDATE_NOOP),
    ),
    (
        "maintain",
        "restore",
        Some(
            "Strata backups are directory copies; stop Vestige and copy a backup's log/ into the data directory",
        ),
    ),
];

pub(super) fn strata_withheld_call(tool: &str, arguments: Option<&Value>) -> Option<String> {
    withheld_call_in(STRATA_WITHHELD_ACTIONS, tool, arguments)
}

pub(super) fn unified_operation(request: &CallToolRequest) -> Result<CallToolRequest, String> {
    let mut name = request.name.clone();
    let mut args = request.arguments.clone();
    let action = args
        .as_ref()
        .and_then(|a| a.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let nested = match (name.as_str(), action) {
        ("session", "reflex") => Some("reflex"),
        ("session", "intention") => Some("intention"),
        ("session", "codebase") => Some("codebase"),
        ("fossilize", "backfill") => Some("backfill"),
        ("curate", "memory") => Some("memory"),
        ("curate", "graph") => Some("graph"),
        ("curate", "ghostlink") => Some("ghostlink"),
        ("curate", "dream") => Some("dream"),
        ("curate", "maintain") => Some("maintain"),
        _ => None,
    };
    if let Some(target) = nested {
        let raw = args
            .as_ref()
            .ok_or_else(|| format!("{} action={action} requires object 'params'", request.name))?;
        let mut params = raw
            .get("params")
            .filter(|p| p.is_object())
            .cloned()
            .ok_or_else(|| format!("{} action={action} requires object 'params'", request.name))?;
        if raw
            .as_object()
            .is_some_and(|obj| obj.keys().any(|k| k != "action" && k != "params"))
        {
            return Err(format!(
                "{} action={action} takes only action and params; put operation fields inside params",
                request.name
            ));
        }
        tools::compact::unfold_arguments(target, &mut params);
        name = target.into();
        args = Some(params);
    } else if name == "session"
        && action == "start"
        && args
            .as_ref()
            .is_some_and(tools::session_unified::uses_context_packet)
    {
        name = "session_start".into();
        if let Some(obj) = args.as_mut().and_then(Value::as_object_mut) {
            obj.remove("action");
        }
    } else if name == "session"
        && args
            .as_ref()
            .is_none_or(|a| a.get("action").is_none_or(|v| v.is_null() || v == "status"))
        && args.as_ref().is_none_or(|a| {
            let vw = a.get("view").and_then(Value::as_str);
            vw != Some("tools") && vw != Some("memory_prs")
        })
    {
        name = "memory_status".into();
        let raw = args.get_or_insert_with(|| json!({}));
        let Some(obj) = raw.as_object_mut() else {
            return Err("arguments must be a JSON object".into());
        };
        obj.remove("action");
        if obj.get("view").is_none() || obj.get("view").and_then(Value::as_str) == Some("system") {
            obj.insert("view".into(), json!("health"));
        }
    }
    Ok(CallToolRequest {
        name,
        arguments: args,
    })
}
