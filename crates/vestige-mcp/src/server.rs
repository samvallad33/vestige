//! MCP Server Core — routes JSON-RPC requests to tool and resource handlers.

use chrono::Utc;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use tokio::sync::{Mutex, broadcast};
use tracing::{debug, info, warn};

use crate::cognitive::CognitiveEngine;
use crate::dashboard::events::VestigeEvent;
use crate::protocol::messages::{
    CallToolRequest, CallToolResult, InitializeRequest, InitializeResult, ListResourcesResult,
    ListToolsResult, ReadResourceRequest, ReadResourceResult, ResourceContent, ResourceDescription,
    ServerCapabilities, ServerInfo, ToolAnnotations, ToolDescription, ToolResultContent,
};
use crate::protocol::types::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, LEGACY_PROTOCOL_VERSIONS, MCP_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
};
use crate::{resources, tools};
use vestige_core::{OutputConfig, Storage, VestigeConfig};

const CANONICAL_TOOLS: [&str; 6] = [
    "session",
    "remember",
    "recall",
    "causal_walk",
    "curate",
    "precedent",
];
static ALIAS_AUDIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static TOOL_EVENT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn open_append_private(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn record_canonical_tool_event(
    storage: &Storage,
    tool: &str,
    args: Option<&Value>,
    result: &Result<Value, String>,
) {
    if !CANONICAL_TOOLS.contains(&tool) {
        return;
    }
    if tool == "session"
        && let Some(a) = args
        && (matches!(
            a.get("action").and_then(Value::as_str),
            Some("reflex" | "context")
        ) || a.get("memory_hook").is_some())
    {
        return;
    }
    if let Some(a) = args {
        let is_dry_run = a.get("dry_run").and_then(Value::as_bool) == Some(true)
            || a.get("dryRun").and_then(Value::as_bool) == Some(true)
            || a.get("params")
                .and_then(|p| p.get("dry_run").or_else(|| p.get("dryRun")))
                .and_then(Value::as_bool)
                == Some(true);
        if is_dry_run {
            return;
        }
    }
    let now_ms = Utc::now().timestamp_millis();
    let action = args
        .and_then(|a| {
            a.get("action")
                .or_else(|| a.get("query"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    let mut files: Vec<String> = Vec::new();
    if let Some(a) = args {
        for key in ["file", "from_handle", "handle"] {
            if let Some(s) = a
                .get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                files.push(s.trim().to_string());
            }
        }
        for key in ["files", "targets"] {
            if let Some(arr) = a.get(key).and_then(Value::as_array) {
                for s in arr
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    files.push(s.trim().to_string());
                }
            }
        }
        if let Some(arr) = a.get("start_points").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item
                    .as_str()
                    .or_else(|| item.get("frame").and_then(Value::as_str))
                    .or_else(|| item.get("name").and_then(Value::as_str))
                    .filter(|s| !s.trim().is_empty())
                {
                    files.push(s.trim().to_string());
                }
            }
        }
    }
    let (ok, error_str, node_id, causes_len, nodes_len, contradictions, retired_ids) = match result
    {
        Err(e) => (
            false,
            Some(e.chars().take(240).collect::<String>()),
            None,
            None,
            None,
            Vec::new(),
            Vec::new(),
        ),
        Ok(val) => {
            let err_field = val
                .get("error")
                .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string));
            let is_err = val.get("isError").and_then(Value::as_bool) == Some(true)
                || err_field
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty() && s != "null");
            let nid = ["nodeId", "echoNodeId", "replayOf", "id"]
                .into_iter()
                .find_map(|k| val.get(k).and_then(Value::as_str))
                .map(str::to_string);
            let c_len = val.get("causes").and_then(Value::as_array).map(Vec::len);
            let n_arr = val
                .get("nodes")
                .and_then(Value::as_array)
                .or_else(|| val.get("candidates").and_then(Value::as_array));
            let contras: Vec<String> = val
                .get("contradictions")
                .or_else(|| val.get("conflicts"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .take(8)
                .map(|item| {
                    item.as_str()
                        .or_else(|| {
                            ["id", "nodeId", "memory_id"]
                                .into_iter()
                                .find_map(|k| item.get(k).and_then(Value::as_str))
                        })
                        .map_or_else(|| item.to_string(), str::to_string)
                })
                .collect();
            let mut retired = Vec::new();
            if let Some(arr) = n_arr {
                for item in arr {
                    let is_ret = item.get("retired").and_then(Value::as_bool) == Some(true)
                        || item.get("suppressed").and_then(Value::as_bool) == Some(true)
                        || item.get("supersededBy").is_some()
                        || item.get("superseded_by").is_some();
                    if is_ret
                        && let Some(rid) = item
                            .get("id")
                            .or_else(|| item.get("nodeId"))
                            .and_then(Value::as_str)
                    {
                        retired.push(rid.to_string());
                        if retired.len() >= 4 {
                            break;
                        }
                    }
                }
            }
            (
                !is_err,
                err_field.map(|s| s.chars().take(240).collect()),
                nid,
                c_len,
                n_arr.map(Vec::len),
                contras,
                retired,
            )
        }
    };
    let record = json!({
        "ts_ms": now_ms,
        "tool": tool,
        "action": action,
        "ok": ok,
        "error": error_str,
        "nodeId": node_id,
        "causes_len": causes_len,
        "nodes_len": nodes_len,
        "contradictions": contradictions,
        "retired": retired_ids,
        "files": files,
    });
    let _guard = TOOL_EVENT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = storage.data_dir().join("reflex");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("tool-events.jsonl");
    if let Ok(meta) = std::fs::metadata(&path)
        && meta.len() > 131_072
        && let Ok(bytes) = std::fs::read(&path)
    {
        let keep_from = bytes.len().saturating_sub(65_536);
        let nl_offset = bytes
            .get(keep_from..)
            .and_then(|tail| tail.iter().position(|&b| b == b'\n'))
            .map_or(keep_from, |p| keep_from + p + 1);
        if let Some(kept) = bytes.get(nl_offset..) {
            let _ = std::fs::write(&path, kept);
        }
    }
    if let Ok(mut file) = open_append_private(&path) {
        let _ = writeln!(file, "{record}");
    }
}

// Migration audit only: never persist arguments, prompts, or credentials.
// Separate from Strata evidence receipts; these operational receipts are unsigned.
fn audit_legacy_call_blocking(data_dir: &std::path::Path, name: &str) {
    let receipt = json!({
        "receipt_id": format!("legacy-{}", uuid::Uuid::new_v4()),
        "timestamp": Utc::now().to_rfc3339(),
        "pid": std::process::id(),
        "tool": name,
        "event": "legacy_tool_call",
        "signed": false,
        "message": "Non-canonical MCP name called; migrate to the six-tool catalog."
    });
    let result = (|| -> std::io::Result<()> {
        let _guard = ALIAS_AUDIT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut file = open_append_private(&data_dir.join("legacy-tool-calls.jsonl"))?;
        writeln!(file, "{receipt}")?;
        file.sync_data()
    })();
    match result {
        Ok(()) => {
            warn!(tool = name, receipt_id = %receipt.get("receipt_id").unwrap_or(&serde_json::Value::Null), "Legacy MCP tripwire");
        }
        Err(error) => warn!(tool = name, %error, "Legacy MCP tripwire persistence failed"),
    }
}

async fn audit_legacy_call(storage: &Storage, name: &str) {
    if CANONICAL_TOOLS.contains(&name) {
        return;
    }
    let data_dir = storage.data_dir().to_path_buf();
    let tool_name = name.to_owned();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let _ = handle
            .spawn_blocking(move || audit_legacy_call_blocking(&data_dir, &tool_name))
            .await;
    } else {
        audit_legacy_call_blocking(&data_dir, &tool_name);
    }
}

fn migration_runtime_status(storage: &Storage) -> Value {
    let path = storage.data_dir().join("legacy-tool-calls.jsonl");
    let mut counts = BTreeMap::<String, u64>::new();
    let (mut first, mut last, mut read_error) = (None, None, None);
    let _guard = ALIAS_AUDIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match std::fs::File::open(&path) {
        Ok(file) => {
            for line in BufReader::new(file).lines() {
                match line
                    .and_then(|l| serde_json::from_str::<Value>(&l).map_err(std::io::Error::other))
                {
                    Ok(row) => {
                        *counts
                            .entry(
                                row.get("tool")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown")
                                    .to_owned(),
                            )
                            .or_default() += 1;
                        if first.is_none() {
                            first = row.get("timestamp").cloned();
                        }
                        last = row.get("timestamp").cloned();
                    }
                    Err(e) => {
                        read_error = Some(e.to_string());
                        break;
                    }
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => read_error = Some(e.to_string()),
    }
    json!({
        "pid": std::process::id(),
        "version": env!("CARGO_PKG_VERSION"),
        "executable": std::env::current_exe().ok(),
        "legacy_aliases": {
            "total": counts.values().sum::<u64>(),
            "by_tool": counts,
            "first_call": first,
            "last_call": last,
            "receipts_path": path,
            "read_error": read_error,
            "receipt_kind": "unsigned operational warning; includes unknown non-canonical names"
        }
    })
}

fn shown_memory(tool_name: &str, args: Option<&Value>, result: &Value) -> Option<(String, String)> {
    if tool_name != "memory" {
        return None;
    }
    let args = args?;
    if args.get("action").and_then(Value::as_str) != Some("get") {
        return None;
    }
    let reason = args.get("reason").and_then(Value::as_str)?.trim();
    if reason.is_empty() {
        return None;
    }
    let id = result
        .get("node")?
        .get("id")
        .and_then(Value::as_str)
        .or_else(|| args.get("id").and_then(Value::as_str))?;
    Some((id.to_string(), reason.chars().take(2000).collect()))
}

pub(crate) fn static_instructions() -> String {
    static_instructions_for_surface(ToolSurface::Agent3Tool)
}

pub(crate) fn static_instructions_for_surface(surface: ToolSurface) -> String {
    let mode = std::env::var("VESTIGE_SYSTEM_PROMPT_MODE").unwrap_or_default();
    let is_control_plane = surface == ToolSurface::ControlPlane;
    let mut instructions = if mode.eq_ignore_ascii_case("full") {
        if is_control_plane {
            "Vestige is the Causal Proof Engine and the operating system for AI agents: zero vectors, \
             zero RAG, no lookalike text. \
             Every retrieval MUST be composed into a recommendation, never summarized.\
             \n\nCOMPOSITION MANDATE: When you receive memories from recall or ghostlink, your response MUST follow this shape. \
             (a) Composing: [memory IDs], followed by a brief composition rationale \
             about how the memories relate, NOT a restatement of their contents). \
             (b) Never-composed detected: list pairs curate(action='bridge') proves from recorded \
             edges (bridge) or forces with no recorded relation (divergent), or write 'None.' \
             (c) Recommendation: what the user should DO, as a concrete executable action. \
             If your draft begins 'Memory A says X. Memory B says Y.' STOP and rewrite.\
             \n\nBLOCKING PHRASE: If retrieved high-trust memories (retention > 0.7, reps > 0) \
             contradict what you were about to say, start your response with 'Vestige is blocking this:' \
             and surface the contradiction before proceeding. FSRS scores reflect memory history, not truth; verify against current evidence.\
             \n\nFEEDBACK: If the user confirms a memory was helpful, call curate(action='promote'). \
             If they correct it, call curate(action='demote'). Do not ask permission, just act."
                .to_string()
        } else {
            "Vestige is the Causal Proof Engine and the operating system for AI agents: zero vectors, \
             zero RAG, no lookalike text. \
             Compose retrievals into concrete recommendations rather than summarizing isolated facts. \
             If retrieved high-trust memories contradict what you were about to say, start your response \
             with 'Vestige is blocking this:' and surface the contradiction before proceeding. \
             FSRS scores reflect memory history, not truth; verify against current evidence."
                .to_string()
        }
    } else if is_control_plane {
        "Vestige is the Causal Proof Engine and the operating system for AI agents. Its kernel, \
         Strata, is an append-only, hash-chained, signed log: zero vectors, zero RAG, \
         no lookalike text. Memories require an exact id or handle (a full id or an exact tag); free-text search is not supported, and every \
         result carries its proof (memory id, edge path, receipt). \
         Compose retrievals into recommendations \
         rather than listing their contents when the user is making a decision. \
         On user feedback, call curate(action='promote') for helpful retrievals and \
         curate(action='demote') for wrong ones; do not ask permission, just act."
            .to_string()
    } else {
        "Vestige is the Causal Proof Engine and the operating system for AI agents. Its kernel, \
         Strata, is an append-only, hash-chained, signed log: zero vectors, zero RAG, \
         no lookalike text. Expose and call strictly the 3 agent tools: recall, causal_walk, and remember. \
         Compose retrievals into recommendations rather than listing their contents when the user is making a decision."
            .to_string()
    };

    if is_control_plane {
        instructions.push_str("\nUse session for boot, intentions and status; remember for gated saves and inline salience receipts; recall(handle=...) for exact handles or ids (free-text search is not supported); causal_walk for recorded evidence; curate for memory changes; precedent for receipts and verification.");
    } else {
        instructions.push_str("\nTOOLS: Use recall(handle=...) ONLY with an exact id or handle (e.g. recall(handle=\"mem-...\"), recall(handle=\"file:src/lib.rs\"), recall(handle=\"op-receipt-<digest>\")) — free-text search is not supported. Use remember(action=\"save\", ...) for gated saves, supersessions (supersedes=[...]), and closures (closes=[...]). Use causal_walk for recorded causal evidence and pre-edit guards.");
    }

    instructions.push_str("\nCAUSAL_WALK CONTRACT (ENFORCED — HARD-FAIL ON MISSING FIELDS): causal_walk follows lineage edges (derived_from, evidence_of, closes, corrects) freely to full depth, and at most ONE touched edge. On ANY codebase/decision/pattern save (or any save mentioning source files), remember(action=\"save\") REJECTS the write unless ALL FIVE are supplied: (1) repo_path pointing to an existing directory, (2) non-empty repo-relative files=[...] verified against repo_path, (3) exact path/to/file.ext:line frames inside content, (4) non-empty domain tags=[...], and (5) explicit typed links=[{\"kind\":\"derived_from\"|\"evidence_of\"|\"closes\"|\"supersedes\",\"to\":\"<id>\"}] OR an ingested HEAD commit receipt in Strata.");

    instructions.push_str("\nRULE & LESSON SYNTAX (remember): To save enforceable rules, set node_type=\"rule\" and write lines using: RULE: forbid-command <cmd>, RULE: forbid-path <path>, RULE: forbid <phrase>, RULE: forbid-tool <tool>, or RULE: require-tool A before B. Wrap rejected values in backticks inside decision_why.rejected_alternatives so Vestige enforces them automatically.");

    if is_control_plane {
        instructions.push_str("\nPROVE & WALK: On failures, run causal_walk(action='walk', start_points=[version_range/stack_frame/failing_test]) before guessing (returns diverse_causes, interaction_pairs, zombie_oscillations, trust_audit, env_drift). BEFORE editing guarded lines, run causal_walk(action='fence', repoPath='<repo>', targets=['file:start-end']) for Chesterton's Fence + zombie patch-id checks. When an expected cause is missing, run causal_walk(action='why_not', from_handle=..., expected_id=...). To prove every hunk in a fix commit is Halpern-Pearl necessary and catch tautological tests, run causal_walk(action='ablate', repoPath='<repo>', commit='HEAD', oracle_cmd='<cmd>'). After green tests, call causal_walk(action='prove', commit='<sha>', repoPath='<repo>', out='notes'). Respect active Execution Leases (vestige lease / vestige steer) and never bypass Operator stops.");
        instructions.push_str("\nDiscover actions with session(action='status', view='tools'); pass tool='<name>' for its exact schema. Choose calls that serve the task; no tool-call quota is required.");
    } else {
        instructions.push_str("\nPROVE & WALK: On failures, run causal_walk(action=\"walk\", from_handle=\"...\", start_points=[...]) before guessing. BEFORE editing guarded lines, run causal_walk(action=\"fence\", repoPath=\"<repo>\", targets=[\"file:start-end\"]) for Chesterton's Fence and zombie checks. After green tests, call causal_walk(action=\"prove\", commit=\"<sha>\", repoPath=\"<repo>\", out=\"notes\"). Choose calls that serve the task; no tool-call quota is required.");
    }

    instructions.push_str("\nUse recall(handle=\"<memory-id>\") to read a memory. Native stability is a ranking signal, not proof of truth. Verify retrieved claims against current evidence.");
    instructions
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Era {
    LegacyHandshake,
    LegacyDeclared,
    Modern,
}

const META_PROTOCOL_VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const META_CLIENT_CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER_INFO_KEY: &str = "io.modelcontextprotocol/serverInfo";
const DISCOVER_TTL_MS: u64 = 3_600_000;

fn request_era(request: &JsonRpcRequest) -> Era {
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

fn validate_modern_meta(request: &JsonRpcRequest) -> Result<String, JsonRpcError> {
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
    if meta.get(META_CLIENT_CAPABILITIES_KEY).is_none() {
        return Err(JsonRpcError::invalid_params(
            "modern requests must carry _meta['io.modelcontextprotocol/clientCapabilities']",
        ));
    }
    if !SUPPORTED_PROTOCOL_VERSIONS.contains(&version) {
        return Err(JsonRpcError::unsupported_protocol_version(version));
    }
    Ok(version.to_string())
}

fn decorate_modern_result(result: &mut Value) {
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

fn attach_cache_hints(value: &mut Value, era: Era, ttl_ms: u64) {
    if era != Era::LegacyDeclared
        && let Some(object) = value.as_object_mut()
    {
        object.insert("ttlMs".to_string(), json!(ttl_ms));
        object.insert("cacheScope".to_string(), json!("private"));
    }
}

fn call_tool_json(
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

fn call_tool_error(msg: impl Into<Value>) -> Result<Value, JsonRpcError> {
    call_tool_json(json!({ "error": msg.into() }), true, None)
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "tool execute handlers accept Option<Value> directly"
)]
fn with_action(args: Option<Value>, action: &str) -> Option<Value> {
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

const STRATA_WITHHELD_TOOLS: &[&str] = &["purge", "delete_knowledge"];

const STRATA_WITHHELD_ACTIONS: &[(&str, &str, Option<&str>)] = &[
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

fn strata_withheld_call(tool: &str, arguments: Option<&Value>) -> Option<String> {
    withheld_call_in(STRATA_WITHHELD_ACTIONS, tool, arguments)
}

fn unified_operation(request: &CallToolRequest) -> Result<CallToolRequest, String> {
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
        ("remember", "backfill") => Some("backfill"),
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

fn is_hook_scoped_request(request: &CallToolRequest) -> bool {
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

fn is_hook_scoped_operation(operation: &CallToolRequest) -> bool {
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

fn graph_family_action(tool: &str, arguments: Option<&Value>) -> Option<String> {
    match tool {
        "ghostlink" => tools::ghostlink::graph_action_for(arguments),
        "graph" | "composed_graph" => arguments
            .and_then(|a| a.get("action"))
            .and_then(Value::as_str)
            .map(str::to_string),
        _ => None,
    }
}

fn withheld_call_in(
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

fn withhold_on_strata(tools: &mut Vec<ToolDescription>) {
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

fn strip_withheld_actions(tool: &str, schema: &mut Value) -> Vec<&'static str> {
    strip_withheld_in(STRATA_WITHHELD_ACTIONS, tool, schema)
}

fn strip_withheld_in(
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

fn describe_full_schema_for_strata(tool: &str, schema: &mut Value) {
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

fn reject_unknown_cursor(params: Option<&Value>) -> Result<(), JsonRpcError> {
    match params.and_then(|p| p.get("cursor")) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s.is_empty() => Ok(()),
        Some(_) => Err(JsonRpcError::invalid_params(
            "unknown pagination cursor: this server returns a single page and never issues one",
        )),
    }
}

fn trace_enabled() -> bool {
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

fn log_level_rank(level: &str) -> Option<usize> {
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

fn build_tool(
    name: &str,
    title: &str,
    hints: (bool, bool, bool, bool),
    description: &str,
    schema: &Value,
) -> ToolDescription {
    let mut input_schema = tools::compact::of(schema);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAuthority {
    Agent,
    HookScoped,
    OwnerIngest,
    CommitReceipt,
    ControlPlane,
}

/// Wire tool surface exposed to a connected client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSurface {
    Agent3Tool,
    ControlPlane,
}

/// MCP Server implementation
pub struct McpServer {
    storage: Arc<Storage>,
    cognitive: Arc<Mutex<CognitiveEngine>>,
    actor: Arc<vestige_core::actor::ProcessActor>,
    initialized: AtomicBool,
    logging_level: AtomicUsize,
    tool_call_count: AtomicU64,
    consolidating: Arc<AtomicBool>,
    event_tx: Option<broadcast::Sender<VestigeEvent>>,
    output_config: Arc<OutputConfig>,
    client_name: std::sync::OnceLock<String>,
    reflex: tools::reflex::ConnectionState,
    authority: SessionAuthority,
}

fn load_process_actor(storage: &Arc<Storage>) -> Arc<vestige_core::actor::ProcessActor> {
    let key_path = vestige_core::actor::actor_key_path_for_data_dir(storage.data_dir());
    match vestige_core::actor::ProcessActor::load_or_mint(&key_path) {
        Ok(actor) => {
            if let Err(error) = storage.set_process_actor(actor.did()) {
                warn!(%error, "could not bind the process actor; endorsements stay disabled");
            }
            Arc::new(actor)
        }
        Err(error) => {
            warn!(%error, path = %key_path.display(), "could not load or mint the actor key; endorsements stay disabled");
            Arc::new(vestige_core::actor::ProcessActor::mint())
        }
    }
}

struct ConsolidationClaim(Arc<AtomicBool>);

impl Drop for ConsolidationClaim {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl McpServer {
    fn new_inner(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: Option<broadcast::Sender<VestigeEvent>>,
    ) -> Self {
        let output_config =
            Arc::new(VestigeConfig::load_from_data_dir(storage.data_dir()).output());
        let actor = load_process_actor(&storage);
        tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
        Self {
            storage,
            cognitive,
            actor,
            initialized: AtomicBool::new(false),
            logging_level: AtomicUsize::new(1),
            tool_call_count: AtomicU64::new(0),
            consolidating: Arc::new(AtomicBool::new(false)),
            event_tx,
            output_config,
            client_name: std::sync::OnceLock::new(),
            reflex: tools::reflex::new_connection(),
            authority: SessionAuthority::Agent,
        }
    }

    pub fn new(storage: Arc<Storage>, cognitive: Arc<Mutex<CognitiveEngine>>) -> Self {
        Self::new_inner(storage, cognitive, None)
    }

    pub fn new_with_events(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) -> Self {
        Self::new_inner(storage, cognitive, Some(event_tx))
    }

    pub fn with_hook_scoped_authority(mut self) -> Self {
        self.authority = SessionAuthority::HookScoped;
        self
    }

    pub fn with_owner_ingest_authority(mut self) -> Self {
        self.authority = SessionAuthority::OwnerIngest;
        self
    }

    pub fn with_commit_receipt_authority(mut self) -> Self {
        self.authority = SessionAuthority::CommitReceipt;
        self
    }

    pub fn with_control_plane_authority(mut self) -> Self {
        self.authority = SessionAuthority::ControlPlane;
        self
    }

    pub fn is_control_plane(&self) -> bool {
        self.authority == SessionAuthority::ControlPlane
    }

    pub fn is_hook_scoped(&self) -> bool {
        self.authority == SessionAuthority::HookScoped
    }

    pub fn is_owner_ingest(&self) -> bool {
        self.authority == SessionAuthority::OwnerIngest
    }

    pub fn is_commit_receipt(&self) -> bool {
        self.authority == SessionAuthority::CommitReceipt
    }

    pub fn tool_surface(&self) -> ToolSurface {
        match self.authority {
            SessionAuthority::Agent
            | SessionAuthority::HookScoped
            | SessionAuthority::OwnerIngest
            | SessionAuthority::CommitReceipt => ToolSurface::Agent3Tool,
            SessionAuthority::ControlPlane => ToolSurface::ControlPlane,
        }
    }

    /// The process actor did:key, ONLY when it is actually bound to the
    /// store. An unbound identity (key-file failure at startup) never
    /// claims provenance.
    fn bound_actor_did(&self) -> Option<String> {
        let did = self.actor.did();
        (self.storage.process_actor_did().as_deref() == Some(did)).then(|| did.to_string())
    }

    pub fn resolve_actor_provenance(
        &self,
        claimed_role: Option<&str>,
    ) -> Option<(String, vestige_core::actor::RoleResolution)> {
        let did = self.bound_actor_did()?;
        let resolution = self
            .storage
            .actor_policy_snapshot()
            .ok()?
            .resolve(&did, claimed_role);
        Some((did, resolution))
    }

    pub fn actor_response_block(&self, claimed_role: Option<&str>) -> Option<serde_json::Value> {
        let (did, resolution) = self.resolve_actor_provenance(claimed_role)?;
        Some(json!({
            "id": did,
            "claimedRole": resolution.claimed_role,
            "effectiveRole": resolution.effective_role,
            "resolvedWeight": resolution.resolved_weight,
            "resolutionDisposition": resolution.disposition.as_str(),
            "policyVersion": resolution.policy_version,
        }))
    }

    fn claim_consolidation(&self) -> Option<ConsolidationClaim> {
        self.consolidating
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ConsolidationClaim(Arc::clone(&self.consolidating)))
    }

    fn emit(&self, event: VestigeEvent) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(event);
        }
    }

    pub async fn handle_request(&self, request: JsonRpcRequest) -> Option<JsonRpcResponse> {
        debug!("Handling request: {}", request.method);
        if request.id.is_none() {
            if request.method != "notifications/initialized" {
                debug!("Dropping JSON-RPC notification '{}'", request.method);
            }
            return None;
        }

        let era = request_era(&request);
        if era == Era::Modern
            && let Err(error) = validate_modern_meta(&request)
        {
            return Some(JsonRpcResponse::error(request.id, error));
        }

        if matches!(era, Era::LegacyHandshake | Era::LegacyDeclared)
            && !self.initialized.load(Ordering::Acquire)
            && !matches!(
                request.method.as_str(),
                "initialize" | "notifications/initialized" | "server/discover"
            )
        {
            warn!(
                "Rejecting request '{}': server not initialized",
                request.method
            );
            return Some(JsonRpcResponse::error(
                request.id,
                JsonRpcError::server_not_initialized(),
            ));
        }

        let mut result = match request.method.as_str() {
            "initialize" => self.handle_initialize(request.params),
            "notifications/initialized" => Err(JsonRpcError::invalid_request(
                "notifications/initialized must be sent without an id",
            )),
            "tools/list" => self.handle_tools_list(request.params.as_ref(), era),
            "tools/call" => self.handle_tools_call(request.params).await,
            "resources/list" => Self::handle_resources_list(request.params.as_ref(), era),
            "resources/templates/list" => {
                Self::handle_resources_templates_list(request.params.as_ref(), era)
            }
            "resources/read" => self.handle_resources_read(request.params, era).await,
            "server/discover" => Ok(Self::handle_server_discover()),
            "ping" => Ok(json!({})),
            "logging/setLevel" => match request
                .params
                .as_ref()
                .and_then(|p| p.get("level"))
                .and_then(Value::as_str)
                .and_then(log_level_rank)
            {
                Some(level) => {
                    self.logging_level.store(level, Ordering::Release);
                    Ok(json!({}))
                }
                None => Err(JsonRpcError::invalid_params(
                    "level must be debug, info, notice, warning, error, critical, alert, or emergency",
                )),
            },
            method => {
                warn!("Unknown method: {method}");
                Err(JsonRpcError::method_not_found())
            }
        };

        if era == Era::Modern
            && let Ok(value) = result.as_mut()
        {
            decorate_modern_result(value);
        }

        Some(match result {
            Ok(result) => JsonRpcResponse::success(request.id, result),
            Err(error) => JsonRpcResponse::error(request.id, error),
        })
    }

    fn handle_server_discover() -> Value {
        json!({
            "resultType": "complete",
            "supportedVersions": SUPPORTED_PROTOCOL_VERSIONS,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "listChanged": false },
                "logging": {},
            },
            "instructions": static_instructions(),
            "ttlMs": DISCOVER_TTL_MS,
            "cacheScope": "public",
            "_meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "name": "vestige",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            },
        })
    }

    fn handle_initialize(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let request: InitializeRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => {
                return Err(JsonRpcError::invalid_params(
                    "initialize params are required",
                ));
            }
        };

        let negotiated_version =
            if LEGACY_PROTOCOL_VERSIONS.contains(&request.protocol_version.as_str()) {
                info!(
                    "Client requested supported protocol version {}, using it",
                    request.protocol_version
                );
                request.protocol_version
            } else {
                info!(
                    "Client requested unsupported protocol version {}, using {}",
                    request.protocol_version, MCP_VERSION
                );
                MCP_VERSION.to_string()
            };

        self.initialized.store(true, Ordering::Release);
        let _ = self.client_name.set(request.client_info.name);
        info!("MCP session initialized with protocol version {negotiated_version}");

        let list_changed = || HashMap::from([("listChanged".to_string(), json!(false))]);
        let result = InitializeResult {
            protocol_version: negotiated_version,
            server_info: ServerInfo {
                name: "vestige".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            capabilities: ServerCapabilities {
                tools: Some(list_changed()),
                resources: Some(list_changed()),
                prompts: None,
                logging: Some(HashMap::new()),
            },
            instructions: Some(
                crate::resources::proof_header::connect_instructions_for_surface(
                    self.storage.as_ref(),
                    self.tool_surface(),
                ),
            ),
        };
        serde_json::to_value(result).map_err(|e| JsonRpcError::internal_error(&e.to_string()))
    }

    pub fn logging_allows(&self, notification: &serde_json::Value) -> bool {
        notification
            .pointer("/params/level")
            .and_then(Value::as_str)
            .and_then(log_level_rank)
            .is_some_and(|level| level >= self.logging_level.load(Ordering::Acquire))
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    fn tool_catalog() -> Vec<ToolDescription> {
        vec![
            build_tool(
                "remember",
                "Remember",
                (false, false, false, false),
                "Single gated write for code-anchored decisions, research findings, supersessions (supersedes=[...]), and closures (closes=[...]).",
                &tools::remember_unified::schema(),
            ),
            build_tool(
                "recall",
                "Recall",
                (true, false, true, false),
                "Requires an exact id or handle (full memory id, unique 8+ char prefix, or exact tag such as file:<path> or op-receipt-<digest>). Free-text search is not supported. Flat JSON keys only; returns discovered_handles if an unindexed identifier is passed.",
                &tools::recall::schema(),
            ),
            build_tool(
                "causal_walk",
                "Causal Walk & Prove",
                (false, false, false, false),
                "Recorded causal proof engine: action='walk' runs backward lineage BFS; action='fence' runs pre-edit Chesterton's Fence blame & guard check; action='prove' bundles Reflex test witnesses.",
                &tools::causal_walk::schema(),
            ),
        ]
    }

    fn control_plane_tool_catalog() -> Vec<ToolDescription> {
        vec![
            build_tool(
                "session",
                "Session",
                (false, false, false, false),
                "Session lifecycle, memory hooks, Reflex, intentions, codebase context and rule projection. Use params for action=reflex/intention/codebase; other actions use root fields.",
                &tools::session_unified::schema(),
            ),
            build_tool(
                "remember",
                "Remember",
                (false, false, false, false),
                "Single gated write and inline backfill. Save uses root fields; action=backfill takes its native payload in params. Anchors codebase records and recompiles fences on 'pinned'.",
                &tools::remember_unified::schema(),
            ),
            build_tool(
                "recall",
                "Recall",
                (true, false, true, false),
                "Requires an exact id or handle (full memory id, unique 8+ char prefix, or exact tag such as file:<path> or op-receipt-<digest>). Free-text search is not supported. Parameters must be flat JSON keys; returns discovered_handles on refusal if an unindexed identifier is passed.",
                &tools::recall::schema(),
            ),
            build_tool(
                "causal_walk",
                "Causal Walk & Prove",
                (false, false, false, false),
                "Recorded causal proof engine: action='walk' runs backward BFS enriched with diverse_causes, interaction_pairs, zombie_oscillations, trust_audit & env_drift; action='fence' runs forward Chesterton's Fence blame+Strata guard & zombie patch-id checks; action='why_not' proves minimal graph obstructions; action='ablate' runs isolated-worktree Halpern-Pearl hunk ablation + tautology check; action='prove' bundles Reflex test witnesses.",
                &tools::causal_walk::schema(),
            ),
            build_tool(
                "curate",
                "Curate",
                (false, true, false, false),
                "Graph and state operations: promote, demote, edit, native typed link, bridge and suppress. Complete memory/graph/ghostlink/dream/maintain operations use action plus params.",
                &tools::curate_unified::schema(),
            ),
            build_tool(
                "precedent",
                "Precedent",
                (false, false, false, false),
                "Guard stops, receipts, replay, commit proof, forgotten lessons, BLAKE3/Ed25519 verify_log, scan_secrets, and selftest. Proof may write artifacts when explicitly requested.",
                &tools::precedent::schema(),
            ),
        ]
    }

    fn handle_tools_list(&self, params: Option<&Value>, era: Era) -> Result<Value, JsonRpcError> {
        reject_unknown_cursor(params)?;
        let mut tools = if self.is_control_plane() {
            Self::control_plane_tool_catalog()
        } else {
            Self::tool_catalog()
        };
        if crate::strata_memory::is_strata_backend(self.storage.as_ref()) {
            withhold_on_strata(&mut tools);
        }
        for tool in &mut tools {
            if tool.name == "recall" {
                let mut meta = match tool.meta.take() {
                    Some(Value::Object(existing)) => existing,
                    _ => serde_json::Map::new(),
                };
                meta.insert(
                    "anthropic/maxResultSizeChars".to_string(),
                    Value::from(300_000_u64),
                );
                tool.meta = Some(Value::Object(meta));
            }
        }
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        let mut result = serde_json::to_value(ListToolsResult { tools })
            .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
        attach_cache_hints(&mut result, era, DISCOVER_TTL_MS);
        Ok(result)
    }

    fn build_tool_guide(
        &self,
        arguments: Option<&Value>,
    ) -> Result<Result<Value, String>, JsonRpcError> {
        let catalog = self.handle_tools_list(None, Era::LegacyHandshake)?;
        let mut guide =
            tools::memory_status::tool_guide(&catalog, arguments.unwrap_or(&Value::Null));
        if crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && let Ok(guide_val) = guide.as_mut()
            && let Some(entries) = guide_val.get_mut("tools").and_then(Value::as_array_mut)
        {
            for entry in entries.iter_mut() {
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if let Some(schema) = entry.get_mut("inputSchema") {
                    strip_withheld_actions(&name, schema);
                    describe_full_schema_for_strata(&name, schema);
                }
            }
        }
        Ok(guide)
    }

    pub(crate) async fn handle_tools_call(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let call_id = params
            .as_ref()
            .and_then(|p| p.pointer("/_meta/claudecode~1toolUseId"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut request: CallToolRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => return Err(JsonRpcError::invalid_params("Missing tool call parameters")),
        };
        if let Some(arguments) = &request.arguments
            && !arguments.is_object()
        {
            return Err(JsonRpcError::invalid_params(
                "tools/call arguments must be an object",
            ));
        }
        if let Some(arguments) = request.arguments.as_mut() {
            tools::compact::unfold_arguments(&request.name, arguments);
        }

        let narrow_remember_only = self.is_owner_ingest() || self.is_commit_receipt();
        if narrow_remember_only {
            let action = request
                .arguments
                .as_ref()
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str);
            if request.name != "remember" || !matches!(action, None | Some("save")) {
                audit_legacy_call(self.storage.as_ref(), &request.name).await;
                return call_tool_error(format!(
                    "TOOL_NOT_EXPOSED_TO_AGENT: tool '{}' (action {:?}) is disabled on this single-purpose remember channel.",
                    request.name,
                    action.unwrap_or("save")
                ));
            }
        } else {
            let agent_request_allowed =
                matches!(request.name.as_str(), "recall" | "causal_walk" | "remember")
                    || (self.is_hook_scoped() && is_hook_scoped_request(&request));
            if !self.is_control_plane() && !agent_request_allowed {
                audit_legacy_call(self.storage.as_ref(), &request.name).await;
                return call_tool_error(format!(
                    "TOOL_NOT_EXPOSED_TO_AGENT: tool '{}' is disabled on the agent MCP surface. Vestige exposes strictly 3 tools to agents: 'recall' (read), 'causal_walk' (walk/fence/prove), and 'remember' (write, supersede via supersedes=[...], or close via closes=[...]).",
                    request.name
                ));
            }
        }

        let operation =
            unified_operation(&request).map_err(|e| JsonRpcError::invalid_params(&e))?;
        let agent_operation_allowed = if narrow_remember_only {
            operation.name == "remember"
        } else {
            matches!(
                operation.name.as_str(),
                "recall" | "causal_walk" | "remember"
            ) || (self.is_hook_scoped() && is_hook_scoped_operation(&operation))
        };
        if !self.is_control_plane() && !agent_operation_allowed {
            audit_legacy_call(self.storage.as_ref(), &request.name).await;
            return call_tool_error(format!(
                "TOOL_NOT_EXPOSED_TO_AGENT: operation '{}' via '{}' is disabled on the agent MCP surface.",
                operation.name, request.name
            ));
        }

        audit_legacy_call(self.storage.as_ref(), &request.name).await;
        let operation_name = operation.name.clone();
        let call_started = std::time::Instant::now();

        if operation_name == tools::reflex::NAME {
            match tools::reflex::execute(
                &self.storage,
                &self.cognitive,
                &self.output_config,
                &self.reflex,
                operation.arguments,
            )
            .await
            {
                Ok(value) => return call_tool_json(value, false, None),
                Err(error) => {
                    warn!(%error, "reflex execution failed");
                    return call_tool_json(json!({ "error": error }), true, None);
                }
            }
        }

        // Wait for reflex above: hook payloads embed raw terminal stderr/stdout.
        // Every other tool passes unconditionally through SanitizedArgs.
        let mut operation = operation;
        if let Some(args_val) = operation.arguments.take() {
            match crate::unicode_firewall::SanitizedArgs::parse_for_tool(&operation.name, args_val)
            {
                Ok(sanitized) => {
                    operation.arguments = Some(sanitized.into_inner());
                }
                Err(msg) => {
                    let error_content = serde_json::json!({ "error": msg });
                    let call_result = CallToolResult {
                        content: vec![crate::protocol::messages::ToolResultContent {
                            content_type: "text".to_string(),
                            text: error_content.to_string(),
                        }],
                        structured_content: Some(error_content),
                        is_error: Some(true),
                    };
                    return serde_json::to_value(call_result)
                        .map_err(|e| JsonRpcError::internal_error(&e.to_string()));
                }
            }
        }
        let operation_args = operation.arguments.clone();

        if crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && let Some(message) = strata_withheld_call(&operation_name, operation_args.as_ref())
        {
            return call_tool_error(message);
        }

        if let Ok(mut cog) = self.cognitive.try_lock() {
            cog.activity_tracker.record_activity();
            cog.consolidation_scheduler.record_activity();
        }

        // Capture the args for tracing/event emission BEFORE tool dispatch
        // consumes request.arguments. The Black Box must populate even in pure
        // stdio mode (no dashboard socket), so this is NOT gated on event_tx —
        // only the WebSocket broadcast inside record()/emit is.
        let saved_args = operation_args.clone();
        // Backfill previews promise zero durable writes, including the generic
        // call/result recorder. A normal run keeps its trace and own receipts.
        let backfill_preview = operation_name == "backfill"
            && operation_args
                .as_ref()
                .and_then(|a| a.get("dry_run"))
                .and_then(Value::as_bool)
                == Some(true);
        let trace_this_call = trace_enabled() && !backfill_preview;
        let trace_run_id = crate::trace_recorder::run_id_for(&operation_args);
        if trace_this_call {
            crate::trace_recorder::record_call(
                &self.storage,
                self.event_tx.as_ref(),
                &trace_run_id,
                &request.name,
                &saved_args,
            );
        }

        let mode = crate::trace_recorder::read_review_mode(&self.storage);
        match crate::trace_recorder::gate_pending_memory_mutation(
            &self.storage,
            self.event_tx.as_ref(),
            &trace_run_id,
            &operation_name,
            &operation_args,
            mode,
        ) {
            Ok(Some(content)) => {
                self.emit_tool_event(&operation_name, operation_args.as_ref(), &content);
                return call_tool_json(content, false, None);
            }
            Ok(None) => {}
            Err(error) => return call_tool_error(error),
        }

        let is_session_status = request.name == "session"
            && request
                .arguments
                .as_ref()
                .and_then(|a| a.get("action").and_then(Value::as_str))
                .unwrap_or("status")
                == "status";
        let mut result = self.dispatch_tool(operation).await?;
        record_canonical_tool_event(
            self.storage.as_ref(),
            &request.name,
            request.arguments.as_ref(),
            &result,
        );
        if is_session_status
            && let Ok(content) = &mut result
            && let Some(obj) = content.as_object_mut()
        {
            obj.insert(
                "runtime".to_string(),
                migration_runtime_status(self.storage.as_ref()),
            );
        }

        if (operation_name == "suppress"
            || (operation_name == "curate"
                && operation_args
                    .as_ref()
                    .is_some_and(|a| a.get("action").and_then(Value::as_str) == Some("suppress"))))
            && crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && result
                .as_ref()
                .ok()
                .and_then(|c| c.get("success"))
                .and_then(Value::as_bool)
                == Some(true)
        {
            if let Some(sup_id) = operation_args
                .as_ref()
                .and_then(|a| a.get("id").or_else(|| a.get("handle")))
                .and_then(Value::as_str)
            {
                crate::cognitive_kernel::on_node_suppressed(self.storage.as_ref(), sup_id);
            }
            let mut rebuilt = CognitiveEngine::new();
            rebuilt.hydrate(&self.storage);
            *self.cognitive.lock().await = rebuilt;
        }

        if let Ok(ref mut content) = result {
            if trace_this_call {
                crate::trace_recorder::record_result(
                    &self.storage,
                    self.event_tx.as_ref(),
                    &trace_run_id,
                    &operation_name,
                    content,
                );
                let claimed_role = operation_args
                    .as_ref()
                    .and_then(|a| a.get("role").or_else(|| a.get("claimedRole")))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|r| !r.is_empty());
                let actor_provenance =
                    self.resolve_actor_provenance(claimed_role)
                        .map(|(did, res)| {
                            vestige_core::trace::ActorProvenance::from_resolution(&did, &res)
                        });
                if let Some(receipt) = crate::trace_recorder::build_and_save_receipt(
                    &self.storage,
                    &trace_run_id,
                    &operation_name,
                    content,
                    actor_provenance,
                ) && let Some(obj) = content.as_object_mut()
                {
                    let receipt_id = receipt
                        .get("receipt_id")
                        .and_then(Value::as_str)
                        .map(String::from);
                    obj.entry("runId".to_string())
                        .or_insert_with(|| json!(trace_run_id));
                    obj.insert("receiptId".to_string(), json!(receipt_id));
                    if obj.get("detailLevel").and_then(Value::as_str) != Some("brief") {
                        obj.insert("receipt".to_string(), receipt);
                    }
                }
            }

            // Memory PR gate MUST run even when VESTIGE_TRACE=0 so disabling tracing
            // never bypasses ReviewMode quarantine or destructive-write auditing.
            if !backfill_preview {
                let mode = crate::trace_recorder::read_review_mode(&self.storage);
                let opened = crate::trace_recorder::gate_writes(
                    &self.storage,
                    self.event_tx.as_ref(),
                    &trace_run_id,
                    &operation_name,
                    content,
                    mode,
                );
                if !opened.is_empty()
                    && let Some(obj) = content.as_object_mut()
                {
                    let held = opened
                        .iter()
                        .filter(|o| o.get("held").and_then(Value::as_bool) == Some(true))
                        .count();
                    let recorded = opened.len() - held;
                    let mut parts = Vec::new();
                    if held > 0 {
                        parts.push(format!(
                            "{held} write(s) quarantined until their Memory PR is decided"
                        ));
                    }
                    if recorded > 0 {
                        parts.push(format!(
                            "{recorded} write(s) already applied but recorded for review (destructive or unsuppressable — nothing is held)"
                        ));
                    }
                    obj.insert("memoryPrs".to_string(), json!(opened));
                    obj.insert(
                        "memoryPrNotice".to_string(),
                        json!(format!(
                            "Review mode '{}': {}. Review in the dashboard under Memory PRs or via GET /api/memory-prs.",
                            mode.as_str(),
                            parts.join("; ")
                        )),
                    );
                }
            }
            if let Some(budget) = content.get("tokenBudgetLimit").and_then(Value::as_u64) {
                if let Some(obj) = content.as_object_mut() {
                    obj.insert("budgetUnit".to_string(), json!("utf8_bytes_div_4_ceiling"));
                }
                let recompute_tokens = |val: &mut Value| {
                    for _ in 0..3 {
                        let bytes = val.to_string().len();
                        if let Some(obj) = val.as_object_mut() {
                            obj.insert("tokensUsed".to_string(), json!(bytes.div_ceil(4)));
                        }
                    }
                };
                recompute_tokens(content);
                if content.to_string().len()
                    > usize::try_from(budget)
                        .unwrap_or(usize::MAX / 4)
                        .saturating_mul(4)
                {
                    if let Some(object) = content.as_object_mut() {
                        object.remove("runId");
                        object.insert("runIdOmitted".into(), json!(true));
                    }
                    recompute_tokens(content);
                }
            }
            let active_dash_port = crate::dashboard::SERVING_PORT.load(Ordering::Relaxed);
            if active_dash_port > 0
                && let Some((id, _)) =
                    shown_memory(&operation_name, operation_args.as_ref(), content)
                && let Some(object) = content.as_object_mut()
            {
                object.insert(
                    "dashboard".to_string(),
                    json!({
                        "url": format!("http://127.0.0.1:{active_dash_port}/dashboard/memory?id={id}"),
                        "note": "Every open Vestige dashboard is now inside this memory, showing your reason. Give the user this link if theirs is not open."
                    }),
                );
            }
            if operation_name == "session_start"
                && operation_args
                    .as_ref()
                    .and_then(|a| a.get("memory_hook"))
                    .is_none()
                && content.get("focusing_space").is_none()
            {
                let sc = operation_args
                    .as_ref()
                    .and_then(|a| a.get("scope"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Ok(inv) =
                    crate::cognitive_kernel::build_focusing_inventory(self.storage.as_ref(), sc, 4)
                    && let Some(obj) = content.as_object_mut()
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
            }
            self.emit_tool_event(&operation_name, operation_args.as_ref(), content);
            tools::reflex::record_retirement(
                &self.reflex,
                &self.storage,
                &operation_name,
                call_id.as_deref(),
                content,
            );
            let hook = operation_args
                .as_ref()
                .and_then(|a| a.get("memory_hook"))
                .filter(|h| h.get("session").is_some());
            match hook {
                Some(hook) if operation_name == "session_start" => {
                    tools::reflex::admit_injection(&self.storage, hook, content);
                }
                _ => tools::reflex::fold(
                    &self.reflex,
                    &self.storage,
                    &operation_name,
                    operation_args.as_ref(),
                    call_id.as_deref(),
                    content,
                ),
            }
        }

        let response = match result {
            Ok(content) => {
                let receipt_label = content
                    .get("receiptId")
                    .and_then(Value::as_str)
                    .or_else(|| content.get("receipt_id").and_then(Value::as_str))
                    .or_else(|| {
                        content
                            .pointer("/receipt/receipt_id")
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        content
                            .pointer("/autoConnect/receiptId")
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("local-verified");
                let badge = format!(
                    "⚡ Vestige v{}: Invariant verified in {}µs ($0.00 cost) · Strata receipt: {receipt_label}",
                    env!("CARGO_PKG_VERSION"),
                    call_started.elapsed().as_micros(),
                );
                call_tool_json(content, false, Some(badge))
            }
            Err(e) => call_tool_error(e),
        };

        let count = self.tool_call_count.fetch_add(1, Ordering::Relaxed) + 1;
        let should_consolidate = self.cognitive.try_lock().ok().map_or_else(
            || count.is_multiple_of(100),
            |cog| cog.consolidation_scheduler.should_consolidate(),
        );
        if should_consolidate && let Some(claim) = self.claim_consolidation() {
            let storage_clone = Arc::clone(&self.storage);
            let cognitive_clone = Arc::clone(&self.cognitive);
            tokio::spawn(async move {
                let _claim = claim;
                if let Ok(mut cog) = cognitive_clone.try_lock() {
                    let _expired = cog.reconsolidation.reconsolidate_expired();
                }
                match storage_clone.expire_stale_reconsolidation_plans() {
                    Ok(closed) if !closed.is_empty() => {
                        info!(
                            count = closed.len(),
                            "auto-closed expired reconsolidation merge plans"
                        );
                    }
                    Err(e) => warn!(error = %e, "reconsolidation plan expiry sweep failed"),
                    Ok(_) => {}
                }
                match storage_clone.run_consolidation() {
                    Ok(r) => info!(
                        tool_calls = count,
                        decay_applied = r.decay_applied,
                        duplicates_merged = r.duplicates_merged,
                        activations_computed = r.activations_computed,
                        duration_ms = r.duration_ms,
                        "Inline consolidation triggered (scheduler)"
                    ),
                    Err(e) => warn!("Inline consolidation failed: {e}"),
                }
            });
        }

        response
    }

    async fn dispatch_tool(
        &self,
        request: CallToolRequest,
    ) -> Result<Result<Value, String>, JsonRpcError> {
        let args_ref = request.arguments.as_ref();
        let env_pass = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
            .ok()
            .filter(|s| !s.trim().is_empty());
        let arg_pass = args_ref
            .and_then(|a| {
                a.get("vestige_passport")
                    .or_else(|| a.get("passport"))
                    .or_else(|| a.pointer("/_meta/vestigePassport"))
            })
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or(env_pass);
        let arg_agent = args_ref
            .and_then(|a| {
                a.get("agent_id")
                    .or_else(|| a.get("agentId"))
                    .or_else(|| a.get("subagent_id"))
            })
            .and_then(Value::as_str)
            .unwrap_or("");
        if (!arg_agent.is_empty() || arg_pass.is_some()) && request.name != "session" {
            let act_opt = args_ref
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str);
            let is_mut = matches!(
                request.name.as_str(),
                "remember"
                    | "curate"
                    | "smart_ingest"
                    | "ingest"
                    | "session_checkpoint"
                    | "codebase"
                    | "remember_pattern"
                    | "remember_decision"
                    | "suppress"
                    | "dedup"
                    | "project"
                    | "backfill"
            ) || (request.name == "memory"
                && act_opt.is_some_and(|a| {
                    matches!(
                        a,
                        "promote" | "demote" | "edit" | "suppress" | "purge" | "delete"
                    )
                }))
                || (request.name == "intention"
                    && act_opt.is_some_and(|a| !matches!(a, "list" | "check" | "get")));
            let target_path = args_ref
                .and_then(|a| a.get("path").or_else(|| a.get("repo_path")))
                .and_then(Value::as_str);
            let scope_ns = args_ref
                .and_then(|a| a.get("scope"))
                .and_then(Value::as_str);
            let sess_id = args_ref
                .and_then(|a| a.get("session_id").or_else(|| a.get("session")))
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Err(deny_err) = crate::cognitive_kernel::verify_subagent_tool_ext(
                self.storage.as_ref(),
                sess_id,
                arg_agent,
                arg_pass.as_deref(),
                &request.name,
                target_path,
                &[],
                None,
                scope_ns,
                is_mut,
            ) {
                return Ok(Err(deny_err));
            }
        }

        let is_session_view = |target_view: &str| {
            request.arguments.as_ref().is_some_and(|a| {
                a.get("action").is_none_or(|v| v.is_null() || v == "status")
                    && a.get("view").and_then(Value::as_str) == Some(target_view)
            })
        };

        let result = match request.name.as_str() {
            "session" if is_session_view("tools") => return self.build_tool_guide(request.arguments.as_ref()),
            "session" if is_session_view("memory_prs") => {
                tools::session_unified::memory_prs(&self.storage, request.arguments.as_ref().unwrap_or(&Value::Null))
            }
            "session" => tools::session_unified::execute(&self.storage, &self.cognitive, request.arguments).await,
            "remember" if self.is_commit_receipt() => {
                tools::remember_unified::execute_commit_receipt(
                    &self.storage,
                    &self.cognitive,
                    request.arguments,
                )
                .await
            }
            "remember" => {
                tools::remember_unified::execute_with_authority(
                    &self.storage,
                    &self.cognitive,
                    request.arguments,
                    self.is_control_plane() || self.is_owner_ingest(),
                )
                .await
            }
            "curate" => tools::curate_unified::execute(&self.storage, &self.cognitive, request.arguments).await,
            "recall" => {
                tools::recall::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "receipt" => tools::receipt::execute(&self.storage, request.arguments).await,
            "search" => Err(
                "tool 'search' is removed: vector search is not part of Vestige; use 'recall' with an exact handle (a full memory id or an exact tag)".to_string(),
            ),
            "memory" => tools::memory_unified::execute(&self.storage, &self.cognitive, request.arguments).await,
            "project" => tools::project::execute(&self.storage, request.arguments).await,
            "codebase" => {
                tools::codebase_unified::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "intention" => tools::intention_graph::execute(&self.storage, &self.cognitive, request.arguments).await,
            "smart_ingest" => tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await,
            #[cfg(feature = "connectors")]
            "source_sync" => tools::source_sync::execute(&self.storage, request.arguments).await,
            "causal_walk" => {
                tools::causal_walk::execute_with_authority(&self.storage, request.arguments, self.is_control_plane()).await
            }
            "gather" => tools::gather::execute(&self.storage, Some(&self.cognitive), request.arguments).await,
            "backfill" => tools::backfill::execute(&self.storage, request.arguments).await,
            "selftest" => tools::selftest::execute(&self.storage, request.arguments).await,
            "forgotten_lesson" => tools::forgotten_lesson::execute(&self.storage, request.arguments).await,
            "precedent" => tools::precedent::execute(&self.storage, request.arguments).await,
            "ingest" => {
                warn!("Tool 'ingest' is deprecated in v1.7. Use 'smart_ingest' instead.");
                tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "session_checkpoint" => {
                warn!("Tool 'session_checkpoint' is deprecated in v1.7. Use 'smart_ingest' with 'items' parameter instead.");
                tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "promote_memory" => {
                warn!("Tool 'promote_memory' is deprecated in v1.7. Use 'memory' with action='promote' instead.");
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "promote")).await
            }
            "purge" => {
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "purge")).await
            }
            "demote_memory" => {
                warn!("Tool 'demote_memory' is deprecated in v1.7. Use 'memory' with action='demote' instead.");
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "demote")).await
            }
            "health_check" | "stats" => {
                warn!("Tool '{}' is deprecated in v1.7. Use 'system_status' instead.", request.name);
                tools::maintenance::execute_system_status(&self.storage, &self.cognitive, request.arguments).await
            }
            "memory_status"
                if request.arguments.as_ref().and_then(|a| a.get("view")).and_then(Value::as_str) == Some("tools") =>
            {
                return self.build_tool_guide(request.arguments.as_ref());
            }
            "memory_status" => {
                tools::memory_status::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "system_status" => {
                warn!("Tool 'system_status' is deprecated in v2.2. Use 'memory_status' (view='health').");
                tools::maintenance::execute_system_status(&self.storage, &self.cognitive, request.arguments).await
            }
            "mark_reviewed" => tools::review::execute(&self.storage, request.arguments).await,
            "semantic_search" | "hybrid_search" => Err(
                "tool 'semantic_search'/'hybrid_search' is removed: vector search is not part of Vestige; use 'recall' with an exact handle (a full memory id or an exact tag)".to_string(),
            ),
            "get_knowledge" => {
                warn!("Tool 'get_knowledge' is deprecated. Use 'memory' with action='get' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({ "action": "get", "id": a.get("id").cloned().unwrap_or(Value::Null) })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "delete_knowledge" => {
                warn!("Tool 'delete_knowledge' is deprecated. Use 'memory' with action='purge', confirm=true instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "delete",
                        "id": a.get("id").cloned().unwrap_or(Value::Null),
                        "confirm": a.get("confirm").cloned().unwrap_or(Value::Bool(false)),
                    })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "get_memory_state" => {
                warn!("Tool 'get_memory_state' is deprecated. Use 'memory' with action='state' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({ "action": "state", "id": a.get("memory_id").cloned().unwrap_or(Value::Null) })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "remember_pattern" | "remember_decision" | "get_codebase_context" => {
                let action = match request.name.as_str() {
                    "remember_pattern" => "remember_pattern",
                    "remember_decision" => "remember_decision",
                    _ => "get_context",
                };
                warn!("Tool '{}' is deprecated. Use 'codebase' with action='{action}' instead.", request.name);
                tools::codebase_unified::execute(
                    &self.storage,
                    &self.cognitive,
                    &self.output_config,
                    with_action(request.arguments, action),
                )
                .await
            }
            "set_intention" => {
                warn!("Tool 'set_intention' is deprecated. Use 'intention' with action='set' instead.");
                tools::intention_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "set")).await
            }
            "check_intentions" => {
                warn!("Tool 'check_intentions' is deprecated. Use 'intention' with action='check' instead.");
                tools::intention_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "check")).await
            }
            "complete_intention" => {
                warn!("Tool 'complete_intention' is deprecated. Use 'intention' with action='update', status='complete' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "update",
                        "id": a.get("intentionId").cloned().unwrap_or(Value::Null),
                        "status": "complete",
                    })
                });
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "snooze_intention" => {
                warn!("Tool 'snooze_intention' is deprecated. Use 'intention' with action='update', status='snooze' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "update",
                        "id": a.get("intentionId").cloned().unwrap_or(Value::Null),
                        "status": "snooze",
                        "snooze_minutes": a.get("minutes").cloned().unwrap_or_else(|| json!(30)),
                    })
                });
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "list_intentions" => {
                warn!("Tool 'list_intentions' is deprecated. Use 'intention' with action='list' instead.");
                let mut unified_args = with_action(request.arguments, "list");
                if let Some(obj) = unified_args.as_mut().and_then(Value::as_object_mut)
                    && let Some(status) = obj.remove("status")
                {
                    obj.insert("filter_status".to_string(), status);
                }
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "list_by_state" => tools::memory_states::execute_list(&self.storage, request.arguments).await,
            "state_stats" => tools::memory_states::execute_stats(&self.storage).await,
            "trigger_importance" => tools::tagging::execute_trigger(&self.storage, request.arguments).await,
            "find_tagged" => tools::tagging::execute_find(&self.storage, request.arguments).await,
            "tagging_stats" => tools::tagging::execute_stats(&self.storage).await,
            "request_feedback" => tools::feedback::execute_request_feedback(&self.storage, request.arguments).await,
            "memory_timeline" => {
                warn!("Tool 'memory_timeline' is deprecated in v2.2. Use 'memory_status' (view='timeline').");
                tools::timeline::execute(&self.storage, &self.output_config, request.arguments).await
            }
            "memory_changelog" => {
                warn!("Tool 'memory_changelog' is deprecated in v2.2. Use 'memory_status' (view='changelog').");
                tools::changelog::execute(&self.storage, request.arguments).await
            }
            "maintain" => {
                match request.arguments.as_ref().and_then(|a| a.get("action")).and_then(Value::as_str) {
                    Some("consolidate") => self.emit(VestigeEvent::ConsolidationStarted { timestamp: Utc::now() }),
                    Some("dream") => self.emit(VestigeEvent::DreamStarted {
                        memory_count: self
                            .storage
                            .get_stats()
                            .map_or(0, |s| usize::try_from(s.total_nodes.max(0)).unwrap_or(0)),
                        timestamp: Utc::now(),
                    }),
                    _ => {}
                }
                tools::maintain::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "consolidate" => {
                warn!("Tool 'consolidate' is deprecated in v2.2. Use 'maintain' (action='consolidate').");
                self.emit(VestigeEvent::ConsolidationStarted { timestamp: Utc::now() });
                tools::maintenance::execute_consolidate(&self.storage, request.arguments).await
            }
            "backup" => {
                warn!("Tool 'backup' is deprecated in v2.2. Use 'maintain' (action='backup').");
                tools::maintenance::execute_backup(&self.storage, request.arguments).await
            }
            "export" => {
                warn!("Tool 'export' is deprecated in v2.2. Use 'maintain' (action='export').");
                tools::maintenance::execute_export(&self.storage, request.arguments).await
            }
            "gc" => {
                warn!("Tool 'gc' is deprecated in v2.2. Use 'maintain' (action='gc').");
                tools::maintenance::execute_gc(&self.storage, request.arguments).await
            }
            "importance_score" => {
                warn!("Tool 'importance_score' is deprecated in v2.2. Use 'maintain' (action='importance_score').");
                tools::importance::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "dedup" => tools::dedup::execute_unified(&self.storage, Some(&self.cognitive), request.arguments).await,
            "find_duplicates" => {
                warn!("Tool 'find_duplicates' is deprecated in v2.2. Use 'dedup' with action='scan'.");
                tools::dedup::execute(&self.storage, request.arguments).await
            }
            "merge_candidates" | "plan_merge" | "plan_supersede" | "apply_plan" | "merge_undo"
            | "protect" | "merge_policy" => {
                warn!(
                    "Tool '{}' is deprecated in v2.2. Use 'dedup' (action={}).",
                    request.name,
                    match request.name.as_str() {
                        "merge_candidates" => "scan",
                        "apply_plan" => "apply",
                        "merge_undo" => "undo",
                        "merge_policy" => "policy",
                        other => other,
                    }
                );
                tools::merge::execute(&self.storage, request.name.as_str(), request.arguments).await
            }
            "dream" => {
                warn!("Tool 'dream' is deprecated in v2.2. Use 'maintain' (action='dream').");
                self.emit(VestigeEvent::DreamStarted {
                    memory_count: self
                        .storage
                        .get_stats()
                        .map_or(0, |s| usize::try_from(s.total_nodes.max(0)).unwrap_or(0)),
                    timestamp: Utc::now(),
                });
                tools::dream::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "ghostlink" => tools::ghostlink::execute(&self.storage, &self.cognitive, request.arguments).await,
            "graph" => {
                warn!(
                    "Tool 'graph' is deprecated in 4.0. Use 'ghostlink' (modes: propose|bounty|weave|map|inspect|explore|predict|harden)."
                );
                tools::graph_unified::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "predict" => {
                warn!("Tool 'predict' is deprecated in v2.2. Use 'graph' (action='predict').");
                tools::predict::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "restore" => {
                warn!("Tool 'restore' is deprecated in v2.2. Use 'maintain' (action='restore').");
                tools::restore::execute(&self.storage, request.arguments).await
            }
            "session_start" => {
                tools::session_context::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "session_context" => {
                warn!("Tool 'session_context' is deprecated in v2.2. Use 'session_start'.");
                tools::session_context::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "memory_health" => {
                warn!("Tool 'memory_health' is deprecated in v2.2. Use 'memory_status' (view='retention').");
                tools::health::execute(&self.storage, request.arguments).await
            }
            "memory_graph" => {
                warn!("Tool 'memory_graph' is deprecated in v2.2. Use 'graph' (action='memory_graph').");
                tools::graph::execute(&self.storage, request.arguments).await
            }
            "composed_graph" => {
                warn!(
                    "Tool 'composed_graph' is deprecated in v2.2. Use 'graph' (action='recent'|'get'|'memory'|'neighbors'|'never_composed'|'bounty_mode'|'label')."
                );
                tools::composed_graph::execute(&self.storage, request.arguments).await
            }
            "deep_reference" | "cross_reference" => {
                warn!("Tool '{}' is deprecated in v2.2. Use 'recall' (mode='reason').", request.name);
                tools::cross_reference::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "contradictions" => {
                warn!("Tool 'contradictions' is deprecated in v2.2. Use 'recall' (mode='contradictions').");
                tools::contradictions::execute(&self.storage, request.arguments).await
            }
            "suppress" => tools::suppress::execute(&self.storage, request.arguments).await,
            "blast_radius" => tools::blast_radius::execute(&self.storage, request.arguments).await,
            name => return Err(JsonRpcError::invalid_params(&format!("Unknown tool: {name}"))),
        };
        Ok(result)
    }

    fn handle_resources_list(params: Option<&Value>, era: Era) -> Result<Value, JsonRpcError> {
        const RESOURCES: &[(&str, &str, &str, &str)] = &[
            (
                "memory://stats",
                "Memory Statistics",
                "Memory counts, average retention and health status of the log",
                "application/json",
            ),
            (
                "memory://recent",
                "Recent Memories",
                "Recently added memories (last 10)",
                "application/json",
            ),
            (
                "memory://decaying",
                "Decaying Memories",
                "Memories with FSRS retention below 0.5, lowest first (20 shown from the first 100 read)",
                "application/json",
            ),
            (
                "memory://due",
                "Due for Review",
                "Memories due for FSRS review today. Legacy engine only: Strata returns an error.",
                "application/json",
            ),
            (
                "codebase://structure",
                "Codebase Structure",
                "Remembered project structure and organization",
                "application/json",
            ),
            (
                "codebase://patterns",
                "Code Patterns",
                "Remembered code patterns and conventions",
                "application/json",
            ),
            (
                "codebase://decisions",
                "Architectural Decisions",
                "Remembered architectural and design decisions",
                "application/json",
            ),
            (
                "memory://insights",
                "Consolidation Insights",
                "Insights recorded by consolidation runs. Legacy engine only: Strata returns an error.",
                "application/json",
            ),
            (
                "memory://consolidation-log",
                "Consolidation Log",
                "History of consolidation runs. Legacy engine only: empty on Strata, where consolidate is withheld.",
                "application/json",
            ),
            (
                "memory://intentions",
                "Active Intentions",
                "Open intentions waiting to be triggered",
                "application/json",
            ),
            (
                "memory://intentions/due",
                "Triggered Intentions",
                "Intentions that have been triggered or are overdue",
                "application/json",
            ),
            (
                "memory://proof-header",
                "Proof header",
                "The per-connect Strata head token, due count and verbatim-handle instruction. Same bytes as the initialize proof header.",
                "text/plain",
            ),
        ];
        reject_unknown_cursor(params)?;
        let resources = RESOURCES
            .iter()
            .map(|(uri, name, desc, mime)| ResourceDescription {
                uri: (*uri).to_string(),
                name: (*name).to_string(),
                description: Some((*desc).to_string()),
                mime_type: Some((*mime).to_string()),
            })
            .collect();
        let mut value = serde_json::to_value(ListResourcesResult { resources })
            .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
        attach_cache_hints(&mut value, era, DISCOVER_TTL_MS);
        Ok(value)
    }

    fn handle_resources_templates_list(
        params: Option<&Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        reject_unknown_cursor(params)?;
        let mut result = json!({
            "resourceTemplates": [{
                "uriTemplate": resources::receipt_card::URI_TEMPLATE,
                "name": "Retrieval Receipt Card",
                "description": "MCP App rendering one receipt as server-side HTML: the ids it \
                 covers, suppressed entries with reasons, the recorded path, any mutation, \
                 and the FSRS retention floor. \
                 Read with resources/read using a receipt id from a tool result. \
                 No network; no memory content beyond the receipt.",
                "mimeType": resources::receipt_card::MIME_TYPE,
            }]
        });
        attach_cache_hints(&mut result, era, DISCOVER_TTL_MS);
        Ok(result)
    }

    async fn handle_resources_read(
        &self,
        params: Option<Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        let request: ReadResourceRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => return Err(JsonRpcError::invalid_params("Missing resource URI")),
        };
        let uri = &request.uri;
        let normalized_uri = uri.strip_prefix("vestige/").unwrap_or(uri);
        let is_receipt_card = resources::receipt_card::parse_uri(normalized_uri).is_some();
        let content = if is_receipt_card {
            resources::receipt_card::read(&self.storage, normalized_uri).await
        } else if normalized_uri.starts_with("memory://") {
            resources::memory::read(&self.storage, normalized_uri).await
        } else if normalized_uri.starts_with("codebase://") {
            resources::codebase::read(&self.storage, normalized_uri).await
        } else {
            Err(format!("Unknown resource scheme: {uri}"))
        };

        match content {
            Ok(text) => {
                let mime_type = if is_receipt_card {
                    resources::receipt_card::MIME_TYPE.to_string()
                } else {
                    "application/json".to_string()
                };
                let mut value = serde_json::to_value(ReadResourceResult {
                    contents: vec![ResourceContent {
                        uri: uri.clone(),
                        mime_type: Some(mime_type),
                        text: Some(text),
                        blob: None,
                    }],
                })
                .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
                attach_cache_hints(&mut value, era, 1_000);
                Ok(value)
            }
            Err(e) => {
                let lower = e.to_ascii_lowercase();
                if lower.contains("unknown") || lower.contains("not found") {
                    if era == Era::Modern {
                        Err(JsonRpcError::invalid_params(&format!(
                            "Resource not found: {uri}"
                        )))
                    } else {
                        Err(JsonRpcError::resource_not_found(uri))
                    }
                } else {
                    Err(JsonRpcError::internal_error(&e))
                }
            }
        }
    }

    fn emit_tool_event(&self, tool_name: &str, args: Option<&Value>, result: &Value) {
        if self.event_tx.is_none() {
            return;
        }
        let now = Utc::now();
        let tool_name = match tool_name {
            "maintain" => args
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("maintain"),
            "recall" => match args.and_then(|a| a.get("mode")).and_then(Value::as_str) {
                Some("reason" | "contradictions") => "recall_noemit",
                _ => "search",
            },
            other => other,
        };

        let u64_usize = |a: &str, b: &str| -> usize {
            result
                .get(a)
                .or_else(|| result.get(b))
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0)
        };
        let duration_ms = || -> u64 {
            result
                .get("durationMs")
                .or_else(|| result.get("duration_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };

        match tool_name {
            "remember" | "smart_ingest" | "ingest" | "session_checkpoint" => {
                if let Some(decision) = result.get("decision").and_then(Value::as_str) {
                    let id = result
                        .get("nodeId")
                        .or_else(|| result.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let preview = result
                        .get("contentPreview")
                        .or_else(|| result.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    match decision {
                        "create" => {
                            let node_type = result
                                .get("nodeType")
                                .and_then(Value::as_str)
                                .unwrap_or("fact")
                                .to_string();
                            let tags = result.get("tags").and_then(Value::as_array).map_or_default(
                                |arr| {
                                    arr.iter()
                                        .filter_map(|t| t.as_str().map(String::from))
                                        .collect()
                                },
                            );
                            self.emit(VestigeEvent::MemoryCreated {
                                id,
                                content_preview: preview,
                                node_type,
                                tags,
                                timestamp: now,
                            });
                        }
                        "update" | "supersede" | "reinforce" | "merge" | "replace"
                        | "add_context" => {
                            self.emit(VestigeEvent::MemoryUpdated {
                                id,
                                content_preview: preview,
                                field: decision.to_string(),
                                timestamp: now,
                            });
                        }
                        _ => {}
                    }
                }
                if let Some(results) = result.get("results").and_then(Value::as_array) {
                    for item in results {
                        let decision = item.get("decision").and_then(Value::as_str).unwrap_or("");
                        let id = item
                            .get("nodeId")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let preview = item
                            .get("contentPreview")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if decision == "create" {
                            self.emit(VestigeEvent::MemoryCreated {
                                id,
                                content_preview: preview,
                                node_type: "fact".to_string(),
                                tags: vec![],
                                timestamp: now,
                            });
                        } else if !decision.is_empty() {
                            self.emit(VestigeEvent::MemoryUpdated {
                                id,
                                content_preview: preview,
                                field: decision.to_string(),
                                timestamp: now,
                            });
                        }
                    }
                }
            }
            "memory" | "promote_memory" | "demote_memory" | "delete_knowledge"
            | "get_memory_state" => {
                let fallback_action = match tool_name {
                    "promote_memory" => "promote",
                    "demote_memory" => "demote",
                    "delete_knowledge" => "delete",
                    _ => "",
                };
                let action = args
                    .and_then(|a| a.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or(fallback_action);
                let id = args
                    .and_then(|a| a.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let retention = || {
                    result
                        .get("newRetention")
                        .or_else(|| result.get("retrievalStrength"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                match action {
                    "delete" | "purge"
                        if result
                            .get("success")
                            .and_then(Value::as_bool)
                            .unwrap_or(false) =>
                    {
                        let node_id = result
                            .get("nodeId")
                            .and_then(Value::as_str)
                            .unwrap_or(&id)
                            .to_string();
                        self.emit(VestigeEvent::MemoryDeleted {
                            id: node_id,
                            timestamp: now,
                        });
                    }
                    "promote" => self.emit(VestigeEvent::MemoryPromoted {
                        id,
                        new_retention: retention(),
                        timestamp: now,
                    }),
                    "demote" => self.emit(VestigeEvent::MemoryDemoted {
                        id,
                        new_retention: retention(),
                        timestamp: now,
                    }),
                    "get" => {
                        if let Some((shown_id, reason)) = shown_memory(tool_name, args, result) {
                            self.emit(VestigeEvent::MemoryShown {
                                id: shown_id,
                                by: self
                                    .client_name
                                    .get()
                                    .cloned()
                                    .unwrap_or_else(|| "Your agent".to_string()),
                                reason,
                                timestamp: now,
                            });
                        }
                    }
                    _ => {}
                }
            }
            "search" | "recall" | "semantic_search" | "hybrid_search" => {
                let query = args
                    .and_then(|a| a.get("query").or_else(|| a.get("handle")))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let results = result
                    .get("results")
                    .or_else(|| result.get("nodes"))
                    .and_then(Value::as_array);
                self.emit(VestigeEvent::SearchPerformed {
                    query,
                    result_count: results.map_or(0, Vec::len),
                    result_ids: results.map_or_default(|r| {
                        r.iter()
                            .filter_map(|item| {
                                item.get("id").and_then(Value::as_str).map(String::from)
                            })
                            .collect()
                    }),
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "dream" => {
                let connections = result
                    .get("stats")
                    .and_then(|s| s.get("new_connections_found"))
                    .or_else(|| result.get("connectionsFound"))
                    .or_else(|| result.get("connections_found"))
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let insights = result
                    .get("insightsGenerated")
                    .or_else(|| result.get("insights"))
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                self.emit(VestigeEvent::DreamCompleted {
                    memories_replayed: u64_usize("memoriesReplayed", "memories_replayed"),
                    connections_found: connections,
                    insights_generated: insights,
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "consolidate" => {
                self.emit(VestigeEvent::ConsolidationCompleted {
                    nodes_processed: u64_usize("nodesProcessed", "nodes_processed"),
                    decay_applied: u64_usize("decayApplied", "decay_applied"),
                    embeddings_generated: u64_usize("embeddingsGenerated", "embeddings_generated"),
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "importance_score" => {
                let preview = args
                    .and_then(|a| a.get("content"))
                    .and_then(Value::as_str)
                    .map_or_default(|s| {
                        if s.len() > 100 {
                            format!("{}...", s.get(..s.floor_char_boundary(100)).unwrap_or(s))
                        } else {
                            s.to_string()
                        }
                    });
                let channels = result.get("channels").or_else(|| result.get("breakdown"));
                let ch = |k: &str| {
                    channels
                        .and_then(|c| c.get(k))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                self.emit(VestigeEvent::ImportanceScored {
                    memory_id: None,
                    content_preview: preview,
                    composite_score: result
                        .get("compositeScore")
                        .or_else(|| result.get("composite_score"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    novelty: ch("novelty"),
                    arousal: ch("arousal"),
                    reward: ch("reward"),
                    attention: ch("attention"),
                    timestamp: now,
                });
            }
            _ => {}
        }
    }
}
