use super::{
    ALIAS_AUDIT_LOCK, BTreeMap, BufRead, BufReader, CANONICAL_TOOLS, Storage, TOOL_EVENT_LOCK,
    ToolSurface, Utc, Value, Write, json, open_append_private, warn,
};

pub(super) fn record_canonical_tool_event(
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
pub(super) fn audit_legacy_call_blocking(data_dir: &std::path::Path, name: &str) {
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

pub(super) async fn audit_legacy_call(storage: &Storage, name: &str) {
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

pub(super) fn migration_runtime_status(storage: &Storage) -> Value {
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

pub(super) fn shown_memory(
    tool_name: &str,
    args: Option<&Value>,
    result: &Value,
) -> Option<(String, String)> {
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
             \n\nCOMPOSITION MANDATE: When you receive memories from exhume or ghostlink, your response MUST follow this shape. \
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
         no lookalike text. Expose and call strictly the 3 agent tools: exhume, retrotrace, and fossilize. \
         Compose retrievals into recommendations rather than listing their contents when the user is making a decision."
            .to_string()
    };

    if is_control_plane {
        instructions.push_str("\nUse session for boot, intentions and status; fossilize for gated saves and inline salience receipts; exhume(handle=...) for exact handles or ids (free-text search is not supported); retrotrace for recorded evidence; curate for memory changes; precedent for receipts and verification.");
    } else {
        instructions.push_str("\nTOOLS: Use exhume(handle=...) with an exact id, handle, batch handles[], file path, tag_prefix, or recent=true. Use fossilize(action=\"save\", ...) for gated saves, supersessions (supersedes=[...]), and closures (closes=[...]). Use retrotrace for recorded causal evidence, forward blast radius, and pre-edit guards.");
    }

    instructions.push_str("\nRETROTRACE CONTRACT (ENFORCED — HARD-FAIL ON MISSING FIELDS): retrotrace follows lineage edges (derived_from, evidence_of, closes, corrects) freely to full depth, and at most ONE touched edge. On ANY codebase/decision/pattern save (or any save mentioning source files), fossilize(action=\"save\") REJECTS the write unless ALL FIVE are supplied: (1) repo_path pointing to an existing directory, (2) non-empty repo-relative files=[...] verified against repo_path, (3) exact path/to/file.ext:line frames inside content, (4) non-empty domain tags=[...], and (5) explicit typed links=[{\"kind\":\"derived_from\"|\"evidence_of\"|\"closes\"|\"supersedes\",\"to\":\"<id>\"}] OR an ingested HEAD commit receipt in Strata.");

    instructions.push_str("\nRULE & LESSON SYNTAX (fossilize): Only the owner makes rules. A RULE: line you save is a proposal and is not enforced until the owner approves it. Wrap rejected values in backticks inside decision_why.rejected_alternatives so Vestige enforces them automatically.");

    if is_control_plane {
        instructions.push_str("\nPROVE & WALK: On failures, run retrotrace(action='walk', start_points=[version_range/stack_frame/failing_test]) or shorthand file/symbol/raw_trace before guessing (returns diverse_causes, interaction_pairs, zombie_oscillations, trust_audit, env_drift). Before editing shared files, run retrotrace(action='blast', file='...') or retrotrace(action='fence', repoPath='<repo>', targets=['file:start-end']). When an expected cause is missing, run retrotrace(action='why_not', from_handle=..., expected_id=...). To prove every hunk in a fix commit is Halpern-Pearl necessary and catch tautological tests, run retrotrace(action='ablate', repoPath='<repo>', commit='HEAD', oracle_cmd='<cmd>'). After green tests, call retrotrace(action='prove', commit='<sha>', repoPath='<repo>', out='notes'). Respect active Execution Leases (vestige lease / vestige steer) and never bypass Operator stops.");
        instructions.push_str("\nDiscover actions with session(action='status', view='tools'); pass tool='<name>' for its exact schema. Choose calls that serve the task; no tool-call quota is required.");
    } else {
        instructions.push_str("\nPROVE & WALK: On failures, run retrotrace(action=\"walk\", file=\"...\", raw_trace=\"...\", from_handle=\"...\", start_points=[...]) before guessing. Before editing guarded lines, run retrotrace(action=\"blast\", file=\"...\") or retrotrace(action=\"fence\", repoPath=\"<repo>\", targets=[\"file:start-end\"]) for Chesterton's Fence and zombie checks. When an expected cause is missing, run retrotrace(action=\"why_not\", from_handle=\"...\", expected_id=\"...\"). After green tests, call retrotrace(action=\"prove\", commit=\"<sha>\", repoPath=\"<repo>\", out=\"notes\"). Choose calls that serve the task; no tool-call quota is required.");
    }

    instructions.push_str("\nUse exhume(handle=\"<memory-id>\") to read a memory. Native stability is a ranking signal, not proof of truth. Verify retrieved claims against current evidence.");
    instructions
}
