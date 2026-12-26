use super::*;

#[derive(Clone, Debug, Default)]
pub(in crate::tools::reflex) struct HostDecision {
    pub block_reason: Option<String>,
    pub permission_decision: Option<String>,
    pub permission_reason: Option<String>,
    pub permit_behavior: Option<String>,
    pub permit_message: Option<String>,
    pub updated_input: Option<Value>,
    pub retry: Option<bool>,
    pub halt_loop: bool,
    pub stop_reason: Option<String>,
    pub exit_code: Option<i32>,
    pub overdue_item: Option<Value>,
    pub system_message: Option<String>,
    pub rewrite_notes: Vec<String>,
    pub ledger: Value,
}

impl HostDecision {
    pub(super) fn deny_pre_tool(&mut self, reason: impl Into<String>) {
        self.permission_decision = Some("deny".into());
        self.permission_reason = Some(reason.into());
    }

    pub(super) fn deny_pre_tool_with_halt(&mut self, reason: String, halt: bool) {
        self.permission_decision = Some("deny".into());
        self.permission_reason = Some(reason.clone());
        if halt {
            self.halt_loop = true;
            self.stop_reason = Some(reason);
        }
    }
}

pub(in crate::tools::reflex) fn cap_context(text: &str) -> String {
    if text.chars().count() <= CONTEXT_CAP {
        return text.to_string();
    }
    let note = "… [Vestige ledger: context truncated to 10000 characters]";
    let room = CONTEXT_CAP.saturating_sub(note.chars().count());
    let mut out = trim_chars(text, room);
    out.push_str(note);
    out
}

pub(in crate::tools::reflex) fn host_json(
    event: &str,
    format: &str,
    text: &str,
    d: &HostDecision,
) -> Value {
    let text = cap_context(text);
    let mut v = serde_json::Map::new();
    if format == "plain" {
        if !text.is_empty() {
            v.insert("context".into(), json!(text));
            v.insert("event".into(), json!(event));
        }
        write_top_level(&mut v, event, d);
        if let Some(p) = &d.permission_decision {
            v.insert("permissionDecision".into(), json!(p));
            if let Some(r) = &d.permission_reason {
                v.insert("permissionDecisionReason".into(), json!(r));
            }
        }
        if let Some(b) = &d.permit_behavior {
            v.insert("permitBehavior".into(), json!(b));
        }
        if let Some(u) = &d.updated_input {
            v.insert("updatedInput".into(), u.clone());
        }
        return Value::Object(v);
    }
    write_top_level(&mut v, event, d);
    if let Some(spec) = specific_output(event, &text, d) {
        v.insert("hookSpecificOutput".into(), spec);
    }
    Value::Object(v)
}

pub(super) fn write_top_level(
    v: &mut serde_json::Map<String, Value>,
    event: &str,
    d: &HostDecision,
) {
    let uses_decision = matches!(
        event,
        "Stop"
            | "SubagentStop"
            | "PostToolBatch"
            | "PreModelSwitch"
            | "UserPromptSubmit"
            | "PostToolUse"
            | "PreCompact"
            | "ConfigChange"
            | "TaskCreated"
            | "WorktreeRemove"
    );
    if uses_decision && let Some(reason) = &d.block_reason {
        v.insert("decision".into(), json!("block"));
        v.insert("reason".into(), json!(reason));
    }
    if d.halt_loop {
        v.insert("continue".into(), json!(false));
        if let Some(reason) = d
            .stop_reason
            .as_deref()
            .or(d.block_reason.as_deref())
            .or(d.permission_reason.as_deref())
        {
            v.insert("stopReason".into(), json!(reason));
        }
    }
    if let Some(msg) = &d.system_message {
        v.insert("systemMessage".into(), json!(msg));
    }
    if event == "WorktreeRemove"
        && let Some(code) = d.exit_code
    {
        v.insert("exitCode".into(), json!(code));
    }
}

pub(super) fn specific_output(event: &str, text: &str, d: &HostDecision) -> Option<Value> {
    let mut spec = serde_json::Map::new();
    let context_ok = !matches!(
        event,
        "PreModelSwitch"
            | "StopFailure"
            | "InstructionsLoaded"
            | "CwdChanged"
            | "FileChanged"
            | "DirectoryAdded"
            | "SessionEnd"
            | "Setup"
    );
    if context_ok && !text.is_empty() {
        spec.insert("additionalContext".into(), json!(text));
    }
    if matches!(event, "PreToolUse" | "PreModelSwitch") {
        if let Some(p) = &d.permission_decision {
            spec.insert("permissionDecision".into(), json!(p));
            if let Some(r) = &d.permission_reason {
                spec.insert("permissionDecisionReason".into(), json!(r));
            }
        }
        if let Some(u) = &d.updated_input {
            spec.insert("updatedInput".into(), u.clone());
        }
    }
    if event == "PermissionRequest"
        && let Some(behavior) = &d.permit_behavior
    {
        let mut decision = serde_json::Map::new();
        decision.insert("behavior".into(), json!(behavior));
        if behavior == "deny"
            && let Some(message) = &d.permit_message
        {
            decision.insert("message".into(), json!(message));
        }
        spec.insert("decision".into(), Value::Object(decision));
    }
    if event == "PermissionDenied"
        && let Some(retry) = d.retry
    {
        spec.insert("retry".into(), json!(retry));
    }
    if spec.is_empty() {
        return None;
    }
    spec.insert("hookEventName".into(), json!(event));
    Some(Value::Object(spec))
}

pub(in crate::tools::reflex) fn register_single_use(g: &mut Global, row: &GateRow, stop_d16: &str) {
    if row.kind != "PERMIT_GRANTED" || !row.single_use {
        return;
    }
    let Some(preview) =
        g.p.recent
            .iter()
            .rev()
            .find(|r| r.d16 == stop_d16)
            .map(|r| normalize_command(&r.preview))
            .filter(|c| !c.is_empty())
    else {
        return;
    };
    let id = row.d16();
    if g.p.permits.iter().any(|p| p.id == id) {
        return;
    }
    let command_hash =
        g.p.commands
            .iter()
            .rev()
            .find(|(_, d16)| d16 == stop_d16)
            .map_or_default(|(h, _)| h.clone());
    g.p.permits.push(Permit {
        id,
        command: preview,
        command_hash,
        session: row.session.clone(),
        expires: Utc::now().timestamp() + PERMIT_TTL_SECS,
        consumed: false,
        consumed_call: String::new(),
    });
    cap_vec_tail(&mut g.p.permits, 100);
    g.dirty = true;
}

pub(super) fn find_valid_permit_pos(
    permits: &[Permit],
    session: &str,
    norm_cmd: &str,
    cmd_hash: &str,
    now: i64,
) -> Option<usize> {
    permits.iter().position(|p| {
        !p.consumed
            && p.session == session
            && p.expires > now
            && (p.command == norm_cmd
                || (!p.command_hash.is_empty()
                    && !cmd_hash.is_empty()
                    && p.command_hash == cmd_hash))
    })
}

/// External git and filesystem probes precomputed strictly BEFORE acquiring
/// `std::sync::Mutex<Global>` so no subprocess spawn or disk walk ever blocks the mutex.
#[derive(Debug, Default)]
pub(in crate::tools::reflex) struct ExternalProbes {
    pub(in crate::tools::reflex) git_head: Option<String>,
    pub(in crate::tools::reflex) commit_facts: Option<crate::commit_receipt::CommitFacts>,
    pub(in crate::tools::reflex) dirty_worktree_reason: Option<String>,
    pub(in crate::tools::reflex) missing_commits: Vec<String>,
    pub(in crate::tools::reflex) missing_files: Vec<String>,
}

pub(in crate::tools::reflex) fn precompute_external_probes(inp: &Input) -> ExternalProbes {
    let mut probes = ExternalProbes::default();
    if !inp.cwd.is_empty()
        && pairing::is_shell(&inp.tool)
        && matches!(inp.event.as_str(), "PreToolUse" | "PostToolUse")
    {
        probes.git_head = pairing::git_head(&inp.cwd);
        if inp.event == "PostToolUse"
            && !response_has_mcp_error(&inp.tool_response)
            && (is_git_commit(&inp.command) || is_git_history_write(&inp.command))
            && let Some(ref sha) = probes.git_head
        {
            probes.commit_facts = crate::commit_receipt::read(Path::new(&inp.cwd), sha);
        }
    }
    if inp.event == "WorktreeRemove" {
        probes.dirty_worktree_reason = dirty_worktree(&inp.worktree_path);
    }
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop")
        && !inp.last_assistant_message.is_empty()
    {
        for sha in commit_handles(&inp.last_assistant_message) {
            if !commit_exists(&inp.cwd, &sha) {
                probes.missing_commits.push(sha);
            }
        }
        for path in file_handles(&inp.last_assistant_message) {
            if !cited_file_exists(&inp.cwd, &path) {
                probes.missing_files.push(path);
            }
        }
    }
    probes
}
