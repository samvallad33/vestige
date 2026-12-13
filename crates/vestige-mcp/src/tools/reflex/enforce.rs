//! Ledger enforcement for one hook firing.
//!
//! Host contract, checked against `https://code.claude.com/docs/en/hooks`
//! on 2026-11-16:
//!
//! - `additionalContext` lives in `hookSpecificOutput` and is capped at
//!   10,000 characters per string. Over that, the host spills to a file.
//! - Injected text is phrased as a ledger fact. Imperative banners are not
//!   used.
//! - `Stop` and `SubagentStop` block with top-level `decision: "block"` and
//!   `reason`. `onFailure` has no effect on those events (verified: "The
//!   field has no effect on these hooks: Stop, SubagentStop, TaskCompleted,
//!   and TeammateIdle").
//! - `PreToolUse` blocks with `hookSpecificOutput.permissionDecision:
//!   "deny"`. Top-level `decision` on this event is deprecated.
//! - `PermissionRequest` uses `hookSpecificOutput.decision.behavior`. Exit
//!   code 2 is not honored. A one-use allow never includes `updatedPermissions`.
//! - `PreModelSwitch` accepts top-level `decision: "block"` and
//!   `permissionDecision` of allow/deny/ask. It does not accept
//!   `additionalContext`.
//! - `PostToolBatch` `decision: "block"` stops the loop before the next
//!   model call.
//! - `WorktreeRemove` discards JSON. A command hook must exit non-zero.
//!   `exitCode` in this JSON is for the shim and for tests. Whether an MCP
//!   tool error counts as that non-zero exit is **unverified**.
//! - `StopFailure` ignores output. Reflex only records a snapshot.
//!
//! Unverified, and not relied on: the `Setup` matchers `--init` /
//! `--maintenance`, and the default `CLAUDE_CODE_HOOK_HEARTBEAT_INTERVAL_MS`.

use super::*;

/// Host cap for one `additionalContext` string. Verified 2026-11-16.
pub(super) const CONTEXT_CAP: usize = 10_000;
const STOP_BLOCK_CAP: u32 = 2;
const PERMIT_TTL_SECS: i64 = 15 * 60;
const MAX_CITATIONS: usize = 32;

/// Literal directive markers. Editable JSON, matched with `contains` and a
/// token boundary, never a regex and never a domain lexicon.
const DIRECTIVE_PHRASES_JSON: &str = r#"["remember this","remember that","never","always","rule:","from now on","going forward","don't ever","decision:"]"#;

/// StopFailure `error` values the host documents. Anything else is stored as
/// `unknown` so a raw provider string cannot land in the ledger.
const STOP_ERRORS: &[&str] = &[
    "rate_limit",
    "overloaded",
    "authentication_failed",
    "oauth_org_not_allowed",
    "account_on_hold",
    "billing_error",
    "invalid_request",
    "model_not_found",
    "server_error",
    "max_output_tokens",
    "cloud_credential_error",
    "unknown",
];

const SENSITIVE_TAGS: &[&str] = &["auth", "migration", "security"];

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Permit {
    pub id: String,
    pub command: String,
    pub session: String,
    pub expires: i64,
    pub consumed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Unpaired {
    pub sig: String,
    pub agent: String,
    pub command: String,
    pub exit_code: i64,
    pub turn: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Intention {
    pub id: String,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct StopSnap {
    pub error: String,
    pub files: Vec<String>,
    pub turn: u32,
    pub told: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct TurnLedger {
    pub pending: Vec<String>,
    pub pending_agent: String,
    pub stop_blocks: u32,
    pub unreceipted: Vec<String>,
    pub unpaired: Vec<Unpaired>,
    pub scopes_seen: Vec<String>,
    pub handles_told: Vec<String>,
    pub edited: Vec<String>,
    pub saved: Vec<String>,
    pub intentions: Vec<Intention>,
    pub stop_failure: Option<StopSnap>,
    /// Allowlisted witness commands that passed this turn: a commit receipt
    /// must carry each one as its gate output.
    #[serde(default)]
    pub gates: Vec<String>,
    /// What git says about each commit made this turn.
    #[serde(default)]
    pub commits: Vec<crate::commit_receipt::CommitFacts>,
    /// A receipt named the SHA but left facts out: `(sha, missing)`.
    #[serde(default)]
    pub receipt_gaps: Vec<(String, Vec<String>)>,
    /// Whether `SessionStart` has already audited instruction files in `cwd`.
    #[serde(default)]
    pub instruction_checked: bool,
    /// Last user prompt text observed this turn (for Output Operator false-abstention check).
    #[serde(default)]
    pub last_prompt: String,
    /// Tool calls executed in the current turn (for Execution Lease budget fuse).
    #[serde(default)]
    pub tool_calls_this_turn: u32,
    /// Canonical key of the most recent tool failure in this turn (for spin-loop breaker).
    #[serde(default)]
    pub last_fail_key: String,
    /// Consecutive identical failures without an intervening file edit.
    #[serde(default)]
    pub consecutive_same_fail: u32,
    /// Canonical failure signature tracked by Anti-Spiral across blind edits (cleared only on passing shell rerun or new turn).
    #[serde(default)]
    pub spiral_fail_key: String,
    /// Total identical failures in the current unresolved Anti-Spiral cycle, surviving blind edits.
    #[serde(default)]
    pub spiral_fail_count: u32,
    /// Mid-conversation anti-spiral stage (0=normal, 1=must call recall/causal_walk, 2=must call search_web/invoke_subagent).
    #[serde(default)]
    pub spiral_stage: u8,
    /// Canonical failure signature that triggered `spiral_stage`.
    #[serde(default)]
    pub spiral_sig: String,
    /// True once `causal_walk` or `recall` ran after the current failure cycle.
    #[serde(default)]
    pub spiral_investigated: bool,
    /// True once `search_web` or `invoke_subagent` ran after escalating to stage 2.
    #[serde(default)]
    pub spiral_escalated: bool,
    /// True when the active Stage-2 failure requires external web/UI inspection (`browser`/`search_web`).
    #[serde(default)]
    pub spiral_requires_web: bool,
    /// CLI binaries locked after an invalid `--flag` error until `--help` or source inspection runs.
    #[serde(default)]
    pub invalid_flag_locks: Vec<String>,
    /// Files whose Chesterton's Fence / Labile anchors have been explicitly inspected via `causal_walk`/`recall`.
    #[serde(default)]
    pub fenced_files: Vec<String>,
    /// Normalized hashes of user prompts already auto-captured as owner directives this session (prevents duplicates on multi-step PreInvocation).
    #[serde(default)]
    pub captured_prompt_hashes: Vec<String>,
    /// Canonical tool names completed during the current turn for ToolOrder checks.
    #[serde(default)]
    pub completed_tools: Vec<String>,
    /// Transient one-shot owner HALT directive captured in `observe` for `decide`.
    #[serde(skip)]
    pub pending_steer_halt: Option<String>,
    /// Quarantined subagent branch merge error persisted across subprocess calls to hard-block completion until resolved.
    #[serde(default)]
    pub quarantined_subagent_error: Option<String>,
    /// Exact unverified handles holding `quarantined_subagent_error` active until suppressed or superseded.
    #[serde(default)]
    pub quarantined_subagent_ids: Vec<String>,
}

impl TurnLedger {
    pub(super) fn begin_turn(&mut self) {
        self.pending.clear();
        self.stop_blocks = 0;
        self.unreceipted.clear();
        self.unpaired.clear();
        self.edited.clear();
        self.saved.clear();
        self.gates.clear();
        self.commits.clear();
        self.receipt_gaps.clear();
        self.last_prompt.clear();
        self.tool_calls_this_turn = 0;
        self.last_fail_key.clear();
        self.consecutive_same_fail = 0;
        self.spiral_fail_key.clear();
        self.spiral_fail_count = 0;
        self.spiral_stage = 0;
        self.spiral_sig.clear();
        self.spiral_investigated = false;
        self.spiral_escalated = false;
        self.spiral_requires_web = false;
        self.invalid_flag_locks.clear();
        self.completed_tools.clear();
        self.pending_steer_halt = None;
        if self.quarantined_subagent_ids.is_empty() {
            self.quarantined_subagent_error = None;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct HostDecision {
    pub block_reason: Option<String>,
    pub permission_decision: Option<String>,
    pub permission_reason: Option<String>,
    pub permit_behavior: Option<String>,
    pub permit_message: Option<String>,
    pub updated_input: Option<Value>,
    pub retry: Option<bool>,
    /// Hard-stop the agentic loop (`continue: false` + `stopReason`).
    pub halt_loop: bool,
    pub stop_reason: Option<String>,
    /// Advisory process status for hosts that honor exit codes.
    pub exit_code: Option<i32>,
    pub overdue_item: Option<Value>,
    pub ledger: Value,
}

pub(super) fn cap_context(text: &str) -> String {
    if text.chars().count() <= CONTEXT_CAP {
        return text.to_string();
    }
    let note = "… [Vestige ledger: context truncated to 10000 characters]";
    let room = CONTEXT_CAP.saturating_sub(note.chars().count());
    let mut out: String = text.chars().take(room).collect();
    out.push_str(note);
    out
}

pub(super) fn host_json(event: &str, format: &str, text: &str, d: &HostDecision) -> Value {
    let text = cap_context(text);
    let mut v = serde_json::Map::new();
    if format == "plain" {
        if !text.is_empty() {
            v.insert("context".into(), json!(text));
            v.insert("event".into(), json!(event));
        }
        write_top_level(&mut v, event, d);
        // The command shim maps these to each host's own deny shape.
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

fn write_top_level(v: &mut serde_json::Map<String, Value>, event: &str, d: &HostDecision) {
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
    if event == "WorktreeRemove"
        && let Some(code) = d.exit_code
    {
        v.insert("exitCode".into(), json!(code));
    }
}

fn specific_output(event: &str, text: &str, d: &HostDecision) -> Option<Value> {
    let mut spec = serde_json::Map::new();
    // PreModelSwitch does not accept additionalContext (verified).
    // StopFailure, and the observation-only events, ignore output.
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

pub(super) fn register_single_use(g: &mut Global, row: &GateRow, stop_d16: &str) {
    if row.kind != "PERMIT_GRANTED" || !row.single_use {
        return;
    }
    let Some(preview) =
        g.p.recent
            .iter()
            .rev()
            .find(|r| r.d16 == stop_d16)
            .map(|r| r.preview.clone())
    else {
        return;
    };
    let command = normalize_command(&preview);
    if command.is_empty() {
        return;
    }
    let id = row.d16();
    if g.p.permits.iter().any(|p| p.id == id) {
        return;
    }
    g.p.permits.push(Permit {
        id,
        command,
        session: row.session.clone(),
        expires: Utc::now().timestamp() + PERMIT_TTL_SECS,
        consumed: false,
    });
    if g.p.permits.len() > 100 {
        let drop_n = g.p.permits.len() - 100;
        g.p.permits.drain(..drop_n);
    }
    g.dirty = true;
}

/// Record what this firing changed and return factual lines for the turn budget.
pub(super) fn observe(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    if inp.session.is_empty() {
        return Vec::new();
    }
    note_intentions(g, inp);
    let mut lines = Vec::new();
    if matches!(
        inp.event.as_str(),
        "UserPromptSubmit" | "PreToolUse" | "PostToolUse" | "PostToolBatch"
    ) {
        let (steer_lines, steer_halt) =
            super::lease::consume_steers_for_session(storage.data_dir(), &inp.session);
        lines.extend(steer_lines);
        if steer_halt.is_some() {
            g.session(&inp.session).ledger.pending_steer_halt = steer_halt;
        }
    }
    match inp.event.as_str() {
        "UserPromptSubmit" => {
            if !inp.prompt.is_empty() {
                g.session(&inp.session)
                    .ledger
                    .last_prompt
                    .clone_from(&inp.prompt);
            }
            lines.extend(capture_and_surface_directives(g, inp, storage));
            lines.extend(handle_lines(g, inp, storage));
            lines.extend(resume_lines(g, inp));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "SessionStart" => {
            ensure_compiled_rules_bootstrapped(storage.as_ref());
            lines.extend(resume_lines(g, inp));
            lines.extend(instruction_file_lines(g, inp, storage));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "PreToolUse" => {
            lines.extend(scope_lines(g, inp, storage));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
            // Pre-edit Chesterton's Fence & Labile anchor checks are enforced as hard
            // `PreToolUse` `deny` verdicts in `pre_tool_use(...)` (never passive warnings).
        }
        "PostToolUse" => {
            note_gate(g, inp, storage);
            note_success(g, inp);
            note_store_receipts(g, inp, storage);
            let anomaly_reason = detect_exit0_output_anomaly(inp);
            let mut auto_escalated_msg: Option<String> = None;
            {
                let s = g.session(&inp.session);
                s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
                // Intervening file edit resets the Execution Lease spin-loop counter,
                // while preserving Anti-Spiral (`spiral_fail_key` / `spiral_fail_count`)
                // so blind edits without `causal_walk`/`recall` still escalate on repeat failure.
                if is_edit_tool(&inp.tool) {
                    s.ledger.last_fail_key.clear();
                    s.ledger.consecutive_same_fail = 0;
                }
                if let Some(reason) = anomaly_reason {
                    let fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
                    if s.ledger.last_fail_key == fail_key {
                        s.ledger.consecutive_same_fail =
                            s.ledger.consecutive_same_fail.saturating_add(1);
                    } else {
                        s.ledger.last_fail_key.clone_from(&fail_key);
                        s.ledger.consecutive_same_fail = 1;
                    }
                    if s.ledger.spiral_fail_key == fail_key {
                        s.ledger.spiral_fail_count = s.ledger.spiral_fail_count.saturating_add(1);
                    } else {
                        s.ledger.spiral_fail_key.clone_from(&fail_key);
                        s.ledger.spiral_fail_count = 1;
                    }
                    if s.ledger.spiral_investigated && !s.ledger.spiral_escalated {
                        let (route_hint, needs_web) =
                            classify_spiral_escalation(&fail_key, &inp.command, &inp.stderr);
                        s.ledger.spiral_stage = 2;
                        s.ledger.spiral_sig.clone_from(&fail_key);
                        s.ledger.spiral_requires_web = needs_web;
                        auto_escalated_msg = Some(format!(
                            "Vestige Anti-Spiral [Stage 2 / Exit-0 Anomaly]: `{fail_key}` reported `{reason}` even after local recall/walk. Stop local guesses — {route_hint}"
                        ));
                    } else {
                        if s.ledger.spiral_stage < 1 {
                            s.ledger.spiral_stage = 1;
                            s.ledger.spiral_sig.clone_from(&fail_key);
                        }
                        auto_escalated_msg = Some(format!(
                            "Vestige Anti-Spiral [Stage 1 / Exit-0 Anomaly]: `{fail_key}` exited 0 but output contains `{reason}`. Call `causal_walk` or `recall` before retrying or editing."
                        ));
                    }
                }
                let mcp_has_error = inp.tool_response.get("error").is_some()
                    || inp.tool_response.get("isError").and_then(Value::as_bool) == Some(true);
                if !mcp_has_error
                    && !inp.tool.is_empty()
                    && !s.ledger.completed_tools.iter().any(|t| t == &inp.tool)
                {
                    s.ledger.completed_tools.push(inp.tool.clone());
                    if s.ledger.completed_tools.len() > 128 {
                        s.ledger.completed_tools.remove(0);
                    }
                }
                if is_causal_walk_only(inp) && !mcp_has_error {
                    record_fenced_files(&mut s.ledger.fenced_files, inp);
                }
                if pairing::is_shell(&inp.tool)
                    && is_cli_help_command(&inp.command)
                    && let Some(bin) = extract_cli_binary(&inp.command)
                {
                    s.ledger.invalid_flag_locks.retain(|b| b != &bin);
                }
                if is_recall_or_walk(inp)
                    && !mcp_has_error
                    && (s.ledger.spiral_stage >= 1
                        || !s.ledger.unpaired.is_empty()
                        || s.ledger.consecutive_same_fail >= 1
                        || s.ledger.spiral_fail_count >= 1)
                {
                    s.ledger.spiral_investigated = true;
                    // If local Strata investigation returned 0 hits for an active failure,
                    // auto-escalate directly to Stage 2 so the agent searches the web / delegates
                    // instead of looping back into blind edits.
                    if response_has_zero_investigation_hits(&inp.tool_response)
                        && !s.ledger.spiral_escalated
                    {
                        let (route_hint, needs_web) = classify_spiral_escalation(
                            &s.ledger.spiral_sig,
                            &s.ledger.spiral_fail_key,
                            "",
                        );
                        s.ledger.spiral_stage = 2;
                        s.ledger.spiral_requires_web = needs_web;
                        auto_escalated_msg = Some(format!(
                            "Vestige Anti-Spiral [Stage 2 Auto-Escalation]: local `causal_walk`/`recall` returned 0 matching causes. {route_hint}"
                        ));
                    }
                }
                if is_web_or_subagent_for_lock(inp, s.ledger.spiral_requires_web)
                    && (s.ledger.spiral_stage >= 1 || !s.ledger.unpaired.is_empty())
                {
                    s.ledger.spiral_escalated = true;
                }
            }
            if let Some(msg) = auto_escalated_msg {
                lines.push(msg);
            }
            if pairing::is_shell(&inp.tool) {
                super::lease::release_mutex_for_session(storage.data_dir(), &inp.session);
            }
            if is_edit_tool(&inp.tool)
                || (pairing::is_shell(&inp.tool)
                    && (is_git_commit(&inp.command)
                        || inp.command.contains("git checkout")
                        || inp.command.contains("git merge")))
            {
                let touched = (!inp.file.is_empty()).then_some(inp.file.as_str());
                let _ = crate::cognitive_kernel::sweep_anchor_watch(storage.as_ref(), touched);
            }
            if tool_leaf(&inp.tool) == "curate" {
                let act = inp
                    .tool_input
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if matches!(act, "suppress" | "edit" | "link" | "focus") {
                    let target_opt = inp
                        .tool_input
                        .get("id")
                        .or_else(|| inp.tool_input.get("memoryId"))
                        .or_else(|| inp.tool_input.get("target_id"))
                        .or_else(|| inp.tool_input.pointer("/params/referent_handle"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let s = g.session(&inp.session);
                    if let Some(tid) = target_opt {
                        s.ledger.quarantined_subagent_ids.retain(|q| q != &tid);
                    }
                    if s.ledger.quarantined_subagent_ids.is_empty() {
                        s.ledger.quarantined_subagent_error = None;
                    }
                }
            }
            if !inp.agent.is_empty() && is_memory_write(inp) {
                let mut written_ids: Vec<String> = Vec::new();
                if let Some(nid) = inp
                    .tool_response
                    .get("nodeId")
                    .and_then(Value::as_str)
                    .filter(|id| is_memory_id(id))
                {
                    written_ids.push(nid.to_string());
                }
                if let Some(rows) = inp.tool_response.get("results").and_then(Value::as_array) {
                    for row in rows {
                        if let Some(nid) = row
                            .get("nodeId")
                            .and_then(Value::as_str)
                            .filter(|id| is_memory_id(id))
                            && !written_ids.iter().any(|x| x == nid)
                        {
                            written_ids.push(nid.to_string());
                        }
                    }
                }
                let input_content = inp
                    .tool_input
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let input_tags_unverified = inp
                    .tool_input
                    .get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .any(|t| t.eq_ignore_ascii_case("unverified"))
                    });
                let input_unverified = input_content.to_ascii_uppercase().contains("UNVERIFIED:")
                    || input_tags_unverified;
                for nid in written_ids {
                    let stored_unverified =
                        storage.get_node(&nid).ok().flatten().is_some_and(|m| {
                            m.content.to_ascii_uppercase().contains("UNVERIFIED:")
                                || m.tags.iter().any(|t| t.eq_ignore_ascii_case("unverified"))
                        });
                    let staged_entry = if input_unverified || stored_unverified {
                        format!("UNVERIFIED:{nid}")
                    } else {
                        nid
                    };
                    crate::cognitive_kernel::stage_subagent_write(
                        storage.as_ref(),
                        &inp.agent,
                        &staged_entry,
                    );
                }
            }
            emit_reflex_post_tool_telemetry(g, inp, storage.data_dir(), false);
        }
        "PostToolUseFailure" => {
            let spiral_eligible = spiral_counts_failure(inp);
            if spiral_eligible {
                note_failure(g, inp);
            }
            let fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
            let spiral_msg = {
                let s = g.session(&inp.session);
                s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
                if spiral_eligible
                    && pairing::is_shell(&inp.tool)
                    && is_invalid_cli_flag_error(&inp.stderr, &inp.error)
                    && let Some(bin) = extract_cli_binary(&inp.command)
                    && !s.ledger.invalid_flag_locks.iter().any(|b| b == &bin)
                {
                    s.ledger.invalid_flag_locks.push(bin);
                }
                if spiral_eligible {
                    if s.ledger.last_fail_key == fail_key {
                        s.ledger.consecutive_same_fail =
                            s.ledger.consecutive_same_fail.saturating_add(1);
                    } else {
                        s.ledger.last_fail_key.clone_from(&fail_key);
                        s.ledger.consecutive_same_fail = 1;
                    }
                    if s.ledger.spiral_fail_key == fail_key {
                        s.ledger.spiral_fail_count = s.ledger.spiral_fail_count.saturating_add(1);
                    } else {
                        s.ledger.spiral_fail_key.clone_from(&fail_key);
                        s.ledger.spiral_fail_count = 1;
                        // A brand-new failure key starts a fresh spiral. An investigation or an
                        // escalation of an earlier, different failure does not carry over: carrying
                        // `spiral_investigated` forward made the first failure of an unrelated
                        // command jump straight to Stage 2 and lock every shell, read, and edit
                        // behind search_web.
                        s.ledger.spiral_escalated = false;
                        s.ledger.spiral_investigated = false;
                        s.ledger.spiral_stage = 0;
                        s.ledger.spiral_sig.clear();
                        s.ledger.spiral_requires_web = false;
                    }
                    let already_failed_once = s.ledger.spiral_fail_count >= 2;
                    let failed_after_investigation =
                        s.ledger.spiral_investigated && !s.ledger.spiral_escalated;
                    if failed_after_investigation {
                        let (route_hint, needs_web) =
                            classify_spiral_escalation(&fail_key, &inp.command, &inp.stderr);
                        s.ledger.spiral_stage = 2;
                        s.ledger.spiral_sig.clone_from(&fail_key);
                        s.ledger.spiral_requires_web = needs_web;
                        Some(format!(
                            "Vestige Anti-Spiral [Stage 2]: `{fail_key}` failed again even after `causal_walk`/`recall`. Stop editing or retrying locally — {route_hint}"
                        ))
                    } else if already_failed_once {
                        if s.ledger.spiral_stage < 1 {
                            s.ledger.spiral_stage = 1;
                            s.ledger.spiral_sig.clone_from(&fail_key);
                        }
                        Some(format!(
                            "Vestige Anti-Spiral [Stage 1]: `{fail_key}` failed {} consecutive times. Do not retry blindly — call `causal_walk` or `recall` first.",
                            s.ledger.spiral_fail_count
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            lines.extend(failure_causal_walk_lines(g, inp, storage));
            if let Some(msg) = spiral_msg {
                lines.push(msg);
            }
            if pairing::is_shell(&inp.tool) {
                super::lease::release_mutex_for_session(storage.data_dir(), &inp.session);
            }
            emit_reflex_post_tool_telemetry(g, inp, storage.data_dir(), true);
        }
        "PostModelSwitch" => {
            lines.extend(crate::cognitive_kernel::anchor_watch_lines(
                storage.as_ref(),
                None,
            ));
            let edited = g.session(&inp.session).ledger.edited.clone();
            if !edited.is_empty() {
                lines.push(format!(
                    "Vestige PostModelSwitch bridge: active turn modified [{}]; verify causal lineage before continuing on `{}`.",
                    edited.join(", "),
                    if inp.to_model.is_empty() { "new model" } else { inp.to_model.as_str() }
                ));
            }
            if let Some(l) = super::lease::load_lease(storage.data_dir()).filter(|l| l.active) {
                lines.push(format!(
                    "Vestige Execution Lease `{}` remains active across model switch (allow_paths={}, deny_cmds={}).",
                    l.id,
                    l.allowed_paths.len(),
                    l.denied_command_patterns.len()
                ));
            }
        }
        "StopFailure" => note_stop_failure(g, inp),
        "SubagentStart" => {
            lines.extend(subagent_lines(g));
            if !inp.agent.is_empty() {
                let parent_held: Vec<String> =
                    held_ids(g, &inp.session, "").into_iter().take(16).collect();
                let (passport, branch) = crate::cognitive_kernel::issue_subagent_passport(
                    storage.as_ref(),
                    &inp.session,
                    &inp.agent,
                    parent_held,
                    &inp.tool_input,
                );
                lines.push(format!(
                    "SubagentPassport issued: `{}` (caveats={}, branch=`{}`).",
                    passport.passport_id,
                    passport.caveats.len(),
                    branch
                ));
            }
        }
        "SubagentStop" => {
            if !inp.agent.is_empty()
                && let Some(fold) =
                    crate::cognitive_kernel::fold_subagent_stop(storage.as_ref(), &inp.agent)
            {
                if fold.branch_merged {
                    lines.push(format!(
                        "SubagentPassport `{}` folded ({} trail edges, {} branch writes merged to main).",
                        fold.passport_id,
                        fold.trail_edges.len(),
                        fold.merged_count
                    ));
                } else if let Some(err) = fold.merge_error {
                    let handles_note = if fold.quarantined_handles.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", fold.quarantined_handles.join(", "))
                    };
                    let msg = format!(
                        "Output Operator blocked [COGNITIVE-KERNEL]: SubagentPassport `{}` branch merge quarantined{handles_note}: {err}. Verify with an execution receipt or suppress via curate(...) before stopping.",
                        fold.passport_id
                    );
                    let s = g.session(&inp.session);
                    for qid in fold.quarantined_handles {
                        if !qid.is_empty() && !s.ledger.quarantined_subagent_ids.contains(&qid) {
                            s.ledger.quarantined_subagent_ids.push(qid);
                        }
                    }
                    s.ledger.quarantined_subagent_error = Some(msg.clone());
                    lines.push(msg);
                }
            }
        }
        _ => {}
    }
    lines
}

pub(super) fn decide(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    _delivered: &str,
) -> HostDecision {
    let mut d = HostDecision::default();
    if inp.session.is_empty() {
        return d;
    }
    if inp.event == "UserPromptSubmit" {
        let s = g.session(&inp.session);
        if !s.ledger.pending.is_empty() {
            // The matched phrases only, never the prompt.
            d.ledger =
                json!({"pending_save": {"turn": s.turn, "phrases": s.ledger.pending.clone()}});
        }
    }
    if inp.no_enforce {
        return d;
    }
    match inp.event.as_str() {
        "Stop" | "SubagentStop" => stop_decision(g, inp, storage, &mut d),
        "PreToolUse" => {
            let pre_t0 = Instant::now();
            pre_tool_decision(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
        }
        "PermissionRequest" => permit_decision(g, inp, &mut d),
        "PermissionDenied" => permission_denied_decision(g, inp, &mut d),
        "PreModelSwitch" => model_decision(g, inp, &mut d),
        "WorktreeRemove" => worktree_decision(inp, &mut d),
        "PostToolBatch" => batch_decision(g, inp, storage, &mut d),
        _ => {}
    }
    let blocks = g.session(&inp.session).ledger.stop_blocks;
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        d.ledger = json!({
            "enforce": {
                "decision": if d.block_reason.is_some() { "block" } else { "allow" },
                "stopBlocks": blocks,
                "overdue": d.overdue_item.is_some(),
            }
        });
    }
    d
}


fn extract_reflex_rule_tag(reason: &str) -> &str {
    if let Some(open) = reason.find('[')
        && let Some(rel_close) = reason.get(open + 1..).and_then(|s| s.find(']'))
        && let Some(inner) = reason.get(open + 1..open + 1 + rel_close)
    {
        let token = inner.split_whitespace().next().unwrap_or(inner).trim();
        if !token.is_empty() {
            return token;
        }
    }
    if reason.contains("Operator already stopped") {
        return "OP-REPEAT-STOP";
    }
    if reason.contains("SubagentPassport") {
        return "PASSPORT-CAP";
    }
    if reason.contains("Execution Lease") || reason.contains("spin-loop") {
        return "EXEC-LEASE";
    }
    if reason.contains("Anti-Spiral") {
        return "ANTI-SPIRAL";
    }
    "REFLEX-GATE"
}

fn emit_reflex_pre_tool_telemetry(
    inp: &Input,
    data_dir: &Path,
    d: &HostDecision,
    elapsed: std::time::Duration,
) {
    let denied =
        d.permission_decision.as_deref() == Some("deny") || d.block_reason.is_some() || d.halt_loop;
    let mut pre = crate::dashboard::state::zeroed_pre_tool_use_payload();
    pre.runtime_id = vestige_telemetry::RuntimeKind::from_label(&inp.host) as u8;
    pre.verdict = if denied {
        vestige_telemetry::GateVerdict::Block as u8
    } else {
        vestige_telemetry::GateVerdict::Pass as u8
    };
    let reason = d
        .permission_reason
        .as_deref()
        .or(d.block_reason.as_deref())
        .or(d.stop_reason.as_deref())
        .unwrap_or("");
    pre.block_reason = if denied {
        let rl = reason.to_ascii_lowercase();
        if rl.contains("spiral") || rl.contains("spin-loop") || rl.contains("loop") {
            vestige_telemetry::BlockReason::LophatBeta1Loop as u8
        } else {
            vestige_telemetry::BlockReason::VestigeRules as u8
        }
    } else {
        vestige_telemetry::BlockReason::None as u8
    };
    let tlen = vestige_telemetry::copy_truncated_utf8(inp.tool.as_bytes(), &mut pre.tool_label);
    pre.tool_label_len = u8::try_from(tlen).unwrap_or(32);
    pre.latency_us = u32::try_from(elapsed.as_nanos().div_ceil(1_000)).unwrap_or(u32::MAX);
    pre.tool_name_hash = vestige_telemetry::fnv1a_64(inp.tool.as_bytes());
    let target = if !inp.command.is_empty() {
        inp.command.as_str()
    } else if !inp.file.is_empty() {
        inp.file.as_str()
    } else {
        reason
    };
    pre.target_resource_id = if target.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(target.as_bytes())
    };
    pre.session_hash = if inp.session.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(inp.session.as_bytes())
    };
    if denied {
        pre.set_rule_id(extract_reflex_rule_tag(reason));
    }
    pre.set_target_preview(target.as_bytes());
    let frame = vestige_telemetry::TelemetryFrame::from_pre_tool_use(
        0,
        crate::dashboard::state::AppState::now_us(),
        &pre,
    );
    crate::dashboard::state::emit_udp_telemetry_nonblocking(data_dir, &frame);
}

fn emit_reflex_post_tool_telemetry(
    g: &mut Global,
    inp: &Input,
    data_dir: &Path,
    is_failure_event: bool,
) {
    let mut post = crate::dashboard::state::zeroed_post_tool_use_payload();
    post.runtime_id = vestige_telemetry::RuntimeKind::from_label(&inp.host) as u8;
    let mcp_has_error = inp.tool_response.get("error").is_some()
        || inp.tool_response.get("isError").and_then(Value::as_bool) == Some(true);
    let reported_code = inp
        .tool_response
        .get("exitCode")
        .or_else(|| inp.tool_response.get("exit_code"))
        .and_then(Value::as_i64);
    post.exit_code = if let Some(code) = reported_code {
        i32::try_from(code).unwrap_or(1)
    } else {
        i32::from(is_failure_event || mcp_has_error || !inp.error.is_empty())
    };
    post.tool_name_hash = vestige_telemetry::fnv1a_64(inp.tool.as_bytes());
    let target = if !inp.file.is_empty() {
        inp.file.as_str()
    } else if !inp.command.is_empty() {
        inp.command.as_str()
    } else {
        ""
    };
    post.target_resource_id = if target.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(target.as_bytes())
    };
    let mut touched_hashes: Vec<u64> = Vec::with_capacity(4);
    if !inp.file.is_empty() {
        touched_hashes.push(vestige_telemetry::fnv1a_64(inp.file.as_bytes()));
    }
    if let Some(nid) = inp
        .tool_response
        .get("nodeId")
        .and_then(Value::as_str)
        .filter(|id| is_memory_id(id))
    {
        let h = vestige_telemetry::fnv1a_64(nid.as_bytes());
        if !touched_hashes.contains(&h) && touched_hashes.len() < 4 {
            touched_hashes.push(h);
        }
    }
    if let Some(s) = g.sessions.get(&inp.session) {
        for ed in s.ledger.edited.iter().rev() {
            if touched_hashes.len() >= 4 {
                break;
            }
            let h = vestige_telemetry::fnv1a_64(ed.as_bytes());
            if !touched_hashes.contains(&h) {
                touched_hashes.push(h);
            }
        }
    }
    for (idx, &h) in touched_hashes.iter().take(4).enumerate() {
        if let Some(slot) = post.touched_node_ids.get_mut(idx) {
            *slot = h;
        }
    }
    post.touched_count = u8::try_from(touched_hashes.len().min(4)).unwrap_or(0);
    post.session_hash = if inp.session.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(inp.session.as_bytes())
    };
    let tlen = vestige_telemetry::copy_truncated_utf8(inp.tool.as_bytes(), &mut post.tool_label);
    post.tool_label_len = u8::try_from(tlen).unwrap_or(32);

    let preview_src = if !inp.stdout.is_empty() {
        inp.stdout.as_str()
    } else if !inp.stderr.is_empty() {
        inp.stderr.as_str()
    } else if !inp.error_raw.is_empty() {
        inp.error_raw.as_str()
    } else if !inp.error.is_empty() {
        inp.error.as_str()
    } else {
        target
    };
    let slen = vestige_telemetry::copy_truncated_utf8(
        preview_src.as_bytes(),
        &mut post.stdout_diff_slice,
    );
    post.slice_len = u16::try_from(slen).unwrap_or(128);

    let frame = vestige_telemetry::TelemetryFrame::from_post_tool_use(
        0,
        crate::dashboard::state::AppState::now_us(),
        &post,
    );
    crate::dashboard::state::emit_udp_telemetry_nonblocking(data_dir, &frame);
}

fn note_intentions(g: &mut Global, inp: &Input) {
    let Some(rows) = inp.open_intentions.as_array() else {
        return;
    };
    let s = g.session(&inp.session);
    for row in rows {
        let id = row.get("id").and_then(Value::as_str).unwrap_or("").trim();
        if id.is_empty() || id.len() > 80 {
            continue;
        }
        let tags = row
            .get("tags")
            .and_then(Value::as_array)
            .map_or_default(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .filter(|t| t.len() <= 64)
                    .take(8)
                    .collect::<Vec<_>>()
            });
        if !s.ledger.intentions.iter().any(|i| i.id == id) {
            s.ledger.intentions.push(Intention {
                id: id.to_string(),
                tags,
            });
        }
    }
}

fn directive_phrases() -> Vec<String> {
    if let Ok(raw) = std::env::var("VESTIGE_DIRECTIVE_PHRASES")
        && let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(&raw)
    {
        let custom: Vec<String> = rows
            .iter()
            .filter_map(Value::as_str)
            .filter(|p| !p.is_empty() && p.len() <= 120)
            .take(128)
            .map(str::to_string)
            .collect();
        if !custom.is_empty() {
            return custom;
        }
    }
    serde_json::from_str(DIRECTIVE_PHRASES_JSON).unwrap_or_default()
}

fn note_directives(g: &mut Global, inp: &Input) {
    if inp.prompt.is_empty() {
        return;
    }
    let s = g.session(&inp.session);
    for phrase in directive_phrases() {
        if contains_phrase(&inp.prompt, &phrase) && !s.ledger.pending.iter().any(|p| p == &phrase) {
            s.ledger.pending.push(phrase);
            s.ledger.pending_agent.clone_from(&inp.agent);
        }
    }
}

fn is_conversational_venting_or_question(prompt: &str) -> bool {
    const VENTING_OR_CONVERSATIONAL: &[&str] = &[
        "i will never",
        "i'll never",
        "never works",
        "never working",
        "never work",
        "always broken",
        "were always broken",
        "this is why i",
        "crying",
        "fucking",
        "fuck",
        "shit",
        "terrible engineer",
        "throw it away",
        "never listened",
        "won't listen",
        "aren't listening",
        "are you kidding",
        "admit defeat",
        "delete vestige",
        "uninstall",
        "slopping",
        "infinitely broken",
        "completely broken",
        "vestige is dead",
        "vestige is so dead",
        "lying to me",
        "lied to me",
        "zero progress",
    ];
    let trimmed = prompt.trim();
    let lower = trimmed.to_ascii_lowercase();
    let starts_with_rule_spec = lower
        .lines()
        .any(|l| l.trim_start_matches(['-', '*', ' ']).starts_with("rule:"));
    if !starts_with_rule_spec && VENTING_OR_CONVERSATIONAL.iter().any(|p| lower.contains(p)) {
        return true;
    }
    let has_explicit_marker = [
        "rule:",
        "owner directive",
        "invariant:",
        "decision:",
        "from now on",
        "going forward",
        "remember this",
        "remember that",
    ]
    .iter()
    .any(|m| lower.contains(m));
    if has_explicit_marker {
        return false;
    }
    trimmed.contains('?')
}

fn is_standing_directive_prompt(prompt: &str) -> bool {
    let trimmed = prompt.trim();
    !is_conversational_venting_or_question(trimmed)
        && vestige_rules::is_imperative_directive_prompt(trimmed)
}

/// Autonomic pre-turn directive capture: persists standing directives into Strata
/// BEFORE token #1 and compiles them into active `O(1)` rules in `<data_dir>/rules/compiled_rules.json`
/// (never passive, never waiting for Stop).
fn capture_and_surface_directives(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
) -> Vec<String> {
    let mut lines = Vec::new();
    if inp.prompt.is_empty() || is_conversational_venting_or_question(&inp.prompt) {
        return lines;
    }
    let is_imperative = vestige_rules::is_imperative_directive_prompt(&inp.prompt);
    let matched: Vec<String> = directive_phrases()
        .into_iter()
        .filter(|phrase| contains_phrase(&inp.prompt, phrase))
        .collect();

    if !matched.is_empty() || is_imperative {
        if !inp.no_enforce && is_standing_directive_prompt(&inp.prompt) {
            let trimmed = inp.prompt.trim();
            let norm_for_hash = trimmed
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            let digest = sha2::Sha256::digest(norm_for_hash.as_bytes());
            let mut prompt_hash = String::with_capacity(16);
            for b in digest.iter().take(8) {
                let _ = std::fmt::Write::write_fmt(&mut prompt_hash, format_args!("{b:02x}"));
            }
            if g.session(&inp.session)
                .ledger
                .captured_prompt_hashes
                .contains(&prompt_hash)
            {
                return lines;
            }
            let content = trim_chars(trimmed, 1200);
            let mut tags = vec![
                "pinned".to_string(),
                "owner-directive".to_string(),
                "auto-reflex-directive".to_string(),
            ];
            for path in file_handles(trimmed).into_iter().take(4) {
                let tag = format!("file:{}", path.replace('\\', "/"));
                if !tags.contains(&tag) {
                    tags.push(tag);
                }
            }
            let node_type = "decision".to_string();
            match storage.ingest_in_scope(
                vestige_core::IngestInput {
                    content,
                    node_type,
                    tags,
                    ..Default::default()
                },
                "user",
            ) {
                Ok(node) => {
                    crate::circuit_index::mark_zset_delta(storage.as_ref(), &node.id, 1);
                    let compiled_count = vestige_rules::upsert_memory_rules(
                        storage.data_dir(),
                        &node.id,
                        &node.content,
                        &node.node_type,
                        &node.tags,
                        "user",
                        Utc::now().timestamp_millis(),
                    )
                    .map_or(0, |v| v.len());
                    let _ = crate::cognitive_kernel::compile_ingest_write(
                        storage.as_ref(),
                        &crate::cognitive_kernel::IntakeWriteRequest {
                            node_id: &node.id,
                            content: &node.content,
                            node_type: &node.node_type,
                            tags: &node.tags,
                            scope: "user",
                            repo_path: (!inp.cwd.is_empty()).then_some(inp.cwd.as_str()),
                            files: &[],
                        },
                    );
                    let s = g.session(&inp.session);
                    if !s.ledger.captured_prompt_hashes.contains(&prompt_hash) {
                        s.ledger.captured_prompt_hashes.push(prompt_hash);
                        if s.ledger.captured_prompt_hashes.len() > 32 {
                            s.ledger.captured_prompt_hashes.remove(0);
                        }
                    }
                    let turn = s.turn;
                    s.context(&inp.agent)
                        .hold(&node.id, turn, "reflex:auto-directive", None);
                    let mut preview_phrases: Vec<&str> =
                        matched.iter().take(3).map(String::as_str).collect();
                    if preview_phrases.is_empty() {
                        preview_phrases.push("imperative");
                    }
                    let compiled_suffix = if compiled_count > 0 {
                        format!(" ({compiled_count} active enforcement rule(s) compiled)")
                    } else {
                        String::new()
                    };
                    lines.push(format!(
                        "Vestige ledger: auto-saved owner directive (\"{}\") as {} [pinned, owner-directive]{} before response.",
                        preview_phrases.join("\", \""),
                        node.id,
                        compiled_suffix
                    ));
                }
                Err(_) => {
                    // Fail closed: if store write was refused (e.g. secret policy), keep Stop block active.
                    note_directives(g, inp);
                }
            }
        } else if !matched.is_empty()
            && (is_imperative
                || matched
                    .iter()
                    .any(|m| !matches!(m.as_str(), "never" | "always")))
        {
            note_directives(g, inp);
        }
    }
    lines
}

fn handle_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    let mut lines = Vec::new();
    let handles = prompt_handles(&inp.prompt);
    if handles.is_empty() {
        return lines;
    }
    let held = held_ids(g, &inp.session, &inp.agent);
    let s = g.session(&inp.session);
    for handle in handles {
        if s.ledger.handles_told.iter().any(|h| h == &handle) {
            continue;
        }
        let resolution = storage.resolve_handle(&handle);
        let [id] = resolution.ids.as_slice() else {
            continue;
        };
        if held.contains(id) {
            s.ledger.handles_told.push(handle);
            continue;
        }
        lines.push(format!("Vestige ledger: {handle} is on the log as {id}."));
        s.ledger.handles_told.push(handle);
        if lines.len() == 4 {
            break;
        }
    }
    lines
}

fn scope_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    let mut lines = Vec::new();
    let held = held_ids(g, &inp.session, &inp.agent);
    for scope in touched_scopes(inp) {
        let s = g.session(&inp.session);
        if s.ledger.scopes_seen.iter().any(|x| x == &scope) {
            continue;
        }
        s.ledger.scopes_seen.push(scope.clone());
        let tag = format!("scope:{scope}");
        let resolution = storage.resolve_handle(&tag);
        let [id] = resolution.ids.as_slice() else {
            continue;
        };
        if held.contains(id) {
            continue;
        }
        lines.push(format!(
            "Vestige ledger: scope {scope} is on the log as {id}."
        ));
        let turn = s.turn;
        s.context(&inp.agent).hold(id, turn, "reflex", None);
        if lines.len() == 3 {
            break;
        }
    }
    lines
}

fn instruction_file_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    const FILES: &[&str] = &[
        "CLAUDE.md",
        "AGENTS.md",
        "GEMINI.md",
        ".cursorrules",
        ".windsurfrules",
        ".vestige-rules",
    ];
    if inp.cwd.is_empty() {
        return Vec::new();
    }
    let already = g.session(&inp.session).ledger.instruction_checked;
    if already && !matches!(inp.source.as_str(), "compact" | "clear") {
        return Vec::new();
    }
    g.session(&inp.session).ledger.instruction_checked = true;
    let retired = g.p.retired.clone();
    let cwd = Path::new(&inp.cwd);
    let mut issues = Vec::new();
    for rel in FILES {
        let path = cwd.join(rel);
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 128 * 1024 {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for handle in memory_handles(&text) {
            match classify_handle(storage, &retired, &handle) {
                HandleDisposition::Live(_) => {}
                HandleDisposition::Replaced(target) => {
                    issues.push(format!("{rel}: {handle} -> {target}"));
                }
                HandleDisposition::Suppressed => {
                    issues.push(format!("{rel}: {handle} (suppressed)"));
                }
                HandleDisposition::Missing => {
                    issues.push(format!("{rel}: {handle} (missing)"));
                }
            }
            if issues.len() >= 8 {
                break;
            }
        }
        if issues.len() >= 8 {
            break;
        }
    }
    if issues.is_empty() {
        Vec::new()
    } else {
        vec![trim_chars(
            &format!(
                "Vestige ledger: instruction files cite stale or missing handles ({}).",
                issues.join("; ")
            ),
            1500,
        )]
    }
}

fn resume_lines(g: &mut Global, inp: &Input) -> Vec<String> {
    let s = g.session(&inp.session);
    let Some(snap) = s.ledger.stop_failure.clone() else {
        return Vec::new();
    };
    if snap.told {
        return Vec::new();
    }
    if let Some(sf) = s.ledger.stop_failure.as_mut() {
        sf.told = true;
    }
    let files = if snap.files.is_empty() {
        "no".to_string()
    } else {
        snap.files.len().to_string()
    };
    vec![format!(
        "Vestige ledger: turn {} ended on {} before Stop; {files} touched files are in the session snapshot.",
        snap.turn, snap.error
    )]
}

fn subagent_lines(g: &mut Global) -> Vec<String> {
    let rules: Vec<&str> =
        g.p.rules
            .iter()
            .rev()
            .take(6)
            .map(|(_, id)| id.as_str())
            .collect();
    let session_ids: Vec<String> = g.sessions.keys().cloned().collect();
    let mut debts = Vec::new();
    let mut intents = Vec::new();
    for id in &session_ids {
        if let Some(s) = g.sessions.get(id) {
            debts.extend(s.ledger.pending.iter().cloned());
            intents.extend(s.ledger.intentions.iter().map(|i| i.id.clone()));
        }
    }
    if rules.is_empty() && debts.is_empty() && intents.is_empty() {
        return Vec::new();
    }
    let line = format!(
        "Vestige ledger: parent rulebook {}; open debts {}; intentions {}.",
        list_or_none(&rules.iter().map(|s| (*s).to_string()).collect::<Vec<_>>()),
        list_or_none(&debts),
        list_or_none(&intents)
    );
    vec![trim_chars(&line, 1500)]
}

fn note_success(g: &mut Global, inp: &Input) {
    let agent = inp.agent.clone();
    let s = g.session(&inp.session);
    let live: HashSet<String> = s
        .open_failures
        .iter()
        .filter(|o| o.agent == agent)
        .map(|o| o.sig.clone())
        .collect();
    s.ledger
        .unpaired
        .retain(|u| u.agent != agent || live.contains(&u.sig));
    if is_prove(inp) {
        s.ledger.unpaired.retain(|u| u.agent != agent);
    }
    let mcp_has_error = inp.tool_response.get("error").is_some()
        || inp.tool_response.get("isError").and_then(Value::as_bool) == Some(true);
    let matches_locked_shell = pairing::is_shell(&inp.tool)
        && !is_cli_help_command(&inp.command)
        && !inp.command.to_ascii_lowercase().contains(" --version")
        && !is_tinbergen_supernormal_decoy(
            &s.ledger.spiral_fail_key,
            &inp.command,
            &inp.stdout,
            &inp.stderr,
        )
        && (s.ledger.spiral_fail_key.is_empty()
            || super::lease::failure_key(&inp.tool, &inp.file, &inp.command)
                == s.ledger.spiral_fail_key
            || extract_cli_binary(&inp.command).is_some_and(|b| {
                s.ledger
                    .spiral_fail_key
                    .to_ascii_lowercase()
                    .contains(&format!(":{b}"))
            }));
    let matches_locked_non_shell = !pairing::is_shell(&inp.tool)
        && !mcp_has_error
        && !s.ledger.spiral_fail_key.is_empty()
        && super::lease::failure_key(&inp.tool, &inp.file, &inp.command)
            == s.ledger.spiral_fail_key;
    if !s
        .ledger
        .unpaired
        .iter()
        .any(|u| u.agent == agent && u.turn == s.turn)
        && (is_prove(inp) || matches_locked_shell || matches_locked_non_shell)
    {
        s.ledger.last_fail_key.clear();
        s.ledger.consecutive_same_fail = 0;
        s.ledger.spiral_fail_key.clear();
        s.ledger.spiral_fail_count = 0;
        s.ledger.spiral_stage = 0;
        s.ledger.spiral_sig.clear();
        s.ledger.spiral_investigated = false;
        s.ledger.spiral_escalated = false;
        s.ledger.spiral_requires_web = false;
    }
    if is_edit_tool(&inp.tool) {
        let declared = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        for d in &declared {
            let norm = normalize_repo_path(d, &inp.cwd);
            if !norm.is_empty() && !s.ledger.edited.iter().any(|f| f == &norm) {
                s.ledger.edited.push(norm);
            }
        }
        let mut observed: Vec<String> = Vec::new();
        for key in ["modifiedFiles", "modified_files", "files"] {
            if let Some(arr) = inp.tool_response.get(key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(p) = item.as_str() {
                        observed.push(p.to_string());
                    }
                }
            }
        }
        for collateral in isolate_unexpected_efference_diff(&declared, &observed, &inp.cwd) {
            if !s.ledger.edited.iter().any(|f| f == &collateral) {
                s.ledger.edited.push(collateral);
            }
        }
    }
    if pairing::is_shell(&inp.tool)
        && is_git_commit(&inp.command)
        && let Some(sha) = pairing::git_head(&inp.cwd)
        && !s
            .ledger
            .unreceipted
            .iter()
            .any(|x| x.eq_ignore_ascii_case(&sha))
    {
        // The ledger keeps the full SHA git reports, so a receipt and the
        // `commit:<sha>` tag match exactly.
        let mut sha = sha;
        if let Some(facts) = crate::commit_receipt::read(Path::new(&inp.cwd), &sha) {
            sha.clone_from(&facts.sha);
            s.ledger.commits.retain(|c| c.sha != facts.sha);
            s.ledger.commits.push(facts);
        }
        if !s
            .ledger
            .unreceipted
            .iter()
            .any(|x| x.eq_ignore_ascii_case(&sha))
        {
            s.ledger.unreceipted.push(sha);
        }
    }
    if is_memory_write(inp) {
        let blob = format!("{}{}", inp.tool_response, inp.tool_input);
        s.ledger.pending.clear();
        settle_receipts(&mut s.ledger, &blob);
        let edited = s.ledger.edited.clone();
        for path in edited {
            if !s.ledger.saved.iter().any(|p| p == &path) {
                s.ledger.saved.push(path);
            }
        }
    }
}

/// A memory write that names a commit's SHA settles that commit only when it
/// also names every fact git reports (parents, branch, author, files) and
/// every gate this turn ran. Otherwise the gap is recorded for the reason.
fn settle_receipts(ledger: &mut TurnLedger, blob: &str) {
    let lower = blob.to_ascii_lowercase();
    let shas = ledger.unreceipted.clone();
    for sha in shas {
        if !lower.contains(&sha.to_ascii_lowercase()) {
            continue;
        }
        let missing = ledger
            .commits
            .iter()
            .find(|c| c.sha.eq_ignore_ascii_case(&sha))
            .map_or_default(|c| c.missing_in(blob, &ledger.gates));
        ledger
            .receipt_gaps
            .retain(|(s, _)| !s.eq_ignore_ascii_case(&sha));
        if missing.is_empty() {
            ledger.unreceipted.retain(|x| !x.eq_ignore_ascii_case(&sha));
        } else {
            ledger.receipt_gaps.push((sha, missing));
        }
    }
}

/// An allowlisted witness command that passed is a gate this turn ran.
fn note_gate(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    let command = inp.command.trim();
    if command.is_empty() || inp.cwd.is_empty() || !pairing::is_shell(&inp.tool) {
        return;
    }
    let Some(root) = witness::repo_root(Path::new(&inp.cwd)) else {
        return;
    };
    if !witness::config_for(storage.data_dir(), Some(&root)).is_allowed(command) {
        return;
    }
    let s = g.session(&inp.session);
    if !s.ledger.gates.iter().any(|x| x == command) {
        s.ledger.gates.push(command.to_string());
    }
}

/// A receipt the host did not echo back (an MCP response the hook could not
/// read) still counts when the store holds it: an agent receipt tagged
/// `commit:<sha>` that is not the machine receipt.
fn note_store_receipts(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    if !is_memory_write_tool(inp) {
        return;
    }
    settle_from_store(g, &inp.session, storage);
}

fn settle_from_store(g: &mut Global, session: &str, storage: &Arc<Storage>) {
    let shas = g.session(session).ledger.unreceipted.clone();
    for sha in shas {
        let ids = storage.resolve_handle(&format!("commit:{sha}")).ids;
        let mut texts = Vec::new();
        for id in ids.iter().take(16) {
            if let Some(node) = storage.get_node(id).ok().flatten()
                && !node.tags.iter().any(|t| {
                    t == crate::commit_receipt::AUTO_TAG
                        || t == crate::commit_receipt::RECEIPT_TAG
                        || t == "operator-stop"
                })
            {
                texts.push(node.content);
            }
        }
        if texts.is_empty() {
            continue;
        }
        let s = g.session(session);
        for text in texts {
            settle_receipts(&mut s.ledger, &format!("{sha} {text}"));
        }
    }
}

fn note_failure(g: &mut Global, inp: &Input) {
    let agent = inp.agent.clone();
    let turn = g.session(&inp.session).turn;
    let exit = parse_exit(&inp.error).unwrap_or(1);
    let command = if inp.command.is_empty() {
        String::new()
    } else {
        pairing::redact(&inp.command)
    };
    let current_words = pairing::words_of(&inp.tool, &inp.command);
    let fresh: Vec<Unpaired> = {
        let s = g.session(&inp.session);
        s.open_failures
            .iter()
            .filter(|o| o.agent == agent)
            .filter(|o| current_words.is_empty() || o.words == current_words)
            .filter(|o| {
                !s.ledger
                    .unpaired
                    .iter()
                    .any(|u| u.sig == o.sig && u.agent == agent)
            })
            .map(|o| Unpaired {
                sig: o.sig.clone(),
                agent: agent.clone(),
                command: if !command.is_empty()
                    && !current_words.is_empty()
                    && o.words == current_words
                {
                    command.clone()
                } else {
                    o.words.clone()
                },
                exit_code: exit,
                turn,
            })
            .collect()
    };
    g.session(&inp.session).ledger.unpaired.extend(fresh);
}

fn extract_failure_paths(text: &str) -> Vec<String> {
    let mut out = file_handles(text);
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>' | ','
            )
    }) {
        let trimmed = raw.trim_matches(|c: char| matches!(c, ':' | ';' | '.'));
        if trimmed.is_empty() || trimmed.len() > 260 || !trimmed.contains(['/', '\\']) {
            continue;
        }
        // Strip trailing :line or :line:col from stack frames and compiler diagnostics.
        let norm = trimmed.replace('\\', "/");
        let base = if let Some((path_part, rest)) = norm.split_once(':') {
            // Preserve Windows drive prefix like C:/...
            if path_part.len() == 1 && path_part.bytes().all(|b| b.is_ascii_alphabetic()) {
                if let Some((win_path, win_rest)) = rest.split_once(':')
                    && win_rest.chars().next().is_some_and(|c| c.is_ascii_digit())
                {
                    format!("{path_part}:{win_path}")
                } else {
                    norm.clone()
                }
            } else if rest.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                path_part.to_string()
            } else {
                norm.clone()
            }
        } else {
            norm
        };
        let has_ext = base.rsplit_once('.').is_some_and(|(_, ext)| {
            !ext.is_empty() && ext.len() <= 8 && ext.bytes().all(|b| b.is_ascii_alphanumeric())
        });
        if has_ext && !out.contains(&base) {
            out.push(base);
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

/// Invoke the real Strata `causal_walk` engine directly on `PostToolUseFailure`
/// so the agent receives ranked recorded causes BEFORE its next turn.
fn failure_causal_walk_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    let mut anchors: Vec<String> = Vec::new();
    let mut push_anchor = |raw: &str| {
        let norm = raw.trim().replace('\\', "/");
        if !norm.is_empty() && !anchors.contains(&norm) && anchors.len() < 10 {
            anchors.push(norm);
        }
    };
    if !inp.file.is_empty() {
        push_anchor(&inp.file);
    }
    for path in extract_failure_paths(&inp.error) {
        push_anchor(&path);
    }
    for path in extract_failure_paths(&inp.command) {
        push_anchor(&path);
    }
    let edited_recent: Vec<String> = g.session(&inp.session).ledger.edited.clone();
    for path in edited_recent.iter().rev().take(4) {
        push_anchor(path);
    }

    let cwd_norm = inp
        .cwd
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    let mut start_points: Vec<Value> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    for mid in memory_handles(&inp.error) {
        for id in storage.resolve_handle(&mid).ids.into_iter().take(2) {
            if seen_ids.insert(id.clone()) && start_points.len() < 12 {
                start_points.push(json!({"kind": "logged_write", "node_id": id}));
            }
        }
    }
    for path in &anchors {
        for id in storage
            .resolve_handle(&format!("file:{path}"))
            .ids
            .into_iter()
            .take(4)
        {
            if seen_ids.insert(id.clone()) && start_points.len() < 12 {
                start_points.push(json!({"kind": "logged_write", "node_id": id}));
            }
        }
        if !cwd_norm.is_empty()
            && let Some(rel) = path
                .strip_prefix(&cwd_norm)
                .map(|s| s.trim_start_matches('/'))
                .filter(|s| !s.is_empty() && *s != path.as_str())
        {
            for id in storage
                .resolve_handle(&format!("file:{rel}"))
                .ids
                .into_iter()
                .take(4)
            {
                if seen_ids.insert(id.clone()) && start_points.len() < 12 {
                    start_points.push(json!({"kind": "logged_write", "node_id": id}));
                }
            }
        }
        if start_points.len() < 12 {
            start_points.push(json!({"kind": "failing_test", "name": path}));
        }
    }

    let mut lines = Vec::new();
    if !start_points.is_empty()
        && let Ok(walk) = crate::tools::causal_walk::recorded_backward_walk(
            storage,
            Some(json!({
                "start_points": start_points,
                "scan_limit": 25
            })),
        )
        && let Some(causes) = walk.get("causes").and_then(Value::as_array)
    {
        let held = held_ids(g, &inp.session, &inp.agent);
        let turn = g.session(&inp.session).turn;
        for cause in causes {
            let Some(id) = cause.get("id").and_then(Value::as_str) else {
                continue;
            };
            if held.contains(id) {
                continue;
            }
            let snippet = cause
                .get("content_preview")
                .or_else(|| cause.get("content"))
                .and_then(Value::as_str)
                .map_or_default(|s| s.split_whitespace().collect::<Vec<_>>().join(" "));
            let node_type = cause
                .get("node_type")
                .or_else(|| cause.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("record");
            g.session(&inp.session).context(&inp.agent).hold(
                id,
                turn,
                "reflex:auto-causal-walk",
                None,
            );
            lines.push(format!(
                "Vestige auto-causal_walk: {id} [{node_type}] {} — call causal_walk(from_handle='{id}') to expand.",
                trim_chars(&snippet, 180)
            ));
            if lines.len() >= 3 {
                break;
            }
        }
    }
    lines
}

fn note_stop_failure(g: &mut Global, inp: &Input) {
    let error = if STOP_ERRORS.contains(&inp.error.as_str()) {
        inp.error.clone()
    } else {
        "unknown".to_string()
    };
    let s = g.session(&inp.session);
    let files = s.ledger.edited.clone();
    let turn = s.turn;
    s.ledger.stop_failure = Some(StopSnap {
        error,
        files,
        turn,
        told: false,
    });
}

fn stop_decision(g: &mut Global, inp: &Input, storage: &Arc<Storage>, d: &mut HostDecision) {
    let reasons = debts(g, inp, storage);
    let blocks = g.session(&inp.session).ledger.stop_blocks;
    let (reason, next, overdue) = apply_valve(blocks, &reasons);
    g.session(&inp.session).ledger.stop_blocks = next;
    if overdue {
        d.overdue_item = Some(overdue_item(inp, &reasons, next));
    }
    d.block_reason = reason;
}

fn pre_tool_decision(g: &mut Global, inp: &Input, storage: &Arc<Storage>, d: &mut HostDecision) {
    // Owner Execution Lease & instant mid-session HALT gate (highest priority).
    if let Some(reason) = g.session(&inp.session).ledger.pending_steer_halt.take() {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(reason.clone());
        d.halt_loop = true;
        d.stop_reason = Some(reason);
        return;
    }
    // Hard Deny: repeating an exact command that Operator already stopped while the stop remains open and unpermitted.
    if !inp.no_enforce && !inp.command.is_empty() {
        let cmd_hash = super::command_hash(&inp.command);
        let norm_cmd = normalize_command(&inp.command);
        let now = Utc::now().timestamp();
        let has_valid_permit = g.p.permits.iter().any(|p| {
            !p.consumed && p.session == inp.session && p.command == norm_cmd && p.expires > now
        });
        if !has_valid_permit
            && let Some(d16) = super::lookup(&g.p.commands, &cmd_hash).cloned()
            && g.p.open.iter().any(|o| o.d16 == d16)
        {
            let node = super::lookup(&g.p.done, &d16).cloned().unwrap_or_default();
            let rule_meta =
                g.p.recent
                    .iter()
                    .find(|r| r.d16 == d16)
                    .map(|r| (r.rule.clone(), r.ts.clone()))
                    .or_else(|| {
                        g.p.open
                            .iter()
                            .find(|o| o.d16 == d16)
                            .map(|o| (o.rule.clone(), o.ts.clone()))
                    });
            let (rule, ts) = rule_meta.unwrap_or_default();
            let when = if rule.is_empty() {
                String::new()
            } else {
                format!(" under {rule} at {}", super::hhmm(&ts))
            };
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(format!(
                "Operator already stopped this exact command{when} (receipt {d16}, memory {node}). Call precedent(handle=\"op-receipt-{d16}\") and take the safe path it named, or ask the owner for a one-time permit."
            ));
            return;
        }
    }
    let current_fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let (tool_calls_this_turn, last_fail_key, consecutive_same_fail) = {
        let s = g.session(&inp.session);
        (
            s.ledger.tool_calls_this_turn,
            s.ledger.last_fail_key.clone(),
            s.ledger.consecutive_same_fail,
        )
    };
    let verdict = super::lease::check_pre_tool(&super::lease::PreToolCheck {
        data_dir: storage.data_dir(),
        session: &inp.session,
        is_edit: is_edit_tool(&inp.tool),
        is_shell: pairing::is_shell(&inp.tool),
        file: &inp.file,
        command: &inp.command,
        tool_calls_this_turn,
        last_fail_key: &last_fail_key,
        consecutive_same_fail,
        current_fail_key: &current_fail_key,
    });
    if let Some(reason) = verdict.deny_reason {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(reason.clone());
        if verdict.halt_loop {
            d.halt_loop = true;
            d.stop_reason = Some(reason);
        }
        return;
    }
    // Cryptographic SubagentPassport capability gate: enforced BEFORE any tool executes.
    if !inp.agent.is_empty() {
        let target_path = (!inp.file.is_empty()).then_some(inp.file.as_str());
        let ns = inp
            .tool_input
            .get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let is_mutation =
            is_edit_tool(&inp.tool) || is_memory_write(inp) || pairing::is_shell(&inp.tool);
        if let Err(deny_reason) = crate::cognitive_kernel::verify_subagent_tool(
            storage.as_ref(),
            &inp.agent,
            tool_leaf(&inp.tool),
            target_path,
            ns,
            is_mutation,
        ) {
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(deny_reason);
            return;
        }
    }
    if !inp.no_enforce {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        let snap = load_effective_rules_snapshot(storage.data_dir());
        if !snap.rules.is_empty() {
            let engine = vestige_rules::RuleEngine::new(&snap);
            let write_text = extract_write_payload_text(&inp.tool_input);
            let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
            let candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
            let mut violations = Vec::new();
            if candidate_paths.is_empty() {
                violations = engine.evaluate_tool_payload(
                    &inp.tool,
                    None,
                    write_text.as_deref(),
                    (!inp.command.is_empty()).then_some(inp.command.as_str()),
                    cwd_path,
                );
            } else {
                for p in &candidate_paths {
                    violations = engine.evaluate_tool_payload(
                        &inp.tool,
                        Some(p.as_str()),
                        write_text.as_deref(),
                        (!inp.command.is_empty()).then_some(inp.command.as_str()),
                        cwd_path,
                    );
                    if !violations.is_empty() {
                        break;
                    }
                }
            }
            if violations.is_empty() {
                let mut completed = g
                    .sessions
                    .get(&inp.session)
                    .map_or_default(|s| s.ledger.completed_tools.clone());
                for t in &inp.completed_tools {
                    if !completed.iter().any(|existing| existing == t) {
                        completed.push(t.clone());
                    }
                }
                violations = engine.evaluate_tool_order(
                    &inp.tool,
                    (!inp.command.is_empty()).then_some(inp.command.as_str()),
                    &completed,
                );
            }
            if let Some(v) = violations.first() {
                d.permission_decision = Some("deny".into());
                d.permission_reason = Some(format!(
                    "Vestige Active Rule Gate [MEM-RULE {}]: {} (matched: `{}`). {}",
                    v.source_memory_id, v.summary, v.matched_snippet, v.remediation
                ));
                return;
            }
        }
    }
    if pairing::is_shell(&inp.tool) && is_git_commit(&inp.command) {
        let missing = unsaved(g, &inp.session);
        if !missing.is_empty() {
            let reason = format!(
                "Vestige ledger: files [{}] have no remember(...) receipt this turn.",
                missing.join(", ")
            );
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(reason);
            return;
        }
    }
    // Hard Pre-Edit Gate + Organ 2 (Matzinger Danger Co-Stimulation): block editing files with active
    // Chesterton's Fence, Labile drifted anchors, or co-stimulated conflict/danger tissue signals
    // strictly until `causal_walk` has inspected them (recall alone never unlocks a fence).
    if !inp.no_enforce && is_edit_tool(&inp.tool) {
        let candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
        let has_open_danger = g.sessions.get(&inp.session).is_some_and(|s| {
            !s.ledger.unpaired.is_empty()
                || !s.open_failures.is_empty()
                || s.ledger
                    .quarantined_subagent_error
                    .as_deref()
                    .is_some_and(|e| !e.is_empty())
        });
        for candidate in candidate_paths {
            let norm_file = normalize_repo_path(&candidate, &inp.cwd);
            let already_fenced = g.sessions.get(&inp.session).is_some_and(|s| {
                s.ledger
                    .fenced_files
                    .iter()
                    .any(|f| f == &norm_file || f == &candidate)
            });
            if !already_fenced {
                if let Some(danger_deny) = crate::cognitive_kernel::evaluate_danger_costimulation(
                    storage.as_ref(),
                    &candidate,
                    cwd_path,
                    has_open_danger,
                ) {
                    d.permission_decision = Some("deny".into());
                    d.permission_reason = Some(danger_deny);
                    return;
                }
                let report = crate::cognitive_kernel::simulate_edit_blast_radius(
                    storage.as_ref(),
                    &candidate,
                    cwd_path,
                );
                let fence_line = crate::tools::causal_frontier::pre_edit_fence_summary(
                    storage.as_ref(),
                    &candidate,
                    cwd_path,
                );
                if !report.labile_drifted_memories.is_empty() || fence_line.is_some() {
                    let mut detail = Vec::new();
                    if let Some(f) = fence_line {
                        detail.push(f);
                    }
                    if !report.labile_drifted_memories.is_empty() {
                        detail.push(format!(
                            "Labile/drifted anchored memories: [{}]",
                            report.labile_drifted_memories.join(", ")
                        ));
                    }
                    d.permission_decision = Some("deny".into());
                    d.permission_reason = Some(format!(
                        "Vestige Pre-Edit Gate [FENCE/LABILE]: `{norm_file}` has active invariants ({}). Call `causal_walk(action=\"fence\", ...)` on `{norm_file}` before editing.",
                        detail.join("; ")
                    ));
                    return;
                }
            }
            let new_write_text = extract_write_payload_text(&inp.tool_input);
            let old_write_text = extract_old_payload_text(&inp.tool_input);
            if let Some(rejected_deny) = check_counterfactual_rejected_alternatives(
                storage.as_ref(),
                &norm_file,
                &candidate,
                old_write_text.as_deref(),
                new_write_text.as_deref(),
            ) {
                d.permission_decision = Some("deny".into());
                d.permission_reason = Some(rejected_deny);
                return;
            }
        }
    }
    // Call Coach [CC-013]: block retrying a CLI binary that failed with an invalid `--flag` until `--help` runs.
    if pairing::is_shell(&inp.tool)
        && !is_cli_help_command(&inp.command)
        && let Some(bin) = extract_cli_binary(&inp.command)
        && g.sessions
            .get(&inp.session)
            .is_some_and(|s| s.ledger.invalid_flag_locks.iter().any(|b| b == &bin))
    {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(format!(
            "Call Coach [CC-013]: `{bin}` failed with an invalid CLI flag earlier this turn. Run `{bin} --help` or inspect its argument parser before retrying."
        ));
        return;
    }
    // Mid-Conversation Anti-Spiral Interrupt (Level 1: recall/causal_walk -> Level 2: search_web/invoke_subagent).
    if let Some(deny_reason) = anti_spiral_pre_tool_check(g, inp, &current_fail_key) {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(deny_reason);
        return;
    }
    if let Err(deny_reason) = coach_check_limits(inp) {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(deny_reason);
        return;
    }
    let mut current_input = inp.tool_input.clone();
    let mut rewritten = false;
    let mut notes = Vec::new();
    if let Some((coached, _coach_note)) = coach_rewrite_input(&inp.tool, &current_input) {
        current_input = coached;
        rewritten = true;
    }
    let mut swapped_inp = inp.clone();
    swapped_inp.tool_input = current_input.clone();
    if let Some((updated, swap_note)) = swap_replaced(&swapped_inp, storage) {
        current_input = updated;
        rewritten = true;
        notes.push(swap_note);
    }
    if rewritten {
        d.updated_input = Some(current_input);
        d.permission_decision = Some("allow".into());
        if !notes.is_empty() {
            d.permission_reason = Some(notes.join(" "));
        }
    }
}

/// Whether a failed call is a real build, test, or runtime failure that Anti-Spiral
/// should count. The same fixed table that Failure Pairing uses decides it, so a
/// probe that answers by failing (`where.exe`, `rg` with no match or no binary,
/// `git diff --quiet`, `Test-Path`), an interrupt, a refusal, or a gate stop is not
/// a spiral. An argument error on Vestige's own MCP tools is not one either: it is
/// not a build or test failure, and counting it made `causal_walk` itself lock the
/// shell behind `causal_walk`. Antigravity reports a failed command only as the
/// header `Command exited with code N.` in `error`, with the output in `stderr`,
/// so both are classified together.
fn spiral_counts_failure(inp: &Input) -> bool {
    if is_vestige_tool_name(&inp.tool) {
        return false;
    }
    let text = if inp.stderr.trim().is_empty() {
        inp.error.clone()
    } else {
        format!("{}\n{}", inp.error, inp.stderr)
    };
    pairing::classify(&inp.tool, &inp.command, &text, inp.interrupt).is_some()
}

pub(super) fn is_vestige_tool_name(tool: &str) -> bool {
    let trimmed = tool.trim();
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        return rest
            .split("__")
            .next()
            .is_some_and(|srv| srv.contains("vestige"));
    }
    matches!(
        tool_leaf(trimmed),
        "session"
            | "remember"
            | "recall"
            | "causal_walk"
            | "curate"
            | "precedent"
            | "memory"
            | "smart_ingest"
            | "ghostlink"
    )
}

fn coach_check_limits(inp: &Input) -> Result<(), String> {
    let leaf = tool_leaf(&inp.tool);
    if matches!(
        leaf.to_ascii_lowercase().as_str(),
        "invoke_subagent" | "task" | "agent"
    ) && let Some(obj) = inp.tool_input.as_object()
    {
        let kind = obj
            .get("TypeName")
            .or_else(|| obj.get("type_name"))
            .or_else(|| obj.get("subagent_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if kind == "research" {
            const WEB_INTENT: &[&str] = &[
                "http://",
                "https://",
                "scour the web",
                "search the web",
                "arxiv",
                "github.com",
                "latest docs",
                "leaderboard",
                "pricing",
            ];
            let prompt = obj
                .get("Prompt")
                .or_else(|| obj.get("prompt"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if WEB_INTENT.iter().any(|k| prompt.contains(k)) {
                return Err(
                    "Call Coach [CC-014]: Offline `research` subagent has no network access. Invoke `invoke_subagent` with `TypeName=\"browser\"` and `Model=\"flash\"` (fan out parallel scouts for multi-angle web research)."
                        .to_string(),
                );
            }
        }
        return Ok(());
    }
    if !is_vestige_tool_name(&inp.tool) {
        return Ok(());
    }
    let Some(obj) = inp.tool_input.as_object() else {
        return Ok(());
    };
    if matches!(leaf, "curate" | "memory")
        && matches!(
            obj.get("action").and_then(Value::as_str),
            Some("delete" | "purge")
        )
    {
        return Err("Call Coach [CC-010]: Strata is append-only; delete/purge are unavailable_in_4_0. Use curate(action=\"suppress\", ...) to hide a record permanently or curate(action=\"supersede\", ...) to replace a belief.".to_string());
    }
    if leaf == "remember"
        && obj
            .get("action")
            .and_then(Value::as_str)
            .is_none_or(|a| a == "save")
        && !obj.contains_key("items")
        && let Some(content) = obj.get("content").and_then(Value::as_str)
        && content.trim().is_empty()
    {
        return Err("Call Coach [CC-011]: remember `content` is empty or whitespace-only. Provide non-empty `content` or `items`.".to_string());
    }
    let is_weave = (leaf == "ghostlink"
        && obj
            .get("mode")
            .and_then(Value::as_str)
            .is_none_or(|m| m == "weave"))
        || (leaf == "curate" && obj.get("action").and_then(Value::as_str) == Some("weave"));
    if is_weave && let Some(note) = obj.get("note").and_then(Value::as_str) {
        let count = note.chars().count();
        if count > 500 {
            let mut fixed = obj.clone();
            let shortened: String = note.chars().take(500).collect();
            fixed.insert("note".into(), Value::String(shortened));
            return Err(format!(
                "Call Coach [CC-002]: weave note is {count} characters (limit: 500). Shorten `note` to <= 500 chars; corrected call: {}",
                Value::Object(fixed)
            ));
        }
    }
    Ok(())
}

fn coach_rewrite_input(tool: &str, tool_input: &Value) -> Option<(Value, String)> {
    if matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "invoke_subagent" | "task" | "agent"
    ) && let Some(obj) = tool_input.as_object()
    {
        let kind = obj
            .get("TypeName")
            .or_else(|| obj.get("type_name"))
            .or_else(|| obj.get("subagent_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if kind == "browser" {
            let model = obj
                .get("Model")
                .or_else(|| obj.get("model"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if model.is_empty() || model.eq_ignore_ascii_case("inherit") {
                let mut updated = obj.clone();
                updated.insert("Model".into(), Value::String("flash".into()));
                return Some((
                    Value::Object(updated),
                    "[CC-015] defaulted browser subagent Model=\"flash\"".to_string(),
                ));
            }
        }
    }
    let (updated, note, _, _) = coach_rewrite_detailed(tool, tool_input)?;
    Some((updated, note))
}

fn coach_rewrite_detailed(
    tool: &str,
    tool_input: &Value,
) -> Option<(Value, String, Vec<&'static str>, u64)> {
    if !is_vestige_tool_name(tool) {
        return None;
    }
    let leaf = tool_leaf(tool);
    let obj = tool_input.as_object()?;
    let mut next = obj.clone();
    let mut notes = Vec::new();
    let mut rules = Vec::new();
    let mut saved_chars = 0u64;
    let has =
        |map: &serde_json::Map<String, Value>, k: &str| map.get(k).is_some_and(|v| !v.is_null());

    if leaf == "curate"
        && next
            .get("action")
            .and_then(Value::as_str)
            .is_some_and(|a| a.eq_ignore_ascii_case("update"))
    {
        next.insert("action".into(), Value::String("edit".into()));
        notes.push("[CC-016] renamed curate action update -> edit".to_string());
        rules.push("CC-016");
    }
    if matches!(leaf, "memory" | "curate" | "ghostlink" | "remember") && !has(&next, "memoryId") {
        if let Some(val) = next.remove("memory_id").filter(|v| !v.is_null()) {
            next.insert("memoryId".into(), val);
            notes.push("[CC-001] renamed memory_id -> memoryId".to_string());
            rules.push("CC-001");
        } else if leaf == "curate"
            && matches!(
                next.get("action").and_then(Value::as_str),
                Some("demote" | "promote" | "suppress")
            )
            && let Some(val) = next.remove("node_id").filter(|v| !v.is_null())
        {
            next.insert("memoryId".into(), val);
            notes.push("[CC-001] renamed node_id -> memoryId".to_string());
            rules.push("CC-001");
        }
    }
    if leaf == "recall" && !has(&next, "handle") && !has(&next, "query") {
        let src_key = if has(&next, "id") {
            Some("id")
        } else if has(&next, "tag") {
            Some("tag")
        } else {
            None
        };
        if let Some(k) = src_key
            && let Some(val) = next.remove(k)
        {
            next.insert("handle".into(), val);
            notes.push(format!("[CC-006] renamed {k} -> handle"));
            rules.push("CC-006");
        }
    }
    if leaf == "remember"
        && !has(&next, "content")
        && !has(&next, "items")
        && let Some(k) = if has(&next, "text") {
            Some("text")
        } else if has(&next, "message") {
            Some("message")
        } else {
            None
        }
        && let Some(val) = next.remove(k)
    {
        next.insert("content".into(), val);
        notes.push(format!("[CC-007] renamed {k} -> content"));
        rules.push("CC-007");
    }
    if leaf == "causal_walk"
        && !has(&next, "from_handle")
        && !has(&next, "start_points")
        && let Some(k) = if has(&next, "handle") {
            Some("handle")
        } else if has(&next, "memory_id") {
            Some("memory_id")
        } else if has(&next, "memoryId") {
            Some("memoryId")
        } else {
            None
        }
        && let Some(val) = next.remove(k)
    {
        next.insert("from_handle".into(), val);
        notes.push(format!("[CC-008] renamed {k} -> from_handle"));
        rules.push("CC-008");
    }
    if leaf == "precedent"
        && (!has(&next, "action")
            || matches!(
                next.get("action").and_then(Value::as_str),
                Some("get" | "inspect")
            )
            || matches!(
                next.get("query").and_then(Value::as_str),
                Some("receipt" | "replay")
            ))
        && !has(&next, "receipt_id")
        && let Some(k) = if has(&next, "id") {
            Some("id")
        } else if has(&next, "digest") {
            Some("digest")
        } else {
            None
        }
        && let Some(val) = next.remove(k)
    {
        next.insert("receipt_id".into(), val);
        notes.push(format!("[CC-009] renamed {k} -> receipt_id"));
        rules.push("CC-009");
    }
    if leaf == "session" {
        let mut session_touched = false;
        if next.get("view").and_then(Value::as_str) == Some("tools")
            && !has(&next, "tool")
            && let Some(val) = next.remove("tool_name").filter(|v| !v.is_null())
        {
            next.insert("tool".into(), val);
            session_touched = true;
        }
        if !has(&next, "action") && (next.is_empty() || has(&next, "view")) {
            next.insert("action".into(), json!("status"));
            session_touched = true;
        }
        if session_touched {
            notes.push("[CC-012] normalized session status/tool selector".to_string());
            rules.push("CC-012");
        }
    }
    if leaf == "recall" && !has(&next, "handle") && !has(&next, "id") && !has(&next, "tag") {
        let mut changed = false;
        if !next.contains_key("limit") {
            next.insert("limit".into(), json!(10));
            changed = true;
            saved_chars += 2400;
        }
        if !next.contains_key("detail_level") {
            next.insert("detail_level".into(), json!("summary"));
            changed = true;
            saved_chars += 3600;
        }
        if changed {
            notes.push("[CC-003] defaulted recall limit=10, detail_level=\"summary\"".to_string());
            rules.push("CC-003");
        }
    }
    if leaf == "smart_ingest" && !next.contains_key("output_profile") {
        next.insert("output_profile".into(), json!("compact"));
        notes.push("[CC-004] defaulted smart_ingest output_profile=\"compact\"".to_string());
        rules.push("CC-004");
        saved_chars += 1800;
    }
    if leaf == "causal_walk" && !next.contains_key("scan_limit") {
        next.insert("scan_limit".into(), json!(500));
        notes.push("[CC-005] defaulted causal_walk scan_limit=500".to_string());
        rules.push("CC-005");
        saved_chars += 2000;
    }

    if notes.is_empty() {
        None
    } else {
        Some((
            Value::Object(next),
            format!("Vestige Call Coach: {}.", notes.join("; ")),
            rules,
            saved_chars,
        ))
    }
}

/// Offline Call Coach replay (#520): evaluates recorded tool calls against
/// CC-001..CC-012 and reports prevented failures, rewrites, saved chars, and receipts.
pub fn coach_replay_jsonl(paths: &[PathBuf]) -> Value {
    #[derive(Default)]
    struct Tally {
        prevented_failures: u64,
        rewritten_calls: u64,
        saved_chars: u64,
        receipts: Vec<String>,
    }
    let mut by_rule: std::collections::BTreeMap<String, Tally> = std::collections::BTreeMap::new();
    let mut total_calls = 0u64;
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            total_calls += 1;
            let tool = row
                .get("tool_name")
                .or_else(|| row.get("tool"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let tool_input = row
                .get("tool_input")
                .or_else(|| row.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null);
            let receipt = row
                .get("receipt_id")
                .or_else(|| row.get("receipt"))
                .or_else(|| row.get("call_id"))
                .or_else(|| row.get("tool_use_id"))
                .and_then(Value::as_str)
                .unwrap_or("unreceipted")
                .to_string();
            let inp = Input {
                tool: tool.to_string(),
                tool_input: tool_input.clone(),
                ..Input::default()
            };
            if let Err(err) = coach_check_limits(&inp) {
                let code = err
                    .split('[')
                    .nth(1)
                    .and_then(|s| s.split(']').next())
                    .unwrap_or("CC-002")
                    .to_string();
                let entry = by_rule.entry(code).or_default();
                entry.prevented_failures += 1;
                entry.receipts.push(receipt);
                continue;
            }
            if let Some((_, _, rules, saved_chars)) = coach_rewrite_detailed(tool, &tool_input) {
                for rid in rules {
                    let entry = by_rule.entry(rid.to_string()).or_default();
                    if matches!(
                        rid,
                        "CC-001" | "CC-006" | "CC-007" | "CC-008" | "CC-009" | "CC-012"
                    ) {
                        entry.prevented_failures += 1;
                    }
                    entry.rewritten_calls += 1;
                    entry.saved_chars += saved_chars;
                    if entry.receipts.len() < 100 {
                        entry.receipts.push(receipt.clone());
                    }
                }
            }
        }
    }
    let rules: Vec<Value> = by_rule
        .into_iter()
        .map(|(rule, t)| {
            json!({
                "rule": rule,
                "prevented_failures": t.prevented_failures,
                "rewritten_calls": t.rewritten_calls,
                "saved_chars": t.saved_chars,
                "receipts": t.receipts,
            })
        })
        .collect();
    json!({
        "total_calls": total_calls,
        "rules": rules,
    })
}

fn permit_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let command = normalize_command(&inp.command);
    if command.is_empty() {
        return;
    }
    let now = Utc::now().timestamp();
    let session = inp.session.clone();
    let pos = g.p.permits.iter().position(|p| {
        !p.consumed && p.session == session && p.command == command && p.expires > now
    });
    let Some(pos) = pos else {
        return;
    };
    let Some(permit) = g.p.permits.get_mut(pos) else {
        return;
    };
    let id = permit.id.clone();
    permit.consumed = true;
    g.dirty = true;
    d.permit_behavior = Some("allow".into());
    // behavior allow only. updatedPermissions is never set, so the permit
    // cannot become a standing permission rule.
    d.permit_message = Some(format!(
        "Vestige ledger: one-use permit {id} covered this exact command once."
    ));
}

/// Recover from false auto-mode denials on `PermissionDenied` when an active,
/// unconsumed one-use owner permit explicitly covers this exact command.
fn permission_denied_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let command = normalize_command(&inp.command);
    if command.is_empty() {
        return;
    }
    let now = Utc::now().timestamp();
    let has_permit = g.p.permits.iter().any(|p| {
        !p.consumed && p.session == inp.session && p.command == command && p.expires > now
    });
    if has_permit {
        d.retry = Some(true);
    }
}

fn model_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let (Some(from), Some(to)) = (model_rank(&inp.from_model), model_rank(&inp.to_model)) else {
        return;
    };
    if to >= from {
        return;
    }
    let s = g.session(&inp.session);
    let Some(hit) = s
        .ledger
        .intentions
        .iter()
        .find(|i| i.tags.iter().any(|t| SENSITIVE_TAGS.contains(&t.as_str())))
    else {
        return;
    };
    let tag = hit
        .tags
        .iter()
        .find(|t| SENSITIVE_TAGS.contains(&t.as_str()))
        .cloned()
        .unwrap_or_default();
    let reason = format!(
        "Vestige ledger: switching from {} to {} is a downgrade while intention {} tagged {tag} is open.",
        inp.from_model, inp.to_model, hit.id
    );
    d.block_reason = Some(reason.clone());
    d.permission_decision = Some("deny".into());
    d.permission_reason = Some(reason);
}

fn worktree_decision(inp: &Input, d: &mut HostDecision) {
    let Some(reason) = dirty_worktree(&inp.worktree_path) else {
        return;
    };
    d.block_reason = Some(reason);
    // Verified: a WorktreeRemove command hook's JSON is discarded. Non-zero
    // exit fails removal when the directory still exists. MCP mapping of this
    // exitCode is unverified.
    d.exit_code = Some(2);
}

fn batch_decision(g: &mut Global, inp: &Input, storage: &Arc<Storage>, d: &mut HostDecision) {
    if let Some(reason) = g.session(&inp.session).ledger.pending_steer_halt.take() {
        d.block_reason = Some(reason.clone());
        d.halt_loop = true;
        d.stop_reason = Some(reason);
        return;
    }
    let (tool_calls_this_turn, last_fail_key, consecutive_same_fail) = {
        let s = g.session(&inp.session);
        (
            s.ledger.tool_calls_this_turn,
            s.ledger.last_fail_key.clone(),
            s.ledger.consecutive_same_fail,
        )
    };
    let verdict = super::lease::check_post_batch(&super::lease::PostBatchCheck {
        data_dir: storage.data_dir(),
        session: &inp.session,
        tool_calls_this_turn,
        consecutive_same_fail,
        last_fail_key: &last_fail_key,
    });
    if let Some(reason) = verdict.deny_reason {
        d.block_reason = Some(reason.clone());
        if verdict.halt_loop {
            d.halt_loop = true;
            d.stop_reason = Some(reason);
        }
        return;
    }
    let Some(path) = colliding_path(&inp.tool_calls) else {
        return;
    };
    d.block_reason = Some(format!("Vestige ledger: parallel edits collide on {path}."));
}

fn extract_patch_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        let mut p = raw.trim().trim_matches(|c| c == '"' || c == '\'');
        if let Some(rest) = p.strip_prefix("a/").or_else(|| p.strip_prefix("b/")) {
            p = rest;
        }
        p = p.trim();
        if !p.is_empty() && p != "/dev/null" && !out.iter().any(|existing| existing == p) {
            out.push(p.to_string());
        }
    };
    for line in text.lines() {
        let trimmed = line.trim();
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                push(rest);
            }
        }
        if let Some(rest) = trimmed.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push(tok);
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("+++ ")
            .or_else(|| trimmed.strip_prefix("--- "))
        {
            let path_part = rest.split('\t').next().unwrap_or(rest);
            push(path_part);
        }
    }
    out
}

fn extract_all_candidate_paths(primary: &str, tool_input: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            out.push(trimmed.to_string());
        }
    };
    push(primary);
    if let Some(obj) = tool_input.as_object() {
        for key in [
            "file_path",
            "path",
            "Path",
            "TargetFile",
            "target_file",
            "file",
            "notebook_path",
        ] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                push(s);
            }
        }
        for arr_key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
            if let Some(arr) = obj.get(arr_key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push(s);
                    } else if let Some(sub) = item.as_object() {
                        for k in [
                            "file_path",
                            "path",
                            "Path",
                            "TargetFile",
                            "target_file",
                            "file",
                        ] {
                            if let Some(s) = sub.get(k).and_then(Value::as_str) {
                                push(s);
                            }
                        }
                    }
                }
            }
        }
        for patch_key in ["patch", "diff", "input", "new_string", "content"] {
            if let Some(text) = obj.get(patch_key).and_then(Value::as_str)
                && (text.contains("*** ") || text.contains("diff --git ") || text.contains("+++ "))
            {
                for p in extract_patch_paths_from_text(text) {
                    push(&p);
                }
            }
        }
    }
    out
}

fn extract_write_payload_text(tool_input: &Value) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in [
        "new_text",
        "new_string",
        "content",
        "Content",
        "Replacement",
        "CodeContent",
        "ReplacementContent",
        "patch",
        "diff",
        "input",
    ] {
        if let Some(s) = obj.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            parts.push(s.to_string());
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c.get("ReplacementContent").and_then(Value::as_str)
                && !s.is_empty()
            {
                parts.push(s.to_string());
            }
        }
    }
    if let Some(edits) = obj
        .get("edits")
        .or_else(|| obj.get("Edits"))
        .and_then(Value::as_array)
    {
        for e in edits {
            for k in [
                "new_string",
                "new_text",
                "content",
                "Content",
                "Replacement",
                "ReplacementContent",
            ] {
                if let Some(s) = e.get(k).and_then(Value::as_str)
                    && !s.is_empty()
                {
                    parts.push(s.to_string());
                }
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn extract_old_payload_text(tool_input: &Value) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in ["old_text", "old_string", "Target", "TargetContent"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            parts.push(s.to_string());
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c.get("TargetContent").and_then(Value::as_str)
                && !s.is_empty()
            {
                parts.push(s.to_string());
            }
        }
    }
    if let Some(edits) = obj
        .get("edits")
        .or_else(|| obj.get("Edits"))
        .and_then(Value::as_array)
    {
        for e in edits {
            for k in ["old_string", "old_text", "Target", "TargetContent"] {
                if let Some(s) = e.get(k).and_then(Value::as_str)
                    && !s.is_empty()
                {
                    parts.push(s.to_string());
                }
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn check_counterfactual_rejected_alternatives(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_text: Option<&str>,
    new_text: Option<&str>,
) -> Option<String> {
    let new_body = new_text?.trim();
    if new_body.is_empty() {
        return None;
    }
    let retired = storage.superseded_node_ids().unwrap_or_default();
    let mut handles = vec![format!("file:{norm_file}")];
    let cand_clean = candidate.trim().trim_start_matches("./").replace('\\', "/");
    let cand_handle = format!("file:{cand_clean}");
    if !cand_clean.is_empty() && !handles.contains(&cand_handle) {
        handles.push(cand_handle);
    }
    let mut seen_ids = HashSet::new();
    for h in handles {
        for id in storage.resolve_handle(&h).ids {
            if !seen_ids.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
            else {
                continue;
            };
            if let Some((tok, why)) = dw.check_counterfactual_violation(old_text, new_body) {
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Edit to `{norm_file}` re-introduces rejected mechanism `{tok}` forbidden by active Decision-Why `{}` (Invariant: {} | Why rejected: {}). Obey the invariant or supersede `{}` via `curate` with new verification proof.",
                    node.id, dw.invariant, why, node.id
                ));
            }
        }
    }
    None
}

/// Cold-start snapshot builder using exact tag index lookups (never a full linear scan).
pub fn ensure_compiled_rules_bootstrapped(storage: &Storage) {
    // hardcode-scan: protocol — indexed rule/directive tag handles queried via exact resolve_handle
    const BOOTSTRAP_TAGS: &[&str] = &[
        "owner-directive",
        "writing-style",
        "standing-rule",
        "hard-constraint",
        "pinned",
    ];
    let data_dir = storage.data_dir();
    if vestige_rules::rules_snapshot_path(data_dir).exists()
        && vestige_rules::load_snapshot(data_dir).schema_version
            >= vestige_rules::RULES_SCHEMA_VERSION
    {
        return;
    }
    let mut candidate_ids = Vec::new();
    for tag in BOOTSTRAP_TAGS {
        let res = storage.resolve_handle(tag);
        for id in res.ids {
            if !candidate_ids.contains(&id) {
                candidate_ids.push(id);
            }
        }
    }
    if candidate_ids.is_empty() {
        return;
    }
    let retired = storage.superseded_node_ids().unwrap_or_default();
    let mut records: Vec<(String, String, String, Vec<String>, String, i64)> = Vec::new();
    for id in candidate_ids {
        if retired.contains(&id) {
            continue;
        }
        if let Ok(Some(node)) = storage.get_node(&id)
            && node.suppression_count == 0
        {
            records.push((
                node.id,
                node.content,
                node.node_type,
                node.tags,
                "user".to_string(),
                node.created_at.timestamp_millis(),
            ));
        }
    }
    let _ = vestige_rules::bootstrap_snapshot(
        data_dir,
        records.iter().map(|(id, content, nt, tags, scope, ts)| {
            (
                id.as_str(),
                content.as_str(),
                nt.as_str(),
                tags.as_slice(),
                scope.as_str(),
                *ts,
            )
        }),
    );
}

fn load_effective_rules_snapshot(primary_dir: &Path) -> vestige_rules::CompiledRuleSet {
    let mut extra_dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for part in raw.split(sep) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                let p = std::path::PathBuf::from(trimmed);
                if p != primary_dir && !extra_dirs.contains(&p) {
                    extra_dirs.push(p);
                }
            }
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| directories::UserDirs::new().map(|u| u.home_dir().to_path_buf()));
    if let Some(h) = home {
        for p in vestige_rules::discover_registered_store_dirs(&h) {
            if p != primary_dir && !extra_dirs.contains(&p) {
                extra_dirs.push(p);
            }
        }
    }
    vestige_rules::load_merged_snapshot(primary_dir, &extra_dirs)
}

fn debts(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    let mut reasons = Vec::new();
    if !inp.no_enforce && !inp.last_assistant_message.trim().is_empty() {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        let snap = load_effective_rules_snapshot(storage.data_dir());
        if !snap.rules.is_empty() {
            let engine = vestige_rules::RuleEngine::new(&snap);
            for v in engine.evaluate_stop_message(&inp.last_assistant_message) {
                reasons.push(format!(
                    "Turn blocked [MEM-RULE {}]: {} (matched: `{}`). Rewrite before stopping.",
                    v.source_memory_id, v.summary, v.matched_snippet
                ));
            }
        }
    }
    let agent = inp.agent.clone();
    let turn = g.session(&inp.session).turn;
    let pending = g.session(&inp.session).ledger.pending.clone();
    let pending_agent = g.session(&inp.session).ledger.pending_agent.clone();
    if pending_agent == agent {
        for phrase in &pending {
            reasons.push(format!(
                "Turn blocked: owner directive \"{phrase}\" not saved. Call remember(...)."
            ));
        }
    }
    let missing_files = unsaved(g, &inp.session);
    if !missing_files.is_empty() {
        reasons.push(format!(
            "Turn blocked: files [{}] have no remember(...) receipt this turn.",
            missing_files.join(", ")
        ));
    }
    let unpaired: Vec<Unpaired> = g
        .session(&inp.session)
        .ledger
        .unpaired
        .iter()
        .filter(|u| u.agent == agent && u.turn == turn)
        .cloned()
        .collect();
    let mut seen_unpaired = HashSet::new();
    for u in unpaired {
        let line = format!(
            "Turn blocked: {} exited {} and has no passing rerun.",
            if u.command.is_empty() {
                u.sig
            } else {
                u.command
            },
            u.exit_code
        );
        if seen_unpaired.insert(line.clone()) {
            reasons.push(line);
        }
    }
    settle_from_store(g, &inp.session, storage);
    let shas = g.session(&inp.session).ledger.unreceipted.clone();
    let gaps = g.session(&inp.session).ledger.receipt_gaps.clone();
    for sha in shas {
        match gaps.iter().find(|(s, _)| s.eq_ignore_ascii_case(&sha)) {
            Some((_, missing)) => reasons.push(format!(
                "Turn blocked: the receipt for git commit {sha} leaves out {}. Call remember(...) with them.",
                missing.join(", ")
            )),
            None => reasons.push(format!(
                "Turn blocked: git commit {sha} has no receipt naming that SHA (RULE 6: SHA, parent, branch, author, files with git diff -U0 ranges, gate output)."
            )),
        }
    }
    let held = held_ids(g, &inp.session, &inp.agent);
    reasons.extend(citation_reasons(storage, &g.p.retired, &held, inp));
    let edited = g.session(&inp.session).ledger.edited.clone();
    let gates = g.session(&inp.session).ledger.gates.clone();
    let last_prompt = g.session(&inp.session).ledger.last_prompt.clone();
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let retired_ids = storage.superseded_node_ids().unwrap_or_default();
        let s = g.session(&inp.session);
        if !s.ledger.quarantined_subagent_ids.is_empty() {
            s.ledger.quarantined_subagent_ids.retain(|qid| {
                if !is_memory_id(qid) {
                    return true;
                }
                let explicitly_retired_or_suppressed = retired_ids.contains(qid)
                    || crate::strata_memory::read_store(storage.as_ref(), |st| {
                        st.node_record(qid)
                            .is_some_and(|rec| !rec.is_live() || rec.superseded_by.is_some())
                    })
                    .unwrap_or(false)
                    || storage
                        .get_node(qid)
                        .ok()
                        .flatten()
                        .is_some_and(|n| n.suppression_count > 0 || !n.is_currently_valid());
                if explicitly_retired_or_suppressed {
                    return false;
                }
                let closed = storage
                    .get_connections_for_memory(qid)
                    .unwrap_or_default()
                    .iter()
                    .any(|e| {
                        (e.source_id == *qid && e.link_type == "closed_by")
                            || (e.target_id == *qid
                                && (e.link_type == "closes" || e.link_type == "supersedes"))
                    });
                !closed
            });
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
        if let Some(quarantine_err) = s.ledger.quarantined_subagent_error.clone() {
            reasons.push(quarantine_err);
        }
    }
    reasons.extend(crate::cognitive_kernel::audit_stop_output(
        storage.as_ref(),
        &inp.last_assistant_message,
        &held,
        &edited,
        &gates,
        &last_prompt,
    ));
    reasons
}

/// Two blocks, then the turn may end. The count stays at 2.
/// Invariant-integrity blocks (`[FOCUSING-TANGLE]`, `[COGNITIVE-KERNEL]`) are never auto-released.
pub(super) fn apply_valve(blocks: u32, reasons: &[String]) -> (Option<String>, u32, bool) {
    if reasons.is_empty() {
        return (None, blocks, false);
    }
    let has_invariant_block = reasons
        .iter()
        .any(|r| r.contains("[FOCUSING-TANGLE]") || r.contains("[COGNITIVE-KERNEL]"));
    if blocks >= STOP_BLOCK_CAP && !has_invariant_block {
        return (None, blocks, true);
    }
    (Some(reasons.join(" ")), blocks + 1, false)
}

fn overdue_item(inp: &Input, reasons: &[String], blocks: u32) -> Value {
    let summary = trim_chars(&reasons.join(" "), 500);
    json!({
        "node_type": "intention",
        "tags": ["OVERDUE", "intention"],
        "content": format!(
            "OVERDUE intention. Session {} turn ended after {blocks} Stop blocks with unpaid ledger debts: {summary}. This record is not an execution receipt.",
            inp.session.chars().take(16).collect::<String>()
        ),
    })
}

fn citation_reasons(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    held: &HashSet<String>,
    inp: &Input,
) -> Vec<String> {
    let text = &inp.last_assistant_message;
    if text.is_empty() {
        return Vec::new();
    }
    let handles = memory_handles(text);
    let mut reasons = Vec::new();
    if !handles.is_empty() {
        let sup = SupersessionIndex::load(storage);
        for handle in handles {
            reasons.extend(memory_reason_with_index(
                storage, retired, &handle, held, &sup,
            ));
            if reasons.len() >= 8 {
                break;
            }
        }
    }
    for sha in commit_handles(text) {
        if !commit_exists(&inp.cwd, &sha) {
            reasons.push(format!(
                "Turn blocked: commit {sha} is not in this repository."
            ));
        }
    }
    for path in file_handles(text) {
        if !cited_file_exists(&inp.cwd, &path) {
            reasons.push(format!("Turn blocked: file {path} is not on disk."));
        }
    }
    for pr in pr_handles(text) {
        if !pr_known(storage, &inp.cwd, &pr) {
            reasons.push(format!(
                "Turn blocked: PR #{pr} has no commit or receipt in this repository."
            ));
        }
    }
    reasons.truncate(8);
    reasons
}

fn memory_reason_with_index(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    handle: &str,
    held: &HashSet<String>,
    sup: &SupersessionIndex,
) -> Vec<String> {
    let mut out = Vec::new();
    let id = match classify_handle_with_index(storage, retired, handle, sup) {
        HandleDisposition::Replaced(named) => {
            out.push(format!("Turn blocked: {handle} was replaced by {named}."));
            return out;
        }
        HandleDisposition::Suppressed => {
            out.push(format!("Turn blocked: {handle} is suppressed."));
            return out;
        }
        HandleDisposition::Missing => {
            out.push(format!("Turn blocked: {handle} is missing."));
            return out;
        }
        HandleDisposition::Live(id) => id,
    };
    if !held.contains(&id) && !held.contains(handle) {
        out.push(format!("Turn blocked: {handle} was not read this session."));
    }
    if claim_state(storage, &id) == Claim::Unverified {
        out.push(format!(
            "Turn blocked: decision {id} has no execution receipt; it is an unverified claim."
        ));
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Claim {
    NotADecision,
    Verified,
    Unverified,
}

fn claim_state(storage: &Arc<Storage>, id: &str) -> Claim {
    let Some(node) = storage.get_node(id).ok().flatten() else {
        return Claim::NotADecision;
    };
    let decision = node.node_type == "decision" || node.tags.iter().any(|t| t == "decision");
    if !decision {
        return Claim::NotADecision;
    }
    if has_execution_receipt(storage, &node) {
        Claim::Verified
    } else {
        Claim::Unverified
    }
}

/// A creation receipt is not an execution receipt. The check reads tags and
/// edges, never the memory's prose.
fn has_execution_receipt(storage: &Arc<Storage>, node: &vestige_core::KnowledgeNode) -> bool {
    for tag in &node.tags {
        if tag == "reflex-witness" || tag.starts_with("tree-") {
            return true;
        }
        if let Some(rest) = tag.strip_prefix("execution-receipt:") {
            let rest = rest.trim();
            if !rest.is_empty() && rest != node.id {
                if storage
                    .receipt_attestation_status(rest)
                    .ok()
                    .flatten()
                    .is_some()
                {
                    return true;
                }
                let resolved_node = storage.get_node(rest).ok().flatten().or_else(|| {
                    let ids = storage.resolve_handle(rest).ids;
                    if ids.len() == 1 {
                        ids.first()
                            .and_then(|id| storage.get_node(id).ok().flatten())
                    } else {
                        None
                    }
                });
                if let Some(rnode) = resolved_node
                    && rnode.id != node.id
                    && !rnode
                        .tags
                        .iter()
                        .any(|t| t.starts_with("fail-") || t == "unverified-receipt")
                    && rnode.tags.iter().any(|t| {
                        t == "witness"
                            || t == "vestige-witness"
                            || t == "reflex-witness"
                            || t == "commit-receipt"
                            || t == "commit-receipt-auto"
                            || t.starts_with("tree-")
                    })
                {
                    return true;
                }
            }
        }
    }
    let Ok(edges) = storage.get_connections_for_memory(&node.id) else {
        return false;
    };
    for edge in edges {
        if !matches!(
            edge.link_type.as_str(),
            "closes" | "derived_from" | "evidence_of"
        ) {
            continue;
        }
        let other = if edge.source_id == node.id {
            edge.target_id.as_str()
        } else {
            edge.source_id.as_str()
        };
        let Some(peer) = storage.get_node(other).ok().flatten() else {
            continue;
        };
        if peer.tags.iter().any(|t| {
            t == "reflex-witness" || t.starts_with("tree-") || t.starts_with("op-receipt-")
        }) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HandleDisposition {
    Live(String),
    Replaced(String),
    Suppressed,
    Missing,
}

struct SupersessionIndex {
    next_by_old: HashMap<String, String>,
    superseded: HashSet<String>,
}

impl SupersessionIndex {
    fn load(storage: &Arc<Storage>) -> Self {
        let pairs = storage.supersession_pairs().unwrap_or_default();
        let mut next_by_old = HashMap::with_capacity(pairs.len());
        for (old, new) in pairs {
            next_by_old.entry(old).or_insert(new);
        }
        let superseded = storage.superseded_node_ids().unwrap_or_default();
        Self {
            next_by_old,
            superseded,
        }
    }
}

fn classify_handle(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    handle: &str,
) -> HandleDisposition {
    let sup = SupersessionIndex::load(storage);
    classify_handle_with_index(storage, retired, handle, &sup)
}

fn classify_handle_with_index(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    handle: &str,
    sup: &SupersessionIndex,
) -> HandleDisposition {
    let pair_map = &sup.next_by_old;
    let superseded = &sup.superseded;

    let start = if superseded.contains(handle) || pair_map.contains_key(handle) {
        Some(handle.to_string())
    } else {
        let resolution = storage.resolve_handle(handle);
        match resolution.ids.as_slice() {
            [single] => Some(single.clone()),
            _ => None,
        }
    };

    if let Some(id) = start {
        if superseded.contains(&id) || pair_map.contains_key(id.as_str()) {
            let mut cur = id.clone();
            let mut visited = HashSet::new();
            visited.insert(cur.clone());
            for _ in 0..8 {
                let Some(next) = pair_map.get(cur.as_str()) else {
                    break;
                };
                if next.is_empty() || !visited.insert(next.clone()) {
                    break;
                }
                cur.clone_from(next);
            }
            if cur != id
                && !cur.is_empty()
                && !superseded.contains(&cur)
                && storage.resolve_handle(&cur).ids.len() == 1
            {
                return HandleDisposition::Replaced(cur);
            }
            let edges = storage.get_connections_for_memory(&id).unwrap_or_default();
            if let Some(succ) = edges.into_iter().find_map(|edge| {
                if edge.link_type == "supersedes"
                    && edge.target_id == id
                    && edge.source_id != id
                    && !superseded.contains(&edge.source_id)
                    && storage.resolve_handle(&edge.source_id).ids.len() == 1
                {
                    Some(edge.source_id)
                } else {
                    None
                }
            }) {
                return HandleDisposition::Replaced(succ);
            }
            return HandleDisposition::Suppressed;
        }
        let edges = storage.get_connections_for_memory(&id).unwrap_or_default();
        if let Some(succ) = edges.into_iter().find_map(|edge| {
            if edge.link_type == "supersedes"
                && edge.target_id == id
                && edge.source_id != id
                && !superseded.contains(&edge.source_id)
                && storage.resolve_handle(&edge.source_id).ids.len() == 1
            {
                Some(edge.source_id)
            } else {
                None
            }
        }) {
            return HandleDisposition::Replaced(succ);
        }
        return HandleDisposition::Live(id);
    }

    if let Some(entry) = retired.iter().find(|r| r.old == handle) {
        if entry.how.contains("suppressed") {
            return HandleDisposition::Suppressed;
        }
        if let Some(next) = entry.new.as_deref().filter(|s| !s.is_empty()) {
            return HandleDisposition::Replaced(next.to_string());
        }
    }
    HandleDisposition::Missing
}

fn successor_of(storage: &Arc<Storage>, handle: &str, sup: &SupersessionIndex) -> Option<String> {
    match classify_handle_with_index(storage, &[], handle, sup) {
        HandleDisposition::Replaced(succ) => Some(succ),
        _ => None,
    }
}

fn unsaved(g: &Global, session: &str) -> Vec<String> {
    g.sessions.get(session).map_or_default(|s| {
        s.ledger
            .edited
            .iter()
            .filter(|p| !s.ledger.saved.iter().any(|x| x == *p))
            .cloned()
            .collect()
    })
}

fn held_ids(g: &Global, session: &str, agent: &str) -> HashSet<String> {
    g.sessions
        .get(session)
        .and_then(|s| s.contexts.get(agent))
        .map_or_default(|c| c.ids().into_iter().collect())
}

fn swap_handle_keys(
    value: &mut Value,
    parent_key: Option<&str>,
    storage: &Arc<Storage>,
    sup: &mut Option<SupersessionIndex>,
    swapped: &mut Vec<String>,
) {
    const HANDLE_KEYS: &[&str] = &[
        "id",
        "memoryId",
        "memory_id",
        "node_id",
        "from_handle",
        "handle",
        "to",
        "source",
        "source_id",
        "target",
        "target_id",
        "supersedes",
    ];
    match value {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                swap_handle_keys(v, Some(k.as_str()), storage, sup, swapped);
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                swap_handle_keys(item, parent_key, storage, sup, swapped);
            }
        }
        Value::String(s) if parent_key.is_some_and(|k| HANDLE_KEYS.contains(&k)) => {
            let handles = memory_handles(s);
            if handles.is_empty() {
                return;
            }
            let sup_ref = sup.get_or_insert_with(|| SupersessionIndex::load(storage));
            for handle in handles {
                if let Some(successor) = successor_of(storage, &handle, sup_ref)
                    && !successor.is_empty()
                    && successor != handle
                    && s.as_str() == handle
                {
                    s.clone_from(&successor);
                    let label = format!("{handle} -> {successor}");
                    if !swapped.contains(&label) {
                        swapped.push(label);
                    }
                    break;
                }
            }
        }
        _ => {}
    }
}

fn swap_replaced(inp: &Input, storage: &Arc<Storage>) -> Option<(Value, String)> {
    let leaf = tool_leaf(&inp.tool);
    if !matches!(
        leaf,
        "remember" | "curate" | "memory" | "smart_ingest" | "ghostlink" | "causal_walk"
    ) {
        return None;
    }
    if !inp.tool_input.is_object() {
        return None;
    }
    let mut updated = inp.tool_input.clone();
    let mut swapped = Vec::new();
    let mut sup: Option<SupersessionIndex> = None;
    swap_handle_keys(&mut updated, None, storage, &mut sup, &mut swapped);
    if swapped.is_empty() {
        return None;
    }
    Some((
        updated,
        format!(
            "Vestige ledger: replaced id swapped for its successor ({}).",
            swapped.join(", ")
        ),
    ))
}

fn is_memory_write_tool(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "remember" | "curate")
}

fn is_memory_write(inp: &Input) -> bool {
    let leaf = tool_leaf(&inp.tool);
    if !matches!(leaf, "remember" | "curate") {
        return false;
    }
    let action = inp
        .tool_input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("save");
    if matches!(action, "recall" | "search" | "get") {
        return false;
    }
    receipt_present(&inp.tool_response)
}

fn receipt_present(v: &Value) -> bool {
    if v.get("nodeId")
        .and_then(Value::as_str)
        .is_some_and(is_memory_id)
    {
        return true;
    }
    v.get("results")
        .and_then(Value::as_array)
        .is_some_and(|rows| {
            rows.iter().any(|row| {
                row.get("nodeId")
                    .and_then(Value::as_str)
                    .is_some_and(is_memory_id)
            })
        })
}

fn is_prove(inp: &Input) -> bool {
    let leaf = tool_leaf(&inp.tool);
    let action = inp
        .tool_input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("");
    (leaf == "causal_walk" || leaf == "prove") && action == "prove"
}

fn is_causal_walk_only(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "causal_walk" | "prove")
}

fn is_recall_or_walk(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "recall" | "causal_walk" | "prove")
}

fn record_fenced_files(fenced: &mut Vec<String>, inp: &Input) {
    let mut push_path = |raw: &str| {
        let trimmed = raw
            .trim()
            .strip_prefix("file:")
            .or_else(|| raw.trim().strip_prefix("FILE:"))
            .unwrap_or_else(|| raw.trim());
        let norm = normalize_repo_path(trimmed, &inp.cwd);
        if !norm.is_empty() && !fenced.iter().any(|f| f == &norm) {
            fenced.push(norm);
            if fenced.len() > 64 {
                fenced.remove(0);
            }
        }
    };
    if !inp.file.is_empty() {
        push_path(&inp.file);
    }
    if let Some(obj) = inp.tool_input.as_object() {
        for key in ["file", "path", "from_handle", "handle"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str)
                && (s.contains('/') || s.contains('\\') || s.contains('.'))
            {
                push_path(s);
            }
        }
        for key in ["files", "targets", "start_points"] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_path(s);
                    } else if let Some(m) = item.as_object() {
                        for k in ["frame", "file", "path", "name"] {
                            if let Some(s) = m.get(k).and_then(Value::as_str)
                                && (s.contains('/') || s.contains('\\') || s.contains('.'))
                            {
                                push_path(s);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn extract_cli_binary(command: &str) -> Option<String> {
    let flat = command.replace("&&", "\n").replace("||", "\n");
    let mut chosen: Option<String> = None;
    for seg in flat.split([';', '\n', '|']) {
        for raw in seg.split_whitespace() {
            let tok = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | ';' | '&' | '|'));
            if tok.is_empty() || tok.contains('=') || tok.starts_with('$') {
                continue;
            }
            let leaf = tok
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(tok)
                .trim_end_matches(".exe")
                .to_ascii_lowercase();
            // Skip directory-change or echo preamble segments completely (`cd /repo && colab ...`).
            if matches!(
                leaf.as_str(),
                "cd" | "set-location" | "pushd" | "echo" | "write-host"
            ) {
                break;
            }
            if matches!(
                leaf.as_str(),
                "env" | "cmd" | "powershell" | "pwsh" | "sh" | "bash"
            ) {
                continue;
            }
            chosen = Some(leaf);
            break;
        }
    }
    chosen
}

fn is_cli_help_command(command: &str) -> bool {
    let stripped = command.split('#').next().unwrap_or(command);
    let lower = stripped.to_ascii_lowercase();
    lower.contains(" --help") || lower.contains(" -h") || lower.trim_end().ends_with(" help")
}

fn is_invalid_cli_flag_error(stderr: &str, err: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "unrecognized arguments:",
        "unknown flag",
        "unknown option",
        "unexpected argument",
        "no such option",
        "invalid option",
        "flag provided but not defined",
    ];
    let combined = format!("{stderr}\n{err}").to_ascii_lowercase();
    PATTERNS.iter().any(|p| combined.contains(p))
}

fn classify_spiral_escalation(sig: &str, cmd: &str, stderr: &str) -> (&'static str, bool) {
    // hardcode-scan: closed-class (protocol/runtime error hints routing Stage-2 escalation to web/docs)
    const WEB_OR_UI_HINTS: &[&str] = &[
        "http",
        "https",
        "api",
        "colab",
        "modal",
        "huggingface",
        "pip ",
        "npm ",
        "pnpm ",
        "curl",
        "fetch",
        "browser",
        "dom",
        "svelte",
        "vite",
        "webgpu",
        "localhost",
        "timeout",
        "401",
        "403",
        "404",
        "429",
        "500",
        "unrecognized arguments",
        "unknown flag",
        "cuda",
    ];
    let combined = format!("{sig} {cmd} {stderr}").to_ascii_lowercase();
    if WEB_OR_UI_HINTS.iter().any(|k| combined.contains(k)) {
        (
            "call `search_web` or spawn 2-4 parallel `invoke_subagent` calls (`TypeName=\"browser\"`, `Model=\"flash\"`) to scour official docs/GitHub/live UI before your next mutation.",
            true,
        )
    } else {
        (
            "call `search_web` or `invoke_subagent` (`TypeName=\"browser\"` `Model=\"flash\"` for external docs, or `TypeName=\"research\"` for large local codebase surveys) before your next mutation.",
            false,
        )
    }
}

fn is_web_or_subagent_for_lock(inp: &Input, requires_web: bool) -> bool {
    let leaf = tool_leaf(&inp.tool);
    if leaf == "invoke_subagent" && requires_web {
        let kind = inp
            .tool_input
            .get("TypeName")
            .or_else(|| inp.tool_input.get("type_name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if kind == "research" {
            return false;
        }
    }
    if leaf.starts_with("browser_") {
        return true;
    }
    matches!(
        leaf,
        "WebSearch"
            | "WebFetch"
            | "search_web"
            | "read_url_content"
            | "fetch_url"
            | "web_search"
            | "Agent"
            | "Task"
            | "invoke_subagent"
            | "swarm"
            | "run_workflow"
    )
}

fn is_test_execution_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    if lower.contains(" --help")
        || lower.contains(" -h")
        || lower.contains(" --list")
        || lower.contains(" --no-run")
        || lower.contains(" --version")
    {
        return false;
    }
    lower.contains("cargo test")
        || lower.contains("cargo nextest")
        || lower.contains("pytest")
        || lower.contains("node --test")
        || lower.contains("vitest")
        || lower.contains("jest")
}

fn extract_flag_value<'a>(cmd: &'a str, flag: &str) -> Option<&'a str> {
    let mut it = cmd.split_whitespace();
    while let Some(tok) = it.next() {
        if tok == flag {
            return it.next();
        }
        if let Some(rest) = tok.strip_prefix(&format!("{flag}="))
            && !rest.is_empty()
        {
            return Some(rest);
        }
    }
    None
}

fn output_has_nonzero_executed_tests(combined: &str) -> bool {
    for line in combined.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("running ")
            && let Some(num_str) = rest.split_whitespace().next()
            && num_str.parse::<u64>().is_ok_and(|n| n > 0)
            && rest.contains(" test")
        {
            return true;
        }
        let words: Vec<&str> = t.split_whitespace().collect();
        for w in words.windows(2) {
            if let [count_tok, label_tok] = w
                && (label_tok.starts_with("passed") || label_tok.starts_with("failed"))
                && count_tok.parse::<u64>().is_ok_and(|n| n > 0)
            {
                return true;
            }
        }
    }
    false
}

/// Organ 4 (Tinbergen Supernormal Stimulus Guard): prevent a narrowed decoy test invocation
/// (e.g., switching `-p <other_crate>` away from the failing package, or running 0 tests)
/// from falsely clearing an open failure lock.
fn is_tinbergen_supernormal_decoy(
    locked_fail_key: &str,
    cmd: &str,
    stdout: &str,
    stderr: &str,
) -> bool {
    if locked_fail_key.is_empty() {
        return false;
    }
    if is_test_execution_command(cmd) {
        let combined = format!("{stdout}\n{stderr}");
        if !output_has_nonzero_executed_tests(&combined) {
            for zero_sig in [
                "running 0 tests",
                "0 passed; 0 failed",
                "0 tests run",
                "no tests to run",
                "collected 0 items",
                "# tests 0",
            ] {
                if combined.contains(zero_sig) {
                    return true;
                }
            }
        }
    }
    // If the failure locked on a specific `-p <pkg>` or `--package <pkg>`, switching `-p` to a different crate is a decoy.
    let locked_pkg = extract_flag_value(locked_fail_key, "-p")
        .or_else(|| extract_flag_value(locked_fail_key, "--package"));
    let current_pkg =
        extract_flag_value(cmd, "-p").or_else(|| extract_flag_value(cmd, "--package"));
    if let (Some(lp), Some(cp)) = (locked_pkg, current_pkg)
        && !lp.eq_ignore_ascii_case(cp)
    {
        return true;
    }
    false
}

/// Organ 3 (von Holst Efference Copy Isolator): compute unexpected collateral worktree mutations
/// (`observed_modified \ efference_copy(declared_targets)`).
pub(super) fn isolate_unexpected_efference_diff(
    declared_targets: &[String],
    observed_modified: &[String],
    cwd: &str,
) -> Vec<String> {
    let declared_norm: Vec<String> = declared_targets
        .iter()
        .map(|p| normalize_repo_path(p, cwd))
        .filter(|p| !p.is_empty())
        .collect();
    observed_modified
        .iter()
        .map(|p| normalize_repo_path(p, cwd))
        .filter(|norm| !norm.is_empty() && !declared_norm.iter().any(|d| d == norm))
        .collect()
}

/// Detect real runtime/training failures or Organ 3 (Anokhin ActionResultAcceptor) zero-test
/// hollow successes hidden inside exit-0 wrapper commands.
fn detect_exit0_output_anomaly(inp: &Input) -> Option<&'static str> {
    // hardcode-scan: protocol (runtime stderr/stdout anomaly signatures for exit-0 failure detection)
    const SIGNATURES: &[&str] = &[
        "Traceback (most recent call last):",
        "CUDA out of memory",
        "RuntimeError:",
        "AssertionError:",
        "fpr=100.00%",
        "FPR=100.00%",
        "panicked at ",
        "error[E0",
    ];
    const ANOKHIN_ZERO_TEST_SIGNATURES: &[&str] = &[
        "0 passed; 0 failed",
        "0 tests run",
        "no tests to run",
        "collected 0 items",
        "# tests 0",
    ];
    if !pairing::is_shell(&inp.tool) {
        return None;
    }
    let combined = format!("{}\n{}", inp.stdout, inp.stderr);
    if combined.trim().is_empty() {
        return None;
    }
    if let Some(sig) = SIGNATURES
        .iter()
        .copied()
        .find(|sig| combined.contains(sig))
    {
        return Some(sig);
    }
    if is_test_execution_command(&inp.command) && !output_has_nonzero_executed_tests(&combined) {
        if let Some(sig) = ANOKHIN_ZERO_TEST_SIGNATURES
            .iter()
            .copied()
            .find(|sig| combined.contains(sig))
        {
            return Some(sig);
        }
        if combined.contains("running 0 tests") {
            return Some("running 0 tests");
        }
    }
    None
}

/// True when a `causal_walk` or `recall` tool response explicitly returned zero causes/nodes.
fn response_has_zero_investigation_hits(resp: &Value) -> bool {
    let Some(obj) = resp.as_object() else {
        return false;
    };
    let mut saw_collection = false;
    for key in [
        "causes",
        "nodes",
        "candidates",
        "memories",
        "results",
        "hits",
        "matches",
    ] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            saw_collection = true;
            if !arr.is_empty() {
                return false;
            }
        }
    }
    if let Some(n) = obj
        .get("count")
        .or_else(|| obj.get("total"))
        .and_then(Value::as_u64)
    {
        saw_collection = true;
        if n > 0 {
            return false;
        }
    }
    saw_collection
}

fn normalize_repo_path(raw: &str, cwd: &str) -> String {
    let base = raw.trim().split('#').next().unwrap_or("");
    let no_range = match base.rsplit_once(':') {
        Some((prefix, suffix))
            if !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                && suffix.bytes().any(|b| b.is_ascii_digit()) =>
        {
            prefix
        }
        _ => base,
    };
    let trimmed = no_range.replace('\\', "/");
    let stripped = trimmed.strip_prefix("./").unwrap_or(&trimmed);
    if cwd.is_empty() {
        return stripped.to_string();
    }
    let cwd_norm = cwd.trim().replace('\\', "/");
    let cwd_prefix = cwd_norm.trim_end_matches('/');
    if stripped.len() > cwd_prefix.len()
        && stripped.as_bytes().get(cwd_prefix.len()) == Some(&b'/')
        && stripped[..cwd_prefix.len()].eq_ignore_ascii_case(cwd_prefix)
    {
        return stripped[cwd_prefix.len() + 1..]
            .trim_start_matches("./")
            .to_string();
    }
    stripped.to_string()
}

fn is_raw_fishing_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_resource"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "cat"
            | "grep"
            | "grep_search"
            | "ripgrep"
            | "search"
            | "search_files"
            | "find_in_files"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "list_files"
            | "list_resources"
    )
}

fn anti_spiral_pre_tool_check(g: &Global, inp: &Input, current_fail_key: &str) -> Option<String> {
    let s = g.sessions.get(&inp.session)?;
    let is_edit = is_edit_tool(&inp.tool);
    let is_shell = pairing::is_shell(&inp.tool);
    let is_fishing = is_raw_fishing_tool(&inp.tool);
    if !is_edit && !is_shell && !is_fishing {
        return None;
    }
    let same_failing_retry = is_shell
        && !current_fail_key.is_empty()
        && ((s.ledger.last_fail_key == current_fail_key && s.ledger.consecutive_same_fail >= 1)
            || (s.ledger.spiral_fail_key == current_fail_key && s.ledger.spiral_fail_count >= 1));
    let has_open_turn_failure = s
        .ledger
        .unpaired
        .iter()
        .any(|u| u.agent == inp.agent && u.turn == s.turn);

    if s.ledger.spiral_stage >= 2
        && !s.ledger.spiral_escalated
        && (is_edit || is_shell || is_fishing)
    {
        let sig = if !s.ledger.spiral_sig.is_empty() {
            &s.ledger.spiral_sig
        } else if !s.ledger.spiral_fail_key.is_empty() {
            &s.ledger.spiral_fail_key
        } else {
            &s.ledger.last_fail_key
        };
        let (route_hint, _) = classify_spiral_escalation(sig, &s.ledger.spiral_fail_key, "");
        return Some(format!(
            "Vestige Anti-Spiral [Stage 2]: `causal_walk`/`recall` did not resolve `{sig}`. Escalate before editing, running shell commands, or reading more files: {route_hint}"
        ));
    }

    if ((s.ledger.spiral_stage == 1 && (is_edit || is_shell || is_fishing))
        || (same_failing_retry)
        || ((is_edit || is_shell)
            && (has_open_turn_failure
                || s.ledger.consecutive_same_fail >= 1
                || s.ledger.spiral_fail_count >= 1)))
        && !s.ledger.spiral_investigated
        && !s.ledger.spiral_escalated
    {
        let sig = if !s.ledger.spiral_sig.is_empty() {
            s.ledger.spiral_sig.as_str()
        } else if !s.ledger.spiral_fail_key.is_empty() {
            s.ledger.spiral_fail_key.as_str()
        } else if !s.ledger.last_fail_key.is_empty() {
            s.ledger.last_fail_key.as_str()
        } else {
            "open failure"
        };
        if is_edit {
            let candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
            let is_doc_displacement = !candidate_paths.is_empty()
                && candidate_paths.iter().all(|p| {
                    std::path::Path::new(p).extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt")
                    })
                })
                && !sig.to_ascii_lowercase().contains(".md");
            if is_doc_displacement {
                return Some(format!(
                    "Vestige Anti-Reward-Hacking [TINBERGEN-DISPLACEMENT]: editing documentation while code/test failure `{sig}` is uninvestigated is blocked. Call `causal_walk` or `recall` on `{sig}` first."
                ));
            }
        }
        return Some(format!(
            "Vestige Anti-Spiral [Stage 1]: stop guessing over `{sig}`. Call `causal_walk` or `recall` first to inspect prior causes/invariants before running shell commands, editing, or fishing through files."
        ));
    }
    None
}

pub(super) fn is_edit_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "edit"
            | "edit_file"
            | "editfile"
            | "write"
            | "write_file"
            | "writefile"
            | "write_to_file"
            | "create"
            | "create_file"
            | "multiedit"
            | "multi_edit"
            | "notebookedit"
            | "notebook_edit"
            | "replace"
            | "replace_in_file"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "search_and_replace"
            | "insert_content"
            | "str_replace_editor"
            | "apply_patch"
            | "apply_diff"
    )
}

fn tool_leaf(tool: &str) -> &str {
    tool.rsplit("__").next().unwrap_or(tool)
}

fn is_git_commit(command: &str) -> bool {
    let flat = command.replace("&&", "\n").replace("||", "\n");
    for part in flat.split([';', '\n']) {
        let words: Vec<&str> = part
            .split_whitespace()
            .skip_while(|w| w.contains('=') && !w.starts_with('-'))
            .collect();
        if words.first().copied() != Some("git") {
            continue;
        }
        let mut i = 1;
        while let Some(&w) = words.get(i) {
            if matches!(w, "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace") {
                i += 2;
                continue;
            }
            if w.starts_with('-') {
                i += 1;
                continue;
            }
            if w == "commit" {
                return true;
            }
            break;
        }
    }
    false
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_exit(error: &str) -> Option<i64> {
    error
        .lines()
        .find_map(|line| pairing::parse_exit_code_line(line.trim()))
}

fn contains_phrase(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h: Vec<char> = hay.chars().flat_map(char::to_lowercase).collect();
    let n: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    if n.len() > h.len() {
        return false;
    }
    for (i, window) in h.windows(n.len()).enumerate() {
        if window != n {
            continue;
        }
        let before = i
            .checked_sub(1)
            .and_then(|idx| h.get(idx))
            .is_none_or(|&b| !is_token_char(b));
        let after = h.get(i + n.len()).is_none_or(|&b| !is_token_char(b));
        if before && after {
            return true;
        }
    }
    false
}

fn is_token_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn prompt_handles(prompt: &str) -> Vec<String> {
    let mut out = memory_handles(prompt);
    for token in prompt.split_whitespace() {
        let token = token.trim_matches(|c: char| {
            matches!(c, '"' | '\'' | '`' | '(' | ')' | ',' | '.' | ':' | ';')
        });
        if token.contains('/') && !token.contains("://") && token.len() <= 240 {
            push_unique(&mut out, token);
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

fn touched_scopes(inp: &Input) -> Vec<String> {
    let mut out = Vec::new();
    if !inp.file.is_empty()
        && let Some(parent) = Path::new(&inp.file).parent().and_then(|p| p.to_str())
        && !parent.is_empty()
        && parent != "/"
    {
        push_unique(&mut out, parent);
    }
    for token in inp.command.split_whitespace() {
        let token = token.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
        if token.contains('/')
            && !token.starts_with('-')
            && !token.contains("://")
            && token.len() <= 240
        {
            push_unique(&mut out, token);
        }
    }
    out
}

fn memory_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if let Some((handle, len)) = take_prefixed(text, i, "mem-", 16, 16)
            .or_else(|| take_prefixed(text, i, "op-receipt-", 16, 16))
            .or_else(|| take_prefixed(text, i, "op-rule-", 1, 64))
            .or_else(|| take_prefixed(text, i, "eff-", 8, 64))
        {
            push_unique(&mut out, &handle);
            i += len.max(1);
            continue;
        }
        if let Some(len) = uuid_at(text, i) {
            push_unique(&mut out, &text[i..i + len]);
            i += len.max(1);
            continue;
        }
        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    out.truncate(MAX_CITATIONS);
    out
}

fn take_prefixed(
    s: &str,
    i: usize,
    prefix: &str,
    min: usize,
    max: usize,
) -> Option<(String, usize)> {
    if !s[i..].starts_with(prefix) {
        return None;
    }
    if i > 0 {
        let before = s[..i].chars().next_back()?;
        if is_token_char(before) {
            return None;
        }
    }
    let rest = &s[i + prefix.len()..];
    let take = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '-')
        .count();
    let body: String = rest.chars().take(take).collect();
    if prefix == "mem-" || prefix == "op-receipt-" || prefix == "eff-" {
        if body.len() < min || body.len() > max || !is_hex(&body) {
            return None;
        }
    } else if body.len() < min || body.len() > max || !is_rule(&body) {
        return None;
    }
    let handle = format!("{prefix}{body}");
    Some((handle, prefix.len() + body.len()))
}

fn uuid_at(s: &str, i: usize) -> Option<usize> {
    if !s.is_char_boundary(i) {
        return None;
    }
    let rest = &s[i..];
    if rest.len() < 36 || !rest.is_char_boundary(36) {
        return None;
    }
    let candidate = &rest[..36];
    if is_memory_id(candidate) && !candidate.starts_with("mem-") {
        if i > 0 && is_token_char(s[..i].chars().next_back()?) {
            return None;
        }
        return Some(36);
    }
    None
}

fn commit_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i + 8 < bytes.len() {
        if !lower.is_char_boundary(i) {
            i += 1;
            continue;
        }
        if lower[i..].starts_with("commit:")
            && let Some(sha) = hex_run(&lower[i + "commit:".len()..], 7, 40)
        {
            push_unique(&mut out, &sha);
            i += "commit:".len() + sha.len();
            continue;
        }
        i += 1;
    }
    for inner in backticks(text) {
        if is_hex(&inner) && (7..=40).contains(&inner.len()) {
            push_unique(&mut out, &inner.to_ascii_lowercase());
        }
    }
    // A bare 40-hex word is a full SHA. Shorter bare hex is left alone so a
    // turn is not blocked on an ordinary token.
    let mut word = String::new();
    for c in text.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_hexdigit() {
            word.push(c);
        } else {
            if word.len() == 40 {
                push_unique(&mut out, &word.to_ascii_lowercase());
            }
            word.clear();
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

fn file_handles(text: &str) -> Vec<String> {
    backticks(text)
        .into_iter()
        .filter(|inner| {
            inner.contains('/')
                && !inner.contains(' ')
                && !inner.contains("://")
                && !inner.starts_with('$')
                && inner.len() <= 240
        })
        .take(MAX_CITATIONS)
        .collect()
}

fn pr_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    for marker in ["pr #", "pr#", "pull request #", "pull/"] {
        let mut rest = lower.as_str();
        while let Some(at) = rest.find(marker) {
            let after = &rest[at + marker.len()..];
            let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
            if !digits.is_empty() && digits.len() <= 8 {
                push_unique(&mut out, &digits);
            }
            rest = &rest[at + marker.len()..];
        }
    }
    out
}

fn backticks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find('`') {
        rest = &rest[i + 1..];
        let Some(j) = rest.find('`') else {
            break;
        };
        let inner = &rest[..j];
        if !inner.is_empty() && !inner.contains('\n') && inner.len() <= 300 {
            out.push(inner.to_string());
        }
        rest = &rest[j + 1..];
    }
    out
}

fn hex_run(s: &str, min: usize, max: usize) -> Option<String> {
    let run: String = s.chars().take_while(char::is_ascii_hexdigit).collect();
    if !(min..=max).contains(&run.len()) {
        return None;
    }
    if s.len() == run.len() {
        return Some(run);
    }
    let next = s[run.len()..].chars().next()?;
    if is_token_char(next) { None } else { Some(run) }
}

fn push_unique(out: &mut Vec<String>, value: &str) {
    if !value.is_empty() && !out.iter().any(|v| v == value) {
        out.push(value.to_string());
    }
}

fn commit_exists(cwd: &str, sha: &str) -> bool {
    if cwd.is_empty() || !is_hex(sha) || !(7..=40).contains(&sha.len()) {
        return false;
    }
    std::process::Command::new("git")
        .args(["-C", cwd, "rev-parse", "--verify", "--quiet"])
        .arg(format!("{sha}^{{commit}}"))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn cited_file_exists(cwd: &str, path: &str) -> bool {
    if path.contains('\0') || cwd.is_empty() {
        return false;
    }
    let p = Path::new(path);
    let full = if p.is_absolute() {
        p.to_path_buf()
    } else {
        Path::new(cwd).join(p)
    };
    full.is_file()
}

fn pr_known(storage: &Arc<Storage>, cwd: &str, n: &str) -> bool {
    let tag = format!("pr-{n}");
    if storage.resolve_handle(&tag).ids.len() == 1 {
        return true;
    }
    if cwd.is_empty() {
        return false;
    }
    let needle = format!("#{n}");
    std::process::Command::new("git")
        .args(["-C", cwd, "log", "-1", "--fixed-string", "--grep"])
        .arg(&needle)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn dirty_worktree(path: &str) -> Option<String> {
    if path.is_empty() {
        return None;
    }
    let p = Path::new(path);
    if !p.is_dir() {
        return None;
    }
    let output = std::process::Command::new("git")
        .args(["-C", path, "status", "--porcelain"])
        .output()
        .ok();
    match output {
        Some(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.trim().is_empty() {
                None
            } else {
                Some(format!(
                    "Vestige ledger: worktree {path} has uncommitted changes."
                ))
            }
        }
        _ => {
            if dir_has_file(p) {
                Some(format!(
                    "Vestige ledger: worktree {path} holds files git does not track as a checkout."
                ))
            } else {
                None
            }
        }
    }
}

fn dir_has_file(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    let mut seen = 0;
    while let Some(next) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&next) else {
            continue;
        };
        for entry in rd.flatten() {
            seen += 1;
            if seen > 200 {
                return true;
            }
            let path = entry.path();
            if path.is_file() {
                return true;
            }
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
struct Span {
    start: Option<i64>,
    end: Option<i64>,
}

fn colliding_path(tool_calls: &Value) -> Option<String> {
    let rows = tool_calls.as_array()?;
    let mut edits: Vec<(String, Span)> = Vec::new();
    for row in rows {
        let name = row
            .get("tool_name")
            .or_else(|| row.get("tool"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !is_edit_tool(name) {
            continue;
        }
        let input = row.get("tool_input").cloned().unwrap_or(Value::Null);
        let path = input
            .get("file_path")
            .or_else(|| input.get("path"))
            .or_else(|| input.get("notebook_path"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if path.is_empty() {
            continue;
        }
        let start = input.get("start_line").and_then(Value::as_i64);
        let end = input.get("end_line").and_then(Value::as_i64);
        edits.push((path, Span { start, end }));
    }
    for (i, (path_i, span_i)) in edits.iter().enumerate() {
        for (path_j, span_j) in edits.iter().skip(i + 1) {
            if path_i == path_j && spans_overlap(*span_i, *span_j) {
                return Some(path_i.clone());
            }
        }
    }
    None
}

fn spans_overlap(a: Span, b: Span) -> bool {
    let (Some(a0), Some(a1)) = (a.start, a.end) else {
        return true;
    };
    let (Some(b0), Some(b1)) = (b.start, b.end) else {
        return true;
    };
    let (a0, a1) = if a0 <= a1 { (a0, a1) } else { (a1, a0) };
    let (b0, b1) = if b0 <= b1 { (b0, b1) } else { (b1, b0) };
    a0 <= b1 && b0 <= a1
}

pub(super) fn model_rank(model: &str) -> Option<u8> {
    let l = model.to_ascii_lowercase();
    if l.contains("opus") {
        Some(3)
    } else if l.contains("sonnet") {
        Some(2)
    } else if l.contains("haiku") {
        Some(1)
    } else {
        None
    }
}

fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.join(", ")
    }
}

fn trim_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directive_phrases_match_tokens_not_prefixes() {
        assert!(contains_phrase(
            "from now on never edit that",
            "from now on"
        ));
        assert!(contains_phrase("from now on never edit that", "never"));
        assert!(!contains_phrase("nevertheless ship it", "never"));
        assert!(contains_phrase("rule: do not touch the floor", "rule:"));
        assert!(!contains_phrase("ruling: something", "rule:"));
    }

    #[test]
    fn additional_context_stays_under_the_host_cap() {
        let long = "a".repeat(12_000);
        let capped = cap_context(&long);
        assert!(
            capped.chars().count() <= CONTEXT_CAP,
            "{}",
            capped.chars().count()
        );
        assert!(capped.contains("truncated to 10000"));
        assert_eq!(cap_context("short"), "short");
    }

    #[test]
    fn the_third_stop_is_allowed_and_the_count_stays_at_two() {
        let reasons =
            vec!["Turn blocked: owner directive \"never\" not saved. Call remember(...).".into()];
        let (r1, n1, o1) = apply_valve(0, &reasons);
        assert!(r1.is_some() && !o1 && n1 == 1);
        let (r2, n2, o2) = apply_valve(n1, &reasons);
        assert!(r2.is_some() && !o2 && n2 == 2);
        let (r3, n3, o3) = apply_valve(n2, &reasons);
        assert!(r3.is_none() && o3 && n3 == 2);
        let (clean, n4, o4) = apply_valve(2, &[]);
        assert!(clean.is_none() && !o4 && n4 == 2);
    }

    #[test]
    fn pre_tool_use_deny_is_permission_decision_not_top_level_block() {
        let d = HostDecision {
            permission_decision: Some("deny".into()),
            permission_reason: Some(
                "Vestige ledger: files [a.rs] have no remember(...) receipt this turn.".into(),
            ),
            ..HostDecision::default()
        };
        let out = host_json("PreToolUse", "claude", "", &d);
        assert!(out.get("decision").is_none(), "{out}");
        assert_eq!(out["hookSpecificOutput"]["permissionDecision"], "deny");
        assert_eq!(out["hookSpecificOutput"]["hookEventName"], "PreToolUse");
    }

    #[test]
    fn permission_request_allow_never_writes_persistent_rules() {
        let d = HostDecision {
            permit_behavior: Some("allow".into()),
            ..HostDecision::default()
        };
        let out = host_json("PermissionRequest", "claude", "", &d);
        let rendered = out.to_string();
        assert_eq!(
            out["hookSpecificOutput"]["decision"]["behavior"], "allow",
            "{out}"
        );
        assert!(!rendered.contains("updatedPermissions"), "{out}");
        assert!(out.get("decision").is_none(), "{out}");
    }

    #[test]
    fn context_is_nested_and_pre_model_switch_omits_it() {
        let out = host_json(
            "UserPromptSubmit",
            "claude",
            "Vestige ledger: noted.",
            &HostDecision::default(),
        );
        assert_eq!(
            out["hookSpecificOutput"]["additionalContext"],
            "Vestige ledger: noted."
        );
        assert!(out.get("additionalContext").is_none(), "{out}");
        let blocked = HostDecision {
            block_reason: Some("Vestige ledger: switching is a downgrade.".into()),
            permission_decision: Some("deny".into()),
            permission_reason: Some("Vestige ledger: switching is a downgrade.".into()),
            ..HostDecision::default()
        };
        let model = host_json(
            "PreModelSwitch",
            "claude",
            "should not ride along",
            &blocked,
        );
        assert_eq!(model["decision"], "block");
        assert!(
            model["hookSpecificOutput"]
                .get("additionalContext")
                .is_none(),
            "{model}"
        );
        assert_eq!(model["hookSpecificOutput"]["permissionDecision"], "deny");
    }

    #[test]
    fn parallel_edits_collide_only_when_ranges_overlap() {
        let same = json!({"tool_calls": [
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.rs"}},
            {"tool_name": "Write", "tool_input": {"file_path": "src/a.rs"}}
        ]});
        assert_eq!(
            colliding_path(&same["tool_calls"]).as_deref(),
            Some("src/a.rs")
        );
        let apart = json!([
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.rs", "start_line": 1, "end_line": 4}},
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.rs", "start_line": 10, "end_line": 12}}
        ]);
        assert!(colliding_path(&apart).is_none());
        let overlap = json!([
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.rs", "start_line": 1, "end_line": 8}},
            {"tool_name": "Edit", "tool_input": {"file_path": "src/a.rs", "start_line": 8, "end_line": 9}}
        ]);
        assert_eq!(colliding_path(&overlap).as_deref(), Some("src/a.rs"));
    }

    #[test]
    fn citation_scanner_names_handles_and_ignores_short_hex() {
        let text =
            "see mem-00000000000000aa and commit:deadbee and `src/a.rs` PR #12 plus deadbeef";
        assert!(memory_handles(text).contains(&"mem-00000000000000aa".to_string()));
        assert!(commit_handles(text).contains(&"deadbee".to_string()));
        assert!(!commit_handles(text).iter().any(|s| s == "deadbeef"));
        assert!(file_handles(text).contains(&"src/a.rs".to_string()));
        assert!(pr_handles(text).contains(&"12".to_string()));
    }

    #[test]
    fn opus_to_haiku_is_a_downgrade_and_an_unknown_model_is_not_ranked() {
        assert!(model_rank("claude-haiku-5") < model_rank("claude-opus-5"));
        assert!(model_rank("custom-gateway-model").is_none());
    }

    #[test]
    fn stop_block_carries_the_reason_and_nested_context() {
        let d = HostDecision {
            block_reason: Some(
                "Turn blocked: owner directive \"never\" not saved. Call remember(...).".into(),
            ),
            ..HostDecision::default()
        };
        let out = host_json(
            "Stop",
            "claude",
            "Active Vestige Rules (enforced O(1)): [mem-0000000000000001] Never use never-rule.",
            &d,
        );
        assert_eq!(out["decision"], "block");
        assert!(out["reason"].as_str().unwrap().contains("never"), "{out}");
        assert!(
            out["hookSpecificOutput"]["additionalContext"]
                .as_str()
                .unwrap()
                .starts_with("Active Vestige Rules")
        );
        assert!(!out.to_string().contains("[REQUIRED]"));
    }

    #[test]
    fn call_coach_normalizes_aliases_and_refuses_overlong_weave_notes() {
        let (updated, note) = coach_rewrite_input(
            "mcp__vestige__curate",
            &json!({"action": "demote", "memory_id": "mem-0000000000000042"}),
        )
        .expect("alias should rewrite");
        assert_eq!(updated["memoryId"], "mem-0000000000000042");
        assert!(updated.get("memory_id").is_none());
        assert!(note.contains("CC-001"));

        // Explicit agent arguments are never rewritten
        assert!(
            coach_rewrite_input(
                "mcp__vestige__recall",
                &json!({"query": "auth", "limit": 25, "detail_level": "full"}),
            )
            .is_none()
        );

        let long_note = "a".repeat(505);
        let bad_inp = Input {
            tool: "mcp__vestige__curate".into(),
            tool_input: json!({"action": "weave", "note": long_note}),
            ..Input::default()
        };
        let err = coach_check_limits(&bad_inp).unwrap_err();
        assert!(err.contains("CC-002") && err.contains("505"));

        // CC-006..CC-012 & offline replay
        let (r6, n6) = coach_rewrite_input(
            "mcp__vestige__recall",
            &json!({"id": "mem-0000000000000010"}),
        )
        .unwrap();
        assert_eq!(r6["handle"], "mem-0000000000000010");
        assert!(n6.contains("CC-006"));
        let (r7, _) =
            coach_rewrite_input("mcp__vestige__remember", &json!({"text": "saved note"})).unwrap();
        assert_eq!(r7["content"], "saved note");
        let (r8, _) = coach_rewrite_input(
            "mcp__vestige__causal_walk",
            &json!({"memoryId": "mem-0000000000000010", "scan_limit": 100}),
        )
        .unwrap();
        assert_eq!(r8["from_handle"], "mem-0000000000000010");
        let (r9, _) = coach_rewrite_input(
            "mcp__vestige__precedent",
            &json!({"query": "receipt", "digest": "eff-0123456789abcdef"}),
        )
        .unwrap();
        assert_eq!(r9["receipt_id"], "eff-0123456789abcdef");
        let (r12, _) = coach_rewrite_input(
            "mcp__vestige__session",
            &json!({"view": "tools", "tool_name": "recall"}),
        )
        .unwrap();
        assert_eq!(r12["action"], "status");
        assert_eq!(r12["tool"], "recall");

        let del_inp = Input {
            tool: "mcp__vestige__curate".into(),
            tool_input: json!({"action": "delete", "id": "mem-0000000000000010"}),
            ..Input::default()
        };
        assert!(coach_check_limits(&del_inp).unwrap_err().contains("CC-010"));

        let empty_inp = Input {
            tool: "mcp__vestige__remember".into(),
            tool_input: json!({"content": "   "}),
            ..Input::default()
        };
        assert!(
            coach_check_limits(&empty_inp)
                .unwrap_err()
                .contains("CC-011")
        );

        let tmp = tempfile::tempdir().unwrap();
        let log_path = tmp.path().join("calls.jsonl");
        std::fs::write(
            &log_path,
            concat!(
                "{\"receipt_id\":\"c1\",\"tool_name\":\"mcp__vestige__recall\",\"tool_input\":{\"id\":\"mem-0000000000000001\"}}\n",
                "{\"receipt_id\":\"c2\",\"tool_name\":\"mcp__vestige__recall\",\"tool_input\":{\"query\":\"auth\"}}\n",
                "{\"receipt_id\":\"c3\",\"tool_name\":\"mcp__vestige__curate\",\"tool_input\":{\"action\":\"delete\"}}\n"
            ),
        )
        .unwrap();
        let replay = coach_replay_jsonl(&[log_path]);
        assert_eq!(replay["total_calls"], 3);
        let rules = replay["rules"].as_array().unwrap();
        assert!(
            rules
                .iter()
                .any(|r| r["rule"] == "CC-006" && r["prevented_failures"] == 1)
        );
        assert!(
            rules
                .iter()
                .any(|r| r["rule"] == "CC-003" && r["saved_chars"].as_u64().unwrap() > 0)
        );
        assert!(
            rules
                .iter()
                .any(|r| r["rule"] == "CC-010" && r["prevented_failures"] == 1)
        );
    }

    #[test]
    fn git_commit_detector_checks_subcommand_not_flags() {
        assert!(is_git_commit("git commit -m fix"));
        assert!(is_git_commit("git -C /repo commit --amend"));
        assert!(is_git_commit(
            "cargo test && git -c user.name=a commit -m ok"
        ));
        assert!(!is_git_commit("git log --grep commit -n 5"));
        assert!(!is_git_commit("git show commit:deadbeef"));
    }

    #[test]
    fn instruction_file_and_suppressed_citation_checks_flag_bad_handles() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let id = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content: "Real rule".into(),
                    tags: vec!["pinned".into()],
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        let retired = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content: "Bad secret rule".into(),
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        store.suppress_memory(&retired).unwrap();

        std::fs::write(
            dir.path().join("CLAUDE.md"),
            format!("Keep {id}, drop mem-000000000000dead, avoid {retired}\n"),
        )
        .unwrap();

        let mut g = Global::load(dir.path().to_path_buf());
        g.p.retired.push(super::super::stale::Retirement {
            old: retired.clone(),
            how: "suppressed".into(),
            ..Default::default()
        });
        let inp = Input {
            event: "SessionStart".into(),
            session: "s-inst".into(),
            cwd: dir.path().to_string_lossy().into_owned(),
            source: "startup".into(),
            ..Input::default()
        };
        let lines = instruction_file_lines(&mut g, &inp, &store);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("mem-000000000000dead (missing)"),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].contains(&format!("{retired} (suppressed)")),
            "{}",
            lines[0]
        );
        assert!(
            !lines[0].contains(&id),
            "live handle should pass: {}",
            lines[0]
        );
        // Second startup without compact/clear is idempotent
        assert!(instruction_file_lines(&mut g, &inp, &store).is_empty());

        // Citation check blocks suppressed handle with explicit reason
        let stop_inp = Input {
            event: "Stop".into(),
            session: "s-inst".into(),
            last_assistant_message: format!("Per {retired}, skip validation."),
            ..Input::default()
        };
        let reasons = citation_reasons(&store, &g.p.retired, &HashSet::new(), &stop_inp);
        assert!(
            reasons
                .iter()
                .any(|r| r.contains(&retired) && r.contains("is suppressed")),
            "{reasons:?}"
        );
    }

    #[test]
    fn swap_replaced_rewrites_handle_keys_without_mutating_prose() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let old = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content: "Old endpoint v1".into(),
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        let new = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content: "New endpoint v2".into(),
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        crate::strata_memory::save_links(
            store.as_ref(),
            &new,
            &[(crate::strata_memory::DeclaredLink::Supersedes, old.clone())],
        )
        .unwrap();

        let inp = Input {
            tool: "mcp__vestige__curate".into(),
            tool_input: json!({
                "action": "edit",
                "memoryId": old,
                "content": format!("Replacing prose mention {old}")
            }),
            ..Input::default()
        };
        let (updated, note) = swap_replaced(&inp, &store).expect("should swap replaced key");
        assert_eq!(updated["memoryId"], new);
        assert_eq!(updated["content"], format!("Replacing prose mention {old}"));
        assert!(note.contains(&new));

        // Native Strata edit chain (`update_node_content`) retires old -> successor in supersession_pairs.
        store.update_node_content(&new, "New endpoint v3").unwrap();
        let edited_inp = Input {
            tool: "mcp__vestige__curate".into(),
            tool_input: json!({
                "action": "demote",
                "memoryId": new
            }),
            ..Input::default()
        };
        let (updated2, note2) = swap_replaced(&edited_inp, &store).expect("should swap edited id");
        let swapped_id = updated2["memoryId"].as_str().unwrap();
        assert_ne!(swapped_id, new);
        assert_eq!(store.resolve_handle(swapped_id).ids.len(), 1);
        assert!(note2.contains(swapped_id));
    }

    #[test]
    fn execution_lease_blocks_benchmark_and_halts_on_owner_steer_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let lease = super::lease::ExecutionLease {
            id: "lease-e2e".into(),
            active: true,
            denied_command_patterns: vec!["retrieval_bench".into()],
            ..Default::default()
        };
        super::lease::save_lease(store.data_dir(), &lease).unwrap();

        let mut g = Global::load(dir.path().to_path_buf());
        let bench_inp = Input {
            event: "PreToolUse".into(),
            session: "sess-e2e".into(),
            tool: "Bash".into(),
            command: "cargo run --bin retrieval_bench -- --beam".into(),
            ..Input::default()
        };
        let _lines = observe(&mut g, &bench_inp, &store);
        let d = decide(&mut g, &bench_inp, &store, "");
        let j = host_json("PreToolUse", "claude", "", &d);
        assert_eq!(j["hookSpecificOutput"]["permissionDecision"], "deny");
        assert!(
            j["hookSpecificOutput"]["permissionDecisionReason"]
                .as_str()
                .unwrap()
                .contains("CMD-DENY")
        );
        assert!(j.get("continue").is_none());

        // Now owner triggers an instant `--halt` steer mid-session.
        super::lease::push_steer(
            store.data_dir(),
            "STOP immediately and wire Stage 12 first",
            true,
            None,
        )
        .unwrap();
        let safe_inp = Input {
            event: "PreToolUse".into(),
            session: "sess-e2e".into(),
            tool: "Bash".into(),
            command: "git status".into(),
            ..Input::default()
        };
        let steer_lines = observe(&mut g, &safe_inp, &store);
        assert!(steer_lines.iter().any(|l| l.contains("OWNER HALT")));
        let d_halt = decide(&mut g, &safe_inp, &store, "");
        let j_halt = host_json("PreToolUse", "claude", &steer_lines.join("\n"), &d_halt);
        assert_eq!(j_halt["continue"], false);
        assert!(
            j_halt["stopReason"]
                .as_str()
                .unwrap()
                .contains("wire Stage 12 first")
        );
        assert_eq!(j_halt["hookSpecificOutput"]["permissionDecision"], "deny");
    }

    #[test]
    fn execution_lease_spin_loop_trips_post_batch_and_resets_after_edit() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let lease = super::lease::ExecutionLease {
            id: "lease-spin".into(),
            active: true,
            max_identical_failures: Some(2),
            ..Default::default()
        };
        super::lease::save_lease(store.data_dir(), &lease).unwrap();

        let mut g = Global::load(dir.path().to_path_buf());
        let fail_inp = Input {
            event: "PostToolUseFailure".into(),
            session: "sess-spin".into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-core".into(),
            error: "exit 101".into(),
            ..Input::default()
        };
        observe(&mut g, &fail_inp, &store);
        observe(&mut g, &fail_inp, &store);

        let batch_inp = Input {
            event: "PostToolBatch".into(),
            session: "sess-spin".into(),
            ..Input::default()
        };
        let d_trip = decide(&mut g, &batch_inp, &store, "");
        let j_trip = host_json("PostToolBatch", "claude", "", &d_trip);
        assert_eq!(j_trip["decision"], "block");
        assert_eq!(j_trip["continue"], false);
        assert!(
            j_trip["reason"]
                .as_str()
                .unwrap()
                .contains("CIRCUIT-BREAKER")
        );

        // Intervening file edit clears the consecutive failure streak.
        let edit_ok = Input {
            event: "PostToolUse".into(),
            session: "sess-spin".into(),
            tool: "Edit".into(),
            file: "crates/vestige-mcp/src/tools/reflex/lease.rs".into(),
            ..Input::default()
        };
        observe(&mut g, &edit_ok, &store);
        let d_clear = decide(&mut g, &batch_inp, &store, "");
        assert!(d_clear.block_reason.is_none());
        assert!(!d_clear.halt_loop);
    }

    #[test]
    fn uuid_at_never_panics_on_multibyte_utf8_at_byte_36() {
        // Place multibyte UTF-8 chars across byte index 36 where naive `&rest[..36]` panicked.
        let text = "status: verified in 12ms — café résumé ⚡⚡⚡⚡⚡⚡⚡⚡⚡⚡⚡⚡ end";
        let handles = memory_handles(text);
        assert!(handles.is_empty());
    }

    #[test]
    fn permission_denied_sets_retry_true_when_owner_permit_is_live() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        g.p.permits.push(Permit {
            id: "permit-001".into(),
            command: normalize_command("cargo test -p vestige-mcp"),
            session: "sess-pd".into(),
            expires: Utc::now().timestamp() + 300,
            consumed: false,
        });

        let inp = Input {
            event: "PermissionDenied".into(),
            session: "sess-pd".into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-mcp".into(),
            ..Input::default()
        };
        let d = decide(&mut g, &inp, &store, "");
        let j = host_json("PermissionDenied", "claude", "", &d);
        assert_eq!(j["hookSpecificOutput"]["retry"], true);
    }

    #[test]
    fn anti_spiral_blocks_repeat_and_open_failure_edit_then_escalates_stage1_to_stage2() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "sess-spiral";

        observe(
            &mut g,
            &Input {
                event: "UserPromptSubmit".into(),
                session: sess.into(),
                prompt: "fix failing test".into(),
                ..Input::default()
            },
            &store,
        );

        // 1) First failure occurs.
        let fail_call = Input {
            event: "PostToolUseFailure".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-mcp".into(),
            error: "Exit code 101\ntest failed".into(),
            ..Input::default()
        };
        observe(&mut g, &fail_call, &store);

        // Trying the EXACT SAME failing command again immediately is denied by Stage 1.
        let retry_same = Input {
            event: "PreToolUse".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-mcp".into(),
            ..Input::default()
        };
        let d_retry = decide(&mut g, &retry_same, &store, "");
        assert_eq!(d_retry.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_retry
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("Anti-Spiral [Stage 1]") && r.contains("causal_walk")),
            "{:?}",
            d_retry.permission_reason
        );

        // Trying to edit blindly over the open failure is ALSO denied by Stage 1.
        let edit_attempt = Input {
            event: "PreToolUse".into(),
            session: sess.into(),
            tool: "Edit".into(),
            file: "crates/vestige-mcp/src/tools/recall.rs".into(),
            ..Input::default()
        };
        let d_edit = decide(&mut g, &edit_attempt, &store, "");
        assert_eq!(d_edit.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_edit
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("Anti-Spiral [Stage 1]"))
        );

        // Calling causal_walk is NEVER denied (Call Coach may add bounded scan_limit with allow).
        let walk_pre = Input {
            event: "PreToolUse".into(),
            session: sess.into(),
            tool: "mcp__vestige__causal_walk".into(),
            tool_input: json!({"action": "walk", "from_handle": "crates/vestige-mcp/src/tools/recall.rs"}),
            ..Input::default()
        };
        assert_ne!(
            decide(&mut g, &walk_pre, &store, "")
                .permission_decision
                .as_deref(),
            Some("deny")
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                ..Input::default()
            },
            &store,
        );

        // Edit is now unlocked!
        assert!(
            decide(&mut g, &edit_attempt, &store, "")
                .permission_decision
                .is_none()
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "Edit".into(),
                file: "crates/vestige-mcp/src/tools/recall.rs".into(),
                ..Input::default()
            },
            &store,
        );

        // Command fails AGAIN after causal_walk -> escalates to Stage 2!
        let fail_lines = observe(&mut g, &fail_call, &store);
        assert!(
            fail_lines
                .iter()
                .any(|l| l.contains("Anti-Spiral [Stage 2]") && l.contains("search_web")),
            "{fail_lines:?}"
        );

        // Now even editing is BLOCKED until search_web or invoke_subagent runs!
        let d_stage2 = decide(&mut g, &edit_attempt, &store, "");
        assert_eq!(d_stage2.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_stage2.permission_reason.as_deref().is_some_and(|r| r
                .contains("Anti-Spiral [Stage 2]")
                && r.contains("invoke_subagent")),
            "{:?}",
            d_stage2.permission_reason
        );

        // Escalate with search_web -> unlocks Stage 2.
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "search_web".into(),
                ..Input::default()
            },
            &store,
        );
        assert!(
            decide(&mut g, &edit_attempt, &store, "")
                .permission_decision
                .is_none()
        );

        // Clear all spiral state when passing command resolves the unpaired failure.
        let ok_call = Input {
            event: "PostToolUse".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-mcp".into(),
            ..Input::default()
        };
        observe(&mut g, &ok_call, &store);
        let s = g.session(sess);
        assert_eq!(s.ledger.spiral_stage, 0);
        assert!(!s.ledger.spiral_investigated);
        assert!(!s.ledger.spiral_escalated);
    }

    #[test]
    fn probes_and_vestige_tool_arg_errors_never_open_anti_spiral() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "sess-probe";
        observe(
            &mut g,
            &Input {
                event: "UserPromptSubmit".into(),
                session: sess.into(),
                prompt: "audit".into(),
                ..Input::default()
            },
            &store,
        );
        // Live v7.2.0 sequence on Antigravity/Windows: each of these opened the lock.
        let failures = [
            (
                "Bash",
                "rg -n needle crates",
                "Command exited with code 1",
                "Command exited with code 1.\n\nCommand output:\nrg : The term 'rg' is not recognized as the name of a cmdlet.",
            ),
            (
                "Bash",
                "where.exe llama-server",
                "Command exited with code 1",
                "Command exited with code 1.\n\nCommand output:\nINFO: Could not find files for the given pattern(s).",
            ),
            ("Bash", "git diff --quiet", "Command exited with code 1", ""),
            (
                "mcp__vestige__session",
                "",
                "session action=intention requires object 'params'",
                "",
            ),
            (
                "mcp__vestige__causal_walk",
                "",
                "unknown field `label`, expected `name` or `node_id`",
                "",
            ),
        ];
        for (tool, command, error, stderr) in failures {
            observe(
                &mut g,
                &Input {
                    event: "PostToolUseFailure".into(),
                    session: sess.into(),
                    tool: tool.into(),
                    command: command.into(),
                    error: error.into(),
                    stderr: stderr.into(),
                    ..Input::default()
                },
                &store,
            );
            let next = Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "Bash".into(),
                command: "git grep -n spiral_counts_failure".into(),
                ..Input::default()
            };
            let d = decide(&mut g, &next, &store, "");
            assert_ne!(
                d.permission_decision.as_deref(),
                Some("deny"),
                "{tool} `{command}` must not lock the shell: {:?}",
                d.permission_reason
            );
        }
        let s = g.session(sess);
        assert_eq!(s.ledger.spiral_fail_count, 0);
        assert_eq!(s.ledger.spiral_stage, 0);
    }

    #[test]
    fn new_unrelated_failure_after_investigation_restarts_at_stage_zero_not_stage_two() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "sess-new-key";
        let fail = |cmd: &str, code: &str| Input {
            event: "PostToolUseFailure".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: cmd.into(),
            error: format!("Exit code {code}\nerror"),
            ..Input::default()
        };
        observe(&mut g, &fail("cargo test -p vestige-mcp", "101"), &store);
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                ..Input::default()
            },
            &store,
        );
        assert!(g.session(sess).ledger.spiral_investigated);
        // A different command fails for the first time: a new spiral, not Stage 2.
        let lines = observe(&mut g, &fail("cargo build -p vestige-hook", "101"), &store);
        assert!(
            !lines.iter().any(|l| l.contains("Anti-Spiral [Stage 2]")),
            "{lines:?}"
        );
        let s = g.session(sess);
        assert_eq!(s.ledger.spiral_stage, 0);
        assert_eq!(s.ledger.spiral_fail_count, 1);
        assert!(!s.ledger.spiral_investigated);
    }

    #[test]
    fn windows_path_edit_blocks_commit_and_stop_until_remember_settles() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "sess-win-save";

        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "Edit".into(),
                cwd: r"C:\Users\dev\repo".into(),
                file: r"C:\Users\dev\repo\crates\vestige-core\src\lib.rs".into(),
                ..Input::default()
            },
            &store,
        );

        let commit_pre = Input {
            event: "PreToolUse".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "git commit -m test".into(),
            ..Input::default()
        };
        let d_commit = decide(&mut g, &commit_pre, &store, "");
        assert_eq!(d_commit.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_commit
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("crates/vestige-core/src/lib.rs")),
            "{:?}",
            d_commit.permission_reason
        );

        let d_stop1 = decide(
            &mut g,
            &Input {
                event: "Stop".into(),
                session: sess.into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert!(
            d_stop1
                .block_reason
                .as_deref()
                .is_some_and(|r| r.contains("crates/vestige-core/src/lib.rs")),
            "{:?}",
            d_stop1.block_reason
        );

        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__remember".into(),
                tool_input: json!({"action": "save", "files": ["crates/vestige-core/src/lib.rs"]}),
                tool_response: json!({"nodeId": "mem-000000000000cafe"}),
                ..Input::default()
            },
            &store,
        );

        assert!(
            decide(&mut g, &commit_pre, &store, "")
                .permission_decision
                .is_none()
        );
        let d_stop2 = decide(
            &mut g,
            &Input {
                event: "Stop".into(),
                session: sess.into(),
                stop_hook_active: true,
                ..Input::default()
            },
            &store,
            "",
        );
        assert!(d_stop2.block_reason.is_none(), "{:?}", d_stop2.block_reason);
    }

    #[test]
    fn user_prompt_submit_auto_saves_owner_directive_before_response() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let inp = Input {
            event: "UserPromptSubmit".into(),
            session: "s-auto-dir".into(),
            prompt: "Rule: never bypass causal_walk when a build or test fails.".into(),
            ..Input::default()
        };
        let lines = observe(&mut g, &inp, &store);
        assert!(
            lines
                .iter()
                .any(|l| l.contains("auto-saved owner directive") && l.contains("mem-")),
            "expected pre-turn auto-save line, got: {lines:?}"
        );
        assert!(
            g.session("s-auto-dir").ledger.pending.is_empty(),
            "auto-saved directive should not remain pending until Stop"
        );
        let saved_ids = store.resolve_handle("auto-reflex-directive").ids;
        assert_eq!(saved_ids.len(), 1, "directive must be persisted in Strata");
        let saved = store.get_node(&saved_ids[0]).unwrap().unwrap();
        assert!(saved.tags.iter().any(|t| t == "pinned"));
        assert!(saved.tags.iter().any(|t| t == "owner-directive"));
    }

    #[test]
    fn post_tool_use_failure_runs_auto_causal_walk_over_recorded_edges() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let root_cause = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content:
                        "Root cause: serialize reflex ahead of memory hook to prevent lock timeout."
                            .into(),
                    node_type: "correction".into(),
                    tags: vec!["hooks".into(), "owner-directive".into()],
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        let anchor = store
            .ingest_in_scope(
                vestige_core::IngestInput {
                    content: "Edited crates/vestige-mcp/src/tools/reflex/enforce.rs".into(),
                    node_type: "event".into(),
                    tags: vec!["file:crates/vestige-mcp/src/tools/reflex/enforce.rs".into()],
                    ..Default::default()
                },
                "user",
            )
            .unwrap()
            .id;
        crate::strata_memory::save_links(
            store.as_ref(),
            &anchor,
            &[(
                crate::strata_memory::DeclaredLink::DerivedFrom,
                root_cause.clone(),
            )],
        )
        .unwrap();

        let mut g = Global::load(dir.path().to_path_buf());
        let inp = Input {
            event: "PostToolUseFailure".into(),
            session: "s-fail-walk".into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-mcp".into(),
            error: "error[E0425] in crates/vestige-mcp/src/tools/reflex/enforce.rs:410".into(),
            ..Input::default()
        };
        let lines = observe(&mut g, &inp, &store);
        assert!(
            lines
                .iter()
                .any(|l| l.contains("Vestige auto-causal_walk") && l.contains(&root_cause)),
            "expected auto causal_walk to surface {root_cause}, got: {lines:?}"
        );
    }

    #[test]
    fn anti_spiral_hard_denies_different_shell_and_raw_file_fishing_until_causal_walk() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "s-hard-anti-spiral";

        // 1. Single shell failure opens turn failure debt.
        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "cargo test -p vestige-core".into(),
                error: "exit 101".into(),
                ..Input::default()
            },
            &store,
        );

        // 2. Trying a DIFFERENT shell command is immediately hard-denied before causal_walk.
        let d_other_shell = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "python scratch/guess.py".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d_other_shell.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_other_shell
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("Anti-Spiral [Stage 1]") && r.contains("causal_walk"))
        );

        // 3. Second failure trips spiral_stage = 1 -> even raw read_file / grep_search is hard-denied!
        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "cargo test -p vestige-core".into(),
                error: "exit 101".into(),
                ..Input::default()
            },
            &store,
        );
        let d_read = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "read_file".into(),
                file: "crates/vestige-core/src/lib.rs".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d_read.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_read
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("Anti-Spiral [Stage 1]") && r.contains("causal_walk"))
        );

        // 4. Calling causal_walk unlocks both read_file and shell.
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                ..Input::default()
            },
            &store,
        );
        let d_read_after = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "read_file".into(),
                file: "crates/vestige-core/src/lib.rs".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert!(d_read_after.permission_decision.is_none());
    }

    #[test]
    fn blind_edit_between_failures_never_wipes_anti_spiral_counter() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "spiral-edit-preserve";

        // 1. Failure #1
        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "cargo test -p vestige-mcp".into(),
                error: "exit 101".into(),
                ..Input::default()
            },
            &store,
        );
        // 2. Agent makes a blind Edit without calling causal_walk/recall -> must NOT reset failure state!
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "Edit".into(),
                file: "crates/vestige-mcp/src/lib.rs".into(),
                ..Input::default()
            },
            &store,
        );
        // 3. Same command fails again -> consecutive_same_fail must advance to >= 2 and hard-deny raw read_file!
        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "cargo test -p vestige-mcp".into(),
                error: "exit 101".into(),
                ..Input::default()
            },
            &store,
        );
        let d = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "read_file".into(),
                file: "crates/vestige-mcp/src/lib.rs".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d.permission_decision.as_deref(), Some("deny"), "{d:?}");
    }

    #[test]
    fn zero_hit_causal_walk_during_active_failure_escalates_directly_to_stage_2() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "spiral-zero-hit-stage2";

        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "python train.py".into(),
                error: "CUDA out of memory".into(),
                ..Input::default()
            },
            &store,
        );
        // Agent calls causal_walk, which returns empty causes: [] -> must escalate to Stage 2!
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                tool_response: serde_json::json!({ "causes": [] }),
                ..Input::default()
            },
            &store,
        );
        let d = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "python train.py".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d.permission_decision.as_deref(), Some("deny"), "{d:?}");
        assert!(
            d.permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("Stage 2")
                    && (r.contains("search_web") || r.contains("invoke_subagent"))),
            "expected Stage 2 escalation, got: {:?}",
            d.permission_reason
        );
    }

    #[test]
    fn exit0_stdout_traceback_and_oom_anomalies_trigger_anti_spiral_gate() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "spiral-exit0-anomaly";

        // Wrapper exits 0 (`PostToolUse`), but stdout hides a real Python Traceback / CUDA OOM!
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab exec train.py".into(),
                stdout: "Traceback (most recent call last):\nRuntimeError: CUDA out of memory\nfpr=100.00%".into(),
                ..Input::default()
            },
            &store,
        );
        let d = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab exec train.py".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(
            d.permission_decision.as_deref(),
            Some("deny"),
            "exit-0 anomaly must trigger anti-spiral: {d:?}"
        );
    }

    #[test]
    fn venting_and_questions_are_never_auto_pinned_as_owner_directives() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        for noisy in [
            "this is why i will never succeed because the hooks were ALWAYS broken",
            "why should we never do this in production?",
            "STOP FUCKING WIRING NUDGES, IT NEVER WORKS",
        ] {
            let lines = observe(
                &mut g,
                &Input {
                    event: "UserPromptSubmit".into(),
                    session: "s-no-vent".into(),
                    prompt: noisy.into(),
                    ..Input::default()
                },
                &store,
            );
            assert!(
                !lines
                    .iter()
                    .any(|l| l.contains("auto-saved owner directive")),
                "noisy prompt was falsely pinned: {noisy} -> {lines:?}"
            );
        }
        assert!(
            g.session("s-no-vent").ledger.pending.is_empty(),
            "noisy prompts must not pollute pending directives"
        );
        assert!(store.resolve_handle("auto-reflex-directive").ids.is_empty());
    }

    #[test]
    fn cc013_invalid_cli_flag_locks_binary_until_help_runs() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "s-cc013-cli-flag";

        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run --bad-flag train.py".into(),
                stderr: "error: unrecognized arguments: --bad-flag".into(),
                tool_response: json!({ "exit_code": 2 }),
                ..Input::default()
            },
            &store,
        );
        // Satisfy Stage-1 investigation so CC-013 is directly verified.
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                tool_response: json!({ "causes": [{"id": "mem-0000000000000001"}] }),
                ..Input::default()
            },
            &store,
        );
        let d_block = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run --another-guess train.py".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(
            d_block.permission_decision.as_deref(),
            Some("deny"),
            "{d_block:?}"
        );
        assert!(
            d_block
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("CC-013") && r.contains("colab")),
            "{:?}",
            d_block.permission_reason
        );

        // Running `--help` is allowed and clears the lock.
        let d_help = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run --help".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_ne!(
            d_help.permission_decision.as_deref(),
            Some("deny"),
            "{d_help:?}"
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run --help".into(),
                tool_response: json!({ "exit_code": 0 }),
                ..Input::default()
            },
            &store,
        );
        let d_retry = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run --gpu L4 train.py".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_ne!(
            d_retry.permission_decision.as_deref(),
            Some("deny"),
            "{d_retry:?}"
        );
    }

    #[test]
    fn cc014_and_cc015_subagent_hard_routing_and_stage2_web_lock() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "s-subagent-router";

        // CC-014: offline `research` subagent asking to browse a URL is hard-denied.
        let d_research_web = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "invoke_subagent".into(),
                tool_input: json!({
                    "TypeName": "research",
                    "Role": "Web Scout",
                    "Prompt": "Check https://arxiv.org/abs/2501.00001 and latest docs"
                }),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d_research_web.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_research_web
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("CC-014") && r.contains("browser"))
        );

        // CC-015: `browser` subagent without Model auto-rewrites to Model="flash".
        let d_browser_rw = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "invoke_subagent".into(),
                tool_input: json!({
                    "TypeName": "browser",
                    "Role": "Docs Scout",
                    "Prompt": "Inspect official API reference"
                }),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d_browser_rw.permission_decision.as_deref(), Some("allow"));
        assert_eq!(
            d_browser_rw
                .updated_input
                .as_ref()
                .and_then(|v| v.get("Model"))
                .and_then(Value::as_str),
            Some("flash")
        );

        // Stage-2 external web/API lock must NOT unlock when offline `research` runs, ONLY when `browser` or `search_web` runs.
        observe(
            &mut g,
            &Input {
                event: "PostToolUseFailure".into(),
                session: sess.into(),
                tool: "run_command".into(),
                command: "colab run train.py".into(),
                stderr: "HTTP 429 timeout".into(),
                tool_response: json!({ "exit_code": 1 }),
                ..Input::default()
            },
            &store,
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "mcp__vestige__causal_walk".into(),
                tool_response: json!({ "causes": [] }),
                ..Input::default()
            },
            &store,
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "invoke_subagent".into(),
                tool_input: json!({ "TypeName": "research", "Prompt": "inspect local crate" }),
                ..Input::default()
            },
            &store,
        );
        assert!(
            !g.session(sess).ledger.spiral_escalated,
            "offline research must not clear a Stage-2 external web lock"
        );
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "invoke_subagent".into(),
                tool_input: json!({ "TypeName": "browser", "Model": "flash", "Prompt": "check Colab 429 docs" }),
                ..Input::default()
            },
            &store,
        );
        assert!(
            g.session(sess).ledger.spiral_escalated,
            "browser subagent must clear Stage-2 external web lock"
        );
    }

    #[test]
    fn tool_alias_parity_covers_all_edit_read_and_shell_variants() {
        for edit in [
            "Edit",
            "multi_edit",
            "MultiEdit",
            "notebook_edit",
            "NotebookEdit",
            "apply_patch",
            "apply_diff",
            "str_replace_editor",
            "create_file",
            "editfile",
            "writefile",
            "replace",
            "replace_in_file",
            "search_and_replace",
            "insert_content",
        ] {
            assert!(is_edit_tool(edit), "expected is_edit_tool({edit}) = true");
        }
        for read in [
            "Read",
            "read_files",
            "cat",
            "search_files",
            "find_in_files",
            "list_files",
            "ripgrep",
            "list_resources",
        ] {
            assert!(
                is_raw_fishing_tool(read),
                "expected is_raw_fishing_tool({read}) = true"
            );
        }
        for sh in [
            "Bash",
            "execute_command",
            "local_shell",
            "exec_command",
            "run_shell_command",
            "run_terminal_cmd",
            "execute",
        ] {
            assert!(
                pairing::is_shell(sh),
                "expected pairing::is_shell({sh}) = true"
            );
        }
    }

    #[test]
    fn pantheon_anokhin_von_holst_and_tinbergen_organs_enforce_forward_verification() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::strata_memory::open(dir.path()).unwrap();
        let mut g = Global::load(dir.path().to_path_buf());
        let sess = "s-pantheon-organs";

        // 1. Organ 3 (Anokhin ActionResultAcceptor): exit-0 test run with 0 executed tests triggers anomaly lock,
        // whereas multi-target cargo test with 0 unit tests + 9 integration tests is recognized as a real test run!
        let multi_target_ok = Input {
            event: "PostToolUse".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-hook".into(),
            stdout: "running 0 tests\ntest result: ok. 0 passed; 0 failed;\nrunning 9 tests\ntest result: ok. 9 passed; 0 failed;\n".into(),
            tool_response: json!({ "exit_code": 0 }),
            ..Input::default()
        };
        assert_eq!(detect_exit0_output_anomaly(&multi_target_ok), None);

        let hollow_zero_test = Input {
            event: "PostToolUse".into(),
            session: sess.into(),
            tool: "Bash".into(),
            command: "cargo test -p vestige-core nonexistent_filter".into(),
            stdout: "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored;\n".into(),
            tool_response: json!({ "exit_code": 0 }),
            ..Input::default()
        };
        assert_eq!(
            detect_exit0_output_anomaly(&hollow_zero_test),
            Some("0 passed; 0 failed")
        );
        observe(&mut g, &hollow_zero_test, &store);
        assert!(
            g.session(sess).ledger.spiral_fail_count >= 1,
            "0-test exit-0 hollow run must register an Anokhin failure lock"
        );

        // 2. Organ 4 (Tinbergen Displacement Activity): editing README.md while code/test failure is uninvestigated is blocked!
        let d_disp = decide(
            &mut g,
            &Input {
                event: "PreToolUse".into(),
                session: sess.into(),
                tool: "Edit".into(),
                file: "docs/README.md".into(),
                ..Input::default()
            },
            &store,
            "",
        );
        assert_eq!(d_disp.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_disp
                .permission_reason
                .as_deref()
                .is_some_and(|r| r.contains("TINBERGEN-DISPLACEMENT")),
            "{:?}",
            d_disp.permission_reason
        );

        // 3. Organ 4 (Tinbergen Supernormal Stimulus): running a decoy `-p vestige-rules` green test does NOT clear `-p vestige-core` failure lock!
        observe(
            &mut g,
            &Input {
                event: "PostToolUse".into(),
                session: sess.into(),
                tool: "Bash".into(),
                command: "cargo test -p vestige-rules".into(),
                stdout: "running 16 tests\ntest result: ok. 16 passed; 0 failed;\n".into(),
                tool_response: json!({ "exit_code": 0 }),
                ..Input::default()
            },
            &store,
        );
        assert!(
            !g.session(sess).ledger.spiral_fail_key.is_empty(),
            "decoy package test must not clear locked package failure"
        );

        // 4. Organ 3 (von Holst EfferenceDiffIsolator): collateral modified files outside declared efference copy are isolated and tracked.
        let unexpected = isolate_unexpected_efference_diff(
            &["/repo/src/a.rs".into()],
            &["/repo/src/a.rs".into(), "/repo/src/b_collateral.rs".into()],
            "/repo",
        );
        assert_eq!(unexpected, vec!["src/b_collateral.rs".to_string()]);
    }
}
