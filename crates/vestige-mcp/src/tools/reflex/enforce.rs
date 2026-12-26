//! Ledger enforcement for one hook firing.
//!
//! Host contract (`https://code.claude.com/docs/en/hooks`):
//! - `additionalContext` in `hookSpecificOutput` is capped at 10,000 chars.
//! - `Stop` / `SubagentStop` / `PostToolBatch` block via top-level `decision: "block"` + `reason`.
//! - `PreToolUse` denies via `hookSpecificOutput.permissionDecision: "deny"`.
//! - `PermissionRequest` uses `hookSpecificOutput.decision.behavior` (never `updatedPermissions` for one-use permits).
//! - `PreModelSwitch` uses top-level `decision: "block"` + `permissionDecision` (no `additionalContext`).
//! - `WorktreeRemove` sets advisory `exitCode: 2`; `StopFailure` records snapshot only.

use super::*;

pub(super) const CONTEXT_CAP: usize = 10_000;
const PERMIT_TTL_SECS: i64 = 15 * 60;
const MAX_CITATIONS: usize = 32;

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

const HANDLE_KEYS: &[&str] = &[
    "handle",
    "to",
    "source",
    "source_id",
    "target",
    "target_id",
];

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Permit {
    pub id: String,
    pub command: String,
    #[serde(default)]
    pub command_hash: String,
    pub session: String,
    pub expires: i64,
    pub consumed: bool,
    #[serde(default)]
    pub consumed_call: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Unpaired {
    pub sig: String,
    pub agent: String,
    pub command: String,
    pub exit_code: i64,
    pub turn: u32,
    #[serde(default)]
    pub repo_root: String,
    #[serde(default)]
    pub cause_ids: Vec<String>,
    #[serde(default)]
    pub shown_cause_ids: Vec<String>,
    #[serde(default)]
    pub last_error: String,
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct FileEffectSnapshot {
    pub rel_path: String,
    pub abs_path: String,
    pub blake3_hex: String,
    pub bytes: Vec<u8>,
    pub file_len: u64,
    pub file_mtime: Option<std::time::SystemTime>,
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
    #[serde(default)]
    pub gates: Vec<String>,
    #[serde(default)]
    pub commits: Vec<crate::commit_receipt::CommitFacts>,
    #[serde(default)]
    pub receipt_gaps: Vec<(String, Vec<String>)>,
    #[serde(default)]
    pub instruction_checked: bool,
    #[serde(default)]
    pub last_prompt: String,
    #[serde(default)]
    pub tool_calls_this_turn: u32,
    #[serde(default)]
    pub last_fail_key: String,
    #[serde(default)]
    pub consecutive_same_fail: u32,
    #[serde(default)]
    pub repeated_failure: super::spiral::RepeatedFailure,
    #[serde(default)]
    pub spiral_stage: u8,
    #[serde(default)]
    pub spiral_sig: String,
    #[serde(default)]
    pub fenced_files: Vec<String>,
    #[serde(default)]
    pub captured_prompt_hashes: Vec<String>,
    #[serde(default)]
    pub completed_tools: Vec<String>,
    #[serde(skip)]
    pub pending_steer_halt: Option<String>,
    #[serde(skip)]
    pub pending_context_omit_warning: Option<String>,
    #[serde(default)]
    pub quarantined_subagent_error: Option<String>,
    #[serde(default)]
    pub quarantined_subagent_ids: Vec<String>,
    #[serde(default)]
    pub researched: Vec<String>,
    #[serde(default)]
    pub research_saved: bool,
    #[serde(default)]
    pub head_before_turn: String,
    #[serde(default)]
    pub turn_started_ms: i64,
    #[serde(default)]
    pub last_executed_tests: usize,
    #[serde(default)]
    pub last_shell_exit_code: i32,
    #[serde(default)]
    pub last_test_stdout: String,
    #[serde(default)]
    pub agent_stop_blocks: HashMap<String, u32>,
    #[serde(skip)]
    pub effect_snapshots: HashMap<String, FileEffectSnapshot>,
    #[serde(default)]
    pub rejected_disk_debts: Vec<(String, String)>,
    #[serde(default)]
    pub subagent_stopped_with_debt: Vec<String>,
    #[serde(default)]
    pub require_causal_walk_this_turn: bool,
    #[serde(default)]
    pub causal_walk_satisfied_this_turn: bool,
    #[serde(default)]
    pub causal_walk_empty_this_turn: bool,
    #[serde(default)]
    pub research_required_before_edit: bool,
    #[serde(default)]
    pub subagents_spawned_this_turn: u32,
    #[serde(default)]
    pub spawned_subagent_ids: Vec<String>,
    #[serde(skip)]
    pub pending_subagent_reservations: u32,
    #[serde(default)]
    pub touched_repo_roots: Vec<String>,
}

impl TurnLedger {
    pub(super) fn begin_turn(&mut self) {
        // Carry unpaid debts (`edited`, `saved`, `unpaired`, `unreceipted`, `commits`,
        // `receipt_gaps`) across new prompts so a second prompt cannot silently erase them.
        self.pending.clear();
        self.stop_blocks = 0;
        self.agent_stop_blocks.clear();
        if self.researched.is_empty() {
            self.research_saved = false;
        }
        self.head_before_turn.clear();
        self.turn_started_ms = chrono::Utc::now().timestamp_millis();
        if self.unreceipted.is_empty() {
            self.gates.clear();
        }
        self.last_prompt.clear();
        self.tool_calls_this_turn = 0;
        self.reset_spiral_state();
        self.completed_tools.clear();
        self.last_executed_tests = 0;
        self.last_shell_exit_code = 0;
        self.last_test_stdout.clear();
        self.pending_steer_halt = None;
        self.require_causal_walk_this_turn = false;
        self.causal_walk_satisfied_this_turn = false;
        self.causal_walk_empty_this_turn = false;
        if !self.researched.is_empty() {
            self.research_required_before_edit = false;
        }
        self.subagents_spawned_this_turn = 0;
        self.spawned_subagent_ids.clear();
        self.pending_subagent_reservations = 0;
        if self.quarantined_subagent_ids.is_empty() {
            self.quarantined_subagent_error = None;
        }
    }

    fn reset_spiral_state(&mut self) {
        self.last_fail_key.clear();
        self.consecutive_same_fail = 0;
        self.repeated_failure = super::spiral::RepeatedFailure::default();
        self.spiral_stage = 0;
        self.spiral_sig.clear();
    }

    /// Counts a failure for Anti-Spiral. Returns what to tell the agent once it is going in circles.
    fn count_repeated_failure(&mut self, fail_key: &str, inp: &Input) -> Option<String> {
        let output = format!("{}\n{}\n{}", inp.error, inp.stderr, inp.stdout);
        let count = self.repeated_failure.record(fail_key, &output);
        if !self.repeated_failure.is_locked() {
            return None;
        }
        self.spiral_stage = 1;
        self.spiral_sig = fail_key.to_string();
        Some(format!(
            "Vestige Anti-Spiral [Stage 1]: `{fail_key}` has now ended in the same failure {count} times. The edits in between did not change it. Call `causal_walk` or `recall` before running it again."
        ))
    }

    fn bump_failure_counters(&mut self, fail_key: &str) {
        if self.last_fail_key == fail_key {
            self.consecutive_same_fail = self.consecutive_same_fail.saturating_add(1);
        } else {
            self.last_fail_key.clear();
            self.last_fail_key.push_str(fail_key);
            self.consecutive_same_fail = 1;
        }
    }

    pub(super) fn has_persisted_state(&self) -> bool {
        !self.pending.is_empty()
            || !self.unpaired.is_empty()
            || !self.unreceipted.is_empty()
            || !self.receipt_gaps.is_empty()
            || !self.commits.is_empty()
            || !self.gates.is_empty()
            || !self.head_before_turn.is_empty()
            || !self.intentions.is_empty()
            || !self.edited.is_empty()
            || !self.saved.is_empty()
            || self.stop_blocks > 0
            || !self.agent_stop_blocks.is_empty()
            || self.spiral_stage > 0
            || !self.repeated_failure.is_empty()
            || self.consecutive_same_fail > 0
            || !self.last_fail_key.is_empty()
            || !self.fenced_files.is_empty()
            || !self.completed_tools.is_empty()
            || self.stop_failure.is_some()
            || !self.rejected_disk_debts.is_empty()
            || !self.subagent_stopped_with_debt.is_empty()
            || !self.quarantined_subagent_ids.is_empty()
            || self.quarantined_subagent_error.is_some()
            || self.subagents_spawned_this_turn > 0
            || !self.spawned_subagent_ids.is_empty()
            || self.turn_started_ms > 0
            || self.require_causal_walk_this_turn
            || self.causal_walk_empty_this_turn
            || self.research_required_before_edit
            || !self.researched.is_empty()
            || self.research_saved
            || !self.touched_repo_roots.is_empty()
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
    pub halt_loop: bool,
    pub stop_reason: Option<String>,
    pub exit_code: Option<i32>,
    pub overdue_item: Option<Value>,
    pub system_message: Option<String>,
    pub rewrite_notes: Vec<String>,
    pub ledger: Value,
}

impl HostDecision {
    fn deny_pre_tool(&mut self, reason: impl Into<String>) {
        self.permission_decision = Some("deny".into());
        self.permission_reason = Some(reason.into());
    }

    fn deny_pre_tool_with_halt(&mut self, reason: String, halt: bool) {
        self.permission_decision = Some("deny".into());
        self.permission_reason = Some(reason.clone());
        if halt {
            self.halt_loop = true;
            self.stop_reason = Some(reason);
        }
    }
}

pub(super) fn cap_context(text: &str) -> String {
    if text.chars().count() <= CONTEXT_CAP {
        return text.to_string();
    }
    let note = "… [Vestige ledger: context truncated to 10000 characters]";
    let room = CONTEXT_CAP.saturating_sub(note.chars().count());
    let mut out = trim_chars(text, room);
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
    if let Some(msg) = &d.system_message {
        v.insert("systemMessage".into(), json!(msg));
    }
    if event == "WorktreeRemove"
        && let Some(code) = d.exit_code
    {
        v.insert("exitCode".into(), json!(code));
    }
}

fn specific_output(event: &str, text: &str, d: &HostDecision) -> Option<Value> {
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

pub(super) fn register_single_use(g: &mut Global, row: &GateRow, stop_d16: &str) {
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
    let command_hash = g
        .p
        .commands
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

fn find_valid_permit_pos(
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
                || (!p.command_hash.is_empty() && !cmd_hash.is_empty() && p.command_hash == cmd_hash))
    })
}

/// External git and filesystem probes precomputed strictly BEFORE acquiring
/// `std::sync::Mutex<Global>` so no subprocess spawn or disk walk ever blocks the mutex.
#[derive(Debug, Default)]
pub(super) struct ExternalProbes {
    pub(super) git_head: Option<String>,
    pub(super) commit_facts: Option<crate::commit_receipt::CommitFacts>,
    pub(super) dirty_worktree_reason: Option<String>,
    pub(super) missing_commits: Vec<String>,
    pub(super) missing_files: Vec<String>,
}

pub(super) fn precompute_external_probes(inp: &Input) -> ExternalProbes {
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

pub(super) fn observe(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
) -> Vec<String> {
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
                let need_walk = prompt_requires_causal_walk(&inp.prompt);
                let s = g.session(&inp.session);
                let same_active_prompt = !s.turn_ended
                    && !s.ledger.last_prompt.is_empty()
                    && s.ledger.last_prompt == inp.prompt;
                if !same_active_prompt {
                    s.ledger.last_prompt.clone_from(&inp.prompt);
                    s.ledger.require_causal_walk_this_turn = need_walk;
                    s.ledger.causal_walk_satisfied_this_turn = false;
                    s.ledger.causal_walk_empty_this_turn = false;
                    if !s.ledger.researched.is_empty() {
                        s.ledger.research_required_before_edit = false;
                    }
                    s.ledger.subagents_spawned_this_turn = 0;
                    s.ledger.spawned_subagent_ids.clear();
                    s.ledger.pending_subagent_reservations = 0;
                } else if need_walk {
                    s.ledger.require_causal_walk_this_turn = true;
                }
            }
            lines.extend(handle_lines(g, inp, storage));
            lines.extend(resume_lines(g, inp));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "SessionStart" => {
            ensure_compiled_rules_bootstrapped(storage.as_ref());
            let cwd_opt = (!inp.cwd.is_empty()).then_some(inp.cwd.as_str());
            if let Some(rendered) = crate::rules_hook::render_authoritative_context(
                storage.as_ref(),
                cwd_opt,
                "Vestige rules (in force):",
                7_600,
            ) {
                lines.push(rendered.text);
                if !rendered.omitted_ids.is_empty() {
                    g.session(&inp.session).ledger.pending_context_omit_warning = Some(format!(
                        "Vestige rule budget capped (9,000 chars): omitted rules [{}].",
                        rendered.omitted_ids.join(", ")
                    ));
                }
            }
            lines.extend(resume_lines(g, inp));
            lines.extend(instruction_file_lines(g, inp, storage));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "PreToolUse" => {
            if pairing::is_shell(&inp.tool)
                && !inp.cwd.is_empty()
                && g.session(&inp.session).ledger.head_before_turn.is_empty()
                && let Some(head) = probes.git_head.as_ref()
            {
                g.session(&inp.session)
                    .ledger
                    .head_before_turn
                    .clone_from(head);
            }
            lines.extend(scope_lines(g, inp, storage));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "PostToolUse" => observe_post_tool_use(g, inp, storage, probes, &mut lines),
        "PostToolUseFailure" => observe_post_tool_failure(g, inp, storage, &mut lines),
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
            let (sub_lines, omit_warn) = subagent_lines(g, inp, storage.as_ref());
            if let Some(warn) = omit_warn {
                g.session(&inp.session).ledger.pending_context_omit_warning = Some(warn);
            }
            lines.extend(sub_lines);
            if !inp.agent.is_empty() {
                push_unique(
                    &mut g.session(&inp.session).ledger.spawned_subagent_ids,
                    &inp.agent,
                );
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
                    "SubagentPassport issued: `{}` (caveats={}, branch=`{}`). Export `{}`={}",
                    passport.passport_id,
                    passport.caveats.len(),
                    branch,
                    vestige_hook::passport::PASSPORT_ENV_VAR,
                    passport.encode_token()
                ));
            }
        }
        _ => {}
    }
    lines
}

fn observe_post_tool_use(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
    lines: &mut Vec<String>,
) {
    note_gate(g, inp, storage);
    note_success(g, inp, probes);
    note_store_receipts(g, inp, storage);
    if !inp.no_enforce && !inp.cwd.is_empty() && !is_vestige_tool_name(&inp.tool) {
        let s = g.session(&inp.session);
        let reverted = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, false);
        lines.extend(reverted);
    }
    {
        let s = g.session(&inp.session);
        s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
        if is_edit_tool(&inp.tool) {
            // The lease counts retries without an edit. Anti-Spiral keeps counting across edits.
            s.ledger.last_fail_key.clear();
            s.ledger.consecutive_same_fail = 0;
        }
        if hides_failed_tests(inp) {
            let fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
            s.ledger.bump_failure_counters(&fail_key);
            let repeated = s.ledger.count_repeated_failure(&fail_key, inp);
            if s.ledger.causal_walk_empty_this_turn
                && s.ledger.researched.is_empty()
                && (s.ledger.consecutive_same_fail >= 2 || repeated.is_some())
            {
                s.ledger.research_required_before_edit = true;
            }
            lines.extend(repeated);
        }
        let mcp_has_error = response_has_mcp_error(&inp.tool_response);
        if !mcp_has_error
            && !inp.tool.is_empty()
            && !s.ledger.completed_tools.iter().any(|t| t == &inp.tool)
        {
            s.ledger.completed_tools.push(inp.tool.clone());
            cap_vec_tail(&mut s.ledger.completed_tools, 128);
        }
        if is_causal_walk_fence(inp) && !mcp_has_error {
            let fence_cwd = v_str(&inp.tool_input, &["repoPath", "repo_path"])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&inp.cwd);
            let cwd_path = (!fence_cwd.is_empty()).then(|| Path::new(fence_cwd));
            record_fenced_files(storage.as_ref(), &mut s.ledger.fenced_files, inp, cwd_path);
        }
        if is_causal_walk_tool(inp) && !mcp_has_error {
            s.ledger.causal_walk_satisfied_this_turn = true;
            let empty = causal_walk_response_is_empty(&inp.tool_response);
            s.ledger.causal_walk_empty_this_turn = empty;
            if !empty {
                s.ledger.research_required_before_edit = false;
            }
        }
        if !mcp_has_error && is_subagent_spawn_tool(&inp.tool) {
            if inp.call.is_empty() {
                if s.ledger.pending_subagent_reservations > 0 {
                    s.ledger.pending_subagent_reservations =
                        s.ledger.pending_subagent_reservations.saturating_sub(1);
                } else {
                    s.ledger.subagents_spawned_this_turn =
                        s.ledger.subagents_spawned_this_turn.saturating_add(1);
                }
            } else if !s
                .ledger
                .spawned_subagent_ids
                .iter()
                .any(|id| id == &inp.call)
            {
                s.ledger.subagents_spawned_this_turn =
                    s.ledger.subagents_spawned_this_turn.saturating_add(1);
            }
        }
        for candidate in extract_all_candidate_paths(&inp.file, &inp.tool_input) {
            let norm = lexical_collapse_slashes(&candidate.replace('\\', "/"));
            if (norm.starts_with('/') || has_win_drive_prefix(&norm))
                && let Some(root) = find_git_root_for(&canonicalize_deepest_path(&norm))
            {
                push_unique(&mut s.ledger.touched_repo_roots, &root);
                cap_vec_tail(&mut s.ledger.touched_repo_roots, 8);
            }
        }
        if !mcp_has_error && is_external_research_tool(&inp.tool) && !is_async_subagent_launch(inp) {
            let summary = summarize_research_tool_call(&inp.tool, &inp.tool_input);
            push_unique(&mut s.ledger.researched, &summary);
            s.ledger.research_required_before_edit = false;
        }
        if is_recall_or_walk(inp) && !mcp_has_error {
            s.ledger.repeated_failure.investigated();
            s.ledger.spiral_stage = 0;
            s.ledger.spiral_sig.clear();
        }
    }
    if hides_failed_tests(inp) {
        note_failure(g, inp, storage);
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
    clear_resolved_quarantine_on_post_tool(g, inp);
    if !inp.agent.is_empty() && is_memory_write(inp) {
        stage_subagent_memory_writes(inp, storage);
    }
    emit_reflex_post_tool_telemetry(g, inp, storage.data_dir(), false);
}

fn clear_resolved_quarantine_on_post_tool(g: &mut Global, inp: &Input) {
    let leaf = tool_leaf(&inp.tool);
    if leaf == "curate" {
        let act = v_str(&inp.tool_input, &["action"]).unwrap_or("");
        if matches!(act, "suppress" | "edit" | "link" | "focus") {
            let target_opt = v_str(&inp.tool_input, &["id", "memoryId", "target_id"])
                .or_else(|| {
                    inp.tool_input
                        .pointer("/params/referent_handle")
                        .and_then(Value::as_str)
                })
                .map(str::to_string);
            let s = g.session(&inp.session);
            if let Some(tid) = target_opt {
                s.ledger.quarantined_subagent_ids.retain(|q| q != &tid);
            }
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
    } else if leaf == "remember" && receipt_present(&inp.tool_response) {
        let mut cleared = Vec::new();
        for key in ["supersedes", "closes"] {
            match inp.tool_input.get(key) {
                Some(Value::String(st)) if !st.trim().is_empty() => {
                    cleared.push(st.trim().to_string());
                }
                Some(Value::Array(arr)) => {
                    cleared.extend(
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    );
                }
                _ => {}
            }
        }
        if !cleared.is_empty() {
            let s = g.session(&inp.session);
            s.ledger
                .quarantined_subagent_ids
                .retain(|q| !cleared.iter().any(|c| c == q));
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
    }
}

fn stage_subagent_memory_writes(inp: &Input, storage: &Arc<Storage>) {
    let mut written_ids: Vec<String> = Vec::new();
    if let Some(nid) = v_str(&inp.tool_response, &["nodeId"]).filter(|id| is_memory_id(id)) {
        written_ids.push(nid.to_string());
    }
    if let Some(rows) = inp.tool_response.get("results").and_then(Value::as_array) {
        for row in rows {
            if let Some(nid) = v_str(row, &["nodeId"]).filter(|id| is_memory_id(id))
                && !written_ids.iter().any(|x| x == nid)
            {
                written_ids.push(nid.to_string());
            }
        }
    }
    let input_content = v_str(&inp.tool_input, &["content"]).unwrap_or("");
    let input_tags_unverified = inp
        .tool_input
        .get("tags")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|t| t.eq_ignore_ascii_case("unverified"))
        });
    let input_unverified =
        input_content.to_ascii_uppercase().contains("UNVERIFIED:") || input_tags_unverified;
    for nid in written_ids {
        let stored_unverified = storage.get_node(&nid).ok().flatten().is_some_and(|m| {
            m.content.to_ascii_uppercase().contains("UNVERIFIED:")
                || m.tags.iter().any(|t| t.eq_ignore_ascii_case("unverified"))
        });
        let staged_entry = if input_unverified || stored_unverified {
            format!("UNVERIFIED:{nid}")
        } else {
            nid
        };
        crate::cognitive_kernel::stage_subagent_write(storage.as_ref(), &inp.agent, &staged_entry);
    }
}

fn observe_post_tool_failure(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    lines: &mut Vec<String>,
) {
    let spiral_eligible = spiral_counts_failure(inp);
    if spiral_eligible {
        note_failure(g, inp, storage);
        let _ = crate::cognitive_kernel::note_post_edit_failure_for_anchors(storage.as_ref());
    }
    let fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let spiral_msg = {
        let s = g.session(&inp.session);
        s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
        s.ledger.last_shell_exit_code = i32::try_from(
            inp.exit_code
                .or_else(|| parse_exit(&inp.error))
                .unwrap_or(1),
        )
        .unwrap_or(1);
        if spiral_eligible {
            s.ledger.bump_failure_counters(&fail_key);
            let repeated = s.ledger.count_repeated_failure(&fail_key, inp);
            if s.ledger.causal_walk_empty_this_turn
                && s.ledger.researched.is_empty()
                && (s.ledger.consecutive_same_fail >= 2 || repeated.is_some())
            {
                s.ledger.research_required_before_edit = true;
            }
            repeated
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

pub(super) fn decide(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    _delivered: &str,
    probes: &ExternalProbes,
) -> HostDecision {
    let mut d = HostDecision::default();
    if inp.session.is_empty() {
        return d;
    }
    if inp.event == "UserPromptSubmit" {
        let s = g.session(&inp.session);
        if !s.ledger.pending.is_empty() {
            d.ledger =
                json!({"pending_save": {"turn": s.turn, "phrases": s.ledger.pending.clone()}});
        }
    }
    if inp.no_enforce {
        if inp.event == "PreToolUse" && (is_edit_tool(&inp.tool) || pairing::is_shell(&inp.tool)) {
            let pre_t0 = Instant::now();
            pre_tool_security_gates(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
        }
        return d;
    }
    match inp.event.as_str() {
        "Stop" | "SubagentStop" => stop_decision(g, inp, storage, probes, &mut d),
        "PreToolUse" => {
            let pre_t0 = Instant::now();
            pre_tool_decision(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
        }
        "PermissionRequest" => permit_decision(g, inp, &mut d),
        "PermissionDenied" => permission_denied_decision(g, inp, &mut d),
        "PreModelSwitch" => model_decision(g, inp, &mut d),
        "WorktreeRemove" => worktree_decision(probes, &mut d),
        "PostToolBatch" => batch_decision(g, inp, storage, &mut d),
        _ => {}
    }
    if matches!(inp.event.as_str(), "SessionStart" | "SubagentStart")
        && let Some(warn) = g
            .session(&inp.session)
            .ledger
            .pending_context_omit_warning
            .take()
    {
        match &mut d.system_message {
            Some(existing) if !existing.is_empty() => {
                existing.push(' ');
                existing.push_str(&warn);
            }
            _ => d.system_message = Some(warn),
        }
    }
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let blocks = g.session(&inp.session).ledger.stop_blocks;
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
    let slen =
        vestige_telemetry::copy_truncated_utf8(preview_src.as_bytes(), &mut post.stdout_diff_slice);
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
        let id = v_str(row, &["id"]).unwrap_or("").trim();
        if id.is_empty() || id.len() > 80 || s.ledger.intentions.iter().any(|i| i.id == id) {
            continue;
        }
        let tags = row
            .get("tags")
            .and_then(Value::as_array)
            .map_or_default(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .filter(|t| t.len() <= 64)
                    .take(8)
                    .map(str::to_string)
                    .collect()
            });
        s.ledger.intentions.push(Intention {
            id: id.to_string(),
            tags,
        });
    }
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
        s.ledger.handles_told.push(handle.clone());
        if !held.contains(id) {
            lines.push(format!("Vestige ledger: {handle} is on the log as {id}."));
            if lines.len() == 4 {
                break;
            }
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
        let resolution = storage.resolve_handle(&format!("scope:{scope}"));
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
    if g.session(&inp.session).ledger.instruction_checked
        && !matches!(inp.source.as_str(), "compact" | "clear")
    {
        return Vec::new();
    }
    g.session(&inp.session).ledger.instruction_checked = true;
    let retired = g.p.retired.clone();
    let sup = match SupersessionIndex::load(storage) {
        Ok(idx) => idx,
        Err(err) => {
            return vec![format!(
                "Vestige ledger [OP-STORAGE-ERR]: failed to load supersession index ({err}); instruction handle check failed closed."
            )];
        }
    };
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
            match classify_handle_with_index(storage, &retired, &handle, &sup) {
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
    let Some(snap) = s.ledger.stop_failure.clone().filter(|sf| !sf.told) else {
        return Vec::new();
    };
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

fn subagent_lines(g: &mut Global, inp: &Input, storage: &Storage) -> (Vec<String>, Option<String>) {
    let mut out = Vec::new();
    let mut omit_warn = None;
    let cwd_opt = (!inp.cwd.is_empty()).then_some(inp.cwd.as_str());
    if let Some(rendered) = crate::rules_hook::render_authoritative_context(
        storage,
        cwd_opt,
        "Vestige rules (in force):",
        7_600,
    ) {
        out.push(rendered.text);
        if !rendered.omitted_ids.is_empty() {
            omit_warn = Some(format!(
                "Vestige rule budget capped (9,000 chars): omitted rules [{}].",
                rendered.omitted_ids.join(", ")
            ));
        }
    }
    let rules: Vec<String> =
        g.p.rules
            .iter()
            .rev()
            .take(6)
            .map(|(_, id)| id.clone())
            .collect();
    let mut debts = Vec::new();
    let mut intents = Vec::new();
    if let Some(s) = g.sessions.get(&inp.session) {
        debts.extend(s.ledger.pending.iter().cloned());
        intents.extend(s.ledger.intentions.iter().map(|i| i.id.clone()));
    }
    if !(rules.is_empty() && debts.is_empty() && intents.is_empty()) {
        out.push(trim_chars(
            &format!(
                "Vestige ledger: parent rulebook {}; open debts {}; intentions {}.",
                list_or_none(&rules),
                list_or_none(&debts),
                list_or_none(&intents)
            ),
            1_200,
        ));
    }
    (out, omit_warn)
}

fn response_has_mcp_error(resp: &Value) -> bool {
    resp.get("error").is_some() || resp.get("isError").and_then(Value::as_bool) == Some(true)
}

fn count_executed_tests_from_output(stdout: &str, stderr: &str) -> usize {
    let combined = format!(
        "{stdout}
{stderr}"
    );
    let mut total = 0usize;
    for line in combined.lines().map(str::trim) {
        let words: Vec<&str> = line.split_whitespace().collect();
        for w in words.windows(2) {
            if let [count_tok, label_tok] = w
                && label_tok.starts_with("passed")
                && let Ok(n) = count_tok.parse::<usize>()
            {
                total = total.saturating_add(n);
            }
        }
        if total == 0
            && let Some(rest) = line.strip_prefix("running ")
            && let Some(num_str) = rest.split_whitespace().next()
            && rest.contains(" test")
            && let Ok(n) = num_str.parse::<usize>()
        {
            total = total.saturating_add(n);
        }
    }
    total
}

fn is_build_or_test_verification_cmd(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty()
        || trimmed.contains([';', '|', '&', '\n', '\r', '`'])
        || trimmed.contains("$(")
    {
        return false;
    }
    let toks: Vec<String> = trimmed
        .split_whitespace()
        .skip_while(|t| {
            t.contains('=') && !t.starts_with('-') && !t.contains('/') && !t.contains('\\')
        })
        .map(|t| {
            let clean = t.trim_matches(['"', '\'']);
            let leaf = clean.rsplit(['/', '\\']).next().unwrap_or(clean);
            leaf.strip_suffix(".exe")
                .unwrap_or(leaf)
                .to_ascii_lowercase()
        })
        .collect();
    let Some(head) = toks.first().map(String::as_str) else {
        return false;
    };
    let sub = toks.get(1).map_or("", String::as_str);
    let sub2 = toks.get(2).map_or("", String::as_str);
    match head {
        "cargo" => {
            let eff = if sub.starts_with('+') { sub2 } else { sub };
            matches!(eff, "test" | "nextest" | "check" | "clippy" | "build")
        }
        "pytest" | "vitest" | "jest" | "mocha" | "tsc" => true,
        "go" => matches!(sub, "test" | "build" | "vet"),
        "python" | "python3" | "py" => sub == "-m" && matches!(sub2, "pytest" | "unittest"),
        "npm" | "pnpm" | "yarn" | "bun" => {
            matches!(sub, "test" | "build")
                || (sub == "run" && matches!(sub2, "test" | "build" | "check" | "lint"))
        }
        _ => false,
    }
}

fn explicit_exit_zero_or_unknown(resp: &Value) -> Option<bool> {
    let raw = resp
        .get("exit_code")
        .or_else(|| resp.get("exitCode"))
        .and_then(Value::as_i64);
    raw.map(|c| c == 0)
}

fn note_success(g: &mut Global, inp: &Input, probes: &ExternalProbes) {
    let agent = inp.agent.clone();
    let s = g.session(&inp.session);
    let stopped_debt_agents = s.ledger.subagent_stopped_with_debt.clone();
    let matches_target_agent = |u_agent: &str| {
        u_agent == agent || (agent.is_empty() && stopped_debt_agents.iter().any(|sa| sa == u_agent))
    };
    let mcp_has_error = response_has_mcp_error(&inp.tool_response);
    let resp_exit = explicit_exit_zero_or_unknown(&inp.tool_response);
    let no_error_exit = inp.exit_code.is_none_or(|c| c == 0) && resp_exit != Some(false);
    let resp_bg = inp
        .tool_response
        .get("backgroundTaskId")
        .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
        || inp.tool_response.get("background") == Some(&Value::Bool(true))
        || inp.tool_response.get("run_in_background") == Some(&Value::Bool(true));
    let is_bg = inp.background || resp_bg;
    let host_low = inp.host.trim().to_ascii_lowercase();
    // These hosts report a failed command through `error` or a failure event, never an exit code.
    let is_claude_code = matches!(
        host_low.as_str(),
        "claude" | "claude-code" | "claude_code" | "antigravity" | "gemini" | "gemini-cli"
    );
    let claude_bash_implicit_ok = is_claude_code
        && inp.event == "PostToolUse"
        && inp.error.trim().is_empty()
        && inp.error_raw.trim().is_empty()
        && !inp.interrupt
        && !is_bg
        && !mcp_has_error
        && no_error_exit
        && inp.exit_code.is_none()
        && resp_exit.is_none();
    let shell_exit_zero = !hides_failed_tests(inp)
        && !mcp_has_error
        && !is_bg
        && !inp.interrupt
        && no_error_exit
        && (inp.exit_code == Some(0) || resp_exit == Some(true) || claude_bash_implicit_ok);
    let is_passing_shell_verify = pairing::is_shell(&inp.tool) && shell_exit_zero;
    let cur_repo_root = if inp.cwd.trim().is_empty() {
        String::new()
    } else {
        find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
    };
    if is_prove(inp)
        && !mcp_has_error
        && inp.error.trim().is_empty()
        && inp.error_raw.trim().is_empty()
        && !inp.interrupt
        && !is_bg
        && no_error_exit
    {
        s.ledger
            .unpaired
            .retain(|u| !matches_target_agent(&u.agent));
        s.open_failures.retain(|o| !matches_target_agent(&o.agent));
        s.ledger.reset_spiral_state();
    } else if is_passing_shell_verify {
        s.ledger.unpaired.retain(|u| {
            !(matches_target_agent(&u.agent)
                && command_clears_unpaired_with_repo(
                    &u.command,
                    &inp.command,
                    &u.repo_root,
                    &cur_repo_root,
                ))
        });
        let still_open_sigs: HashSet<String> = s
            .ledger
            .unpaired
            .iter()
            .filter(|u| matches_target_agent(&u.agent))
            .map(|u| u.sig.clone())
            .collect();
        s.open_failures
            .retain(|o| !matches_target_agent(&o.agent) || still_open_sigs.contains(&o.sig));
        if is_test_execution_command(&inp.command) && still_open_sigs.is_empty() {
            s.ledger.reset_spiral_state();
        }
    }
    if pairing::is_shell(&inp.tool) && !mcp_has_error && !is_bg && !inp.interrupt && no_error_exit {
        if shell_exit_zero {
            s.ledger.last_shell_exit_code = 0;
            if is_test_execution_command(&inp.command) {
                let parsed_count = count_executed_tests_from_output(&inp.stdout, &inp.stderr);
                s.ledger.last_executed_tests = parsed_count;
                s.ledger.last_test_stdout = trim_chars(
                    &format!(
                        "{}
{}",
                        inp.stdout, inp.stderr
                    ),
                    256,
                );
                push_unique(&mut s.ledger.gates, inp.command.trim());
            }
        }
        let (shell_write_targets, _) = super::shell_ast::extract_write_targets(&inp.command);
        for raw_t in shell_write_targets {
            let eff_cwd = target_repo_cwd(&raw_t, &inp.cwd);
            if is_ignored_or_ephemeral_shell_target(&raw_t, &eff_cwd) {
                continue;
            }
            let norm = normalize_repo_path(&raw_t, &eff_cwd);
            if !norm.is_empty() && is_savable_repo_path(&raw_t, &eff_cwd) {
                if s.ledger.turn_started_ms == 0 {
                    s.ledger.turn_started_ms = Utc::now().timestamp_millis();
                }
                push_unique(&mut s.ledger.edited, &norm);
                s.ledger.saved.retain(|sv| !path_matches_covered(&norm, sv));
            }
        }
    }
    let cur_fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let matches_locked_key = !mcp_has_error
        && no_error_exit
        && !is_bg
        && !inp.interrupt
        && (!pairing::is_shell(&inp.tool) || shell_exit_zero)
        && !hides_failed_tests(inp)
        && s.ledger.repeated_failure.has_command(&cur_fail_key);
    if matches_locked_key {
        s.ledger.reset_spiral_state();
    }
    if is_edit_tool(&inp.tool) && !mcp_has_error && no_error_exit {
        let declared = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        for d in &declared {
            let eff_cwd = target_repo_cwd(d, &inp.cwd);
            if !is_savable_repo_path(d, &eff_cwd) {
                continue;
            }
            let norm = normalize_repo_path(d, &eff_cwd);
            if s.ledger.turn_started_ms == 0 {
                s.ledger.turn_started_ms = Utc::now().timestamp_millis();
            }
            push_unique(&mut s.ledger.edited, &norm);
            s.ledger.saved.retain(|sv| !path_matches_covered(&norm, sv));
        }
        let mut observed: Vec<String> = Vec::new();
        for key in [
            "modifiedFiles",
            "modified_files",
            "files",
            "paths",
            "editedFiles",
        ] {
            if let Some(arr) = inp.tool_response.get(key).and_then(Value::as_array) {
                observed.extend(arr.iter().filter_map(Value::as_str).map(str::to_string));
            }
        }
        for single_key in ["filePath", "file_path", "path"] {
            if let Some(p) =
                v_str(&inp.tool_response, &[single_key]).filter(|p| !p.trim().is_empty())
            {
                observed.push(p.to_string());
            }
        }
        for collateral in isolate_unexpected_efference_diff(&declared, &observed, &inp.cwd) {
            if !is_savable_repo_path(&collateral, &inp.cwd) {
                continue;
            }
            push_unique(&mut s.ledger.edited, &collateral);
            s.ledger
                .saved
                .retain(|sv| !path_matches_covered(&collateral, sv));
        }
    }
    if pairing::is_shell(&inp.tool)
        && !mcp_has_error
        && (is_git_commit(&inp.command) || is_git_history_write(&inp.command))
        && let Some(sha_ref) = probes.git_head.as_ref()
    {
        let mut sha = sha_ref.clone();
        if let Some(facts) = probes.commit_facts.as_ref() {
            sha.clone_from(&facts.sha);
            s.ledger.commits.retain(|c| c.sha != facts.sha);
            s.ledger.commits.push(facts.clone());
        }
        if is_git_commit(&inp.command)
            && shell_exit_zero
            && !s.ledger.head_before_turn.trim().is_empty()
            && !sha.trim().is_empty()
            && !sha.eq_ignore_ascii_case(&s.ledger.head_before_turn)
        {
            push_unique(&mut s.ledger.unreceipted, &sha);
        }
        if shell_exit_zero {
            s.ledger.head_before_turn = sha;
        }
    }
    if is_memory_write(inp) {
        let blob = format!("{}{}", inp.tool_response, inp.tool_input);
        s.ledger.pending.clear();
        settle_receipts(&mut s.ledger, &blob);
        if !s.ledger.researched.is_empty() && memory_write_covers_research(&inp.tool_input) {
            s.ledger.researched.clear();
            s.ledger.research_saved = true;
        }
        let edited = s.ledger.edited.clone();
        let covered = extract_remember_covered_files(&inp.tool_input, &inp.cwd);
        for c in &covered {
            let exact_hits: Vec<String> = edited.iter().filter(|p| p.as_str() == c.as_str()).cloned().collect();
            if !exact_hits.is_empty() {
                for path in exact_hits {
                    push_unique(&mut s.ledger.saved, &path);
                }
                continue;
            }
            let suffix_hits: Vec<String> = edited
                .iter()
                .filter(|p| path_matches_covered(p, c))
                .cloned()
                .collect();
            if suffix_hits.len() == 1
                && let Some(only) = suffix_hits.first()
            {
                push_unique(&mut s.ledger.saved, only);
            }
        }
    }
}

fn settle_receipts(ledger: &mut TurnLedger, blob: &str) {
    let lower = blob.to_ascii_lowercase();
    for sha in ledger.unreceipted.clone() {
        if !lower.contains(&sha.to_ascii_lowercase()) {
            continue;
        }
        let missing = ledger
            .commits
            .iter()
            .find(|c| c.sha.eq_ignore_ascii_case(&sha))
            .map_or_else(
                || vec!["missing commit facts for verification".to_string()],
                |c| c.missing_in(blob, &ledger.gates),
            );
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

fn note_gate(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    let command = inp.command.trim();
    if command.is_empty() || inp.cwd.is_empty() || !pairing::is_shell(&inp.tool) {
        return;
    }
    let Some(root) = witness::repo_root(Path::new(&inp.cwd)) else {
        return;
    };
    if witness::config_for(storage.data_dir(), Some(&root)).is_allowed(command) {
        push_unique(&mut g.session(&inp.session).ledger.gates, command);
    }
}

fn note_store_receipts(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    if matches!(tool_leaf(&inp.tool), "remember" | "curate") {
        settle_from_store(g, &inp.session, &inp.cwd, storage);
    }
}

fn settle_from_store(g: &mut Global, session: &str, cwd: &str, storage: &Arc<Storage>) {
    let Ok(retired) = storage.superseded_node_ids() else {
        tracing::error!("settle_from_store: failed to load superseded_node_ids; failing closed");
        return;
    };
    let repo = RepoScope::new(cwd);
    let node_settles = |node: &vestige_core::KnowledgeNode| -> bool {
        !retired.contains(&node.id)
            && node.suppression_count == 0
            && node.is_currently_valid()
            && repo.matches(&node.tags)
            && !node.tags.iter().any(|t| {
                t == crate::commit_receipt::AUTO_TAG
                    || t == crate::commit_receipt::RECEIPT_TAG
                    || t == "operator-stop"
            })
    };
    for sha in g.session(session).ledger.unreceipted.clone() {
        let mut texts = Vec::new();
        for id in storage
            .resolve_handle(&format!("commit:{sha}"))
            .ids
            .iter()
            .rev()
            .take(16)
        {
            if let Some(node) = storage.get_node(id).ok().flatten()
                && node_settles(&node)
            {
                texts.push(node.content);
            }
        }
        if !texts.is_empty() {
            let s = g.session(session);
            for text in texts {
                settle_receipts(&mut s.ledger, &format!("{sha} {text}"));
            }
        }
    }
    let (unsaved_paths, turn_started_ms) = {
        let s = g.session(session);
        let paths: Vec<String> = s
            .ledger
            .edited
            .iter()
            .filter(|p| !s.ledger.saved.iter().any(|sv| path_matches_covered(p, sv)))
            .cloned()
            .collect();
        (paths, s.ledger.turn_started_ms)
    };
    if turn_started_ms > 0 && !unsaved_paths.is_empty() {
        let mut newly_saved = Vec::new();
        for path in unsaved_paths {
            let handle = format!("file:{path}");
            let matched = storage
                .resolve_handle(&handle)
                .ids
                .iter()
                .rev()
                .take(16)
                .any(|id| {
                    let Ok(Some(node)) = storage.get_node(id) else {
                        return false;
                    };
                    node.created_at.timestamp_millis() >= turn_started_ms && node_settles(&node)
                });
            if matched {
                newly_saved.push(path);
            }
        }
        if !newly_saved.is_empty() {
            let s = g.session(session);
            for path in newly_saved {
                push_unique(&mut s.ledger.saved, &path);
            }
        }
    }
    let needs_research_settle = {
        let s = g.session(session);
        s.ledger.turn_started_ms > 0 && !s.ledger.researched.is_empty() && !s.ledger.research_saved
    };
    if needs_research_settle {
        let turn_ms = g.session(session).ledger.turn_started_ms;
        let saved_research = ["research", "finding", "web-research"]
            .iter()
            .any(|handle| {
                storage
                    .resolve_handle(handle)
                    .ids
                    .iter()
                    .rev()
                    .take(16)
                    .any(|id| {
                        let Ok(Some(node)) = storage.get_node(id) else {
                            return false;
                        };
                        let has_research_tag = node
                            .tags
                            .iter()
                            .any(|t| matches!(t.as_str(), "research" | "finding" | "web-research"));
                        node.created_at.timestamp_millis() >= turn_ms
                            && node_settles(&node)
                            && has_research_tag
                    })
            });
        if saved_research {
            let s = g.session(session);
            s.ledger.researched.clear();
            s.ledger.research_saved = true;
        }
    }
}

fn target_repo_cwd(raw_path: &str, fallback_cwd: &str) -> String {
    let clean = raw_path.replace('\\', "/");
    if (clean.starts_with('/') || has_win_drive_prefix(&clean))
        && let Some(root) = find_git_root_for(&canonicalize_deepest_path(&clean))
    {
        return root;
    }
    fallback_cwd.to_string()
}

fn parse_command_program_and_args(cmd: &str) -> Vec<String> {
    cmd.split_whitespace()
        .skip_while(|t| {
            t.contains('=') && !t.starts_with('-') && !t.contains('/') && !t.contains('\\')
        })
        .map(|t| t.trim_matches(['"', '\'']).to_string())
        .collect()
}

fn is_unfiltered_same_test_runner(failed_cmd: &str, passing_cmd: &str) -> bool {
    let f_toks = parse_command_program_and_args(failed_cmd);
    let p_toks = parse_command_program_and_args(passing_cmd);
    let (Some(f_head), Some(p_head)) = (f_toks.first(), p_toks.first()) else {
        return false;
    };
    let prog = |raw: &str| -> String {
        let leaf = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
        leaf.strip_suffix(".exe")
            .unwrap_or(leaf)
            .to_ascii_lowercase()
    };
    let head = prog(p_head);
    if prog(f_head) != head {
        return false;
    }
    let p_rest: Vec<String> = p_toks
        .iter()
        .skip(1)
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let is_narrowing_flag = |tok: &str| {
        let key = tok.split('=').next().unwrap_or(tok);
        matches!(
            key,
            "-k" | "--keyword"
                | "-m"
                | "-t"
                | "--testnamepattern"
                | "-g"
                | "--grep"
                | "-run"
                | "--run"
                | "--filter"
                | "-e"
                | "--exact"
                | "--skip"
                | "--lib"
                | "--bin"
                | "--bins"
                | "--test"
                | "--example"
                | "--examples"
                | "--doc"
                | "--bench"
                | "--benches"
                | "-p"
                | "--package"
                | "--ignored"
                | "--include-ignored"
        )
    };
    match head.as_str() {
        "cargo" => {
            let f_sub = f_toks
                .iter()
                .skip(1)
                .find(|t| !t.starts_with('+'))
                .map(|s| s.to_ascii_lowercase());
            let Some(ps) = p_rest.iter().find(|t| !t.starts_with('+')).cloned() else {
                return false;
            };
            if !matches!(ps.as_str(), "test" | "nextest") || f_sub.as_deref() != Some(ps.as_str()) {
                return false;
            }
            let after_sub: Vec<&str> = p_rest
                .iter()
                .skip_while(|t| *t != &ps)
                .skip(1)
                .map(String::as_str)
                .collect();
            let after_nextest_run = if ps == "nextest" && after_sub.first() == Some(&"run") {
                after_sub.get(1..).unwrap_or(&[])
            } else {
                &after_sub[..]
            };
            let before_dd = after_nextest_run.split(|t| *t == "--").next().unwrap_or(&[]);
            before_dd
                .iter()
                .all(|t| t.starts_with('-') && !is_narrowing_flag(t))
                && after_nextest_run
                    .iter()
                    .skip_while(|t| **t != "--")
                    .skip(1)
                    .all(|t| matches!(*t, "--nocapture" | "--quiet" | "-q"))
        }
        "pytest" | "vitest" | "jest" | "mocha" => p_rest
            .iter()
            .all(|t| t.starts_with('-') && !is_narrowing_flag(t)),
        "go" => {
            p_rest.first().map(String::as_str) == Some("test")
                && p_rest
                    .iter()
                    .skip(1)
                    .all(|t| t == "./..." || (t.starts_with('-') && !is_narrowing_flag(t)))
        }
        _ => false,
    }
}

pub(super) fn command_clears_unpaired(failed_cmd: &str, passing_cmd: &str) -> bool {
    command_clears_unpaired_with_repo(failed_cmd, passing_cmd, "", "")
}

fn command_clears_unpaired_with_repo(
    failed_cmd: &str,
    passing_cmd: &str,
    failed_repo: &str,
    passing_repo: &str,
) -> bool {
    if !failed_repo.is_empty() && !passing_repo.is_empty() && failed_repo != passing_repo {
        return false;
    }
    if !is_test_execution_command(passing_cmd) && !is_build_or_test_verification_cmd(passing_cmd) {
        return false;
    }
    if is_test_execution_command(failed_cmd) && !is_test_execution_command(passing_cmd) {
        return false;
    }
    let fn_cmd = normalize_command(&pairing::redact(failed_cmd));
    let pn_cmd = normalize_command(&pairing::redact(passing_cmd));
    if fn_cmd == pn_cmd {
        return true;
    }
    if is_test_execution_command(failed_cmd) && is_test_execution_command(passing_cmd) {
        return is_unfiltered_same_test_runner(failed_cmd, passing_cmd);
    }
    false
}

fn is_ignored_or_ephemeral_shell_target(raw: &str, cwd: &str) -> bool {
    let norm_raw = raw.trim().replace('\\', "/");
    if norm_raw.is_empty()
        || matches!(
            norm_raw.to_ascii_lowercase().as_str(),
            "/dev/null" | "/dev/stdout" | "/dev/stderr" | "nul" | "-"
        )
    {
        return true;
    }
    let low_raw = norm_raw.to_ascii_lowercase();
    if low_raw.starts_with("/tmp/")
        || low_raw.starts_with("/var/tmp/")
        || low_raw.contains("/appdata/local/temp/")
        || low_raw.starts_with("c:/windows/temp/")
    {
        return true;
    }
    let rel = normalize_repo_path(raw, cwd);
    let low_rel = rel.to_ascii_lowercase();
    if low_rel.starts_with(".git/")
        || low_rel == ".git"
        || low_rel.starts_with(".vestige/")
        || low_rel.starts_with("target/")
        || low_rel.starts_with("dist/")
        || low_rel.starts_with("build/")
        || low_rel.starts_with("node_modules/")
        || low_rel.starts_with("__pycache__/")
        || low_rel.starts_with(".next/")
    {
        return true;
    }
    if !cwd.trim().is_empty()
        && let Some(root) = find_git_root_for(cwd)
    {
        let rel_for_git = strip_dir_prefix_rel(&lexical_collapse_slashes(raw), &root)
            .unwrap_or_else(|| rel.clone());
        if let Ok(status) = std::process::Command::new("git")
            .args(["-C", &root, "check-ignore", "-q", "--", &rel_for_git])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            && status.success()
        {
            return true;
        }
    }
    false
}

fn collect_rsb_cause_ids(
    storage: &Arc<Storage>,
    inp_file: &str,
    command: &str,
    error_blob: &str,
    cwd: &str,
    edited: &[String],
    scan_limit: usize,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: on error old lessons stay in force, which is stricter
    let mut push_live = |id: &str| {
        if !retired.contains(id)
            && !out.iter().any(|x| x == id)
            && let Ok(Some(node)) = storage.get_node(id)
            && node.suppression_count == 0
            && node.is_currently_valid()
            && !node.tags.iter().any(|t| {
                t == crate::commit_receipt::AUTO_TAG
                    || t == crate::commit_receipt::RECEIPT_TAG
                    || t == "operator-stop"
            })
        {
            out.push(id.to_string());
        }
    };
    for mid in memory_handles(error_blob) {
        push_live(&mid);
    }
    let mut anchors: Vec<String> = Vec::new();
    let mut push_anchor = |raw: &str| {
        let norm = raw.trim().replace('\\', "/");
        if !norm.is_empty() && !anchors.contains(&norm) && anchors.len() < 12 {
            anchors.push(norm);
        }
    };
    if !inp_file.is_empty() {
        push_anchor(inp_file);
    }
    for p in extract_failure_paths(error_blob)
        .into_iter()
        .chain(extract_failure_paths(command))
    {
        push_anchor(&p);
    }
    for p in edited.iter().rev().take(4) {
        push_anchor(p);
    }
    let cwd_norm = cwd
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    let mut start_points: Vec<Value> = Vec::new();
    let mut seen_sp: HashSet<String> = HashSet::new();
    let mut push_sp = |sp: &mut Vec<Value>, handle: &str, limit: usize| {
        for id in storage.resolve_handle(handle).ids.into_iter().rev().take(limit) {
            if seen_sp.insert(id.clone()) && sp.len() < 16 {
                sp.push(json!({"kind": "logged_write", "node_id": id}));
            }
            push_live(&id);
        }
    };
    for mid in memory_handles(error_blob) {
        push_sp(&mut start_points, &mid, 2);
    }
    for path in &anchors {
        push_sp(&mut start_points, &format!("file:{path}"), 6);
        let rel = normalize_repo_path(path, cwd);
        if !rel.is_empty() && rel != *path {
            push_sp(&mut start_points, &format!("file:{rel}"), 6);
        }
        if !cwd_norm.is_empty()
            && let Some(stripped) = path
                .strip_prefix(&cwd_norm)
                .map(|s| s.trim_start_matches('/'))
                .filter(|s| !s.is_empty())
        {
            push_sp(&mut start_points, &format!("file:{stripped}"), 6);
        }
        if start_points.len() < 16 {
            start_points.push(json!({"kind": "failing_test", "name": path}));
        }
    }
    if !start_points.is_empty()
        && let Ok(walk) = crate::tools::causal_walk::recorded_backward_walk(
            storage,
            Some(json!({"start_points": start_points, "scan_limit": scan_limit})),
        )
        && let Some(causes) = walk.get("causes").and_then(Value::as_array)
    {
        for cause in causes {
            if let Some(id) = v_str(cause, &["id"]) {
                push_live(id);
            }
        }
    }
    out
}

fn format_rsb_cause_detail(storage: &Storage, id: &str) -> Option<String> {
    let node = storage.get_node(id).ok().flatten()?; // SILENT-OK: an unreadable memory is left out of the message text
    if node.suppression_count > 0 || !node.is_currently_valid() {
        return None;
    }
    let files: Vec<&str> = node
        .tags
        .iter()
        .filter_map(|t| t.strip_prefix("file:"))
        .collect();
    let files_str = if files.is_empty() {
        String::new()
    } else {
        format!(" files=[{}]", files.join(", "))
    };
    if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content) {
        let alts: Vec<String> = dw
            .rejected_alternatives
            .iter()
            .take(4)
            .map(|a| format!("{} ({})", a.alternative, a.why_rejected))
            .collect();
        Some(format!(
            "  RSB cause `{id}` [{}{}]: Invariant: {} | Root cause: {} | Rejected: {}",
            node.node_type,
            files_str,
            dw.invariant,
            dw.root_cause,
            if alts.is_empty() {
                "none".to_string()
            } else {
                alts.join("; ")
            }
        ))
    } else {
        let clean: String = node
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        Some(format!(
            "  RSB cause `{id}` [{}{}]: {}",
            node.node_type,
            files_str,
            trim_chars(&clean, 360)
        ))
    }
}

fn note_failure(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    let agent = inp.agent.clone();
    let error_blob = if inp.stderr.trim().is_empty() {
        inp.error.clone()
    } else if inp.error.trim().is_empty() {
        inp.stderr.clone()
    } else {
        format!("{}\n{}", inp.error, inp.stderr)
    };
    let exit = inp
        .exit_code
        .or_else(|| parse_exit(&error_blob))
        .unwrap_or(1);
    let command = if inp.command.is_empty() {
        String::new()
    } else {
        pairing::redact(&inp.command)
    };
    let last_error = trim_chars(error_blob.trim(), 320);
    let edited_snap = g.session(&inp.session).ledger.edited.clone();
    let cause_ids = collect_rsb_cause_ids(
        storage,
        &inp.file,
        &inp.command,
        &error_blob,
        &inp.cwd,
        &edited_snap,
        25,
    );
    let repo_root = if inp.cwd.trim().is_empty() {
        String::new()
    } else {
        find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
    };
    let current_words = pairing::words_of(&inp.tool, &inp.command);
    let turn = g.session(&inp.session).turn;
    let s = g.session(&inp.session);
    for existing in &mut s.ledger.unpaired {
        if existing.agent == agent
            && ((!command.is_empty() && existing.command == command)
                || (!current_words.is_empty() && existing.command == current_words))
        {
            existing.exit_code = exit;
            if existing.repo_root.is_empty() && !repo_root.is_empty() {
                existing.repo_root.clone_from(&repo_root);
            }
            if !last_error.is_empty() {
                existing.last_error.clone_from(&last_error);
            }
            for cid in &cause_ids {
                if !existing.cause_ids.contains(cid) {
                    existing.cause_ids.push(cid.clone());
                }
            }
        }
    }
    let fresh: Vec<Unpaired> = s
        .open_failures
        .iter()
        .filter(|o| o.agent == agent && (current_words.is_empty() || o.words == current_words))
        .filter(|o| {
            !s.ledger
                .unpaired
                .iter()
                .any(|u| u.sig == o.sig && u.agent == agent)
        })
        .map(|o| Unpaired {
            sig: o.sig.clone(),
            agent: agent.clone(),
            command: if !command.is_empty() && !current_words.is_empty() && o.words == current_words
            {
                command.clone()
            } else {
                o.words.clone()
            },
            exit_code: exit,
            turn,
            repo_root: repo_root.clone(),
            cause_ids: cause_ids.clone(),
            shown_cause_ids: Vec::new(),
            last_error: last_error.clone(),
        })
        .collect();
    if fresh.is_empty() && !command.is_empty() && pairing::is_shell(&inp.tool) {
        let sig = super::sha256_prefix(&format!("{}\n{}", inp.tool, command), 16);
        if !s
            .ledger
            .unpaired
            .iter()
            .any(|u| u.agent == agent && (u.sig == sig || u.command == command))
        {
            s.ledger.unpaired.push(Unpaired {
                sig,
                agent,
                command,
                exit_code: exit,
                turn,
                repo_root,
                cause_ids,
                shown_cause_ids: Vec::new(),
                last_error,
            });
        }
    } else {
        s.ledger.unpaired.extend(fresh);
    }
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
        let norm = trimmed.replace('\\', "/");
        let base = if let Some((path_part, rest)) = norm.split_once(':') {
            if path_part.len() == 1 && path_part.bytes().all(|b| b.is_ascii_alphabetic()) {
                if let Some((win_path, win_rest)) = rest.split_once(':')
                    && win_rest.chars().next().is_some_and(|c| c.is_ascii_digit())
                {
                    format!("{path_part}:{win_path}")
                } else {
                    norm
                }
            } else if rest.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                path_part.to_string()
            } else {
                norm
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
    for path in extract_failure_paths(&inp.error)
        .into_iter()
        .chain(extract_failure_paths(&inp.command))
    {
        push_anchor(&path);
    }
    for path in g
        .session(&inp.session)
        .ledger
        .edited
        .clone()
        .iter()
        .rev()
        .take(4)
    {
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
    let mut push_resolved = |out: &mut Vec<Value>, handle: &str, limit: usize| {
        for id in storage.resolve_handle(handle).ids.into_iter().rev().take(limit) {
            if seen_ids.insert(id.clone()) && out.len() < 12 {
                out.push(json!({"kind": "logged_write", "node_id": id}));
            }
        }
    };
    for mid in memory_handles(&inp.error) {
        push_resolved(&mut start_points, &mid, 2);
    }
    for path in &anchors {
        push_resolved(&mut start_points, &format!("file:{path}"), 4);
        if !cwd_norm.is_empty()
            && let Some(rel) = path
                .strip_prefix(&cwd_norm)
                .map(|s| s.trim_start_matches('/'))
                .filter(|s| !s.is_empty() && *s != path.as_str())
        {
            push_resolved(&mut start_points, &format!("file:{rel}"), 4);
        }
        if start_points.len() < 12 {
            start_points.push(json!({"kind": "failing_test", "name": path}));
        }
    }

    let mut lines = Vec::new();
    if !start_points.is_empty()
        && let Ok(walk) = crate::tools::causal_walk::recorded_backward_walk(
            storage,
            Some(json!({"start_points": start_points, "scan_limit": 25})),
        )
        && let Some(causes) = walk.get("causes").and_then(Value::as_array)
    {
        let held = held_ids(g, &inp.session, &inp.agent);
        let turn = g.session(&inp.session).turn;
        for cause in causes {
            let Some(id) = v_str(cause, &["id"]) else {
                continue;
            };
            if held.contains(id) {
                continue;
            }
            let snippet = v_str(cause, &["content_preview", "content"])
                .map_or_default(|s| s.split_whitespace().collect::<Vec<_>>().join(" "));
            let node_type = v_str(cause, &["node_type", "type"]).unwrap_or("record");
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
    s.ledger.stop_failure = Some(StopSnap {
        error,
        files: s.ledger.edited.clone(),
        turn: s.turn,
        told: false,
    });
}

fn stop_decision(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
    d: &mut HostDecision,
) {
    let mut reasons = debts(g, inp, storage, probes);
    let agent_key = if inp.agent.is_empty() {
        "__main__".to_string()
    } else {
        inp.agent.clone()
    };
    let blocks = g
        .session(&inp.session)
        .ledger
        .agent_stop_blocks
        .get(&agent_key)
        .copied()
        .unwrap_or(0);
    if inp.event == "SubagentStop" && !inp.agent.is_empty() {
        if reasons.is_empty() {
            if let Some(fold) =
                crate::cognitive_kernel::fold_subagent_stop(storage.as_ref(), &inp.agent)
            {
                if fold.branch_merged {
                    g.session(&inp.session)
                        .ledger
                        .subagent_stopped_with_debt
                        .retain(|a| a != &inp.agent);
                } else if let Some(err) = fold.merge_error {
                    let handles_note = if fold.quarantined_handles.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", fold.quarantined_handles.join(", "))
                    };
                    let msg = format!(
                        "Output Operator blocked [COGNITIVE-KERNEL]: SubagentPassport `{}` branch merge quarantined{handles_note}: {err}. Verify with an execution receipt or supersede/close via remember(..., supersedes=[...]) before stopping.",
                        fold.passport_id
                    );
                    let s = g.session(&inp.session);
                    for qid in fold.quarantined_handles {
                        if !qid.is_empty() && !s.ledger.quarantined_subagent_ids.contains(&qid) {
                            s.ledger.quarantined_subagent_ids.push(qid);
                        }
                    }
                    s.ledger.quarantined_subagent_error = Some(msg.clone());
                    push_unique(&mut s.ledger.subagent_stopped_with_debt, &inp.agent);
                    reasons.push(msg);
                }
            }
        } else {
            let s = g.session(&inp.session);
            push_unique(&mut s.ledger.subagent_stopped_with_debt, &inp.agent);
        }
    }
    let (reason, next, _overdue) = apply_valve(blocks, &reasons);
    {
        let s = g.session(&inp.session);
        s.ledger.agent_stop_blocks.insert(agent_key, next);
        if inp.agent.is_empty() {
            s.ledger.stop_blocks = next;
        }
    }
    d.block_reason = reason;
}

fn pre_tool_security_gates(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) -> bool {
    if let Some(reason) = g.session(&inp.session).ledger.pending_steer_halt.take() {
        d.deny_pre_tool_with_halt(reason, true);
        return true;
    }
    let is_shell = pairing::is_shell(&inp.tool);
    let (shell_write_targets, shell_has_dynamic_write) = if is_shell {
        super::shell_ast::extract_write_targets(&inp.command)
    } else {
        (Vec::new(), false)
    };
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
        is_shell,
        file: &inp.file,
        extra_files: &shell_write_targets,
        has_dynamic_write: shell_has_dynamic_write,
        command: &inp.command,
        tool_calls_this_turn,
        last_fail_key: &last_fail_key,
        consecutive_same_fail,
        current_fail_key: &current_fail_key,
    });
    if let Some(reason) = verdict.deny_reason {
        d.deny_pre_tool_with_halt(reason, verdict.halt_loop);
        return true;
    }
    // Cryptographic SubagentPassport capability gate: enforced BEFORE any tool executes.
    let env_pass_tok = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let inp_pass_tok = env_pass_tok.or_else(|| {
        inp.tool_input
            .get("vestige_passport")
            .or_else(|| inp.tool_input.get("passport"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
    });
    let require_passport = std::env::var("VESTIGE_REQUIRE_PASSPORT").ok().as_deref() == Some("1");
    if !inp.agent.is_empty() || inp_pass_tok.is_some() || require_passport {
        if is_shell && shell_has_dynamic_write {
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(
                "Vestige SubagentPassport [DYNAMIC-WRITE-DENY]: dynamic or unparseable shell write target is refused under SubagentPassport.".into(),
            );
            return true;
        }
        let all_candidates = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        let primary_target = (!inp.file.is_empty())
            .then_some(inp.file.as_str())
            .or_else(|| all_candidates.first().map(String::as_str))
            .or_else(|| shell_write_targets.first().map(String::as_str));
        let mut extra_targets: Vec<String> = all_candidates
            .iter()
            .filter(|p| Some(p.as_str()) != primary_target)
            .cloned()
            .collect();
        for st in &shell_write_targets {
            if Some(st.as_str()) != primary_target
                && !extra_targets.iter().any(|existing| existing == st)
            {
                extra_targets.push(st.clone());
            }
        }
        let cwd_opt = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
        let ns = inp
            .tool_input
            .get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let pre_mem_mut = {
            let leaf = tool_leaf(&inp.tool);
            let act = inp
                .tool_input
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("save");
            (leaf == "remember"
                && (act.is_empty()
                    || act.eq_ignore_ascii_case("save")
                    || act.eq_ignore_ascii_case("backfill")))
                || (leaf == "curate" && !matches!(act, "list" | "get" | "status" | "inspect"))
        };
        let is_mutation =
            is_edit_tool(&inp.tool) || pre_mem_mut || is_memory_write(inp) || is_shell;
        if let Err(deny_reason) = crate::cognitive_kernel::verify_subagent_tool_ext(
            storage.as_ref(),
            &inp.session,
            &inp.agent,
            inp_pass_tok.as_deref(),
            tool_leaf(&inp.tool),
            primary_target,
            &extra_targets,
            cwd_opt,
            ns,
            is_mutation,
        ) {
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(deny_reason);
            return true;
        }
    }
    if is_shell && let Some(bypass_reason) = detect_shell_control_or_git_bypass(&inp.command) {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(bypass_reason);
        return true;
    }
    false
}

fn full_rule_text(storage: &Storage, mem_id: &str, fallback: &str) -> String {
    storage
        .get_node(mem_id)
        .ok() // SILENT-OK: an unreadable memory is left out of the message text
        .flatten()
        .map(|node| {
            node.content
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn find_real_link_id(storage: &Storage, files: &[&str], sha: Option<&str>) -> Option<String> {
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: on error old lessons stay in force, which is stricter
    let is_usable = |id: &str, skip_stop: bool| -> bool {
        !id.is_empty()
            && !retired.contains(id)
            && matches!(storage.get_node(id), Ok(Some(ref n)) if n.suppression_count == 0
                && n.is_currently_valid()
                && (!skip_stop || !n.tags.iter().any(|t| t == "operator-stop")))
    };
    if let Some(s) = sha.filter(|s| !s.trim().is_empty()) {
        for id in storage.resolve_handle(&format!("commit:{s}")).ids {
            if is_usable(&id, true) {
                return Some(id);
            }
        }
    }
    for f in files {
        let clean = f.trim().trim_start_matches("./").replace('\\', "/");
        if clean.is_empty() {
            continue;
        }
        for id in storage.resolve_handle(&format!("file:{clean}")).ids {
            if is_usable(&id, true) {
                return Some(id);
            }
        }
    }
    if let Ok(nodes) = storage.get_all_nodes(20, 0) {
        if let Some(n) = nodes.iter().find(|n| is_usable(&n.id, true)) {
            return Some(n.id.clone());
        }
        if let Some(n) = nodes.iter().find(|n| is_usable(&n.id, false)) {
            return Some(n.id.clone());
        }
    }
    None
}

fn build_ready_remember_call_json(
    repo_path: &str,
    files: &[String],
    content: &str,
    tags: &[String],
    link_id: Option<&str>,
) -> String {
    let links = match link_id {
        Some(id) => serde_json::json!([{ "kind": "derived_from", "to": id }]),
        None => serde_json::json!([]),
    };
    serde_json::json!({
        "action": "save",
        "node_type": "decision",
        "repo_path": repo_path,
        "files": files,
        "tags": tags,
        "content": content,
        "decision_why": {
            "root_cause": "Describe the bug or requirement that prompted this change",
            "invariant": "Describe the condition future edits must preserve",
            "rejected_alternatives": [{
                "alternative": "Leaving previous unguarded implementation unchanged",
                "why_rejected": "Failed to satisfy the required invariant for this change"
            }],
            "verification": "Describe the test command and observed pass output"
        },
        "links": links,
    })
    .to_string()
}

fn pre_tool_decision(g: &mut Global, inp: &Input, storage: &Arc<Storage>, d: &mut HostDecision) {
    // Owner Execution Lease, instant mid-session HALT, SubagentPassport, and control-plane gates.
    if pre_tool_security_gates(g, inp, storage, d) {
        return;
    }
    if !inp.no_enforce && !inp.command.is_empty() {
        let cmd_hash = super::command_hash(&inp.command);
        let norm_cmd = normalize_command(&inp.command);
        let now = Utc::now().timestamp();
        if let Some(pos) = find_valid_permit_pos(&g.p.permits, &inp.session, &norm_cmd, &cmd_hash, now) {
            if let Some(permit) = g.p.permits.get_mut(pos) {
                permit.consumed = true;
                permit.consumed_call.clone_from(&inp.call);
                g.dirty = true;
            }
        } else if let Some(d16) = super::lookup(&g.p.commands, &cmd_hash).cloned()
            && g.p.open.iter().any(|o| o.d16 == d16)
        {
            let node = super::lookup(&g.p.done, &d16).cloned().unwrap_or_default();
            let (rule, ts) =
                g.p.recent
                    .iter()
                    .find(|r| r.d16 == d16)
                    .map(|r| (r.rule.clone(), r.ts.clone()))
                    .or_else(|| {
                        g.p.open
                            .iter()
                            .find(|o| o.d16 == d16)
                            .map(|o| (o.rule.clone(), o.ts.clone()))
                    })
                    .unwrap_or_default();
            let when = if rule.is_empty() {
                String::new()
            } else {
                format!(" under {rule} at {}", super::hhmm(&ts))
            };
            d.deny_pre_tool(format!(
                "Operator already stopped this exact command{when} (receipt {d16}, memory {node}). Call recall(handle=\"op-receipt-{d16}\") and take the safe path it named, or ask the owner for a one-time permit."
            ));
            return;
        }
    }
    // Lease & SubagentPassport gates already ran in `pre_tool_security_gates`.
    if !inp.no_enforce
        && !inp.tool.trim().is_empty()
        && !is_vestige_tool_name(&inp.tool)
        && !is_non_code_ui_tool(&inp.tool)
        && g.sessions.get(&inp.session).is_some_and(|s| {
            s.ledger.require_causal_walk_this_turn && !s.ledger.causal_walk_satisfied_this_turn
        })
    {
        let suggested = extract_all_candidate_paths(&inp.file, &inp.tool_input)
            .into_iter()
            .next()
            .map(|p| normalize_repo_path(&p, &inp.cwd))
            .filter(|p| !p.is_empty())
            .map_or_else(|| "vst:focusing".to_string(), |p| format!("file:{p}"));
        d.deny_pre_tool(format!(
            "Vestige Causal-First Gate [OP-CAUSAL-FIRST]: this prompt reported a bug, regression, or failure. Call `causal_walk(action=\"walk\", from_handle=\"{suggested}\")` first before reading, searching, editing files, or running shell commands. `causal_walk` and `recall` remain open, and all tools unlock immediately once `causal_walk` succeeds."
        ));
        return;
    }
    if !inp.no_enforce
        && is_subagent_spawn_tool(&inp.tool)
        && let Some(limit) = resolve_owner_subagent_limit(storage.as_ref(), &inp.cwd)
    {
        let used = g.sessions.get(&inp.session).map_or(0, |s| {
            let ids = u32::try_from(s.ledger.spawned_subagent_ids.len()).unwrap_or(u32::MAX);
            s.ledger.subagents_spawned_this_turn.max(ids)
        });
        if used >= limit {
            d.deny_pre_tool(format!(
                "Vestige Subagent Cap [OP-SUBAGENT-LIMIT]: already spawned {used}/{limit} subagents this turn (owner limit). Work directly or finish existing subagents."
            ));
            return;
        }
    }
    let is_mutating_edit_or_write = is_edit_tool(&inp.tool)
        || (pairing::is_shell(&inp.tool) && is_shell_command_mutating_write(&inp.command));
    if !inp.no_enforce
        && is_mutating_edit_or_write
        && g.sessions.get(&inp.session).is_some_and(|s| {
            s.ledger.research_required_before_edit && s.ledger.researched.is_empty()
        })
    {
        d.deny_pre_tool(
            "Vestige Research Gate [OP-RESEARCH-REQUIRED]: causal_walk found no recorded cause and the same failure returned. Look it up first using WebSearch, search_web, WebFetch, or a research subagent before making another edit. Edits unlock immediately once research runs.",
        );
        return;
    }
    let is_real_file_edit = is_edit_tool(&inp.tool);
    let carries_command = !inp.command.trim().is_empty() || inp.command_unreadable;
    let effective_is_shell = pairing::is_shell(&inp.tool)
        || (!is_real_file_edit
            && !is_vestige_tool_name(&inp.tool)
            && !is_known_safe_readonly_tool(&inp.tool)
            && carries_command);
    if !inp.no_enforce {
        if inp.tool.trim().is_empty() {
            d.deny_pre_tool(
                "Vestige Input Gate [OP-PARSE-FAIL]: tool call has no readable tool_name; blocked fail-closed.",
            );
            return;
        }
        if effective_is_shell && (inp.command_unreadable || inp.command.trim().is_empty()) {
            d.deny_pre_tool(format!(
                "Vestige Input Gate [OP-PARSE-FAIL]: shell tool `{}` has missing or unreadable command; blocked fail-closed.",
                inp.tool
            ));
            return;
        }
        if is_real_file_edit && extract_all_candidate_paths(&inp.file, &inp.tool_input).is_empty() {
            d.deny_pre_tool(format!(
                "Vestige Input Gate [OP-PARSE-FAIL]: edit/write tool `{}` has no readable target path; blocked fail-closed.",
                inp.tool
            ));
            return;
        }
        if !is_real_file_edit
            && !effective_is_shell
            && !is_vestige_tool_name(&inp.tool)
            && !is_known_safe_readonly_tool(&inp.tool)
            && !vestige_hook::rules::is_known_host_tool(&inp.tool)
        {
            // Unknown tool: hold a script to every shell rule and a named file to every write rule.
            if let Some(script) = vestige_hook::rules::unknown_tool_script(&inp.tool_input) {
                let mut as_shell = inp.clone();
                as_shell.command = script.to_string();
                as_shell.tool = "Bash".to_string();
                pre_tool_decision(g, &as_shell, storage, d);
                return;
            }
            let mut named = extract_all_candidate_paths(&inp.file, &inp.tool_input);
            named.extend(vestige_hook::rules::unknown_tool_paths(&inp.tool_input));
            if !named.is_empty() {
                let mut as_write = inp.clone();
                as_write.tool = if vestige_hook::rules::is_reader_tool(&inp.tool) {
                    "Read".to_string()
                } else {
                    "Write".to_string()
                };
                if let Some(map) = as_write.tool_input.as_object_mut() {
                    map.insert("paths".to_string(), json!(named));
                }
                pre_tool_decision(g, &as_write, storage, d);
                return;
            }
        }
    }
    let is_ro_exempt = is_known_safe_readonly_tool(&inp.tool)
        || is_vestige_tool_name(&inp.tool)
        || (!is_real_file_edit && effective_is_shell && is_readonly_corrupt_fallback(&inp.command));
    let mut cached_rule_engine: Option<Arc<vestige_hook::rules::RuleEngine>> = None;
    if !inp.no_enforce && !is_vestige_tool_name(&inp.tool) {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        let engine_opt = match try_load_effective_rule_engine(storage.data_dir()) {
            Ok(e) => e,
            Err(err) => {
                if is_ro_exempt {
                    None
                } else {
                    d.deny_pre_tool(format!(
                        "Vestige Active Rule Gate [OP-RULES-CORRUPT]: failed to load compiled rules ({err}); failing closed."
                    ));
                    return;
                }
            }
        };
        cached_rule_engine.clone_from(&engine_opt);
        if let Some(engine) = engine_opt {
            let write_text = is_real_file_edit
                .then(|| extract_added_write_payload_text(&inp.tool_input))
                .flatten();
            let old_text_for_rule = is_real_file_edit
                .then(|| extract_old_payload_text(&inp.tool_input))
                .flatten();
            let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
            let cmd_opt = (!inp.command.is_empty()).then_some(inp.command.as_str());
            let eval_tool = if effective_is_shell && !pairing::is_shell(&inp.tool) {
                "Bash"
            } else {
                inp.tool.as_str()
            };
            let is_reader_check = vestige_hook::rules::is_reader_tool(&inp.tool);
            let candidate_paths = if is_real_file_edit || is_reader_check {
                extract_all_candidate_paths(&inp.file, &inp.tool_input)
            } else {
                Vec::new()
            };
            let mut violations = if !is_real_file_edit && !is_reader_check && cmd_opt.is_none() {
                Vec::new()
            } else if candidate_paths.is_empty() {
                engine.evaluate_tool_payload_with_old(
                    eval_tool,
                    None,
                    old_text_for_rule.as_deref(),
                    write_text.as_deref(),
                    cmd_opt,
                    cwd_path,
                )
            } else {
                candidate_paths
                    .iter()
                    .find_map(|p| {
                        let file_cwd = target_repo_cwd(p, &inp.cwd);
                        let file_cwd_path = (!file_cwd.is_empty()).then(|| Path::new(&file_cwd));
                        let v = engine.evaluate_tool_payload_with_old(
                            eval_tool,
                            Some(p.as_str()),
                            old_text_for_rule.as_deref(),
                            write_text.as_deref(),
                            cmd_opt,
                            file_cwd_path.or(cwd_path),
                        );
                        (!v.is_empty()).then_some(v)
                    })
                    .unwrap_or_default()
            };
            if violations.is_empty() {
                let mut completed = g
                    .sessions
                    .get(&inp.session)
                    .map_or_default(|s| s.ledger.completed_tools.clone());
                for t in &inp.completed_tools {
                    push_unique(&mut completed, t);
                }
                violations = engine.evaluate_tool_order(eval_tool, cmd_opt, &completed);
            }
            if let Some(v) = violations.first() {
                let rule_full = full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                d.deny_pre_tool(format!(
                    "Vestige Active Rule Gate [MEM-RULE {}]: {} (matched: `{}`). Do not run this. Only the owner can lift it.",
                    v.source_memory_id, rule_full, v.matched_snippet
                ));
                return;
            }
        }
    }
    // Verify no out-of-band / background rejected write landed on disk before running the next tool or commit.
    if !inp.no_enforce && !inp.cwd.is_empty() && !is_vestige_tool_name(&inp.tool) {
        let s = g.session(&inp.session);
        let reverted = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, false);
        if let Some(first_rev) = reverted.first() {
            d.deny_pre_tool(first_rev.clone());
            return;
        }
    }
    let dw_entry = if effective_is_shell {
        let dw_repo = RepoScope::new(&inp.cwd);
        Some((
            dw_repo,
            active_decision_why_cached(storage.as_ref(), &inp.cwd),
        ))
    } else {
        None
    };
    let (dw_protected_files, dw_matcher) = dw_entry
        .as_ref()
        .map_or((Vec::new(), None), |(_, entry)| entry.clone());
    let (shell_static_targets, shell_hidden_var_target) = if effective_is_shell {
        let repo_ref = dw_entry.as_ref().map(|(r, _)| r);
        extract_shell_write_candidates_fast(
            &inp.command,
            &inp.cwd,
            &dw_protected_files,
            dw_matcher.as_deref(),
            repo_ref,
        )
    } else {
        (Vec::new(), false)
    };
    if !inp.no_enforce
        && effective_is_shell
        && shell_hidden_var_target
        && !dw_protected_files.is_empty()
    {
        d.deny_pre_tool(
            "Vestige Counterfactual Gate [OP-REJECTED-ALT]: shell write target is hidden inside a variable while protected Decision-Why invariants exist. Pass the literal file path so Vestige can verify it.",
        );
        return;
    }
    if !inp.no_enforce
        && effective_is_shell
        && let Some(bypass_reason) = detect_shell_control_or_git_bypass(&inp.command)
    {
        d.deny_pre_tool(bypass_reason);
        return;
    }
    // Check `ForbidPathPrefix` compiled rules against shell write/delete targets too.
    if !inp.no_enforce
        && effective_is_shell
        && !shell_static_targets.is_empty()
        && let Some(ref engine) = cached_rule_engine
    {
        let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
        for st in &shell_static_targets {
            let vs =
                engine.evaluate_tool_payload("Write", Some(st.as_str()), None, None, cwd_path);
            if let Some(v) = vs.first() {
                let rule_full =
                    full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                d.deny_pre_tool(format!(
                    "Vestige Active Rule Gate [MEM-RULE {}]: {} (matched: `{}`). Do not run this. Only the owner can lift it.",
                    v.source_memory_id, rule_full, v.matched_snippet
                ));
                return;
            }
        }
    }
    // Pre-Edit Gate + Organ 2 (Matzinger Danger Co-Stimulation): match strictly on repo-relative
    // `file:<repo_rel_path>` within active scope, surface non-owner fences as advisory context,
    // and pass real session telemetry counts into `CognitiveSuiteInput`.
    if !inp.no_enforce && (is_real_file_edit || !shell_static_targets.is_empty()) {
        let mut candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        for st in &shell_static_targets {
            if !candidate_paths.iter().any(|p| p == st) {
                candidate_paths.push(st.clone());
            }
        }
        // Ignore caller-supplied `tool_input.scope`; use server-controlled active scope only.
        let active_scope = "user";
        let (
            has_open_danger,
            open_failure_count,
            falsified_streak,
            expected_min_tests,
            executed_tests,
            last_exit_code,
            last_stdout,
        ) = g.sessions.get(&inp.session).map_or(
            (false, 0usize, 0u32, 0usize, 0usize, 0i32, Vec::new()),
            |s| {
                let fail_cnt = s.open_failures.len().max(s.ledger.unpaired.len());
                let danger = fail_cnt > 0
                    || s.ledger
                        .quarantined_subagent_error
                        .as_deref()
                        .is_some_and(|e| !e.is_empty());
                let has_ran_tests = !s.ledger.gates.is_empty() || s.ledger.last_executed_tests > 0;
                (
                    danger,
                    fail_cnt,
                    s.ledger.consecutive_same_fail,
                    usize::from(has_ran_tests),
                    s.ledger.last_executed_tests,
                    s.ledger.last_shell_exit_code,
                    s.ledger.last_test_stdout.as_bytes().to_vec(),
                )
            },
        );
        let new_write_text = extract_added_write_payload_text(&inp.tool_input);
        let old_write_text = extract_old_payload_text(&inp.tool_input);
        for candidate in candidate_paths {
            let file_cwd = target_repo_cwd(&candidate, &inp.cwd);
            let file_cwd_path = (!file_cwd.is_empty()).then(|| Path::new(&file_cwd));
            let norm_file = normalize_repo_path(&candidate, &file_cwd);
            let required_sigs = match compute_file_fence_sigs(
                storage.as_ref(),
                &norm_file,
                file_cwd_path,
                active_scope,
            ) {
                Ok(sigs) => sigs,
                Err(err) => {
                    d.deny_pre_tool(format!(
                        "Vestige Pre-Edit Gate [OP-STORAGE-ERR]: failed to verify fences on `{norm_file}` ({err}); failing closed."
                    ));
                    return;
                }
            };
            let already_fenced = g.sessions.get(&inp.session).is_some_and(|s| {
                if required_sigs.is_empty() {
                    s.ledger.fenced_files.iter().any(|f| {
                        f == &norm_file
                            || f == &candidate
                            || f.starts_with(&format!("{norm_file}#"))
                    })
                } else {
                    required_sigs
                        .iter()
                        .all(|sig| s.ledger.fenced_files.iter().any(|f| f == sig))
                }
            });
            if !already_fenced {
                if let Some(danger_deny) = crate::cognitive_kernel::evaluate_danger_costimulation(
                    storage.as_ref(),
                    &norm_file,
                    file_cwd_path,
                    has_open_danger,
                ) {
                    d.deny_pre_tool(danger_deny);
                    return;
                }
                let report = crate::cognitive_kernel::simulate_edit_blast_radius(
                    storage.as_ref(),
                    &norm_file,
                    file_cwd_path,
                );
                let owner_fence_line = classify_repo_rel_fence(
                    storage.as_ref(),
                    &norm_file,
                    file_cwd_path,
                    active_scope,
                );
                let gov_report = crate::cognitive_kernel::evaluate_cognitive_governors(
                    &vestige_core::cognitive::CognitiveSuiteInput {
                        expected_min_tests: u32::try_from(expected_min_tests).unwrap_or(u32::MAX),
                        executed_tests: u32::try_from(executed_tests).unwrap_or(u32::MAX),
                        exit_code: last_exit_code,
                        stdout: last_stdout.clone(),
                        open_failures: open_failure_count,
                        drifted_fences: report.labile_drifted_memories.len(),
                        target_out_degree: report.anchored_memories.len(),
                        has_walk_proof: already_fenced,
                        signal2_damage_active: open_failure_count >= 2
                            && !report.labile_drifted_memories.is_empty(),
                        falsified_streak,
                    },
                );
                let has_blocking_fence_or_drift =
                    owner_fence_line.is_some() || !report.labile_drifted_memories.is_empty();
                if has_blocking_fence_or_drift
                    || matches!(
                        gov_report.highest_decision,
                        vestige_core::cognitive::CognitiveDecision::Block
                            | vestige_core::cognitive::CognitiveDecision::Quarantine
                    )
                {
                    let mut detail = Vec::new();
                    if let Some(f) = owner_fence_line {
                        detail.push(f);
                    }
                    if !report.labile_drifted_memories.is_empty() {
                        detail.push(format!(
                            "Labile/drifted anchored memories: [{}]",
                            report.labile_drifted_memories.join(", ")
                        ));
                    }
                    if !gov_report.receipts.is_empty() {
                        let codes: Vec<&str> = gov_report
                            .receipts
                            .iter()
                            .map(|r| r.governor_code)
                            .collect();
                        detail.push(format!("governors=[{}]", codes.join(",")));
                    }
                    let repo_root = if file_cwd.trim().is_empty() {
                        ".".to_string()
                    } else {
                        find_git_root_for(&file_cwd).unwrap_or_else(|| file_cwd.clone())
                    };
                    let line_count = read_repo_file_text(&norm_file, &file_cwd)
                        .map_or(1, |s| s.lines().count().max(1));
                    let fence_json = serde_json::json!({
                        "action": "fence",
                        "repoPath": repo_root,
                        "targets": [format!("{norm_file}:1-{line_count}")],
                    })
                    .to_string();
                    d.deny_pre_tool(format!(
                        "Vestige Pre-Edit Gate [FENCE/LABILE]: `{norm_file}` has active invariants ({}). Call: causal_walk({fence_json}) before editing.",
                        detail.join("; ")
                    ));
                    return;
                }
            }
            if is_real_file_edit
                && let Some(rejected_deny) = check_counterfactual_rejected_alternatives(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    old_write_text.as_deref(),
                    new_write_text.as_deref(),
                    &file_cwd,
                )
            {
                d.deny_pre_tool(rejected_deny);
                return;
            }
            // The edit alone can hold too little of a rejected fix to be recognized: one changed line of
            // it completes the rest that is already in the file. So the file is checked as it would be.
            if is_real_file_edit
                && let Some(before) = read_repo_file_text(&norm_file, &file_cwd)
                && let Some(after) = file_after_edit(&before, &inp.tool_input)
                && let Some(rejected_deny) = check_counterfactual_rejected_alternatives(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    Some(&before),
                    Some(&after),
                    &file_cwd,
                )
            {
                d.deny_pre_tool(rejected_deny);
                return;
            }
            if effective_is_shell {
                let disk_old = read_repo_file_text(&norm_file, &file_cwd);
                if let Some(rejected_deny) = check_counterfactual_rejected_alternatives_shell(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    disk_old.as_deref(),
                    &inp.command,
                    &file_cwd,
                ) {
                    d.deny_pre_tool(rejected_deny);
                    return;
                }
            }
        }
    }
    if !inp.no_enforce
        && let Some(deny_reason) = {
            let current_fail_key = super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
            anti_spiral_pre_tool_check(g, inp, &current_fail_key)
        }
    {
        d.deny_pre_tool(deny_reason);
        return;
    }
    // Snapshot all Decision-Why protected files right before an allowed call runs
    // so PostToolUse / next PreToolUse / Stop can detect & revert opaque or background writes
    // while preserving the user's own unsaved work that existed before this call.
    if !inp.cwd.is_empty() && !is_vestige_tool_name(&inp.tool) {
        let s = g.session(&inp.session);
        capture_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd);
    }
    if let Err(deny_reason) = coach_check_limits(inp) {
        d.deny_pre_tool(deny_reason);
        return;
    }
    let mut current_input = inp.tool_input.clone();
    let mut rewritten = false;
    let mut notes = Vec::new();
    if let Some((coached, _)) = coach_rewrite_input(&inp.tool, &current_input) {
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
        d.rewrite_notes.extend(notes);
    }
    if !inp.no_enforce
        && d.permission_decision.is_none()
        && !d.halt_loop
        && is_subagent_spawn_tool(&inp.tool)
        && resolve_owner_subagent_limit(storage.as_ref(), &inp.cwd).is_some()
    {
        let s = g.session(&inp.session);
        if inp.call.is_empty() {
            s.ledger.subagents_spawned_this_turn =
                s.ledger.subagents_spawned_this_turn.saturating_add(1);
            s.ledger.pending_subagent_reservations =
                s.ledger.pending_subagent_reservations.saturating_add(1);
        } else {
            push_unique(&mut s.ledger.spawned_subagent_ids, &inp.call);
        }
    }
}

/// A test run that failed although its shell reported success.
fn hides_failed_tests(inp: &Input) -> bool {
    pairing::is_shell(&inp.tool)
        && is_test_execution_command(&inp.command)
        && super::spiral::hides_failed_tests(
            &inp.command,
            &format!("{}\n{}", inp.stdout, inp.stderr),
        )
}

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
    let is_srv = |srv: &str| {
        matches!(
            srv.to_ascii_lowercase().as_str(),
            "vestige" | "vestige-mcp" | "vestige_mcp" | "vestige_vestige" | "plugin_vestige_vestige"
        )
    };
    let is_leaf = |leaf: &str| {
        matches!(
            leaf,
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
    };
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        let Some((srv, leaf)) = rest.split_once("__") else {
            return false;
        };
        return is_srv(srv) && is_leaf(leaf);
    }
    if trimmed.len() > 12
        && trimmed
            .as_bytes()
            .get(..12)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp_vestige_"))
    {
        return is_leaf(trimmed.get(12..).unwrap_or(""));
    }
    if let Some((prefix, leaf)) = trimmed
        .split_once("__")
        .or_else(|| trimmed.split_once(':'))
        .or_else(|| trimmed.split_once('/'))
    {
        return is_srv(prefix) && is_leaf(leaf);
    }
    matches!(
        trimmed,
        "session"
            | "remember"
            | "recall"
            | "causal_walk"
            | "curate"
            | "precedent"
            | "smart_ingest"
            | "ghostlink"
    )
}

fn coach_check_limits(inp: &Input) -> Result<(), String> {
    if !is_vestige_tool_name(&inp.tool) {
        return Ok(());
    }
    let leaf = tool_leaf(&inp.tool);
    let Some(obj) = inp.tool_input.as_object() else {
        return Ok(());
    };
    if matches!(leaf, "curate" | "memory")
        && matches!(
            v_str(&inp.tool_input, &["action"]),
            Some("delete" | "purge")
        )
    {
        return Err("Call Coach [CC-010]: Strata is append-only; delete/purge are unavailable_in_4_0. Use curate(action=\"suppress\", ...) to hide a record permanently or curate(action=\"supersede\", ...) to replace a belief.".to_string());
    }
    if leaf == "remember"
        && v_str(&inp.tool_input, &["action"]).is_none_or(|a| a == "save")
        && !obj.contains_key("items")
        && let Some(content) = v_str(&inp.tool_input, &["content"])
        && content.trim().is_empty()
    {
        return Err("Call Coach [CC-011]: remember `content` is empty or whitespace-only. Provide non-empty `content` or `items`.".to_string());
    }
    Ok(())
}

fn coach_rewrite_input(tool: &str, tool_input: &Value) -> Option<(Value, String)> {
    let (updated, note, _, _) = coach_rewrite_detailed(tool, tool_input)?;
    Some((updated, note))
}

fn rename_first_present(
    next: &mut serde_json::Map<String, Value>,
    target: &str,
    candidates: &[&str],
    code: &'static str,
    notes: &mut Vec<String>,
    rules: &mut Vec<&'static str>,
) -> bool {
    let has = |m: &serde_json::Map<String, Value>, k: &str| m.get(k).is_some_and(|v| !v.is_null());
    if has(next, target) {
        return false;
    }
    for &k in candidates {
        if has(next, k)
            && let Some(val) = next.remove(k)
        {
            next.insert(target.into(), val);
            notes.push(format!("[{code}] renamed {k} -> {target}"));
            rules.push(code);
            return true;
        }
    }
    false
}

fn coach_rewrite_detailed(
    tool: &str,
    tool_input: &Value,
) -> Option<(Value, String, Vec<&'static str>, u64)> {
    if !is_vestige_tool_name(tool) {
        return None;
    }
    let leaf = tool_leaf(tool);
    let mut next = tool_input.as_object()?.clone();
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
    if matches!(leaf, "memory" | "curate")
        && !rename_first_present(
            &mut next,
            "memoryId",
            &["memory_id"],
            "CC-001",
            &mut notes,
            &mut rules,
        )
        && leaf == "curate"
        && matches!(
            next.get("action").and_then(Value::as_str),
            Some("demote" | "promote" | "suppress")
        )
    {
        rename_first_present(
            &mut next,
            "memoryId",
            &["node_id"],
            "CC-001",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "recall" && !has(&next, "query") {
        rename_first_present(
            &mut next,
            "handle",
            &["id", "tag"],
            "CC-006",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "remember" && !has(&next, "items") {
        rename_first_present(
            &mut next,
            "content",
            &["text", "message"],
            "CC-007",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "causal_walk" && !has(&next, "start_points") {
        rename_first_present(
            &mut next,
            "from_handle",
            &["handle", "memory_id", "memoryId"],
            "CC-008",
            &mut notes,
            &mut rules,
        );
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
    {
        rename_first_present(
            &mut next,
            "receipt_id",
            &["id", "digest"],
            "CC-009",
            &mut notes,
            &mut rules,
        );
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
    let is_lookup_mode = next
        .get("mode")
        .and_then(Value::as_str)
        .is_none_or(|m| m.trim().is_empty() || m == "lookup");
    if leaf == "recall"
        && is_lookup_mode
        && !has(&next, "handle")
        && !has(&next, "id")
        && !has(&next, "tag")
    {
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

    (!notes.is_empty()).then(|| {
        (
            Value::Object(next),
            format!("Vestige Call Coach: {}.", notes.join("; ")),
            rules,
            saved_chars,
        )
    })
}

pub fn coach_replay_jsonl(paths: &[PathBuf]) -> Value {
    #[derive(Default)]
    struct Tally {
        prevented_failures: u64,
        rewritten_calls: u64,
        saved_chars: u64,
        receipts: Vec<String>,
    }
    let mut by_rule: BTreeMap<String, Tally> = BTreeMap::new();
    let mut total_calls = 0u64;
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let Ok(row) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            total_calls += 1;
            let tool = v_str(&row, &["tool_name", "tool"]).unwrap_or("");
            let tool_input = row
                .get("tool_input")
                .or_else(|| row.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null);
            let receipt = v_str(&row, &["receipt_id", "receipt", "call_id", "tool_use_id"])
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
    let cmd_hash = super::command_hash(&inp.command);
    let now = Utc::now().timestamp();
    let pos_opt = find_valid_permit_pos(&g.p.permits, &inp.session, &command, &cmd_hash, now)
        .or_else(|| {
            (!inp.call.is_empty()).then(|| {
                g.p.permits.iter().position(|p| {
                    p.consumed
                        && p.consumed_call == inp.call
                        && p.session == inp.session
                        && p.expires > now
                        && (p.command == command
                            || (!p.command_hash.is_empty() && p.command_hash == cmd_hash))
                })
            })?
        });
    let Some(pos) = pos_opt else {
        return;
    };
    let Some(permit) = g.p.permits.get_mut(pos) else {
        return;
    };
    let id = permit.id.clone();
    permit.consumed = true;
    permit.consumed_call.clear();
    g.dirty = true;
    d.permit_behavior = Some("allow".into());
    d.permit_message = Some(format!(
        "Vestige ledger: one-use permit {id} covered this exact command once."
    ));
}

fn permission_denied_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let command = normalize_command(&inp.command);
    let cmd_hash = super::command_hash(&inp.command);
    if !command.is_empty()
        && find_valid_permit_pos(
            &g.p.permits,
            &inp.session,
            &command,
            &cmd_hash,
            Utc::now().timestamp(),
        )
        .is_some()
    {
        d.retry = Some(true);
    }
}

fn model_decision(_g: &mut Global, _inp: &Input, _d: &mut HostDecision) {}

fn worktree_decision(probes: &ExternalProbes, d: &mut HostDecision) {
    if let Some(reason) = probes.dirty_worktree_reason.as_ref() {
        d.block_reason = Some(reason.clone());
        d.exit_code = Some(2);
    }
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
    if let Some(path) = colliding_path(&inp.tool_calls) {
        d.block_reason = Some(format!("Vestige ledger: parallel edits collide on {path}."));
    }
}

fn extract_patch_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        let mut p = raw.trim().trim_matches(|c| c == '"' || c == '\'');
        if let Some(rest) = p.strip_prefix("a/").or_else(|| p.strip_prefix("b/")) {
            p = rest;
        }
        p = p.trim();
        if !p.is_empty() && p != "/dev/null" && !p.starts_with('-') {
            push_unique(&mut out, p);
        }
    };
    for line in text.lines().map(str::trim) {
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = line.strip_prefix(prefix) {
                push(rest);
            }
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push(tok);
            }
        } else if let Some(rest) = line.strip_prefix("+++ ") {
            push(rest.split('\t').next().unwrap_or(rest));
        }
    }
    out
}

fn extract_all_candidate_paths(primary: &str, tool_input: &Value) -> Vec<String> {
    const SINGLE_KEYS: &[&str] = &[
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "filePath",
        "target_file",
        "AbsolutePath",
        "FilePath",
        "File",
        "file",
        "notebook_path",
    ];
    let mut out = Vec::new();
    push_unique(&mut out, primary.trim());
    if let Some(obj) = tool_input.as_object() {
        for key in SINGLE_KEYS {
            if let Some(s) = obj.get(*key).and_then(Value::as_str) {
                push_unique(&mut out, s.trim());
            }
        }
        for arr_key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
            if let Some(arr) = obj.get(arr_key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_unique(&mut out, s.trim());
                    } else if let Some(sub) = item.as_object() {
                        for k in SINGLE_KEYS {
                            if let Some(s) = sub.get(*k).and_then(Value::as_str) {
                                push_unique(&mut out, s.trim());
                            }
                        }
                    }
                }
            }
        }
        for patch_key in ["patch", "diff", "input", "command"] {
            if let Some(text) = obj.get(patch_key).and_then(Value::as_str)
                && (text.contains("*** ") || text.contains("diff --git ") || text.contains("+++ "))
            {
                for p in extract_patch_paths_from_text(text) {
                    push_unique(&mut out, &p);
                }
            }
        }
    }
    out
}

fn extract_added_lines_from_patch(diff_text: &str) -> String {
    let is_diff_shaped = diff_text.contains("@@ ")
        || diff_text.contains("diff --git ")
        || diff_text.contains("*** Begin Patch")
        || diff_text.contains("*** Update File:")
        || diff_text.contains("*** Add File:");
    if !is_diff_shaped {
        return diff_text.to_string();
    }
    let mut added = Vec::new();
    for line in diff_text.lines() {
        if line.starts_with("+++ ") || line.starts_with("+++\t") {
            continue;
        }
        if let Some(rest) = line.strip_prefix('+') {
            added.push(rest);
        }
    }
    added.join("\n")
}

fn extract_added_write_payload_text(tool_input: &Value) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in [
        "new_text",
        "new_string",
        "new_source",
        "new_str",
        "file_text",
        "content",
        "Content",
        "Replacement",
        "CodeContent",
        "ReplacementContent",
    ] {
        if let Some(s) = obj
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(s.to_string());
        }
    }
    for diff_key in ["patch", "diff", "input", "command"] {
        if let Some(s) = obj
            .get(diff_key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let only_added = extract_added_lines_from_patch(s);
            if !only_added.is_empty() {
                parts.push(only_added);
            }
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c
                .get("ReplacementContent")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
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
                "new_source",
                "new_str",
                "file_text",
                "content",
                "Content",
                "Replacement",
                "ReplacementContent",
            ] {
                if let Some(s) = e.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    parts.push(s.to_string());
                }
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n"))
}

fn classify_repo_rel_fence(
    storage: &Storage,
    norm_file: &str,
    cwd: Option<&Path>,
    active_scope: &str,
) -> Option<String> {
    let cwd_str = cwd.and_then(|p| p.to_str()).unwrap_or("");
    let clean = norm_file.trim().trim_start_matches("./").replace('\\', "/");
    if clean.is_empty() {
        return None;
    }
    let exact_tag = format!("file:{clean}");
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            tracing::error!(error = %err, file = clean, "classify_repo_rel_fence failed closed on superseded_node_ids");
            return Some(format!(
                "Owner Chesterton's Fence [STORAGE-DEGRADED] on `{clean}`: could not load superseded_node_ids ({err})."
            ));
        }
    };
    let repo = RepoScope::new(cwd_str);
    let mut owner_entries = Vec::new();
    for id in storage.resolve_handle(&exact_tag).ids {
        if retired.contains(&id) {
            continue;
        }
        match storage.node_is_in_scope(&id, active_scope) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(err) => {
                tracing::error!(error = %err, id, scope = active_scope, "fence scope check failed closed");
                owner_entries.push(id);
                continue;
            }
        }
        let node = match storage.get_node(&id) {
            Ok(Some(n)) => n,
            Ok(None) => continue,
            Err(err) => {
                tracing::error!(error = %err, id, "fence node read failed closed");
                owner_entries.push(id);
                continue;
            }
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        if !repo.matches(&node.tags) {
            continue;
        }
        let has_exact_tag = node.tags.iter().any(|t| t.replace('\\', "/") == exact_tag);
        if !has_exact_tag {
            continue;
        }
        let has_decision_why = node.node_type.eq_ignore_ascii_case("decision")
            && (node.tags.iter().any(|t| t == "has:decision-why")
                || vestige_core::codebase::decision_why::DecisionWhy::parse_from_content(
                    &node.content,
                )
                .is_some());
        let is_owner_fence = has_decision_why
            || node.node_type.eq_ignore_ascii_case("rule")
            || node
                .tags
                .iter()
                .any(|t| vestige_hook::rules::is_authority_tag(t));
        if !is_owner_fence {
            continue;
        }
        let clean_text = node
            .content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" | ");
        let entry = if clean_text.is_empty() {
            node.id
        } else {
            format!("{}: {}", node.id, clean_text)
        };
        owner_entries.push(entry);
    }
    (!owner_entries.is_empty()).then(|| {
        format!(
            "Owner Chesterton's Fence on `{clean}`: [{}]",
            owner_entries.join(" || ")
        )
    })
}

fn compute_file_fence_sigs(
    storage: &Storage,
    norm_file: &str,
    cwd: Option<&Path>,
    active_scope: &str,
) -> Result<Vec<String>, String> {
    let cwd_str = cwd.and_then(|p| p.to_str()).unwrap_or("");
    let clean = norm_file.trim().trim_start_matches("./").replace('\\', "/");
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let exact_tag = format!("file:{clean}");
    let retired = storage
        .superseded_node_ids()
        .map_err(|e| format!("superseded_node_ids: {e}"))?;
    let repo = RepoScope::new(cwd_str);
    let mut sigs = Vec::new();
    for id in storage.resolve_handle(&exact_tag).ids {
        if retired.contains(&id) {
            continue;
        }
        let in_scope = storage
            .node_is_in_scope(&id, active_scope)
            .map_err(|e| format!("node_is_in_scope({id}): {e}"))?;
        if !in_scope {
            continue;
        }
        let node_opt = storage
            .get_node(&id)
            .map_err(|e| format!("get_node({id}): {e}"))?;
        let Some(node) = node_opt else {
            continue;
        };
        if node.suppression_count > 0
            || !node.is_currently_valid()
            || !repo.matches(&node.tags)
            || !node.tags.iter().any(|t| t.replace('\\', "/") == exact_tag)
        {
            continue;
        }
        let has_dw = node.node_type.eq_ignore_ascii_case("decision")
            && (node.tags.iter().any(|t| t == "has:decision-why")
                || vestige_core::codebase::decision_why::DecisionWhy::parse_from_content(
                    &node.content,
                )
                .is_some());
        let is_owner = has_dw
            || node.node_type.eq_ignore_ascii_case("rule")
            || node
                .tags
                .iter()
                .any(|t| vestige_hook::rules::is_authority_tag(t));
        if is_owner {
            let h = blake3::hash(node.content.as_bytes()).to_hex();
            let short = h.as_str().get(..12).unwrap_or(h.as_str());
            sigs.push(format!("{clean}#{}#{short}", node.id));
        }
    }
    Ok(sigs)
}

fn is_readonly_corrupt_fallback(cmd: &str) -> bool {
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    let Some(first) = toks.first().map(|t| t.to_ascii_lowercase()) else {
        return false;
    };
    if cmd.contains([';', '|', '&', '>', '<', '`', '\n']) || cmd.contains("$(") {
        return false;
    }
    matches!(
        first.as_str(),
        "ls" | "dir" | "pwd" | "cat" | "head" | "tail"
    ) || (first == "git"
        && toks.get(1).is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "status" | "log" | "diff" | "show" | "branch" | "rev-parse"
            )
        }))
}

fn extract_payload_text(
    tool_input: &Value,
    top_keys: &[&str],
    chunk_key: &str,
    edit_keys: &[&str],
) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in top_keys {
        if let Some(s) = obj
            .get(*key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(s.to_string());
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c
                .get(chunk_key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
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
            for k in edit_keys {
                if let Some(s) = e.get(*k).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    parts.push(s.to_string());
                }
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n"))
}

const OLD_TEXT_KEYS: [&str; 5] = [
    "old_string",
    "old_text",
    "old_str",
    "Target",
    "TargetContent",
];
const NEW_TEXT_KEYS: [&str; 6] = [
    "new_string",
    "new_text",
    "new_str",
    "Replacement",
    "ReplacementContent",
    "replacement",
];

/// The file as it would be after a replace-text edit, or `None` when the call is another kind of write,
/// names text the file does not hold, or does not say what replaces it. Several edits in one call apply in order.
fn file_after_edit(before: &str, tool_input: &Value) -> Option<String> {
    let text = |v: &Value, keys: &[&str]| {
        keys.iter()
            .find_map(|k| v.get(*k).and_then(Value::as_str))
            .map(str::to_string)
    };
    let mut steps: Vec<&Value> = ["edits", "Edits", "ReplacementChunks"]
        .iter()
        .filter_map(|k| tool_input.get(*k).and_then(Value::as_array))
        .flatten()
        .collect();
    if steps.is_empty() {
        steps.push(tool_input);
    }
    let mut after = before.to_string();
    let mut changed = false;
    for step in steps {
        let Some(old) = text(step, &OLD_TEXT_KEYS).filter(|t| !t.is_empty()) else {
            continue;
        };
        // No new text named: the file after this edit is unknown, so the edit is checked by its own text
        let new = text(step, &NEW_TEXT_KEYS)?;
        // A file with Windows line ends is edited with plain ones by some tools
        let old = if after.contains(&old) {
            old
        } else {
            old.replace('\n', "\r\n")
        };
        if !after.contains(&old) {
            continue;
        }
        let every = ["replace_all", "replaceAll", "AllowMultiple"]
            .iter()
            .any(|k| step.get(*k).and_then(Value::as_bool) == Some(true));
        after = if every {
            after.replace(&old, &new)
        } else {
            after.replacen(&old, &new, 1)
        };
        changed = true;
    }
    changed.then_some(after)
}

fn extract_old_payload_text(tool_input: &Value) -> Option<String> {
    extract_payload_text(
        tool_input,
        &[
            "old_text",
            "old_string",
            "old_str",
            "Target",
            "TargetContent",
        ],
        "TargetContent",
        &[
            "old_string",
            "old_text",
            "old_str",
            "Target",
            "TargetContent",
        ],
    )
}

fn normalize_repo_tag_path(raw: &str) -> String {
    let cleaned = strip_verbatim_win_prefix(raw.trim().replace('\\', "/"));
    let trimmed = cleaned.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

fn canonical_abs_key(p: &Path) -> String {
    let canon = canonicalize_deepest_path(&lexical_collapse_slashes(&p.to_string_lossy()));
    normalize_repo_tag_path(&canon)
}

fn worktree_parent_root(repo_root: &str) -> Option<String> {
    let dot_git = Path::new(repo_root).join(".git");
    let meta = std::fs::metadata(&dot_git).ok()?; // SILENT-OK: no readable .git file means not a linked worktree
    if !meta.is_file() || meta.len() > 1024 {
        return None;
    }
    let text = std::fs::read_to_string(&dot_git).ok()?; // SILENT-OK: no readable .git file means not a linked worktree
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("gitdir:") else {
            continue;
        };
        let norm = normalize_repo_tag_path(rest);
        if let Some((parent_root, _)) = norm.split_once("/.git/worktrees/") {
            let trimmed = parent_root.trim_end_matches('/');
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// The repo a call stands in, read from disk once. Build it before a loop over records: finding the repo
/// takes several disk reads and the answer is the same for every record in one check.
pub(crate) struct RepoScope {
    /// `None` when the call names no directory, which matches every record.
    here: Option<RepoHere>,
}

struct RepoHere {
    raw_root: String,
    cwd_canon: String,
    root: String,
    worktree_parent: Option<String>,
    leaf: String,
}

impl RepoScope {
    pub(crate) fn new(cwd: &str) -> Self {
        if cwd.trim().is_empty() {
            return Self { here: None };
        }
        let raw_root = find_git_root_for(cwd).unwrap_or_else(|| cwd.to_string());
        let cwd_canon = canonicalize_deepest_path(&lexical_collapse_slashes(cwd.trim()));
        let root = normalize_repo_tag_path(&raw_root);
        let leaf = Path::new(&root)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        Self {
            here: Some(RepoHere {
                worktree_parent: worktree_parent_root(&raw_root),
                raw_root,
                cwd_canon,
                root,
                leaf,
            }),
        }
    }

    pub(crate) fn raw_root(&self) -> Option<&str> {
        self.here.as_ref().map(|h| h.raw_root.as_str())
    }

    pub(crate) fn root_key(&self) -> &str {
        self.here.as_ref().map_or("", |h| h.root.as_str())
    }

    pub(crate) fn normalize_path(&self, raw: &str, cwd: &str) -> String {
        let Some(here) = &self.here else {
            return normalize_repo_path(raw, cwd);
        };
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
        let trimmed = no_range.trim().replace('\\', "/");
        if trimmed.is_empty() {
            return String::new();
        }
        let is_abs = trimmed.starts_with('/') || has_win_drive_prefix(&trimmed);
        let combined = if is_abs || cwd.trim().is_empty() {
            lexical_collapse_slashes(&trimmed)
        } else {
            lexical_collapse_slashes(&format!("{}/{}", here.cwd_canon, trimmed))
        };
        // Fast path: lexically clean path inside the precomputed repo root needs zero disk syscalls.
        if let Some(rel) = strip_dir_prefix_rel(&combined, &here.raw_root) {
            return rel;
        }
        let resolved = canonicalize_deepest_path(&combined);
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &here.raw_root) {
            return rel;
        }
        if let Some(git_root) = find_git_root_for(&resolved)
            && let Some(rel) = strip_dir_prefix_rel(&resolved, &git_root)
        {
            return rel;
        }
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &here.cwd_canon) {
            return rel;
        }
        resolved.trim_start_matches("./").to_string()
    }

    pub(crate) fn matches(&self, tags: &[String]) -> bool {
        let Some(here) = &self.here else {
            return true;
        };
        let mut git_roots = Vec::new();
        let mut named_repos = Vec::new();
        for tag in tags {
            if let Some(v) = tag.strip_prefix("git-root:") {
                let norm = normalize_repo_tag_path(v);
                if !norm.is_empty() {
                    git_roots.push(norm);
                }
            } else if let Some(v) = tag
                .strip_prefix("repo:")
                .or_else(|| tag.strip_prefix("project:"))
                .or_else(|| tag.strip_prefix("codebase:"))
            {
                let norm = normalize_repo_tag_path(v);
                if !norm.is_empty() {
                    named_repos.push(norm);
                }
            }
        }
        let is_here =
            |r: &String| *r == here.root || here.worktree_parent.as_deref() == Some(r.as_str());
        if !git_roots.is_empty() {
            return git_roots.iter().any(is_here);
        }
        if !named_repos.is_empty() {
            return named_repos.iter().any(|r| {
                is_here(r) || (!r.contains('/') && !here.leaf.is_empty() && *r == here.leaf)
            });
        }
        true
    }
}

fn check_counterfactual_rejected_alternatives(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_text: Option<&str>,
    new_text: Option<&str>,
    cwd: &str,
) -> Option<String> {
    let new_body = new_text?.trim();
    if new_body.is_empty() {
        return None;
    }
    let repo = RepoScope::new(cwd);
    check_counterfactual_rejected_alternatives_with_scope(
        storage, norm_file, candidate, old_text, new_body, &repo, None,
    )
}

fn check_counterfactual_rejected_alternatives_with_scope(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_text: Option<&str>,
    new_body: &str,
    repo: &RepoScope,
    retired_opt: Option<&HashSet<String>>,
) -> Option<String> {
    if new_body.trim().is_empty() {
        return None;
    }
    let owned_retired;
    let retired = if let Some(r) = retired_opt {
        r
    } else {
        owned_retired = match storage.superseded_node_ids() {
            Ok(ids) => ids,
            Err(err) => {
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to load superseded_node_ids for `{norm_file}` ({err}); failing closed."
                ));
            }
        };
        &owned_retired
    };
    let mut handles = vec![format!("file:{norm_file}")];
    let cand_clean = candidate.trim().trim_start_matches("./").replace('\\', "/");
    if !cand_clean.is_empty() {
        push_unique(&mut handles, &format!("file:{cand_clean}"));
    }
    let mut seen_ids = HashSet::new();
    for h in handles {
        for id in storage.resolve_handle(&h).ids {
            if !seen_ids.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let node = match storage.get_node(&id) {
                Ok(Some(n)) => n,
                Ok(None) => continue,
                Err(err) => {
                    return Some(format!(
                        "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to read Decision-Why node `{id}` for `{norm_file}` ({err}); failing closed."
                    ));
                }
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            if !repo.matches(&node.tags) {
                continue;
            }
            if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
                && let Some((tok, why)) = dw.check_counterfactual_violation(old_text, new_body)
            {
                let reason_txt = if why.trim().is_empty() {
                    dw.invariant.as_str()
                } else {
                    why.as_str()
                };
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Edit to `{norm_file}` re-introduces rejected value `{tok}` forbidden by active Decision-Why `{}`. Avoid `{tok}` because: {reason_txt} (Invariant: {}). Obey the invariant or supersede `{}` via `remember(..., supersedes=['...'])` with new verification proof.",
                    node.id, dw.invariant, node.id
                ));
            }
        }
    }
    None
}

fn check_counterfactual_rejected_alternatives_shell(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_disk_text: Option<&str>,
    shell_cmd: &str,
    cwd: &str,
) -> Option<String> {
    if shell_cmd.trim().is_empty() {
        return None;
    }
    let repo = RepoScope::new(cwd);
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            return Some(format!(
                "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to load superseded_node_ids for `{norm_file}` ({err}); failing closed."
            ));
        }
    };
    let mut handles = vec![format!("file:{norm_file}")];
    let cand_clean = candidate.trim().trim_start_matches("./").replace('\\', "/");
    if !cand_clean.is_empty() {
        push_unique(&mut handles, &format!("file:{cand_clean}"));
    }
    let mut seen_ids = HashSet::new();
    for h in handles {
        for id in storage.resolve_handle(&h).ids {
            if !seen_ids.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let node = match storage.get_node(&id) {
                Ok(Some(n)) => n,
                Ok(None) => continue,
                Err(err) => {
                    return Some(format!(
                        "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to read Decision-Why node `{id}` for `{norm_file}` ({err}); failing closed."
                    ));
                }
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            if !repo.matches(&node.tags) {
                continue;
            }
            if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
                && let Some((tok, why)) =
                    dw.check_counterfactual_violation_including_quotes(old_disk_text, shell_cmd)
            {
                let reason_txt = if why.trim().is_empty() {
                    dw.invariant.as_str()
                } else {
                    why.as_str()
                };
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Shell write to `{norm_file}` re-introduces rejected value `{tok}` forbidden by active Decision-Why `{}`. Avoid `{tok}` because: {reason_txt} (Invariant: {}).",
                    node.id, dw.invariant
                ));
            }
        }
    }
    None
}

type ProtectedFilesEntry = (
    Vec<String>,
    Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>>,
);

struct CachedDwFiles {
    log_head: u64,
    at: Instant,
    files: Vec<String>,
    matcher: Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>>,
}

fn build_protected_files_matcher(
    files: &[String],
) -> Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>> {
    let mut pat_set: Vec<(&str, u32)> = Vec::with_capacity(files.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(files.len());
    for (idx, pf) in files.iter().enumerate() {
        let Ok(pat_id) = u32::try_from(idx) else {
            break;
        };
        if !pf.is_empty() && seen.insert(pf.as_str()) {
            pat_set.push((pf.as_str(), pat_id));
        }
    }
    if pat_set.is_empty() {
        return None;
    }
    daachorse::DoubleArrayAhoCorasick::with_values(pat_set)
        .ok()
        .map(Arc::new)
}

fn compute_active_decision_why_files(storage: &Storage, repo: &RepoScope) -> Option<Vec<String>> {
    let retired = storage.superseded_node_ids().ok()?; // SILENT-OK: caller never caches None so transient read errors fail open only for zero retries
    let mut out = Vec::new();
    for id in storage.resolve_handle("has:decision-why").ids {
        if retired.contains(&id) {
            continue;
        }
        let Ok(Some(node)) = storage.get_node(&id) else {
            continue;
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        if !repo.matches(&node.tags) {
            continue;
        }
        for tag in &node.tags {
            if let Some(rel) = tag.strip_prefix("file:") {
                let clean = rel.trim().trim_start_matches("./").replace('\\', "/");
                if !clean.is_empty() && !out.iter().any(|x| x == &clean) {
                    out.push(clean);
                }
            }
        }
    }
    Some(out)
}

fn active_decision_why_cached_with_scope(
    storage: &Storage,
    repo: &RepoScope,
) -> ProtectedFilesEntry {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<(PathBuf, String), CachedDwFiles>>,
    > = std::sync::OnceLock::new();

    let log_head = crate::strata_memory::head_seq(storage);
    let cache_key = (storage.data_dir().to_path_buf(), repo.root_key().to_string());
    if let Some(head) = log_head {
        let guard = CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get(&cache_key)
            && entry.log_head == head
            && entry.at.elapsed() < OFFLINE_COPY_MAX_AGE
        {
            return (entry.files.clone(), entry.matcher.clone());
        }
    }
    let Some(files) = compute_active_decision_why_files(storage, repo) else {
        // Never cache a failed read: keep previous good cache entry if present, or return empty uncached.
        tracing::error!("active_decision_why_files failed to read superseded_node_ids; skipping cache insert");
        return (Vec::new(), None);
    };
    let matcher = build_protected_files_matcher(&files);
    if let Some(head) = log_head {
        let mut guard = CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(
            cache_key,
            CachedDwFiles {
                log_head: head,
                at: Instant::now(),
                files: files.clone(),
                matcher: matcher.clone(),
            },
        );
    }
    (files, matcher)
}

fn active_decision_why_cached(storage: &Storage, cwd: &str) -> ProtectedFilesEntry {
    let repo = RepoScope::new(cwd);
    active_decision_why_cached_with_scope(storage, &repo)
}

fn read_repo_file_text(rel_path: &str, cwd: &str) -> Option<String> {
    let base = find_git_root_for(cwd).unwrap_or_else(|| cwd.to_string());
    if base.trim().is_empty() {
        return None;
    }
    let full = Path::new(&base).join(rel_path);
    let meta = std::fs::metadata(&full).ok()?; // SILENT-OK: a missing file has no previous text
    if meta.len() > 2 * 1024 * 1024 {
        return None;
    }
    std::fs::read_to_string(&full).ok() // SILENT-OK: a missing file has no previous text
}

fn capture_effect_snapshots(ledger: &mut TurnLedger, storage: &Storage, cwd: &str) {
    const MAX_SNAP_BYTES: u64 = 2 * 1024 * 1024;
    let repo = RepoScope::new(cwd);
    let base = repo.raw_root().unwrap_or(cwd);
    if base.trim().is_empty() {
        return;
    }
    let (protected_files, _) = active_decision_why_cached_with_scope(storage, &repo);
    for rel in protected_files {
        let abs = Path::new(base).join(&rel);
        let Ok(meta) = std::fs::metadata(&abs) else {
            continue;
        };
        if !meta.is_file() || meta.len() > MAX_SNAP_BYTES {
            continue;
        }
        let file_len = meta.len();
        let file_mtime = meta.modified().ok();
        let fast_key = normalize_repo_tag_path(&abs.to_string_lossy());
        if file_mtime.is_some()
            && let Some(prev) = ledger.effect_snapshots.get(&fast_key)
            && prev.rel_path == rel
            && prev.file_len == file_len
            && prev.file_mtime == file_mtime
        {
            continue;
        }
        let Ok(bytes) = std::fs::read(&abs) else {
            continue;
        };
        let abs_key = canonical_abs_key(&abs);
        let blake3_hex = blake3::hash(&bytes).to_hex().to_string();
        ledger.effect_snapshots.insert(
            abs_key.clone(),
            FileEffectSnapshot {
                rel_path: rel,
                abs_path: abs_key,
                blake3_hex,
                bytes,
                file_len,
                file_mtime,
            },
        );
    }
}

/// Fast pure-Rust check via `gix` whether the worktree file bytes match the `HEAD` tree blob OID.
/// Returns `Some(true)` on exact match; `None` on error or mismatch so callers can fall back to `git diff`.
fn gix_file_matches_head(base: &str, rel: &str, abs: &Path) -> Option<bool> {
    let repo = gix::open(base).ok()?; // SILENT-OK: falls back to git diff below
    let head_tree = repo.head_tree().ok()?; // SILENT-OK: falls back to git diff below
    let entry = head_tree
        .lookup_entry_by_path(Path::new(rel))
        .ok()??; // SILENT-OK: falls back to git diff below
    let bytes = std::fs::read(abs).ok()?; // SILENT-OK: falls back to git diff below
    let oid = gix::objs::compute_hash(repo.object_hash(), gix::object::Kind::Blob, &bytes).ok()?; // SILENT-OK: falls back to git diff below
    (oid == entry.id().detach()).then_some(true)
}

/// True when the file is exactly what git has checked out and this session has not committed:
/// the value came from a branch switch, pull or the repo itself, not from the agent.
fn came_from_git(ledger: &TurnLedger, base: &str, rel: &str) -> bool {
    if !ledger.commits.is_empty() || !ledger.unreceipted.is_empty() {
        return false;
    }
    let abs = Path::new(base).join(rel);
    if gix_file_matches_head(base, rel, &abs) == Some(true) {
        return true;
    }
    std::process::Command::new("git")
        .args(["-C", base, "diff", "--quiet", "HEAD", "--", rel])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|st| st.success())
}

fn verify_effect_snapshots(
    ledger: &mut TurnLedger,
    storage: &Storage,
    cwd: &str,
    force_full_hash: bool,
) -> Vec<String> {
    const MAX_SNAP_BYTES: u64 = 2 * 1024 * 1024;
    let repo = RepoScope::new(cwd);
    let base = repo.raw_root().unwrap_or(cwd);
    if base.trim().is_empty() {
        return Vec::new();
    }
    let (protected_files, _) = active_decision_why_cached_with_scope(storage, &repo);
    let mut retired_cache: Option<HashSet<String>> = None;
    let mut alerts = Vec::new();
    for rel in protected_files {
        let abs = Path::new(base).join(&rel);
        let Ok(meta) = std::fs::metadata(&abs) else {
            continue;
        };
        if !meta.is_file() || meta.len() > MAX_SNAP_BYTES {
            continue;
        }
        let file_len = meta.len();
        let file_mtime = meta.modified().ok();
        let fast_key = normalize_repo_tag_path(&abs.to_string_lossy());
        if !force_full_hash
            && file_mtime.is_some()
            && let Some(prev) = ledger.effect_snapshots.get(&fast_key)
            && prev.rel_path == rel
            && prev.file_len == file_len
            && prev.file_mtime == file_mtime
            && !ledger
                .rejected_disk_debts
                .iter()
                .any(|(k, _)| k == &prev.abs_path)
        {
            continue;
        }
        let Ok(cur_bytes) = std::fs::read(&abs) else {
            continue;
        };
        let abs_key = canonical_abs_key(&abs);
        let cur_hex = blake3::hash(&cur_bytes).to_hex().to_string();
        let has_disk_debt = ledger
            .rejected_disk_debts
            .iter()
            .any(|(k, _)| k == &abs_key);
        let retired_ref = if retired_cache.is_none() {
            retired_cache = storage.superseded_node_ids().ok();
            retired_cache.as_ref()
        } else {
            retired_cache.as_ref()
        };
        let Some(prev_snap) = ledger.effect_snapshots.get(&abs_key).cloned() else {
            let cur_s = String::from_utf8_lossy(&cur_bytes);
            if check_counterfactual_rejected_alternatives_with_scope(
                storage,
                &rel,
                &rel,
                None,
                cur_s.trim(),
                &repo,
                retired_ref,
            )
            .is_some()
                && !came_from_git(ledger, base, &rel)
            {
                if !has_disk_debt {
                    ledger
                        .rejected_disk_debts
                        .push((abs_key.clone(), rel.clone()));
                }
            } else {
                ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
            }
            ledger.effect_snapshots.insert(
                abs_key.clone(),
                FileEffectSnapshot {
                    rel_path: rel,
                    abs_path: abs_key,
                    blake3_hex: cur_hex,
                    bytes: cur_bytes,
                    file_len,
                    file_mtime,
                },
            );
            continue;
        };
        if prev_snap.abs_path != abs_key {
            continue;
        }
        if prev_snap.blake3_hex == cur_hex {
            if let Some(slot) = ledger.effect_snapshots.get_mut(&abs_key) {
                slot.file_len = file_len;
                slot.file_mtime = file_mtime;
            }
            if has_disk_debt {
                let cur_s = String::from_utf8_lossy(&cur_bytes);
                if check_counterfactual_rejected_alternatives_with_scope(
                    storage,
                    &rel,
                    &rel,
                    None,
                    cur_s.trim(),
                    &repo,
                    retired_ref,
                )
                .is_none()
                {
                    ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
                }
            }
            continue;
        }
        push_unique(&mut ledger.edited, &rel);
        let old_s = String::from_utf8_lossy(&prev_snap.bytes);
        let new_s = String::from_utf8_lossy(&cur_bytes);
        if let Some(deny) = check_counterfactual_rejected_alternatives_with_scope(
            storage,
            &rel,
            &rel,
            Some(&old_s),
            new_s.trim(),
            &repo,
            retired_ref,
        ) {
            // Never write the user's file: the change may be their own work or a branch switch.
            // The debt holds Stop until the value is gone.
            if came_from_git(ledger, base, &rel) {
                ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
            } else {
                if !has_disk_debt {
                    ledger
                        .rejected_disk_debts
                        .push((abs_key.clone(), rel.clone()));
                }
                alerts.push(format!(
                    "Vestige Effect Gate [OP-REJECTED-ALT]: `{rel}` now contains a rejected value. Your file was not changed. Remove the value before finishing. {deny}"
                ));
            }
        } else if has_disk_debt
            && check_counterfactual_rejected_alternatives_with_scope(
                storage,
                &rel,
                &rel,
                None,
                new_s.trim(),
                &repo,
                retired_ref,
            )
            .is_none()
        {
            ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
        }
        ledger.effect_snapshots.insert(
            abs_key.clone(),
            FileEffectSnapshot {
                rel_path: rel,
                abs_path: abs_key,
                blake3_hex: cur_hex,
                bytes: cur_bytes,
                file_len,
                file_mtime,
            },
        );
    }
    alerts
}

fn is_shell_path_boundary(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'\'' | b'"' | b';' | b'|' | b'&' | b'(' | b')' | b'>' | b'<' | b',' | b'='
        )
}

fn is_known_script_or_file_writer_cmd(cmd: &super::shell_ast::ParsedCommand) -> bool {
    let Some(first) = cmd.words.first() else {
        return false;
    };
    let exe = super::shell_ast::exe_basename(first);
    match exe.as_str() {
        // `sed -n` and `sed 's/a/b/'` without `-i` only read/print to stdout; only `-i`/`--in-place` mutates files.
        "sed" => cmd.words.iter().skip(1).any(|a| {
            a == "-i" || a == "--in-place" || a.starts_with("-i") || a.starts_with("--in-place=")
        }),
        "perl" => cmd.words.iter().skip(1).any(|a| {
            a == "-i" || a == "-pi" || a.starts_with("-i") || a.starts_with("-pi") || a == "-e"
        }),
        "tee" | "patch" | "python" | "python3" | "py" | "node" | "ruby" | "set-content"
        | "out-file" | "add-content" | "pwsh" | "powershell" => true,
        _ => false,
    }
}

fn extract_shell_write_candidates_fast(
    cmd: &str,
    cwd: &str,
    protected_files: &[String],
    matcher: Option<&daachorse::DoubleArrayAhoCorasick<u32>>,
    repo_opt: Option<&RepoScope>,
) -> (Vec<String>, bool) {
    let analysis = super::shell_ast::analyze_shell(cmd);
    let mut targets = super::shell_ast::write_targets_from_analysis(&analysis);
    let has_ast_writer = analysis
        .simple_commands
        .iter()
        .any(is_known_script_or_file_writer_cmd);
    let has_shell_writer =
        !targets.is_empty() || analysis.parse_failed || analysis.has_dynamic_write || has_ast_writer;
    let mut hidden_var = false;
    if has_shell_writer {
        // Detect redirection or sed/perl/PowerShell/tee target hidden in a variable (`> "$f"`, `>$f`, `-Path $f`, `sed -i ... $f`).
        let toks: Vec<&str> = cmd.split_whitespace().collect();
        let is_var_ref = |raw: &str| -> bool {
            let c = raw.trim_matches(['"', '\'', ';', ')', '(', ',']);
            c.starts_with('$') || c.starts_with("${")
        };
        for tok in &toks {
            if let Some(pos) = tok.find('>') {
                let rhs = tok.get(pos + 1..).unwrap_or("").trim_start_matches(['>', '|', '&']);
                if !rhs.is_empty() && is_var_ref(rhs) {
                    hidden_var = true;
                }
            }
        }
        for w in toks.windows(2) {
            if let [op, arg] = w {
                let op_low = op.to_ascii_lowercase();
                if (matches!(
                    op_low.as_str(),
                    ">" | ">>" | ">|" | "1>" | "tee" | "-path" | "-literalpath" | "-filepath"
                ) || op.ends_with('>')
                    || op_low == "-i"
                    || op_low == "-pi")
                    && is_var_ref(arg)
                {
                    hidden_var = true;
                }
            }
        }
        for sc in &analysis.simple_commands {
            let Some(first) = sc.words.first() else {
                continue;
            };
            let exe = super::shell_ast::exe_basename(first);
            let is_inplace = match exe.as_str() {
                "sed" => sc.words.iter().skip(1).any(|a| {
                    a == "-i" || a == "--in-place" || a.starts_with("-i") || a.starts_with("--in-place=")
                }),
                "perl" => sc.words.iter().skip(1).any(|a| {
                    a == "-i" || a == "-pi" || a.starts_with("-i") || a.starts_with("-pi")
                }),
                _ => false,
            };
            if is_inplace
                && let Some(last) = sc.words.iter().skip(1).rev().find(|w| !w.starts_with('-'))
                && is_var_ref(last)
            {
                hidden_var = true;
            }
        }
        if !protected_files.is_empty() {
            let cmd_slash = cmd.replace('\\', "/");
            let bytes = cmd_slash.as_bytes();
            let owned_matcher;
            let ac = if let Some(m) = matcher {
                Some(m)
            } else {
                owned_matcher = build_protected_files_matcher(protected_files);
                owned_matcher.as_deref()
            };
            if let Some(ac) = ac {
                for m in ac.find_overlapping_iter(&cmd_slash) {
                    let start = m.start();
                    let end = m.end();
                    let left_ok = start == 0
                        || bytes
                            .get(start.saturating_sub(1))
                            .is_some_and(|&b| is_shell_path_boundary(b) || b == b'/');
                    let right_ok =
                        end == bytes.len() || bytes.get(end).is_some_and(|&b| is_shell_path_boundary(b));
                    if left_ok
                        && right_ok
                        && let Some(pf) = protected_files.get(m.value() as usize)
                        && !targets.iter().any(|x| x == pf)
                    {
                        targets.push(pf.clone());
                    }
                }
            }
            // Match cwd-relative suffixes when running a script writer from a subdirectory.
            let subdir_prefix = if cwd.trim().is_empty() {
                None
            } else {
                find_git_root_for(&canonicalize_deepest_path(cwd)).and_then(|root| {
                    let cwd_canon = canonicalize_deepest_path(cwd);
                    strip_dir_prefix_rel(&cwd_canon, &root).filter(|r| !r.is_empty())
                })
            };
            if let Some(prefix) = subdir_prefix {
                let pfx = format!("{}/", prefix.trim_end_matches('/'));
                let sub_pairs: Vec<(String, String)> = protected_files
                    .iter()
                    .filter_map(|pf| {
                        pf.strip_prefix(&pfx)
                            .filter(|s| !s.is_empty())
                            .map(|s| (s.to_string(), pf.clone()))
                    })
                    .collect();
                if !sub_pairs.is_empty() {
                    let sub_names: Vec<String> = sub_pairs.iter().map(|(s, _)| s.clone()).collect();
                    if let Some(sub_ac) = build_protected_files_matcher(&sub_names) {
                        for m in sub_ac.find_overlapping_iter(&cmd_slash) {
                            let start = m.start();
                            let end = m.end();
                            let left_ok = start == 0
                                || bytes
                                    .get(start.saturating_sub(1))
                                    .is_some_and(|&b| is_shell_path_boundary(b) || b == b'/');
                            let right_ok = end == bytes.len()
                                || bytes.get(end).is_some_and(|&b| is_shell_path_boundary(b));
                            if left_ok
                                && right_ok
                                && let Some((_, full_pf)) = sub_pairs.get(m.value() as usize)
                                && !targets.iter().any(|x| x == full_pf)
                            {
                                targets.push(full_pf.clone());
                            }
                        }
                    }
                }
            }
            // Only resolve tokens containing `..` (e.g., `src/sub/../file.rs`) through the filesystem.
            if cmd_slash.contains("..") {
                let owned_repo;
                let repo = if let Some(r) = repo_opt {
                    r
                } else {
                    owned_repo = RepoScope::new(cwd);
                    &owned_repo
                };
                let resolved_dotdot: HashSet<String> = cmd_slash
                    .split(|c: char| {
                        c.is_ascii_whitespace() || (c.is_ascii() && is_shell_path_boundary(c as u8))
                    })
                    .filter(|t| t.contains(".."))
                    .map(|t| repo.normalize_path(t.trim_start_matches("./"), cwd))
                    .filter(|t| !t.is_empty())
                    .collect();
                if !resolved_dotdot.is_empty() {
                    for pf in protected_files {
                        if !targets.iter().any(|x| x == pf) && resolved_dotdot.contains(pf) {
                            targets.push(pf.clone());
                        }
                    }
                }
            }
        }
    }
    (targets, hidden_var)
}

fn load_or_create_offline_key(rules_dir: &Path) -> Option<[u8; 32]> {
    if std::fs::create_dir_all(rules_dir).is_err() {
        return None;
    }
    let key_path = rules_dir.join("offline.key");
    match std::fs::read(&key_path) {
        Ok(b) if b.len() == 32 => {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&b);
            Some(arr)
        }
        _ => {
            let mut arr = [0u8; 32];
            if getrandom::fill(&mut arr).is_err() {
                return None;
            }
            if std::fs::write(&key_path, arr).is_err() {
                return None;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Err(err) =
                    std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))
                {
                    tracing::warn!(error = %err, "could not restrict the offline rules key to its owner");
                }
            }
            Some(arr)
        }
    }
}

pub fn sync_offline_rules_context_snapshot(storage: &Storage) {
    let rules_dir = storage.data_dir().join("rules");
    let Some(key_bytes) = load_or_create_offline_key(&rules_dir) else {
        return;
    };
    let items = crate::rules_hook::collect_authoritative_rules(storage, None);
    if let Err(err) = vestige_hook::rules::write_offline_rules_context_with_key(
        storage.data_dir(),
        &key_bytes,
        &items,
    ) {
        tracing::warn!(error = %err, "could not write the offline rules copy");
    }
}

pub fn sync_offline_lessons_snapshot(storage: &Storage) {
    sync_offline_rules_context_snapshot(storage);
    let data_dir = storage.data_dir();
    let rules_dir = data_dir.join("rules");
    let Some(key_bytes) = load_or_create_offline_key(&rules_dir) else {
        return;
    };
    let Ok(retired) = storage.superseded_node_ids() else {
        return;
    };
    let mut lessons = Vec::new();
    for id in storage.resolve_handle("has:decision-why").ids {
        if retired.contains(&id) {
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
        let rejected: Vec<Value> = dw
            .rejected_tokens()
            .into_iter()
            .map(|(tok, why)| json!({ "token": tok, "why": why }))
            .collect();
        if rejected.is_empty() {
            continue;
        }
        let repo_roots: Vec<String> = node
            .tags
            .iter()
            .filter_map(|t| t.strip_prefix("git-root:"))
            .map(normalize_repo_tag_path)
            .filter(|s| !s.is_empty())
            .collect();
        for tag in &node.tags {
            if let Some(rel) = tag.strip_prefix("file:") {
                let clean = rel.trim().trim_start_matches("./").replace('\\', "/");
                if !clean.is_empty() {
                    lessons.push(json!({
                        "id": node.id,
                        "file": clean,
                        "invariant": dw.invariant,
                        "rejected": rejected,
                        "repo_roots": repo_roots,
                    }));
                }
            }
        }
    }
    let lessons_val = Value::Array(lessons);
    let Ok(canonical_lessons) = serde_json::to_vec(&lessons_val) else {
        return;
    };
    let mac_hex = blake3::keyed_hash(&key_bytes, &canonical_lessons)
        .to_hex()
        .to_string();
    let envelope = json!({
        "version": 1u32,
        "mac_hex": mac_hex,
        "lessons": lessons_val,
    });
    if let Ok(encoded) = serde_json::to_vec_pretty(&envelope) {
        static SNAP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let nonce = SNAP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = rules_dir.join(format!(
            "offline_lessons.json.tmp.{}.{nonce}",
            std::process::id()
        ));
        let dest = rules_dir.join("offline_lessons.json");
        if std::fs::write(&tmp, &encoded).is_ok() {
            let mut replaced = false;
            let mut last_err = None;
            for attempt in 0..6u64 {
                match std::fs::rename(&tmp, &dest) {
                    Ok(()) => {
                        replaced = true;
                        break;
                    }
                    Err(err) => {
                        last_err = Some(err);
                        std::thread::sleep(std::time::Duration::from_millis(5 + attempt * 5));
                    }
                }
            }
            if !replaced {
                let _ = std::fs::remove_file(&tmp);
                if let Some(err) = last_err {
                    tracing::warn!(error = %err, "could not replace the offline lessons copy");
                }
            }
        }
    }
}

/// How old the offline copies may get with no write to the log: a lesson can start or stop being valid
/// by its dates alone.
const OFFLINE_COPY_MAX_AGE: std::time::Duration = std::time::Duration::from_mins(1);

/// What the offline copies of one store were last written from.
struct OfflineCopies {
    log_head: u64,
    files: Vec<Option<(u64, std::time::SystemTime)>>,
    at: Instant,
}

/// The size and time of each offline copy, so one that was edited, replaced or deleted is written again.
fn offline_copy_stamps(data_dir: &Path) -> Vec<Option<(u64, std::time::SystemTime)>> {
    ["offline_lessons.json", "rules_context.json", "offline.key"]
        .iter()
        .map(|name| {
            let meta = std::fs::metadata(data_dir.join("rules").join(name)).ok()?; // SILENT-OK: a missing copy is written again
            Some((meta.len(), meta.modified().ok()?)) // SILENT-OK: a copy with no readable time is written again
        })
        .collect()
}

/// Writes the offline copies only when they can differ from the ones on disk. This runs on every hook
/// call and every connection, and writing them reads every lesson and rule in the store: on a large
/// store that made each tool call wait for seconds.
fn refresh_offline_copies(storage: &Storage) {
    static WRITTEN: std::sync::OnceLock<std::sync::Mutex<HashMap<PathBuf, OfflineCopies>>> =
        std::sync::OnceLock::new();

    let data_dir = storage.data_dir();
    // Read before the copies are written: a save that lands meanwhile makes the next call write again
    let log_head = crate::strata_memory::head_seq(storage);
    let mut written = WRITTEN
        .get_or_init(std::sync::Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stamps = offline_copy_stamps(data_dir);
    if let (Some(head), Some(last)) = (log_head, written.get(data_dir))
        && last.log_head == head
        && last.at.elapsed() < OFFLINE_COPY_MAX_AGE
        && last.files == stamps
        && stamps.iter().all(Option::is_some)
    {
        return;
    }
    sync_offline_lessons_snapshot(storage);
    match log_head {
        Some(log_head) => {
            written.insert(
                data_dir.to_path_buf(),
                OfflineCopies {
                    log_head,
                    files: offline_copy_stamps(data_dir),
                    at: Instant::now(),
                },
            );
        }
        None => {
            written.remove(data_dir);
        }
    }
}

pub fn ensure_compiled_rules_bootstrapped(storage: &Storage) {
    static VERIFIED_SNAP: std::sync::OnceLock<
        std::sync::Mutex<HashMap<PathBuf, (u64, std::time::SystemTime)>>,
    > = std::sync::OnceLock::new();

    refresh_offline_copies(storage);
    let data_dir = storage.data_dir();
    let snap_path = vestige_hook::rules::rules_snapshot_path(data_dir);
    let snap_stamp = std::fs::metadata(&snap_path)
        .ok()
        .and_then(|m| Some((m.len(), m.modified().ok()?)));
    let snap_exists = snap_stamp.is_some() || snap_path.exists();
    if let Some(stamp) = snap_stamp {
        let verified = VERIFIED_SNAP
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if verified.get(data_dir) == Some(&stamp) {
            return;
        }
    }
    if snap_exists {
        match vestige_hook::rules::try_load_snapshot(data_dir) {
            Ok(Some(snap)) if snap.schema_version >= vestige_hook::rules::RULES_SCHEMA_VERSION => {
                if let Some(stamp) = snap_stamp {
                    VERIFIED_SNAP
                        .get_or_init(std::sync::Mutex::default)
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(data_dir.to_path_buf(), stamp);
                }
                return;
            }
            Ok(_) | Err(vestige_hook::rules::RuleStoreError::SchemaMismatch { .. }) => {
                VERIFIED_SNAP
                    .get_or_init(std::sync::Mutex::default)
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(data_dir);
            }
            Err(err) => {
                VERIFIED_SNAP
                    .get_or_init(std::sync::Mutex::default)
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(data_dir);
                let _ = vestige_hook::rules::preserve_corrupt_snapshot_copy(data_dir); // SILENT-OK: extra copy only; the rules are rebuilt from the signed log
                tracing::error!(error = %err, dir = %data_dir.display(), "compiled_rules.json corrupt during bootstrap; preserving bytes and rebuilding from Strata");
            }
        }
    } else {
        VERIFIED_SNAP
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(data_dir);
    }
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            tracing::error!(error = %err, "ensure_compiled_rules_bootstrapped aborted: superseded_node_ids failed");
            return;
        }
    };
    let all_nodes = match storage.get_all_nodes(i32::MAX, 0) {
        Ok(nodes) => nodes,
        Err(err) => {
            tracing::error!(error = %err, "ensure_compiled_rules_bootstrapped aborted: get_all_nodes failed");
            return;
        }
    };
    let mut live_ids: HashSet<String> = HashSet::new();
    let mut records: Vec<(String, String, String, Vec<String>, String, i64)> = Vec::new();
    for node in all_nodes {
        if !retired.contains(&node.id) && node.suppression_count == 0 && node.is_currently_valid() {
            live_ids.insert(node.id.clone());
            if !vestige_hook::rules::compile_memory_to_rules(
                &node.id,
                &node.content,
                &node.node_type,
                &node.tags,
                "user",
                node.created_at.timestamp_millis(),
            )
            .is_empty()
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
    }
    if (!records.is_empty() || snap_exists)
        && let Err(err) = vestige_hook::rules::bootstrap_snapshot_preserving_live(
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
            Some(&live_ids),
        )
    {
        tracing::error!(error = %err, dir = %data_dir.display(), "rulesBootstrapError: failed to bootstrap compiled rules snapshot");
    }
}

struct CachedEffectiveRules {
    stamps: Vec<Option<(u64, std::time::SystemTime)>>,
    engine: Option<Arc<vestige_hook::rules::RuleEngine>>,
}

fn extra_rule_data_dirs(primary_dir: &Path) -> Vec<PathBuf> {
    let mut extra_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for trimmed in raw.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(trimmed);
            if p != primary_dir && !extra_dirs.contains(&p) {
                extra_dirs.push(p);
            }
        }
    }
    extra_dirs
}

fn rule_dir_stamps(dirs: &[PathBuf]) -> Vec<Option<(u64, std::time::SystemTime)>> {
    dirs.iter()
        .map(|d| {
            let meta = std::fs::metadata(vestige_hook::rules::rules_snapshot_path(d)).ok()?; // SILENT-OK: missing snapshot forces reload
            Some((meta.len(), meta.modified().ok()?)) // SILENT-OK: unreadable mtime forces reload
        })
        .collect()
}

fn try_load_effective_rule_engine(
    primary_dir: &Path,
) -> Result<Option<Arc<vestige_hook::rules::RuleEngine>>, vestige_hook::rules::RuleStoreError> {
    static ENGINE_CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<Vec<PathBuf>, CachedEffectiveRules>>,
    > = std::sync::OnceLock::new();

    let mut dirs = Vec::with_capacity(2);
    dirs.push(primary_dir.to_path_buf());
    dirs.extend(extra_rule_data_dirs(primary_dir));
    let stamps = rule_dir_stamps(&dirs);
    let any_exists_without_stamp = dirs
        .iter()
        .zip(stamps.iter())
        .any(|(d, st)| st.is_none() && vestige_hook::rules::rules_snapshot_path(d).exists());
    if !any_exists_without_stamp {
        let cache = ENGINE_CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = cache.get(&dirs)
            && hit.stamps == stamps
        {
            return Ok(hit.engine.clone());
        }
    }
    let snap = try_load_effective_rules_snapshot(primary_dir)?;
    let engine = (!snap.rules.is_empty())
        .then(|| Arc::new(vestige_hook::rules::RuleEngine::new(&snap)));
    if !any_exists_without_stamp {
        ENGINE_CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                dirs,
                CachedEffectiveRules {
                    stamps,
                    engine: engine.clone(),
                },
            );
    }
    Ok(engine)
}

fn try_load_effective_rules_snapshot(
    primary_dir: &Path,
) -> Result<vestige_hook::rules::CompiledRuleSet, vestige_hook::rules::RuleStoreError> {
    let extra_dirs = extra_rule_data_dirs(primary_dir);
    match vestige_hook::rules::try_load_merged_snapshot(primary_dir, &extra_dirs) {
        Ok(set) => Ok(set),
        Err(err) => {
            if let Ok(Some(backup)) = vestige_hook::rules::try_load_last_good_snapshot(primary_dir)
            {
                tracing::error!(
                    error = %err,
                    dir = %primary_dir.display(),
                    "primary compiled_rules.json failed verification; serving signed last_good backup"
                );
                return Ok(backup);
            }
            Err(err)
        }
    }
}

#[allow(dead_code, reason = "kept for direct snapshot callers and parity with try_load_effective_rule_engine")]
fn load_effective_rules_snapshot(primary_dir: &Path) -> vestige_hook::rules::CompiledRuleSet {
    match try_load_effective_rules_snapshot(primary_dir) {
        Ok(rules) => rules,
        Err(err) => {
            tracing::error!(error = %err, "active rules could not be loaded");
            vestige_hook::rules::CompiledRuleSet::default()
        }
    }
}

fn debts(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let waivers = match vestige_hook::rules::waivers::load_active_waivers(storage.data_dir()) {
        Ok(w) => w,
        Err(err) => {
            reasons.push(format!("Turn blocked [OP-WAIVER-CORRUPT]: {err}"));
            Vec::new()
        }
    };
    if !inp.no_enforce && !inp.last_assistant_message.trim().is_empty() {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        match try_load_effective_rules_snapshot(storage.data_dir()) {
            Ok(snap) => {
                if !snap.rules.is_empty() {
                    let engine = vestige_hook::rules::RuleEngine::new(&snap);
                    for v in engine.evaluate_stop_message(&inp.last_assistant_message) {
                        if vestige_hook::rules::waivers::is_waived(
                            &waivers,
                            &[&v.rule_id, &v.source_memory_id],
                        ) {
                            continue;
                        }
                        let rule_full =
                            full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                        reasons.push(format!(
                            "Turn blocked [MEM-RULE {}]: {} (matched: `{}`). Rewrite before stopping. Only the owner can lift it.",
                            v.source_memory_id, rule_full, v.matched_snippet
                        ));
                    }
                }
            }
            Err(err) => {
                reasons.push(format!(
                    "Turn blocked [OP-RULES-CORRUPT]: failed to load compiled rules ({err})."
                ));
            }
        }
    }
    let agent = inp.agent.clone();
    let agent_key = if agent.is_empty() {
        "__main__".to_string()
    } else {
        agent.clone()
    };
    let (prev_blocks, stopped_debt_agents, edited_snap) = {
        let s = g.session(&inp.session);
        (
            s.ledger
                .agent_stop_blocks
                .get(&agent_key)
                .copied()
                .unwrap_or(0),
            s.ledger.subagent_stopped_with_debt.clone(),
            s.ledger.edited.clone(),
        )
    };
    let matches_agent = |u_agent: &str| {
        u_agent == agent || (agent.is_empty() && stopped_debt_agents.iter().any(|a| a == u_agent))
    };
    let mut unpaired_items: Vec<Unpaired> = g
        .session(&inp.session)
        .ledger
        .unpaired
        .iter()
        .filter(|u| matches_agent(&u.agent))
        // Only a failed test or build has a passing rerun that can clear it.
        .filter(|u| {
            is_test_execution_command(&u.command) || is_build_or_test_verification_cmd(&u.command)
        })
        .cloned()
        .collect();
    if prev_blocks >= 2 {
        for u in &mut unpaired_items {
            if !u.last_error.is_empty() {
                let wider = collect_rsb_cause_ids(
                    storage,
                    "",
                    &u.command,
                    &u.last_error,
                    &inp.cwd,
                    &edited_snap,
                    100,
                );
                for cid in wider {
                    if !u.cause_ids.contains(&cid) {
                        u.cause_ids.push(cid);
                    }
                }
            }
        }
    }
    let grounded_idk = matches!(inp.event.as_str(), "Stop" | "SubagentStop")
        && is_grounded_idk_report(&inp.last_assistant_message);
    if !grounded_idk {
        let mut seen_unpaired = HashSet::new();
        for u in &mut unpaired_items {
            let cmd_display = if u.command.is_empty() {
                u.sig.clone()
            } else {
                u.command.clone()
            };
            let waive_id = vestige_hook::rules::waivers::short_waiver_id("fail", &u.sig);
            if vestige_hook::rules::waivers::is_waived(&waivers, &[&waive_id, &u.sig, &cmd_display])
            {
                continue;
            }
            let mut block_msg = format!(
                "Turn blocked: {cmd_display} exited {} and has no passing rerun [waive:{waive_id}]. Fix it, then rerun exactly: `{cmd_display}`",
                u.exit_code
            );
            if !seen_unpaired.insert(block_msg.clone()) {
                continue;
            }
            let mut cause_lines: Vec<String> = Vec::new();
            let display_ids: Vec<String> = if prev_blocks >= 2 {
                let unseen: Vec<String> = u
                    .cause_ids
                    .iter()
                    .filter(|cid| !u.shown_cause_ids.contains(cid))
                    .cloned()
                    .collect();
                if unseen.is_empty() {
                    u.cause_ids.clone()
                } else {
                    unseen
                }
            } else {
                u.cause_ids.clone()
            };
            for cid in &display_ids {
                if let Some(detail) = format_rsb_cause_detail(storage.as_ref(), cid) {
                    if !u.shown_cause_ids.contains(cid) {
                        u.shown_cause_ids.push(cid.clone());
                    }
                    cause_lines.push(detail);
                }
            }
            if cause_lines.is_empty() {
                block_msg.push_str(" RSB trace found no prior causal memory for this failure; ask the owner for guidance.");
            } else {
                block_msg.push('\n');
                block_msg.push_str(&cause_lines.join("\n"));
            }
            reasons.push(block_msg);
        }
        if !unpaired_items.is_empty() {
            let s = g.session(&inp.session);
            for upd in unpaired_items {
                if let Some(slot) = s
                    .ledger
                    .unpaired
                    .iter_mut()
                    .find(|cur| cur.sig == upd.sig && cur.agent == upd.agent)
                {
                    slot.cause_ids = upd.cause_ids;
                    slot.shown_cause_ids = upd.shown_cause_ids;
                }
            }
        }
    }
    settle_from_store(g, &inp.session, &inp.cwd, storage);
    let (shas, gaps, commits_snap, gates_snap) = {
        let s = g.session(&inp.session);
        (
            s.ledger.unreceipted.clone(),
            s.ledger.receipt_gaps.clone(),
            s.ledger.commits.clone(),
            s.ledger.gates.clone(),
        )
    };
    for sha in shas {
        if vestige_hook::rules::waivers::is_waived(&waivers, &[&sha]) {
            continue;
        }
        let repo_root = if inp.cwd.trim().is_empty() {
            ".".to_string()
        } else {
            find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
        };
        let facts_opt = commits_snap
            .iter()
            .find(|c| c.sha.eq_ignore_ascii_case(&sha))
            .cloned()
            .or_else(|| {
                (!inp.cwd.trim().is_empty())
                    .then(|| crate::commit_receipt::read(Path::new(&repo_root), &sha))
                    .flatten()
            });
        let commit_call_suffix = {
            let (files_vec, file_ranges, parents_str, branch_str, author_str) =
                if let Some(ref facts) = facts_opt {
                    let fvec: Vec<String> = facts.files.iter().map(|f| f.path.clone()).collect();
                    let franges: Vec<String> = facts
                        .file_lines()
                        .into_iter()
                        .map(|l| if l.contains(':') { l } else { format!("{l}:1") })
                        .collect();
                    let pstr = if facts.parents.is_empty() {
                        "none".to_string()
                    } else {
                        facts.parents.join(", ")
                    };
                    let bstr = facts.branch.clone().unwrap_or_else(|| "HEAD".to_string());
                    let astr = if facts.author.trim().is_empty() {
                        "author".to_string()
                    } else {
                        facts.author.clone()
                    };
                    (fvec, franges, pstr, bstr, astr)
                } else {
                    (
                        Vec::new(),
                        Vec::new(),
                        "none".to_string(),
                        "HEAD".to_string(),
                        "author".to_string(),
                    )
                };
            let file_refs: Vec<&str> = files_vec.iter().map(String::as_str).collect();
            let gates_str = if gates_snap.is_empty() {
                "none".to_string()
            } else {
                gates_snap.join(", ")
            };
            let ranges_str = if file_ranges.is_empty() {
                "no file diffs".to_string()
            } else {
                file_ranges.join(", ")
            };
            let content = format!(
                "Recorded commit {sha} (parent: {parents_str}; branch: {branch_str}; author: {author_str}) updating {ranges_str}; gates: {gates_str}."
            );
            let tags = vec![format!("commit:{sha}"), "code-change".to_string()];
            let link_id = find_real_link_id(storage.as_ref(), &file_refs, Some(&sha));
            let ready_json = build_ready_remember_call_json(
                &repo_root,
                &files_vec,
                &content,
                &tags,
                link_id.as_deref(),
            );
            format!(" Call: remember({ready_json})")
        };
        match gaps.iter().find(|(s, _)| s.eq_ignore_ascii_case(&sha)) {
            Some((_, missing)) => reasons.push(format!(
                "Turn blocked: the receipt for git commit {sha} leaves out {}.{commit_call_suffix}",
                missing.join(", ")
            )),
            None => reasons.push(format!(
                "Turn blocked: git commit {sha} has no receipt naming that SHA (RULE 6: SHA, parent, branch, author, files with git diff -U0 ranges, gate output).{commit_call_suffix}"
            )),
        }
    }
    let held = held_ids(g, &inp.session, &inp.agent);
    let (known_repo_files, touched_repo_roots): (Vec<String>, Vec<String>) = {
        let s = g.session(&inp.session);
        (
            s.ledger
                .edited
                .iter()
                .chain(s.ledger.fenced_files.iter())
                .cloned()
                .collect(),
            s.ledger.touched_repo_roots.clone(),
        )
    };
    reasons.extend(citation_reasons(
        storage,
        &g.p.retired,
        &held,
        &known_repo_files,
        &touched_repo_roots,
        inp,
        probes,
    ));
    if !inp.no_enforce
        && !inp.cwd.is_empty()
        && matches!(inp.event.as_str(), "Stop" | "SubagentStop")
    {
        let (reverted, disk_debts) = {
            let s = g.session(&inp.session);
            let rev = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, true);
            (rev, s.ledger.rejected_disk_debts.clone())
        };
        reasons.extend(reverted);
        let mut remaining_disk_debts = Vec::new();
        let disk_base = find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone());
        for (abs_key, rel) in disk_debts {
            let disk_waive_id = vestige_hook::rules::waivers::short_waiver_id("disk", &rel);
            if vestige_hook::rules::waivers::is_waived(&waivers, &[&disk_waive_id, &rel]) {
                continue;
            }
            let full = Path::new(&disk_base).join(&rel);
            let full_key = canonical_abs_key(&full);
            if full_key != abs_key {
                remaining_disk_debts.push((abs_key, rel));
                continue;
            }
            if let Ok(disk_bytes) = std::fs::read(&full) {
                let disk_s = String::from_utf8_lossy(&disk_bytes);
                if let Some(deny) = check_counterfactual_rejected_alternatives(
                    storage.as_ref(),
                    &rel,
                    &rel,
                    None,
                    Some(&disk_s),
                    &inp.cwd,
                ) {
                    reasons.push(format!(
                        "Turn blocked [OP-REJECTED-ALT-DEBT]: `{rel}` on disk contains a rejected value forbidden by an active lesson [waive:{disk_waive_id}]. Remove the rejected value or supersede the lesson before stopping. {deny}"
                    ));
                    remaining_disk_debts.push((abs_key, rel));
                }
            }
        }
        g.session(&inp.session).ledger.rejected_disk_debts = remaining_disk_debts;
    }
    let (edited, saved, gates, last_prompt) = {
        let s = g.session(&inp.session);
        (
            s.ledger.edited.clone(),
            s.ledger.saved.clone(),
            s.ledger.gates.clone(),
            s.ledger.last_prompt.clone(),
        )
    };
    if !inp.no_enforce && matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let unsaved: Vec<&str> = edited
            .iter()
            .map(String::as_str)
            .filter(|path| !saved.iter().any(|sv| path_matches_covered(path, sv)))
            .filter(|path| {
                let wid = vestige_hook::rules::waivers::short_waiver_id("edit", path);
                !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, path])
            })
            .collect();
        if !unsaved.is_empty() {
            let wid = vestige_hook::rules::waivers::short_waiver_id("edit", &unsaved.join(","));
            let repo_root = if inp.cwd.trim().is_empty() {
                ".".to_string()
            } else {
                find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
            };
            let files_vec: Vec<String> = unsaved.iter().map(|s| (*s).to_string()).collect();
            let anchors: Vec<String> = files_vec
                .iter()
                .map(|f| {
                    if f.contains(':') {
                        f.clone()
                    } else {
                        format!("{f}:1")
                    }
                })
                .collect();
            let content = format!(
                "Updated {} to record what changed and why.",
                anchors.join(", ")
            );
            let tags = vec!["code-change".to_string()];
            let link_id = find_real_link_id(storage.as_ref(), &unsaved, None);
            let ready_json = build_ready_remember_call_json(
                &repo_root,
                &files_vec,
                &content,
                &tags,
                link_id.as_deref(),
            );
            reasons.push(format!(
                "Turn blocked [UNSAVED-EDITS]: edited {} without a matching remember(...) receipt [waive:{wid}]. Call: remember({ready_json})",
                unsaved.join(", ")
            ));
        }
        if !grounded_idk {
            let (researched_items, research_saved) = {
                let s = g.session(&inp.session);
                (s.ledger.researched.clone(), s.ledger.research_saved)
            };
            if !researched_items.is_empty() && !research_saved {
                let joined = researched_items.join(", ");
                let wid = vestige_hook::rules::waivers::short_waiver_id("research", &joined);
                if !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, "research"]) {
                    let ready_json = serde_json::to_string(&json!({
                        "action": "save",
                        "node_type": "fact",
                        "tags": ["research"],
                        "content": format!("Recorded research findings from {joined} so future agents start with the answer."),
                        "evidence": "Summarize the verified source or finding",
                        "implication": "State how this changes future work"
                    }))
                    .unwrap_or_else(|_| "{}".to_string());
                    reasons.push(format!(
                        "Turn blocked [UNSAVED-RESEARCH]: researched {joined} without saving what you learned via remember(...) [waive:{wid}]. Call: remember({ready_json})"
                    ));
                }
            }
        }
    }
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let retired_ids = storage.superseded_node_ids().unwrap_or_default();
        let s = g.session(&inp.session);
        if !s.ledger.quarantined_subagent_ids.is_empty() {
            s.ledger.quarantined_subagent_ids.retain(|qid| {
                if !is_memory_id(qid) {
                    return true;
                }
                let retired_or_suppressed = retired_ids.contains(qid)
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
                if retired_or_suppressed {
                    return false;
                }
                !storage
                    .get_connections_for_memory(qid)
                    .unwrap_or_default()
                    .iter()
                    .any(|e| {
                        (e.source_id == *qid && e.link_type == "closed_by")
                            || (e.target_id == *qid
                                && matches!(e.link_type.as_str(), "closes" | "supersedes"))
                    })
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

pub(super) fn apply_valve(blocks: u32, reasons: &[String]) -> (Option<String>, u32, bool) {
    if reasons.is_empty() {
        return (None, blocks, false);
    }
    let next = blocks.saturating_add(1);
    let mut out = format!("Stop block #{next} | Open debts ({}):", reasons.len());
    for (idx, reason) in reasons.iter().enumerate() {
        let _ = // SILENT-OK: writing to a String cannot fail
            std::fmt::Write::write_fmt(&mut out, format_args!("\n{}. {}", idx + 1, reason.trim()));
    }
    out.push_str("\nTake the next step now.");
    (Some(out), next, false)
}

fn citation_reasons(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    held: &HashSet<String>,
    known_repo_files: &[String],
    touched_repo_roots: &[String],
    inp: &Input,
    probes: &ExternalProbes,
) -> Vec<String> {
    let text = &inp.last_assistant_message;
    if text.is_empty() {
        return Vec::new();
    }
    let handles = memory_handles(text);
    let mut reasons = Vec::new();
    if !handles.is_empty() {
        match SupersessionIndex::load(storage) {
            Ok(sup) => {
                for handle in handles {
                    reasons.extend(memory_reason_with_index(
                        storage, retired, &handle, held, &sup,
                    ));
                    if reasons.len() >= 8 {
                        break;
                    }
                }
            }
            Err(err) => {
                reasons.push(format!(
                    "Turn blocked [OP-STORAGE-ERR]: failed to verify cited memory handles ({err})."
                ));
            }
        }
    }
    for sha in &probes.missing_commits {
        reasons.push(format!(
            "Turn blocked: commit {sha} is not in this repository."
        ));
    }
    let mut known_repo_roots: Vec<String> = known_repo_files
        .iter()
        .filter_map(|p| {
            let norm = p.replace('\\', "/");
            (norm.starts_with('/') || has_win_drive_prefix(&norm))
                .then(|| find_git_root_for(&canonicalize_deepest_path(&norm)))
                .flatten()
        })
        .collect();
    for root in touched_repo_roots {
        push_unique(&mut known_repo_roots, root);
    }
    for path in &probes.missing_files {
        let clean = strip_file_line_col_suffix(path.trim()).replace('\\', "/");
        if known_repo_files
            .iter()
            .any(|k| k == &clean || k.ends_with(&format!("/{clean}")))
            || known_repo_roots
                .iter()
                .any(|root| Path::new(root).join(&clean).exists())
        {
            continue;
        }
        reasons.push(format!("Turn blocked: file {path} is not on disk."));
    }
    reasons.truncate(8);
    reasons
}

fn memory_reason_with_index(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    handle: &str,
    _held: &HashSet<String>,
    sup: &SupersessionIndex,
) -> Vec<String> {
    let id = match classify_handle_with_index(storage, retired, handle, sup) {
        HandleDisposition::Replaced(named) => {
            return vec![format!("Turn blocked: {handle} was replaced by {named}.")];
        }
        HandleDisposition::Suppressed => {
            return vec![format!("Turn blocked: {handle} is suppressed.")];
        }
        HandleDisposition::Missing => {
            return vec![format!("Turn blocked: {handle} is missing.")];
        }
        HandleDisposition::Live(id) => id,
    };
    if let Some(node) = storage.get_node(&id).ok().flatten()
        && node.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("unverified")
                || t.eq_ignore_ascii_case("quarantined")
                || t == "unverified-receipt"
        })
        && claim_state(storage, &id) == Claim::Unverified
    {
        return vec![format!(
            "Turn blocked: decision {id} has no execution receipt; it is an unverified claim."
        )];
    }
    Vec::new()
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
    if node.node_type != "decision" && !node.tags.iter().any(|t| t == "decision") {
        return Claim::NotADecision;
    }
    if has_execution_receipt(storage, &node) {
        Claim::Verified
    } else {
        Claim::Unverified
    }
}

fn has_execution_receipt(storage: &Arc<Storage>, node: &vestige_core::KnowledgeNode) -> bool {
    for tag in &node.tags {
        if tag == "reflex-witness" || tag.starts_with("tree-") {
            return true;
        }
        if let Some(rest) = tag.strip_prefix("execution-receipt:").map(str::trim)
            && !rest.is_empty()
            && rest != node.id
        {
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
                (ids.len() == 1)
                    .then(|| ids.first())
                    .flatten()
                    .and_then(|id| storage.get_node(id).ok().flatten())
            });
            if let Some(rnode) = resolved_node
                && rnode.id != node.id
                && !rnode
                    .tags
                    .iter()
                    .any(|t| t.starts_with("fail-") || t == "unverified-receipt")
                && rnode.tags.iter().any(|t| {
                    matches!(
                        t.as_str(),
                        "witness"
                            | "vestige-witness"
                            | "reflex-witness"
                            | "commit-receipt"
                            | "commit-receipt-auto"
                    ) || t.starts_with("tree-")
                })
            {
                return true;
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
        if let Some(peer) = storage.get_node(other).ok().flatten()
            && peer.tags.iter().any(|t| {
                t == "reflex-witness" || t.starts_with("tree-") || t.starts_with("op-receipt-")
            })
        {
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
    fn load(storage: &Arc<Storage>) -> Result<Self, String> {
        let pairs = storage.supersession_pairs().map_err(|err| {
            tracing::error!(error = %err, "SupersessionIndex::load failed on supersession_pairs");
            format!("supersession_pairs: {err}")
        })?;
        let mut next_by_old = HashMap::with_capacity(pairs.len());
        for (old, new) in pairs {
            next_by_old.entry(old).or_insert(new);
        }
        let superseded = storage.superseded_node_ids().map_err(|err| {
            tracing::error!(error = %err, "SupersessionIndex::load failed on superseded_node_ids");
            format!("superseded_node_ids: {err}")
        })?;
        Ok(Self {
            next_by_old,
            superseded,
        })
    }
}

fn classify_handle_with_index(
    storage: &Arc<Storage>,
    retired: &[super::stale::Retirement],
    handle: &str,
    sup: &SupersessionIndex,
) -> HandleDisposition {
    let pair_map = &sup.next_by_old;
    let superseded = &sup.superseded;
    if handle.starts_with("eff-")
        && storage.get_receipt(handle).ok().flatten().is_some()
    {
        return HandleDisposition::Live(handle.to_string());
    }
    let edge_successor = |target: &str| -> Option<String> {
        storage
            .get_connections_for_memory(target)
            .unwrap_or_default()
            .into_iter()
            .find_map(|edge| {
                (edge.link_type == "supersedes"
                    && edge.target_id == target
                    && edge.source_id != target
                    && !superseded.contains(&edge.source_id)
                    && storage.resolve_handle(&edge.source_id).ids.len() == 1)
                    .then_some(edge.source_id)
            })
    };

    let start = if superseded.contains(handle) || pair_map.contains_key(handle) {
        Some(handle.to_string())
    } else {
        match storage.resolve_handle(handle).ids.as_slice() {
            [single] => Some(single.clone()),
            _ => None,
        }
    };

    if let Some(id) = start {
        if superseded.contains(&id) || pair_map.contains_key(id.as_str()) {
            let mut cur = id.clone();
            let mut visited = HashSet::from([cur.clone()]);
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
            if let Some(succ) = edge_successor(&id) {
                return HandleDisposition::Replaced(succ);
            }
            return HandleDisposition::Suppressed;
        }
        if let Some(succ) = edge_successor(&id) {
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
) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            let link_kind_is_mutation = map
                .get("kind")
                .and_then(Value::as_str)
                .is_some_and(|k| matches!(k, "supersedes" | "closes"));
            for (k, v) in map.iter_mut() {
                if link_kind_is_mutation && k == "to" {
                    continue;
                }
                swap_handle_keys(v, Some(k.as_str()), storage, sup, swapped)?;
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                swap_handle_keys(item, parent_key, storage, sup, swapped)?;
            }
        }
        Value::String(s) if parent_key.is_some_and(|k| HANDLE_KEYS.contains(&k)) => {
            let handles = memory_handles(s);
            if handles.is_empty() {
                return Ok(());
            }
            if sup.is_none() {
                *sup = Some(SupersessionIndex::load(storage)?);
            }
            let Some(sup_ref) = sup.as_ref() else {
                return Ok(());
            };
            for handle in handles {
                if let Some(successor) = successor_of(storage, &handle, sup_ref)
                    && !successor.is_empty()
                    && successor != handle
                    && s.as_str() == handle
                {
                    s.clone_from(&successor);
                    push_unique(swapped, &format!("{handle} -> {successor}"));
                    break;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn swap_replaced(inp: &Input, storage: &Arc<Storage>) -> Option<(Value, String)> {
    let leaf = tool_leaf(&inp.tool);
    if !matches!(
        leaf,
        "remember" | "curate" | "memory" | "smart_ingest" | "ghostlink"
    ) || !inp.tool_input.is_object()
    {
        return None;
    }
    if leaf == "curate"
        && matches!(
            v_str(&inp.tool_input, &["action"]).unwrap_or(""),
            "suppress" | "edit" | "supersede" | "close" | "retire"
        )
    {
        return None;
    }
    let mut updated = inp.tool_input.clone();
    let mut swapped = Vec::new();
    let mut sup = None;
    if let Err(err) = swap_handle_keys(&mut updated, None, storage, &mut sup, &mut swapped) {
        tracing::warn!(error = %err, "swap_replaced skipped due to supersession index error");
        return None;
    }
    (!swapped.is_empty()).then(|| {
        (
            updated,
            format!(
                "Vestige ledger: replaced id swapped for its successor ({}).",
                swapped.join(", ")
            ),
        )
    })
}

fn path_matches_covered(edited: &str, covered: &str) -> bool {
    if covered == edited {
        return true;
    }
    (covered.contains('/') && edited.ends_with(&format!("/{covered}")))
        || (edited.contains('/') && covered.ends_with(&format!("/{edited}")))
}

fn is_memory_write(inp: &Input) -> bool {
    let action = v_str(&inp.tool_input, &["action"]).unwrap_or("save");
    match tool_leaf(&inp.tool) {
        "remember" => {
            (action.is_empty() || action.eq_ignore_ascii_case("save"))
                && receipt_present(&inp.tool_response)
        }
        "curate" => matches!(action, "edit" | "supersede") && receipt_present(&inp.tool_response),
        _ => false,
    }
}

fn obj_covers_research(obj: &serde_json::Map<String, Value>) -> bool {
    obj.get("tags")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(Value::as_str).any(|t| {
                matches!(
                    t.trim().to_ascii_lowercase().as_str(),
                    "research" | "finding" | "web-research"
                )
            })
        })
}

fn memory_write_covers_research(tool_input: &Value) -> bool {
    let Some(obj) = tool_input.as_object() else {
        return false;
    };
    if obj.is_empty() {
        return false;
    }
    obj_covers_research(obj)
        || obj
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(Value::as_object)
                    .any(obj_covers_research)
            })
}

fn extract_remember_covered_files(tool_input: &Value, cwd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_raw = |raw: &str| {
        let trimmed = raw.trim();
        let stripped = trimmed
            .strip_prefix("file:")
            .or_else(|| trimmed.strip_prefix("FILE:"))
            .unwrap_or(trimmed);
        let before_sym = stripped.split("::").next().unwrap_or(stripped);
        let parsed = vestige_core::codebase::AnchorDraft::parse(before_sym);
        push_unique(&mut out, &normalize_repo_path(&parsed.file_path, cwd));
    };
    let collect_obj = |obj: &serde_json::Map<String, Value>, push: &mut dyn FnMut(&str)| {
        if let Some(arr) = obj.get("files").and_then(Value::as_array) {
            arr.iter().filter_map(Value::as_str).for_each(&mut *push);
        }
        if let Some(arr) = obj.get("tags").and_then(Value::as_array) {
            for t in arr.iter().filter_map(Value::as_str) {
                if t.starts_with("file:") || t.contains('/') {
                    push(t);
                }
            }
        }
        if let Some(content) = obj.get("content").and_then(Value::as_str) {
            for fh in file_handles(content) {
                push(&fh);
            }
        }
    };
    if let Some(obj) = tool_input.as_object() {
        collect_obj(obj, &mut push_raw);
        if let Some(items) = obj.get("items").and_then(Value::as_array) {
            for it in items.iter().filter_map(Value::as_object) {
                collect_obj(it, &mut push_raw);
            }
        }
    }
    out
}

fn is_git_commit(command: &str) -> bool {
    super::shell_ast::is_git_commit_ast(command)
}

fn is_git_history_write(command: &str) -> bool {
    super::shell_ast::is_git_history_write_ast(command)
}

fn detect_shell_control_or_git_bypass(command: &str) -> Option<String> {
    super::shell_ast::detect_git_or_control_bypass_ast(command)
}

fn receipt_present(v: &Value) -> bool {
    v_str(v, &["nodeId"]).is_some_and(is_memory_id)
        || v.get("results")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                rows.iter()
                    .any(|row| v_str(row, &["nodeId"]).is_some_and(is_memory_id))
            })
}

fn is_prove(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "causal_walk" | "prove")
        && v_str(&inp.tool_input, &["action"]) == Some("prove")
}

fn is_causal_walk_fence(inp: &Input) -> bool {
    if tool_leaf(&inp.tool) != "causal_walk" {
        return false;
    }
    inp.tool_input
        .get("action")
        .and_then(Value::as_str)
        .is_some_and(|a| a.eq_ignore_ascii_case("fence"))
}

fn is_causal_walk_tool(inp: &Input) -> bool {
    tool_leaf(&inp.tool).eq_ignore_ascii_case("causal_walk")
}

fn causal_walk_response_is_empty(resp: &Value) -> bool {
    fn inspect_obj(v: &Value) -> Option<bool> {
        const NON_EMPTY_ARRAY_KEYS: &[&str] =
            &["causes", "lessons", "nodes", "matches", "hits", "results"];
        let obj = v.as_object()?;
        if let Some(sc) = obj.get("structuredContent")
            && let Some(decided) = inspect_obj(sc)
        {
            return Some(decided);
        }
        let mut saw_known_array = false;
        for k in NON_EMPTY_ARRAY_KEYS {
            if let Some(arr) = obj.get(*k).and_then(Value::as_array) {
                saw_known_array = true;
                if !arr.is_empty() {
                    return Some(false);
                }
            }
        }
        if let Some(status) = obj.get("status").and_then(Value::as_str)
            && matches!(status, "no_causes" | "needs_report" | "empty")
        {
            return Some(true);
        }
        if saw_known_array {
            return Some(true);
        }
        if let Some(eb) = obj.get("empty_because").and_then(Value::as_str)
            && !eb.trim().is_empty()
        {
            return Some(true);
        }
        if let Some(arr) = obj.get("content").and_then(Value::as_array) {
            for item in arr {
                if let Some(txt) = item.get("text").and_then(Value::as_str) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(txt)
                        && let Some(decided) = inspect_obj(&parsed)
                    {
                        return Some(decided);
                    }
                    let low = txt.to_ascii_lowercase();
                    if low.contains("no_causes") || low.contains("no recorded") {
                        return Some(true);
                    }
                }
            }
        }
        None
    }

    if let Some(decided) = inspect_obj(resp) {
        return decided;
    }
    if let Some(txt) = resp.as_str() {
        if let Ok(parsed) = serde_json::from_str::<Value>(txt)
            && let Some(decided) = inspect_obj(&parsed)
        {
            return decided;
        }
        let low = txt.to_ascii_lowercase();
        return low.contains("no_causes") || low.contains("no recorded");
    }
    false
}

fn is_external_research_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
            | "agent"
            | "task"
            | "invoke_subagent"
    )
}

fn is_subagent_spawn_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "agent" | "task" | "invoke_subagent"
    )
}

fn is_async_subagent_launch(inp: &Input) -> bool {
    let leaf = tool_leaf(&inp.tool).to_ascii_lowercase();
    if leaf == "invoke_subagent" {
        return true;
    }
    if !matches!(leaf.as_str(), "agent" | "task") {
        return false;
    }
    if inp.tool_input.get("run_in_background").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    let resp = inp.tool_response.to_string();
    resp.contains("Created the following subagent")
        || resp.contains("will send you a message when it has completed")
}

fn parse_subagent_cap_in_text(text: &str) -> Option<u32> {
    let norm = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let mut best: Option<u32> = None;
    let mut record = |n: u32| {
        best = Some(best.map_or(n, |cur| cur.min(n)));
    };
    for prefix in ["max-subagents ", "max subagents "] {
        let mut rest = norm.as_str();
        while let Some((_, after)) = rest.split_once(prefix) {
            if let Some(tok) = after.split_whitespace().next() {
                let clean = tok.trim_matches(|c: char| !c.is_ascii_digit());
                if let Ok(n) = clean.parse::<u32>() {
                    record(n);
                }
            }
            rest = after;
        }
    }
    for prefix in ["at most ", "never launch more than "] {
        let mut rest = norm.as_str();
        while let Some((_, after)) = rest.split_once(prefix) {
            let mut words = after.split_whitespace();
            if let (Some(num_tok), Some(unit_tok)) = (words.next(), words.next()) {
                let clean_num = num_tok.trim_matches(|c: char| !c.is_ascii_digit());
                let clean_unit = unit_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                if (clean_unit.starts_with("subagent") || clean_unit.starts_with("agent"))
                    && let Ok(n) = clean_num.parse::<u32>()
                {
                    record(n);
                }
            }
            rest = after;
        }
    }
    best
}

fn resolve_owner_subagent_limit(storage: &Storage, cwd: &str) -> Option<u32> {
    if let Ok(raw) = std::env::var("VESTIGE_MAX_SUBAGENTS")
        && let Ok(n) = raw.trim().parse::<u32>()
    {
        return Some(n);
    }
    let repo = RepoScope::new(cwd);
    let retired = storage.superseded_node_ids().unwrap_or_default();
    let mut seen = HashSet::new();
    let mut best: Option<u32> = None;
    for tag in [
        "owner-directive",
        "owner",
        "owner-rule",
        "hard-constraint",
        "standing-rule",
        "pinned",
    ] {
        for id in storage.resolve_handle(tag).ids {
            if !seen.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0
                || !node.is_currently_valid()
                || !repo.matches(&node.tags)
                || vestige_hook::rules::is_unapproved_proposal(&node.tags)
            {
                continue;
            }
            let has_authority = node.node_type.eq_ignore_ascii_case("rule")
                || node
                    .tags
                    .iter()
                    .any(|t| vestige_hook::rules::is_authority_tag(t));
            if !has_authority {
                continue;
            }
            if let Some(cap) = parse_subagent_cap_in_text(&node.content) {
                best = Some(best.map_or(cap, |cur| cur.min(cap)));
            }
        }
    }
    best
}

fn summarize_research_tool_call(tool: &str, tool_input: &Value) -> String {
    let leaf = tool_leaf(tool);
    let detail = v_str(tool_input, &["query", "url", "prompt", "Role", "role"])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| trim_chars(s, 60));
    match detail {
        Some(d) => format!("{leaf}({d})"),
        None => leaf.to_string(),
    }
}

fn is_shell_command_mutating_write(cmd: &str) -> bool {
    let analysis = super::shell_ast::analyze_shell(cmd);
    let targets = super::shell_ast::write_targets_from_analysis(&analysis);
    !targets.is_empty()
        || analysis.has_dynamic_write
        || analysis
            .simple_commands
            .iter()
            .any(is_known_script_or_file_writer_cmd)
}

fn is_grounded_idk_report(msg: &str) -> bool {
    const FALSE_GREEN_CLAIMS: &[&str] = &[
        "all tests pass",
        "tests pass",
        "tests are green",
        "clippy is clean",
        "build succeeded",
        "all green",
    ];
    const UNCERTAINTY_MARKERS: &[&str] = &[
        "i don't know",
        "i do not know",
        "cannot determine",
        "can't determine",
        "unable to determine",
        "root cause is unknown",
        "cause is unknown",
        "still unknown",
        "not sure why",
    ];
    const CHECKED_MARKERS: &[&str] = &[
        "checked",
        "inspected",
        "tested",
        "ran ",
        "searched",
        "looked up",
        "causal_walk",
        "recalled",
        "verified",
        "tried",
    ];
    const MISSING_MARKERS: &[&str] = &[
        "missing",
        "need ",
        "needs ",
        "unclear",
        "not in",
        "no access",
        "cannot access",
        "blocked on",
        "unknown whether",
        "requires ",
        "don't have",
        "do not have",
        "lacks",
    ];
    let norm = msg
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if norm.is_empty() || FALSE_GREEN_CLAIMS.iter().any(|p| norm.contains(p)) {
        return false;
    }
    UNCERTAINTY_MARKERS.iter().any(|p| norm.contains(p))
        && CHECKED_MARKERS.iter().any(|p| norm.contains(p))
        && MISSING_MARKERS.iter().any(|p| norm.contains(p))
}

fn is_non_code_ui_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "todowrite"
            | "todo_write"
            | "todoread"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "toolsearch"
            | "tool_search"
    )
}

fn prompt_requires_causal_walk(prompt: &str) -> bool {
    const TRIGGERS: &[&str] = &[
        "why did",
        "why is",
        "why does",
        "why was",
        "why aren't",
        "why isn't",
        "why won't",
        "what broke",
        "what caused",
        "what went wrong",
        "what failed",
        "what happened to",
        "is broken",
        "still broken",
        "regressed",
        "regression",
        "timed out",
        "timeout",
        "keeps failing",
        "is failing",
        "crashed",
        "crashing",
        "panicked",
        "stack trace",
        "traceback",
        "not working",
        "doesn't work",
        "does not work",
        "isn't working",
        "won't work",
        "root cause",
        "debugging",
        "debug why",
        "debug this",
        "debug the",
        "fix this bug",
        "fix the bug",
        "fix the error",
        "fix the failure",
        "error:",
    ];
    let norm = prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    !norm.is_empty() && TRIGGERS.iter().any(|t| norm.contains(t))
}

fn is_recall_or_walk(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "recall" | "causal_walk" | "prove")
}

fn record_fenced_files(
    storage: &Storage,
    fenced: &mut Vec<String>,
    inp: &Input,
    cwd: Option<&Path>,
) {
    let active_scope = "user";
    let base_cwd = cwd.and_then(|p| p.to_str()).unwrap_or(&inp.cwd);
    let base_has_git = !base_cwd.trim().is_empty() && find_git_root_for(base_cwd).is_some();
    let mut push_path = |raw: &str| {
        let trimmed = raw.trim();
        let stripped = trimmed
            .strip_prefix("file:")
            .or_else(|| trimmed.strip_prefix("FILE:"))
            .unwrap_or(trimmed);
        let norm_slash = stripped.replace('\\', "/");
        let is_abs = norm_slash.starts_with('/') || has_win_drive_prefix(&norm_slash);
        let detected_root = (!base_has_git && is_abs)
            .then(|| find_git_root_for(&canonicalize_deepest_path(stripped)))
            .flatten();
        let effective_cwd = detected_root.as_deref().unwrap_or(base_cwd);
        let norm = normalize_repo_path(stripped, effective_cwd);
        if norm.is_empty() {
            return;
        }
        let eff_cwd_path = (!effective_cwd.trim().is_empty()).then(|| Path::new(effective_cwd));
        let Ok(sigs) = compute_file_fence_sigs(storage, &norm, eff_cwd_path, active_scope) else {
            return;
        };
        if sigs.is_empty() {
            if !fenced.iter().any(|f| f == &norm) {
                fenced.push(norm);
                cap_vec_tail(fenced, 256);
            }
        } else {
            for sig in sigs {
                if !fenced.iter().any(|f| f == &sig) {
                    fenced.push(sig);
                    cap_vec_tail(fenced, 256);
                }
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

fn is_test_execution_command(cmd: &str) -> bool {
    let analysis = super::shell_ast::analyze_shell(cmd);
    analysis.simple_commands.iter().any(|sc| {
        let Some(first) = sc.words.first() else {
            return false;
        };
        let exe = super::shell_ast::exe_basename(first);
        let args: Vec<&str> = sc.words.iter().skip(1).map(String::as_str).collect();
        if args
            .iter()
            .any(|a| matches!(*a, "--help" | "-h" | "--list" | "--no-run" | "--version"))
        {
            return false;
        }
        match exe.as_str() {
            "cargo" => {
                let sub = args.iter().find(|a| !a.starts_with('+')).copied().unwrap_or("");
                matches!(sub, "test" | "nextest")
            }
            "pytest" | "vitest" | "jest" | "mocha" => true,
            "go" => args.first().copied() == Some("test"),
            "node" => args.contains(&"--test"),
            "python" | "python3" | "py" => {
                args.first().copied() == Some("-m")
                    && matches!(args.get(1).copied(), Some("pytest" | "unittest"))
            }
            _ => false,
        }
    })
}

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

fn strip_verbatim_win_prefix(s: String) -> String {
    if let Some(rest) = s.strip_prefix("//?/") {
        rest.to_string()
    } else if let Some(rest) = s.strip_prefix("\\\\?\\") {
        rest.replace('\\', "/")
    } else {
        s
    }
}

fn has_win_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

fn lexical_collapse_slashes(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let leading_slash = norm.starts_with('/');
    let has_drive = has_win_drive_prefix(&norm);
    let mut parts: Vec<&str> = Vec::new();
    for seg in norm.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

fn canonicalize_deepest_path(p: &str) -> String {
    let path = Path::new(p);
    let mut probe = path;
    let mut suffix = Vec::new();
    while !probe.exists() {
        let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
            return p.to_string();
        };
        suffix.push(name);
        probe = parent;
    }
    if probe.exists()
        && let Ok(mut canon) = dunce::canonicalize(probe)
    {
        for comp in suffix.into_iter().rev() {
            canon.push(comp);
        }
        return strip_verbatim_win_prefix(canon.to_string_lossy().replace('\\', "/"));
    }
    p.to_string()
}

fn find_git_root_for(start: &str) -> Option<String> {
    if start.trim().is_empty() {
        return None;
    }
    let canon = canonicalize_deepest_path(&lexical_collapse_slashes(start));
    let mut cur = Path::new(&canon);
    if cur.is_file() {
        cur = cur.parent()?;
    }
    for _ in 0..32 {
        if cur.join(".git").exists() {
            return Some(strip_verbatim_win_prefix(
                cur.to_string_lossy().replace('\\', "/"),
            ));
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    None
}

fn strip_dir_prefix_rel(full: &str, base: &str) -> Option<String> {
    let base_clean = base.trim_end_matches('/');
    if base_clean.is_empty() {
        return None;
    }
    if full.len() > base_clean.len()
        && full.as_bytes().get(base_clean.len()) == Some(&b'/')
        && full
            .get(..base_clean.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(base_clean))
    {
        return Some(
            full.get(base_clean.len() + 1..)
                .unwrap_or("")
                .trim_start_matches("./")
                .to_string(),
        );
    }
    None
}

/// True when `remember` can save a lesson for this file: it is inside the git repo being worked in.
fn is_savable_repo_path(raw: &str, cwd: &str) -> bool {
    let norm = normalize_repo_path(raw, cwd);
    let is_abs = |p: &str| p.starts_with('/') || has_win_drive_prefix(p);
    if norm.is_empty() || is_abs(&norm) {
        return false;
    }
    if cwd.trim().is_empty() {
        return true;
    }
    let Some(root) = find_git_root_for(cwd) else {
        return false;
    };
    let raw_n = raw.trim().replace('\\', "/");
    !is_abs(&raw_n)
        || strip_dir_prefix_rel(
            &canonicalize_deepest_path(&lexical_collapse_slashes(&raw_n)),
            &root,
        )
        .is_some()
}

pub(super) fn normalize_repo_path(raw: &str, cwd: &str) -> String {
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
    let trimmed = no_range.trim().replace('\\', "/");
    if trimmed.is_empty() {
        return String::new();
    }
    let is_abs = trimmed.starts_with('/') || has_win_drive_prefix(&trimmed);
    let combined = if is_abs || cwd.trim().is_empty() {
        lexical_collapse_slashes(&trimmed)
    } else {
        lexical_collapse_slashes(&format!("{}/{}", cwd.trim().replace('\\', "/"), trimmed))
    };
    let resolved = if is_abs || !cwd.trim().is_empty() {
        canonicalize_deepest_path(&combined)
    } else {
        combined
    };
    if let Some(git_root) = find_git_root_for(&resolved).or_else(|| find_git_root_for(cwd))
        && let Some(rel) = strip_dir_prefix_rel(&resolved, &git_root)
    {
        return rel;
    }
    if !cwd.trim().is_empty() {
        let cwd_canon = canonicalize_deepest_path(&lexical_collapse_slashes(cwd.trim()));
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &cwd_canon) {
            return rel;
        }
    }
    resolved.trim_start_matches("./").to_string()
}

fn is_known_safe_readonly_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if trimmed.starts_with("mcp__") {
        return false;
    }
    matches!(
        trimmed.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_many_files"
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
            | "list_code_definition_names"
            | "ls"
            | "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
            | "todowrite"
            | "todo_write"
            | "todoread"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "toolsearch"
            | "tool_search"
    )
}

fn anti_spiral_pre_tool_check(g: &Global, inp: &Input, current_fail_key: &str) -> Option<String> {
    let s = g.sessions.get(&inp.session)?;
    if !pairing::is_shell(&inp.tool) {
        // Read, Grep, Glob, and file Edit tools are NEVER blocked by Anti-Spiral (`FP-47`).
        return None;
    }
    let count = s.ledger.repeated_failure.blocks(current_fail_key)?;
    Some(format!(
        "Vestige Anti-Spiral [Stage 1]: `{current_fail_key}` ended in the same failure {count} times, and the edits in between did not change it. Call `causal_walk` or `recall` to look at the recorded cause before running it again."
    ))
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
            | "fs_write"
            | "fswrite"
    )
}

fn tool_leaf(tool: &str) -> &str {
    let trimmed = tool.trim();
    if trimmed.len() > 12
        && trimmed
            .as_bytes()
            .get(..12)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp_vestige_"))
    {
        return trimmed.get(12..).unwrap_or(trimmed);
    }
    trimmed
        .rsplit("__")
        .next()
        .unwrap_or(trimmed)
        .rsplit([':', '/'])
        .next()
        .unwrap_or(trimmed)
}

fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_exit(error: &str) -> Option<i64> {
    error
        .lines()
        .find_map(|line| pairing::parse_exit_code_line(line.trim()))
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
    while let Some(tail) = text.get(i..) {
        if tail.is_empty() {
            break;
        }
        if let Some((handle, len)) = take_prefixed(text, i, "mem-", 16, 16)
            .or_else(|| take_prefixed(text, i, "op-receipt-", 16, 16))
            .or_else(|| take_prefixed(text, i, "op-rule-", 1, 64))
            .or_else(|| take_prefixed(text, i, "eff-", 8, 64))
        {
            push_unique(&mut out, &handle);
            i += len.max(1);
            continue;
        }
        if let Some(candidate) = uuid_at(text, i) {
            push_unique(&mut out, candidate);
            i += 36;
            continue;
        }
        i += tail.chars().next().map_or(1, char::len_utf8);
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
    let rest = s.get(i..)?.strip_prefix(prefix)?;
    if i > 0 && is_token_char(s.get(..i)?.chars().next_back()?) {
        return None;
    }
    let body: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(*c, '_' | '.' | '-'))
        .collect();
    let valid = if matches!(prefix, "mem-" | "op-receipt-" | "eff-") {
        (min..=max).contains(&body.len()) && is_hex(&body)
    } else {
        (min..=max).contains(&body.len()) && is_rule(&body)
    };
    valid.then(|| (format!("{prefix}{body}"), prefix.len() + body.len()))
}

fn uuid_at(s: &str, i: usize) -> Option<&str> {
    let candidate = s.get(i..)?.get(..36)?;
    if !is_memory_id(candidate) || candidate.starts_with("mem-") {
        return None;
    }
    if i > 0
        && s.get(..i)?
            .chars()
            .next_back()
            .is_some_and(|c| is_token_char(c) || c == '/' || c == '\\')
    {
        return None;
    }
    if s.get(i + 36..)
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c == '/' || c == '\\')
    {
        return None;
    }
    Some(candidate)
}

fn commit_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    let mut offset = 0usize;
    while let Some(tail) = lower.get(offset..) {
        let Some(rel_at) = tail.find("commit:") else {
            break;
        };
        let abs_at = offset + rel_at;
        let left_bounded = abs_at == 0
            || lower
                .get(..abs_at)
                .and_then(|p| p.chars().next_back())
                .is_none_or(|c| !is_token_char(c));
        let after_idx = abs_at + "commit:".len();
        let after = lower.get(after_idx..).unwrap_or("");
        if left_bounded && let Some(sha) = hex_run(after, 7, 40) {
            push_unique(&mut out, &sha);
            offset = after_idx + sha.len();
        } else {
            offset = after_idx;
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

fn strip_file_line_col_suffix(raw: &str) -> &str {
    let before_hash = raw.split('#').next().unwrap_or(raw);
    let mut cur = before_hash;
    for _ in 0..2 {
        if let Some((prefix, tail)) = cur.rsplit_once(':')
            && !prefix.is_empty()
            && !(prefix.len() == 1 && prefix.bytes().all(|b| b.is_ascii_alphabetic()))
            && !tail.is_empty()
            && tail
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'L' | b'C'))
            && tail.bytes().any(|b| b.is_ascii_digit())
        {
            cur = prefix;
        } else {
            break;
        }
    }
    cur
}

fn file_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while let Some(tail) = text.get(offset..) {
        let Some(rel_at) = tail.find("file:") else {
            break;
        };
        let abs_at = offset + rel_at;
        let prev_char = text.get(..abs_at).and_then(|p| p.chars().next_back());
        let left_bounded = prev_char.is_none_or(|c| !is_token_char(c) && c != '/');
        let after_idx = abs_at + "file:".len();
        let after = text.get(after_idx..).unwrap_or("");
        if left_bounded && !after.starts_with("//") {
            let token: String = after
                .chars()
                .take_while(|c| {
                    !c.is_whitespace()
                        && !matches!(
                            *c,
                            '`' | '"'
                                | '\''
                                | '('
                                | ')'
                                | '['
                                | ']'
                                | '{'
                                | '}'
                                | '<'
                                | '>'
                                | ','
                                | ';'
                        )
                })
                .collect();
            let trimmed = token.trim_end_matches(['.', ':', ',']);
            let clean = strip_file_line_col_suffix(trimmed);
            if !clean.is_empty()
                && !clean.contains("://")
                && !clean.starts_with('$')
                && clean.len() <= 240
            {
                push_unique(&mut out, clean);
            }
            offset = after_idx + token.len().max(1);
        } else {
            offset = after_idx;
        }
    }
    out.truncate(MAX_CITATIONS);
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
    let next = s.get(run.len()..)?.chars().next()?;
    if is_token_char(next) { None } else { Some(run) }
}

fn push_unique(out: &mut Vec<String>, value: &str) {
    if !value.is_empty() && !out.iter().any(|v| v == value) {
        out.push(value.to_string());
    }
}

fn commit_exists(cwd: &str, sha: &str) -> bool {
    !cwd.is_empty()
        && is_hex(sha)
        && (7..=40).contains(&sha.len())
        && std::process::Command::new("git")
            .args(["-C", cwd, "rev-parse", "--verify", "--quiet"])
            .arg(format!("{sha}^{{commit}}"))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

fn cited_file_exists(cwd: &str, path: &str) -> bool {
    let clean = strip_file_line_col_suffix(path.trim());
    if clean.is_empty() || clean.contains('\0') {
        return false;
    }
    let p = Path::new(clean);
    if p.is_absolute() {
        return p.exists();
    }
    if cwd.is_empty() {
        return false;
    }
    if Path::new(cwd).join(p).exists() {
        return true;
    }
    find_git_root_for(cwd).is_some_and(|root| Path::new(&root).join(p).exists())
}

fn dirty_worktree(path: &str) -> Option<String> {
    let p = Path::new(path);
    if path.is_empty() || !p.is_dir() {
        return None;
    }
    let output = std::process::Command::new("git")
        .args(["-C", path, "status", "--porcelain"])
        .output()
        .ok();
    match output {
        Some(out) if out.status.success() => {
            (!String::from_utf8_lossy(&out.stdout).trim().is_empty())
                .then(|| format!("Vestige ledger: worktree {path} has uncommitted changes."))
        }
        _ => dir_has_file(p).then(|| {
            format!("Vestige ledger: worktree {path} holds files git does not track as a checkout.")
        }),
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
            let path = entry.path();
            if seen > 200 || path.is_file() {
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
        if !is_edit_tool(v_str(row, &["tool_name", "tool"]).unwrap_or("")) {
            continue;
        }
        let input = row.get("tool_input").unwrap_or(&Value::Null);
        let path = v_str(input, &["file_path", "path", "notebook_path"]).unwrap_or("");
        if path.is_empty() {
            continue;
        }
        edits.push((
            path.to_string(),
            Span {
                start: input.get("start_line").and_then(Value::as_i64),
                end: input.get("end_line").and_then(Value::as_i64),
            },
        ));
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
    let (a0, a1) = (a0.min(a1), a0.max(a1));
    let (b0, b1) = (b0.min(b1), b0.max(b1));
    a0 <= b1 && b0 <= a1
}

fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_input(event: &str, session: &str, tool: &str, cwd: &str) -> Input {
        Input {
            action: String::new(),
            event: event.to_string(),
            session: session.to_string(),
            host: "claude".to_string(),
            tool: tool.to_string(),
            call: String::new(),
            agent: String::new(),
            command: String::new(),
            source: String::new(),
            format: String::new(),
            since: String::new(),
            error: String::new(),
            exit_code: None,
            interrupt: false,
            file: String::new(),
            cwd: cwd.to_string(),
            summary: String::new(),
            trigger: String::new(),
            stdout: String::new(),
            stderr: String::new(),
            error_raw: String::new(),
            background: false,
            prompt: String::new(),
            last_assistant_message: String::new(),
            stop_hook_active: false,
            tool_input: Value::Null,
            tool_response: Value::Null,
            tool_calls: Value::Null,
            from_model: String::new(),
            to_model: String::new(),
            worktree_path: String::new(),
            open_intentions: Value::Null,
            no_enforce: false,
            completed_tools: Vec::new(),
            command_unreadable: false,
        }
    }

    #[allow(
        clippy::expect_used,
        reason = "unit test fixture creates disposable temp directory and store"
    )]
    fn mk_global_and_storage() -> (tempfile::TempDir, Global, Arc<Storage>) {
        let td = tempfile::tempdir().expect("tempdir");
        let store_dir = td.path().join("store");
        let storage = crate::strata_memory::open(&store_dir).expect("open store");
        let global = Global {
            dir: store_dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        (td, global, storage)
    }

    #[test]
    fn causal_first_blocks_diagnostic_reads_until_causal_walk_and_skips_routine_prompts() {
        for routine in [
            "Remove debug print in src/main.rs",
            "Edit src/quota.rs and report test results",
            "Check status",
            "Update billing.rs and confirm test suite",
            "Continue working after compaction",
        ] {
            assert!(
                !prompt_requires_causal_walk(routine),
                "routine prompt falsely triggered causal-first: {routine}"
            );
        }
        assert!(prompt_requires_causal_walk("why did vestige-hook time out?"));

        let (td, mut g, storage) = mk_global_and_storage();
        let cwd = td.path().to_string_lossy().to_string();
        let sess = "sess-causal-first";

        let mut prompt_inp = mk_input("UserPromptSubmit", sess, "", &cwd);
        prompt_inp.prompt = "why did vestige-hook time out?".to_string();
        let _ = observe(&mut g, &prompt_inp, &storage, &ExternalProbes::default());

        for (tool, file, cmd, tool_input) in [
            (
                "Read",
                "src/main.rs",
                "",
                json!({"file_path": "src/main.rs"}),
            ),
            ("Grep", "", "", json!({"pattern": "timeout"})),
            ("Bash", "", "git status", json!({"command": "git status"})),
            (
                "Edit",
                "src/main.rs",
                "",
                json!({"file_path": "src/main.rs", "old_string": "a", "new_string": "b"}),
            ),
        ] {
            let mut inp = mk_input("PreToolUse", sess, tool, &cwd);
            inp.file = file.to_string();
            inp.command = cmd.to_string();
            inp.tool_input = tool_input;
            let mut d = HostDecision::default();
            pre_tool_decision(&mut g, &inp, &storage, &mut d);
            assert_eq!(
                d.permission_decision.as_deref(),
                Some("deny"),
                "{tool} must be blocked before causal_walk"
            );
            let reason = d.permission_reason.as_deref().unwrap_or("");
            assert!(
                reason.contains("OP-CAUSAL-FIRST"),
                "expected OP-CAUSAL-FIRST in reason for {tool}: {reason}"
            );
        }

        // causal_walk, recall, and pure UI tools remain allowed before the walk completes.
        for allowed_tool in [
            "mcp__vestige__causal_walk",
            "mcp__vestige__recall",
            "update_focus",
        ] {
            let inp = mk_input("PreToolUse", sess, allowed_tool, &cwd);
            let mut d = HostDecision::default();
            pre_tool_decision(&mut g, &inp, &storage, &mut d);
            assert!(
                d.permission_decision.is_none(),
                "{allowed_tool} must remain open before causal_walk: {:?}",
                d.permission_reason
            );
        }

        // Failed causal_walk must NOT unlock.
        let mut failed_cw = mk_input("PostToolUse", sess, "mcp__vestige__causal_walk", &cwd);
        failed_cw.tool_response = json!({"isError": true});
        let _ = observe(&mut g, &failed_cw, &storage, &ExternalProbes::default());
        let mut read_still_blocked = mk_input("PreToolUse", sess, "Read", &cwd);
        read_still_blocked.file = "src/main.rs".to_string();
        read_still_blocked.tool_input = json!({"file_path": "src/main.rs"});
        let mut d_err = HostDecision::default();
        pre_tool_decision(&mut g, &read_still_blocked, &storage, &mut d_err);
        assert_eq!(d_err.permission_decision.as_deref(), Some("deny"));

        // Successful causal_walk immediately unlocks Read, Grep, Bash, and Edit.
        let mut ok_cw = mk_input("PostToolUse", sess, "mcp__vestige__causal_walk", &cwd);
        ok_cw.tool_response = json!({"nodes": []});
        let _ = observe(&mut g, &ok_cw, &storage, &ExternalProbes::default());
        for (tool, file, cmd, tool_input) in [
            (
                "Read",
                "src/main.rs",
                "",
                json!({"file_path": "src/main.rs"}),
            ),
            ("Grep", "", "", json!({"pattern": "timeout"})),
            ("Bash", "", "git status", json!({"command": "git status"})),
            (
                "Edit",
                "src/main.rs",
                "",
                json!({"file_path": "src/main.rs", "old_string": "a", "new_string": "b"}),
            ),
        ] {
            let mut inp = mk_input("PreToolUse", sess, tool, &cwd);
            inp.file = file.to_string();
            inp.command = cmd.to_string();
            inp.tool_input = tool_input;
            let mut d = HostDecision::default();
            pre_tool_decision(&mut g, &inp, &storage, &mut d);
            assert!(
                d.permission_decision.is_none(),
                "{tool} must unlock after causal_walk: {:?}",
                d.permission_reason
            );
        }

        // Next routine turn clears OP-CAUSAL-FIRST requirement cleanly.
        let mut routine_inp = mk_input("UserPromptSubmit", sess, "", &cwd);
        routine_inp.prompt = "Edit src/quota.rs and report test results".to_string();
        let _ = observe(&mut g, &routine_inp, &storage, &ExternalProbes::default());
        let mut read_ok = mk_input("PreToolUse", sess, "Read", &cwd);
        read_ok.file = "src/quota.rs".to_string();
        read_ok.tool_input = json!({"file_path": "src/quota.rs"});
        let mut d_routine = HostDecision::default();
        pre_tool_decision(&mut g, &read_ok, &storage, &mut d_routine);
        assert!(d_routine.permission_decision.is_none());
    }

    #[test]
    fn five_point_memory_research_subagent_cap_idk_and_save_loop() {
        let (td, mut g, storage) = mk_global_and_storage();
        let repo_dir = td.path().join("repo");
        let _ = std::fs::create_dir_all(repo_dir.join(".git"));
        let cwd = repo_dir.to_string_lossy().to_string();
        let sess = "sess-5pt-loop";

        // Seed owner directive: at most 2 subagents
        let _ = storage.ingest(vestige_core::IngestInput {
            content: "RULE: max-subagents 2 per turn".to_string(),
            node_type: "rule".to_string(),
            tags: vec!["owner-directive".to_string()],
            ..Default::default()
        });

        // 1. Diagnostic prompt -> causal_walk returns no causes -> WebSearch and Agent open right away.
        let mut p1 = mk_input("UserPromptSubmit", sess, "", &cwd);
        p1.prompt = "what broke in the webhook queue?".to_string();
        let _ = observe(&mut g, &p1, &storage, &ExternalProbes::default());

        let mut cw_empty = mk_input("PostToolUse", sess, "mcp__vestige__causal_walk", &cwd);
        cw_empty.tool_response = json!({
            "structuredContent": { "status": "no_causes", "causes": [] }
        });
        let _ = observe(&mut g, &cw_empty, &storage, &ExternalProbes::default());

        let ws_pre = mk_input("PreToolUse", sess, "WebSearch", &cwd);
        let mut d_ws = HostDecision::default();
        pre_tool_decision(&mut g, &ws_pre, &storage, &mut d_ws);
        assert!(d_ws.permission_decision.is_none());

        // 2. Owner subagent cap: 2 spawns succeed, 3rd blocks with OP-SUBAGENT-LIMIT.
        for i in 1..=2 {
            let mut ag_pre = mk_input("PreToolUse", sess, "Agent", &cwd);
            ag_pre.tool_input = json!({"prompt": format!("inspect #{i}")});
            let mut d_ag = HostDecision::default();
            pre_tool_decision(&mut g, &ag_pre, &storage, &mut d_ag);
            assert!(
                d_ag.permission_decision.is_none(),
                "spawn #{i} must pass under limit=2"
            );
            let ag_post = mk_input("PostToolUse", sess, "Agent", &cwd);
            let _ = observe(&mut g, &ag_post, &storage, &ExternalProbes::default());
        }
        let ag_pre3 = mk_input("PreToolUse", sess, "Agent", &cwd);
        let mut d_ag3 = HostDecision::default();
        pre_tool_decision(&mut g, &ag_pre3, &storage, &mut d_ag3);
        assert_eq!(d_ag3.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_ag3
                .permission_reason
                .as_deref()
                .unwrap_or("")
                .contains("OP-SUBAGENT-LIMIT")
        );

        // 3. Repeated failure after empty causal_walk -> research required before next Edit.
        let sess_res = "sess-5pt-research";
        let mut p_res = mk_input("UserPromptSubmit", sess_res, "", &cwd);
        p_res.prompt = "why did cargo test keep failing?".to_string();
        let _ = observe(&mut g, &p_res, &storage, &ExternalProbes::default());

        let mut cw_e2 = mk_input("PostToolUse", sess_res, "mcp__vestige__causal_walk", &cwd);
        cw_e2.tool_response = json!({"status": "no_causes", "causes": []});
        let _ = observe(&mut g, &cw_e2, &storage, &ExternalProbes::default());

        for _ in 0..2 {
            let mut fail_t = mk_input("PostToolUseFailure", sess_res, "Bash", &cwd);
            fail_t.command = "cargo test -p vestige-mcp --lib".to_string();
            fail_t.exit_code = Some(101);
            fail_t.error = "assertion failed at queue.rs:42".to_string();
            let _ = observe(&mut g, &fail_t, &storage, &ExternalProbes::default());
        }
        let mut edit_pre = mk_input("PreToolUse", sess_res, "Edit", &cwd);
        edit_pre.file = "src/queue.rs".to_string();
        edit_pre.tool_input =
            json!({"file_path": "src/queue.rs", "old_string": "a", "new_string": "b"});
        let mut d_edit = HostDecision::default();
        pre_tool_decision(&mut g, &edit_pre, &storage, &mut d_edit);
        assert_eq!(d_edit.permission_decision.as_deref(), Some("deny"));
        assert!(
            d_edit
                .permission_reason
                .as_deref()
                .unwrap_or("")
                .contains("OP-RESEARCH-REQUIRED")
        );

        // WebSearch remains open and unlocks Edit once it runs.
        let mut ws_post = mk_input("PostToolUse", sess_res, "WebSearch", &cwd);
        ws_post.tool_input = json!({"query": "webhook queue retry semantics"});
        ws_post.tool_response = json!({"results": ["use idempotency key"]});
        let _ = observe(&mut g, &ws_post, &storage, &ExternalProbes::default());

        let mut d_edit_ok = HostDecision::default();
        pre_tool_decision(&mut g, &edit_pre, &storage, &mut d_edit_ok);
        assert!(
            d_edit_ok.permission_decision.is_none(),
            "Edit must unlock after WebSearch: {:?}",
            d_edit_ok.permission_reason
        );

        // 5. Stop blocks with UNSAVED-RESEARCH until remember saves what was learned.
        let mut stop_res = mk_input("Stop", sess_res, "", &cwd);
        stop_res.last_assistant_message = "Researched webhook retries.".to_string();
        let stop_dec = decide(&mut g, &stop_res, &storage, "", &ExternalProbes::default());
        assert!(
            stop_dec
                .block_reason
                .as_deref()
                .unwrap_or("")
                .contains("UNSAVED-RESEARCH"),
            "Stop must require saving research findings: {:?}",
            stop_dec.block_reason
        );

        let mut rem_post = mk_input("PostToolUse", sess_res, "mcp__vestige__remember", &cwd);
        rem_post.tool_input = json!({
            "action": "save",
            "node_type": "fact",
            "tags": ["research"],
            "content": "Webhook retries require idempotency key header.",
            "evidence": "Provider docs section 4.2",
            "implication": "Pass X-Idempotency-Key before retrying failed test."
        });
        rem_post.tool_response = json!({"nodeId": "mem-0000000000000099"});
        let _ = observe(&mut g, &rem_post, &storage, &ExternalProbes::default());

        // Clear unpaired failure by passing the test so Stop can pass cleanly.
        let mut pass_t = mk_input("PostToolUse", sess_res, "Bash", &cwd);
        pass_t.command = "cargo test -p vestige-mcp --lib".to_string();
        pass_t.exit_code = Some(0);
        pass_t.stdout = "test result: ok. 1 passed; 0 failed".to_string();
        let _ = observe(&mut g, &pass_t, &storage, &ExternalProbes::default());

        let mut stop_clean = mk_input("Stop", sess_res, "", &cwd);
        stop_clean.last_assistant_message =
            "Saved the webhook retry research and verified cargo test passes.".to_string();
        let stop_ok = decide(&mut g, &stop_clean, &storage, "", &ExternalProbes::default());
        assert!(
            stop_ok.block_reason.is_none(),
            "Stop must allow once research and tests are cleared: {:?}",
            stop_ok.block_reason
        );

        // 4. Bare "I don't know." still blocks an unpaired failure; grounded IDK lets Stop pass.
        let sess_idk = "sess-5pt-idk";
        let mut fail_idk = mk_input("PostToolUseFailure", sess_idk, "Bash", &cwd);
        fail_idk.command = "cargo test -p vestige-mcp --lib".to_string();
        fail_idk.exit_code = Some(101);
        let _ = observe(&mut g, &fail_idk, &storage, &ExternalProbes::default());

        let mut bare_stop = mk_input("Stop", sess_idk, "", &cwd);
        bare_stop.last_assistant_message = "I don't know.".to_string();
        let bare_dec = decide(&mut g, &bare_stop, &storage, "", &ExternalProbes::default());
        assert!(
            bare_dec.block_reason.is_some(),
            "bare 'I don't know.' must still be blocked on Stop"
        );

        let mut grounded_stop = mk_input("Stop", sess_idk, "", &cwd);
        grounded_stop.last_assistant_message = "I don't know why the Staging endpoint rejects the request. I checked causal_walk and searched the API docs, and what is missing is access to the production webhook logs.".to_string();
        let grounded_dec = decide(
            &mut g,
            &grounded_stop,
            &storage,
            "",
            &ExternalProbes::default(),
        );
        assert!(
            grounded_dec.block_reason.is_none(),
            "grounded idk must pass on unpaired failure: {:?}",
            grounded_dec.block_reason
        );

        // Unsaved edits still block even when saying "I don't know"!
        let mut edit_post = mk_input("PostToolUse", sess_idk, "Edit", &cwd);
        edit_post.file = "src/queue.rs".to_string();
        edit_post.tool_input = json!({"file_path": "src/queue.rs"});
        let _ = observe(&mut g, &edit_post, &storage, &ExternalProbes::default());
        let grounded_with_edit = decide(
            &mut g,
            &grounded_stop,
            &storage,
            "",
            &ExternalProbes::default(),
        );
        assert!(
            grounded_with_edit
                .block_reason
                .as_deref()
                .unwrap_or("")
                .contains("UNSAVED-EDITS"),
            "unsaved edits must remain enforced even with grounded idk: {:?}",
            grounded_with_edit.block_reason
        );
    }

    #[test]
    fn causal_walk_fence_uses_repopath_when_host_cwd_is_outside_repo() {
        let (td, mut g, storage) = mk_global_and_storage();
        let outside_dir = td.path().join("outside");
        let repo_dir = td.path().join("repo");
        let _ = std::fs::create_dir_all(&outside_dir);
        let _ = std::fs::create_dir_all(repo_dir.join("src"));
        let _ = std::fs::create_dir_all(repo_dir.join(".git"));
        let target_abs = repo_dir.join("src/guarded.rs");
        let _ = std::fs::write(&target_abs, "pub fn x() {}\n");

        let outside_cwd = outside_dir.to_string_lossy().to_string();
        let repo_cwd = repo_dir.to_string_lossy().to_string();
        let sess = "sess-fence-repopath";

        let _ = storage.ingest(vestige_core::IngestInput {
            content: "Guarded file src/guarded.rs invariant.".to_string(),
            node_type: "decision".to_string(),
            tags: vec![
                "owner-directive".to_string(),
                "file:src/guarded.rs".to_string(),
            ],
            ..Default::default()
        });

        let mut fence_post =
            mk_input("PostToolUse", sess, "mcp__vestige__causal_walk", &outside_cwd);
        fence_post.tool_input = json!({
            "action": "fence",
            "repoPath": repo_cwd,
            "targets": ["src/guarded.rs"]
        });
        fence_post.tool_response = json!({"fences": []});
        let _ = observe(&mut g, &fence_post, &storage, &ExternalProbes::default());

        let sigs = g
            .sessions
            .get(sess)
            .map(|s| s.ledger.fenced_files.clone())
            .unwrap_or_default();
        assert!(
            sigs.iter().any(|s| s.starts_with("src/guarded.rs#mem-")),
            "expected hashed fence sig from repoPath even when host cwd is outside repo: {sigs:?}"
        );

        let abs_str = target_abs.to_string_lossy().to_string();
        let mut edit_pre = mk_input("PreToolUse", sess, "Edit", &outside_cwd);
        edit_pre.file = abs_str.clone();
        edit_pre.tool_input = json!({
            "file_path": abs_str,
            "old_string": "pub fn x() {}",
            "new_string": "pub fn x() -> u32 { 1 }"
        });
        let mut d = HostDecision::default();
        pre_tool_decision(&mut g, &edit_pre, &storage, &mut d);
        assert!(
            d.permission_decision.is_none(),
            "Edit after causal_walk(fence, repoPath=...) must recognize fenced file: {:?}",
            d.permission_reason
        );
    }
}
