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

#[path = "enforce/citations.rs"]
mod citations;
#[path = "enforce/coach.rs"]
mod coach;
#[path = "enforce/cross_repo.rs"]
mod cross_repo;
#[path = "enforce/debts.rs"]
mod debts;
#[path = "enforce/decide.rs"]
mod decide;
#[path = "enforce/escalation.rs"]
mod escalation;
#[path = "enforce/events.rs"]
mod events;
#[path = "enforce/failure.rs"]
mod failure;
#[path = "enforce/host.rs"]
mod host;
#[path = "enforce/ledger.rs"]
mod ledger;
#[path = "enforce/observe.rs"]
mod observe;
#[path = "enforce/offline.rs"]
mod offline;
#[path = "enforce/paths.rs"]
mod paths;
#[path = "enforce/pre_tool.rs"]
mod pre_tool;
#[path = "enforce/proactive.rs"]
mod proactive;
#[path = "enforce/prompt_handles.rs"]
mod prompt_handles;
#[path = "enforce/rejected.rs"]
mod rejected;
#[path = "enforce/repo_scope.rs"]
mod repo_scope;
#[path = "enforce/research.rs"]
mod research;
#[path = "enforce/settle.rs"]
mod settle;
#[path = "enforce/snapshots.rs"]
mod snapshots;
#[path = "enforce/stop_security.rs"]
mod stop_security;
#[path = "enforce/success.rs"]
mod success;
#[path = "enforce/tool_kinds.rs"]
mod tool_kinds;
pub(in crate::tools::reflex) use citations::*;
pub use coach::*;
pub(crate) use cross_repo::extract_contract_tags;
use cross_repo::{attach_cross_repo_contract_walk, file_history_note};
use debts::debts;
pub(in crate::tools::reflex) use decide::*;
use events::{
    batch_decision, classify_repo_rel_fence, compute_file_fence_sigs,
    extract_added_write_payload_text, extract_all_candidate_paths, model_decision,
    permission_denied_decision, permit_decision, worktree_decision,
};
use failure::{
    collect_rsb_cause_ids, failure_causal_walk_lines, format_rsb_cause_detail, note_failure,
    note_stop_failure,
};
pub(in crate::tools::reflex) use host::*;
pub(in crate::tools::reflex) use ledger::*;
pub(in crate::tools::reflex) use observe::*;
pub use offline::*;
pub(in crate::tools::reflex) use paths::*;
use pre_tool::pre_tool_decision;
pub(in crate::tools::reflex) use proactive::{ProactiveInjection, compact_trim};
pub(in crate::tools::reflex) use prompt_handles::*;
use rejected::{
    active_decision_why_cached, active_decision_why_cached_with_scope, anchor_paths,
    build_protected_files_matcher, came_from_git, capture_effect_snapshots,
    check_counterfactual_rejected_alternatives_shell,
    check_counterfactual_rejected_alternatives_with_scope, compute_active_decision_why_files,
    read_repo_file_text,
};
pub(crate) use repo_scope::*;
use research::{
    causal_walk_response_is_empty, detect_shell_control_or_git_bypass,
    extract_remember_covered_files, held_ids, is_causal_walk_fence, is_causal_walk_tool,
    is_git_commit, is_git_history_write, is_memory_write, is_prove, memory_write_covers_research,
    path_matches_covered, receipt_present, swap_replaced,
};
pub(in crate::tools::reflex) use settle::*;
use snapshots::{
    MAX_CHECK_BYTES, baseline_of, check_file_after_edit, extract_shell_write_candidates_fast,
    is_known_script_or_file_writer_cmd, read_for_check, verify_effect_snapshots,
};
use stop_security::{
    build_ready_remember_call_json, find_real_link_id, full_rule_text, pre_tool_security_gates,
    stop_decision,
};
use success::{
    instruction_file_lines, is_build_or_test_verification_cmd, note_success,
    response_has_mcp_error, resume_lines, subagent_lines,
};
use tool_kinds::{
    is_async_subagent_launch, is_exhume_or_retrotrace, is_external_research_tool,
    is_grounded_idk_report, is_non_code_ui_tool, is_shell_command_mutating_write,
    is_subagent_spawn_tool, prompt_requires_causal_walk, record_fenced_files,
    resolve_owner_subagent_limit, summarize_research_tool_call,
};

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
            strict_workflow_override: Some(true),
            synthetic_probe: false,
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
        assert!(prompt_requires_causal_walk(
            "why did vestige-hook time out?"
        ));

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
            "mcp__vestige__retrotrace",
            "mcp__vestige__exhume",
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
        let mut failed_cw = mk_input("PostToolUse", sess, "mcp__vestige__retrotrace", &cwd);
        failed_cw.tool_response = json!({"isError": true});
        let _ = observe(&mut g, &failed_cw, &storage, &ExternalProbes::default());
        let mut read_still_blocked = mk_input("PreToolUse", sess, "Read", &cwd);
        read_still_blocked.file = "src/main.rs".to_string();
        read_still_blocked.tool_input = json!({"file_path": "src/main.rs"});
        let mut d_err = HostDecision::default();
        pre_tool_decision(&mut g, &read_still_blocked, &storage, &mut d_err);
        assert_eq!(d_err.permission_decision.as_deref(), Some("deny"));

        // Successful causal_walk immediately unlocks Read, Grep, Bash, and Edit.
        let mut ok_cw = mk_input("PostToolUse", sess, "mcp__vestige__retrotrace", &cwd);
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

        let mut cw_empty = mk_input("PostToolUse", sess, "mcp__vestige__retrotrace", &cwd);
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

        let mut cw_e2 = mk_input("PostToolUse", sess_res, "mcp__vestige__retrotrace", &cwd);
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

        let mut rem_post = mk_input("PostToolUse", sess_res, "mcp__vestige__fossilize", &cwd);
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
        let stop_ok = decide(
            &mut g,
            &stop_clean,
            &storage,
            "",
            &ExternalProbes::default(),
        );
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

        let mut fence_post = mk_input(
            "PostToolUse",
            sess,
            "mcp__vestige__retrotrace",
            &outside_cwd,
        );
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
            .map_or_default(|s| s.ledger.fenced_files.clone());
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
            "Edit after retrotrace(fence, repoPath=...) must recognize fenced file: {:?}",
            d.permission_reason
        );
    }
}
