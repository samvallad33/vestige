#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    unsafe_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "E2E test suite exercises Rust 2024 env mutation and direct unwrap assertions"
)]
//! End-to-end verification of Vestige's 3-tool Agent MCP surface (`recall`, `causal_walk`, `remember`),
//! control-plane tool lockdown (`TOOL_NOT_EXPOSED_TO_AGENT`), mandatory `[RESEARCH-WHY]` & `DecisionWhy`,
//! first-class `supersedes` and `closes` on `remember`, `StrataStore` strict provenance, and fail-closed
//! `SubagentPassport` enforcement.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

struct AgentMcp {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl AgentMcp {
    fn spawn(data_dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"))
            .arg("--data-dir")
            .arg(data_dir)
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn vestige-mcp in default Agent mode");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut s = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        };
        let init = s.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "agent-e2e", "version": "1.0.0" }
            }),
        );
        assert!(init.get("result").is_some(), "initialize failed: {init}");
        writeln!(
            s.stdin,
            "{}",
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .unwrap();
        s.stdin.flush().unwrap();
        s
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        writeln!(
            self.stdin,
            "{}",
            json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
        )
        .unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF on Agent MCP stdout");
            let msg: Value = serde_json::from_str(line.trim()).unwrap();
            if msg.get("id") == Some(&json!(id)) {
                return msg;
            }
        }
    }

    fn call_tool_raw(&mut self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

impl Drop for AgentMcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn agent_surface_exposes_strictly_three_tools_and_enforces_research_and_code_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("store");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();

    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&repo_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    std::fs::write(
        repo_dir.join("src/engine.rs"),
        "pub fn compute_limit(x: u64) -> u64 {\n    x.saturating_add(1)\n}\n",
    )
    .unwrap();
    git(&["add", "src/engine.rs"]);
    git(&[
        "-c",
        "user.name=E2E",
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "Initial engine implementation with saturating bound",
    ]);

    let mut mcp = AgentMcp::spawn(&data_dir);

    // 1. tools/list must advertise strictly 3 tools: exhume, fossilize, retrotrace
    let list_res = mcp.rpc("tools/list", json!({}));
    let tools = list_res["result"]["tools"].as_array().unwrap();
    let mut names: Vec<String> = tools
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec!["exhume", "fossilize", "retrotrace"],
        "Agent surface must expose strictly 3 tools"
    );

    // 2. Every legacy / control-plane tool (including retired aliases) must be rejected on Agent sessions
    for blocked in [
        "remember",
        "recall",
        "causal_walk",
        "session",
        "curate",
        "precedent",
        "smart_ingest",
        "ghostlink",
        "memory",
        "codebase",
        "suppress",
        "dedup",
    ] {
        let resp = mcp.call_tool_raw(blocked, json!({}));
        assert_eq!(
            resp["result"]["isError"],
            json!(true),
            "non-agent tool `{blocked}` must fail closed: {resp}"
        );
        let err_txt = resp.to_string();
        assert!(
            err_txt.contains("TOOL_NOT_EXPOSED_TO_AGENT"),
            "`{blocked}` must return TOOL_NOT_EXPOSED_TO_AGENT: {err_txt}"
        );
    }

    // 3. Agent `remember` without Research-Why or DecisionWhy must be rejected
    let bare_save = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Unprovenanced research note without source or evidence",
            "node_type": "fact",
            "tags": ["research-test"]
        }),
    );
    assert_eq!(
        bare_save["result"]["isError"],
        json!(true),
        "bare unprovenanced save must be rejected: {bare_save}"
    );
    let bare_txt = bare_save.to_string();
    assert!(
        bare_txt.contains("RESEARCH_COMPLETENESS_REJECTED")
            && bare_txt.contains("MISSING_RESEARCH_SOURCE")
            && bare_txt.contains("MISSING_RESEARCH_EVIDENCE")
            && bare_txt.contains("MISSING_RESEARCH_IMPLICATION"),
        "expected structured RESEARCH_COMPLETENESS_REJECTED rejection: {bare_save}"
    );

    // 4. Agent `remember` WITH structured Research-Why (source, evidence, implication) succeeds
    let research_save = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "SQLite WAL checkpoints block writers when wal_autocheckpoint exceeds shared-memory page bounds.",
            "node_type": "fact",
            "source_url": "https://www.sqlite.org/wal.html",
            "evidence": "Section 2.2 documents passive vs RESTART checkpoint writer starvation under continuous readers.",
            "implication": "Bound reader transactions to <= 50ms before triggering TRUNCATE checkpoints.",
            "tags": ["sqlite-wal", "research"]
        }),
    );
    assert_ne!(
        research_save["result"]["isError"],
        json!(true),
        "valid Research-Why save must succeed: {research_save}"
    );
    let research_id = research_save["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(research_id, "");

    // 5a. Trying to launder a source-file edit via `scope: "personal"` or `node_type: "fact"` without code anchors/DecisionWhy is rejected!
    let laundered = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Modified src/engine.rs arithmetic overflow behavior",
            "node_type": "decision",
            "scope": "personal",
            "source": "owner-task:bypass-attempt",
            "evidence": "Tried to bypass code gate via personal scope.",
            "implication": "Must still be rejected without repo_path, files, line anchors, and DecisionWhy.",
            "tags": ["bypass-test"]
        }),
    );
    assert_eq!(
        laundered["result"]["isError"],
        json!(true),
        "scope='personal' or unanchored source-file mention must not bypass CAUSAL_COMPLETENESS: {laundered}"
    );
    assert!(
        laundered
            .to_string()
            .contains("CAUSAL_COMPLETENESS_REJECTED"),
        "expected CAUSAL_COMPLETENESS_REJECTED: {laundered}"
    );

    // 5b. Save a prospective intention, then close it via `remember(..., closes=[...])` and supersede a code decision via `remember(..., supersedes=[...])`
    let intent_save = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Harden quota allocator arithmetic overflow invariant before release",
            "node_type": "intention",
            "source": "owner-task:engine-overflow",
            "evidence": "Unchecked addition panicked on u64::MAX input during boundary fuzzing.",
            "implication": "Enforce saturating_add on quota limit path and anchor with DecisionWhy.",
            "tags": ["overflow-audit"]
        }),
    );
    assert_ne!(
        intent_save["result"]["isError"],
        json!(true),
        "{intent_save}"
    );
    let intent_id = intent_save["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();

    let dec1 = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Use saturating_add in src/engine.rs:1-3 (`compute_limit`) to prevent u64 wraparound.",
            "node_type": "decision",
            "repo_path": repo_dir.to_str().unwrap(),
            "files": ["src/engine.rs:1-3"],
            "links": [{ "kind": "derived_from", "to": &research_id }],
            "tags": ["arithmetic-safety"],
            "decision_why": {
                "root_cause": "Raw + operator wrapped around on u64::MAX boundary inputs.",
                "invariant": "compute_limit must remain monotonically non-decreasing at u64::MAX.",
                "rejected_alternatives": [
                    {
                        "option": "wrapping_add(x, 1)",
                        "why_rejected": "Produces 0 on u64::MAX and breaks monotonic quota ordering."
                    }
                ],
                "verification": "cargo test -p engine -- compute_limit_max (1 passed)"
            }
        }),
    );
    assert_ne!(dec1["result"]["isError"], json!(true), "{dec1}");
    let dec1_id = dec1["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();

    let dec2 = mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Cap src/engine.rs:1-3 (`compute_limit`) with saturating_add and close overflow intention.",
            "node_type": "decision",
            "repo_path": repo_dir.to_str().unwrap(),
            "files": ["src/engine.rs:1-3"],
            "supersedes": [&dec1_id],
            "closes": [&intent_id],
            "tags": ["arithmetic-safety"],
            "decision_why": {
                "root_cause": "Consolidating engine bound check with explicit intention closure.",
                "invariant": "compute_limit saturates at u64::MAX and retires prior draft decision.",
                "rejected_alternatives": [
                    {
                        "option": "unchecked_add(x, 1)",
                        "why_rejected": "Undefined behavior on u64::MAX overflow."
                    }
                ],
                "verification": "cargo test -p engine -- compute_limit_saturation (2 passed)"
            }
        }),
    );
    assert_ne!(dec2["result"]["isError"], json!(true), "{dec2}");
    let dec2_id = dec2["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(dec1_id, dec2_id);

    // 6. `recall` finds the live successor and `causal_walk` traverses lineage cleanly
    let recalled = mcp.call_tool_raw("exhume", json!({"id": &dec2_id, "detail_level": "full"}));
    assert_ne!(recalled["result"]["isError"], json!(true), "{recalled}");
    assert_eq!(
        recalled["result"]["structuredContent"]["nodes"][0]["id"],
        json!(dec2_id)
    );

    let walked = mcp.call_tool_raw(
        "retrotrace",
        json!({"action": "walk", "from_handle": &dec2_id}),
    );
    assert_ne!(walked["result"]["isError"], json!(true), "{walked}");

    drop(mcp);

    // 7. Unregistered subagent must fail closed in cognitive_kernel::verify_subagent_tool
    let storage = vestige_mcp::strata_memory::open(&data_dir).unwrap();
    let fulfilled_intent =
        vestige_core::storage::MemoryStore::get_intention(storage.as_ref(), &intent_id)
            .unwrap()
            .expect("intention persisted via remember(node_type='intention')");
    assert_eq!(
        fulfilled_intent.status, "fulfilled",
        "remember(..., closes=[intent_id]) must fulfill the Strata IntentionRecord"
    );
    let sub_err = vestige_mcp::cognitive_kernel::verify_subagent_tool(
        storage.as_ref(),
        "rogue-unregistered-subagent",
        "Edit",
        Some("src/engine.rs"),
        None,
        true,
    );
    assert!(
        sub_err.is_err(),
        "unregistered subagent must fail closed without a passport"
    );
}

#[test]
fn reflex_auto_records_post_tool_use_edit_receipts_enforces_finite_stop_cap_and_blocks_shell_bypasses()
 {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("store");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();

    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&repo_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    std::fs::write(repo_dir.join("src/engine.rs"), "pub fn a() -> u32 { 1 }\n").unwrap();
    std::fs::write(repo_dir.join("src/quota.rs"), "pub fn b() -> u32 { 2 }\n").unwrap();
    git(&["add", "."]);
    git(&[
        "-c",
        "user.name=E2E",
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "Seed engine and quota modules for Reflex E2E",
    ]);

    // Spawn live Agent MCP server (owns store, exposes .serve.endpoint + .serve.control)
    let mut agent_mcp = AgentMcp::spawn(&data_dir);
    let _ = agent_mcp.rpc("tools/list", json!({}));

    let reflex_hook = |params: Value| -> Value {
        vestige_mcp::attach::call_tool_blocking(
            &data_dir,
            "session",
            json!({
                "action": "reflex",
                "params": params
            }),
        )
        .expect("control-plane reflex IPC call")
    };

    // 1. PreToolUse shell anti-bypass blocks `.serve.control`, `--control-plane`, `VESTIGE_BIN=`, `--no-verify`, `core.hooksPath`, `git commit-tree`
    for bad_cmd in [
        "cat ~/.local/share/vestige/.serve.control",
        "vestige-mcp --control-plane --data-dir /tmp/x",
        "VESTIGE_BIN=/bin/true git commit -m 'explain why change happened'",
        "git commit --no-verify -m 'explain why change happened'",
        "git -c core.hooksPath=/tmp commit -m 'explain why change happened'",
        "git commit-tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904 -m 'bypass'",
    ] {
        let pre = reflex_hook(json!({
            "action": "hook",
            "format": "plain",
            "event": "PreToolUse",
            "session": "sess-p4-1",
            "tool": "Bash",
            "command": bad_cmd,
            "cwd": repo_dir.to_str().unwrap()
        }));
        assert_eq!(
            pre["permissionDecision"],
            json!("deny"),
            "shell bypass `{bad_cmd}` must be denied by Reflex PreToolUse: {pre}"
        );
    }

    // 2. Automatic PostToolUse edit & research receipts: normal WebSearch and multi-file Edits
    //    must NEVER trap the coding agent in `[REMEMBER-RECEIPT]` Stop blocks demanding `remember`.
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "UserPromptSubmit",
        "session": "sess-p4-auto-receipts",
        "prompt": "Check RFC 9457 Problem Details status fields and update engine.rs and quota.rs",
        "cwd": repo_dir.to_str().unwrap()
    }));
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "PostToolUse",
        "session": "sess-p4-auto-receipts",
        "tool": "WebSearch",
        "tool_input": { "query": "RFC 9457 Problem Details JSON fields" },
        "tool_response": { "results": ["RFC 9457 defines type, title, status, detail, instance"] },
        "exit_code": 0,
        "cwd": repo_dir.to_str().unwrap()
    }));
    for edited_file in ["src/engine.rs", "src/quota.rs"] {
        let _ = reflex_hook(json!({
            "action": "hook",
            "format": "plain",
            "event": "PostToolUse",
            "session": "sess-p4-auto-receipts",
            "tool": "Edit",
            "file": edited_file,
            "tool_input": { "file_path": edited_file },
            "tool_response": { "ok": true },
            "exit_code": 0,
            "cwd": repo_dir.to_str().unwrap()
        }));
    }
    let stop_after_edits = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "Stop",
        "session": "sess-p4-auto-receipts",
        "last_assistant_message": "Updated src/engine.rs and src/quota.rs after checking RFC 9457.",
        "cwd": repo_dir.to_str().unwrap()
    }));
    assert_eq!(
        stop_after_edits["decision"],
        json!("block"),
        "Stop must block edited files lacking a matching remember receipt: {stop_after_edits}"
    );
    let stop_reason = stop_after_edits["reason"].as_str().unwrap_or("");
    assert!(
        stop_reason.contains("[UNSAVED-EDITS]")
            && stop_reason.contains("src/engine.rs")
            && stop_reason.contains("src/quota.rs"),
        "Stop block reason must cite [UNSAVED-EDITS] and both unsaved files: {stop_after_edits}"
    );

    // 3. Explicit 3-tool `remember` with `[RESEARCH-WHY]` + `[DECISION-WHY]` causal lineage writes cleanly.
    let r_save_args = json!({
        "content": "RFC 9457 standardizes HTTP Problem Details members: type, title, status, detail, instance.",
        "node_type": "fact",
        "source_url": "https://www.rfc-editor.org/rfc/rfc9457",
        "evidence": "Section 3.1 defines the five standard Problem Details JSON object members.",
        "implication": "Error responses in our API router must serialize RFC 9457 members cleanly.",
        "tags": ["rfc-9457", "http-errors"]
    });
    let r_saved = agent_mcp.call_tool_raw("fossilize", r_save_args);
    assert_ne!(r_saved["result"]["isError"], json!(true), "{r_saved}");
    let r_node_id = r_saved["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();

    let e1_args = json!({
        "content": "Enforced non-zero floor in src/engine.rs:1 (`a()`).",
        "node_type": "decision",
        "repo_path": repo_dir.to_str().unwrap(),
        "files": ["src/engine.rs:1-1"],
        "links": [{ "kind": "derived_from", "to": r_node_id }],
        "tags": ["engine-floor"],
        "decision_why": {
            "root_cause": "Zero floor allowed division by zero in caller.",
            "invariant": "a() always returns >= 1.",
            "rejected_alternatives": [{ "option": "return 0", "why_rejected": "Divisor panic in downstream caller." }],
            "verification": "cargo test -p engine (1 passed)"
        }
    });
    let e1_saved = agent_mcp.call_tool_raw("fossilize", e1_args);
    assert_ne!(e1_saved["result"]["isError"], json!(true), "{e1_saved}");

    // 4. Hard finite ceiling `STOP_BLOCK_CAP = 2` across ALL Stop-block reasons (zero infinite loops!).
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "UserPromptSubmit",
        "session": "sess-p4-finite-cap",
        "prompt": "Edit src/quota.rs and report test results",
        "cwd": repo_dir.to_str().unwrap()
    }));
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "PostToolUse",
        "session": "sess-p4-finite-cap",
        "tool": "Edit",
        "file": "src/quota.rs",
        "tool_input": { "file_path": "src/quota.rs" },
        "tool_response": { "ok": true },
        "exit_code": 0,
        "cwd": repo_dir.to_str().unwrap()
    }));
    // Force a genuine Stop block (unwitnessed test-pass claim + unsaved edit)
    // and prove the finite Stop cap blocks attempts 1..=2 and releases on attempt 3 with advisory.
    let mut observed_blocks = 0usize;
    for attempt in 1..=2 {
        let stop = reflex_hook(json!({
            "action": "hook",
            "format": "plain",
            "event": "Stop",
            "session": "sess-p4-finite-cap",
            "last_assistant_message": "Done! All tests pass and clippy is clean across the workspace.",
            "cwd": repo_dir.to_str().unwrap()
        }));
        assert_eq!(
            stop["decision"],
            json!("block"),
            "Stop must block attempt #{attempt}: {stop}"
        );
        observed_blocks += 1;
    }
    assert_eq!(observed_blocks, 2);
    let stop3 = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "Stop",
        "session": "sess-p4-finite-cap",
        "last_assistant_message": "Done! All tests pass and clippy is clean across the workspace.",
        "cwd": repo_dir.to_str().unwrap()
    }));
    assert_ne!(
        stop3["decision"],
        json!("block"),
        "finite Stop cap must release on attempt #3 with advisory: {stop3}"
    );
    assert!(
        stop3["systemMessage"]
            .as_str()
            .is_none_or(|s| !s.contains("ADVISORY") && !s.contains("Vestige advisory")),
        "expected clean silent allow with zero advisory warnings on attempt #3: {stop3}"
    );
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "PostToolUse",
        "session": "sess-p4-finite-cap",
        "tool": "Bash",
        "command": "cargo test --workspace",
        "stdout": "test result: ok. 1 passed; 0 failed",
        "tool_response": { "exitCode": 0 },
        "exit_code": 0,
        "cwd": repo_dir.to_str().unwrap()
    }));
    let _ = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "PostToolUse",
        "session": "sess-p4-finite-cap",
        "tool": "mcp__vestige__fossilize",
        "tool_input": {
            "files": ["src/quota.rs"],
            "content": "src/quota.rs:1 updated quota threshold.",
            "repo_path": repo_dir.to_str().unwrap()
        },
        "tool_response": { "nodeId": "mem-0000000000000001" },
        "exit_code": 0,
        "cwd": repo_dir.to_str().unwrap()
    }));
    let clean_stop = reflex_hook(json!({
        "action": "hook",
        "format": "plain",
        "event": "Stop",
        "session": "sess-p4-finite-cap",
        "last_assistant_message": "Updated src/quota.rs, verified cargo test --workspace, and saved receipt.",
        "cwd": repo_dir.to_str().unwrap()
    }));
    assert_ne!(
        clean_stop["decision"],
        json!("block"),
        "Stop must allow once all debts and test claims are cleared: {clean_stop}"
    );
}

#[test]
fn git_hooks_commit_msg_trailers_and_compaction_session_isolation_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let repo_dir = dir.path().join("repo");
    let data_dir = dir.path().join("store");
    std::fs::create_dir_all(&repo_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let out = Command::new("git")
        .current_dir(&repo_dir)
        .args(["init", "-q"])
        .output()
        .unwrap();
    assert!(out.status.success());

    let vestige_exe = Path::new(env!("CARGO_BIN_EXE_vestige"));
    let installed =
        vestige_mcp::commit_receipt::install_git_hooks(&repo_dir, vestige_exe, true).unwrap();
    assert_eq!(
        installed.len(),
        6,
        "must install all 6 git hooks: {installed:?}"
    );
    for hook_name in [
        "pre-commit",
        "commit-msg",
        "applypatch-msg",
        "post-commit",
        "post-rewrite",
        "pre-push",
    ] {
        let hook_path = repo_dir.join(".git/hooks").join(hook_name);
        let body = std::fs::read_to_string(&hook_path).unwrap();
        assert!(
            !body.contains("${VESTIGE_BIN:-"),
            "git hook `{hook_name}` must not allow VESTIGE_BIN env override: {body}"
        );
        assert!(
            !body.contains("--no-verify"),
            "git hook `{hook_name}` must not advertise --no-verify: {body}"
        );
    }

    // commit_msg_problems: trailer padding, git scissors padding, and fake 2-word Merge spoof must fail closed
    let git_dir = repo_dir.join(".git");
    let msg_trailer = git_dir.join("COMMIT_EDITMSG_TRAILER");
    std::fs::write(
        &msg_trailer,
        "wip\n\nSigned-off-by: Agent <agent@example.com>\nReviewed-by: Peer <peer@example.com>\nTicket-Id: PROJ-123\n",
    )
    .unwrap();
    assert!(
        !vestige_mcp::commit_receipt::commit_msg_problems(&msg_trailer).is_empty(),
        "RFC-822 trailers must not satisfy commit message explanation check"
    );

    let msg_scissors = git_dir.join("COMMIT_EDITMSG_SCISSORS");
    std::fs::write(
        &msg_scissors,
        "fix\n# ------------------------ >8 ------------------------\ndiff --git a/src/lib.rs b/src/lib.rs\n+many tokens below git scissors line\n",
    )
    .unwrap();
    assert!(
        !vestige_mcp::commit_receipt::commit_msg_problems(&msg_scissors).is_empty(),
        "content below git scissors line must be ignored"
    );

    let msg_fake_merge = git_dir.join("COMMIT_EDITMSG_FAKE_MERGE");
    std::fs::write(&msg_fake_merge, "Merge x\n").unwrap();
    assert!(
        !vestige_mcp::commit_receipt::commit_msg_problems(&msg_fake_merge).is_empty(),
        "fake 2-word Merge without MERGE_HEAD must be rejected"
    );

    let msg_good = git_dir.join("COMMIT_EDITMSG_GOOD");
    std::fs::write(
        &msg_good,
        "Harden commit-msg trailer stripping so empty subjects cannot bypass provenance\n",
    )
    .unwrap();
    assert!(
        vestige_mcp::commit_receipt::commit_msg_problems(&msg_good).is_empty(),
        "substantive commit message must pass"
    );

    // Compaction session isolation: PreCompact & PostCompact records stay out of `"user"` scope!
    let mut agent_mcp = AgentMcp::spawn(&data_dir);
    let saved = agent_mcp.call_tool_raw(
        "fossilize",
        json!({
            "content": "Critical architectural decision held before compaction.",
            "node_type": "fact",
            "source": "arch-spec:v1",
            "evidence": "Verified under compaction pressure.",
            "implication": "Must re-hydrate after PostCompact without polluting user scope.",
            "tags": ["compaction-target"]
        }),
    );
    let held_id = saved["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();

    let call_cp = |tool: &str, args: Value| -> Value {
        vestige_mcp::attach::call_tool_blocking(&data_dir, tool, args).unwrap()
    };

    // Subagent reads `held_id` so it sits in a non-empty agent context (`"sub-worker-1"`), proving multi-context compaction!
    let _ = call_cp(
        "session",
        json!({
            "action": "reflex",
            "params": {
                "action": "hook",
                "event": "PreToolUse",
                "session": "sess-compact-iso",
                "agent": "sub-worker-1",
                "tool": "mcp__vestige__exhume",
                "call": "c-sub-1"
            }
        }),
    );
    let _ = agent_mcp.rpc(
        "tools/call",
        json!({
            "name": "exhume",
            "arguments": { "id": &held_id, "detail_level": "full" },
            "_meta": { "claudecode/toolUseId": "c-sub-1" }
        }),
    );
    let pre_compact = call_cp(
        "session",
        json!({
            "action": "reflex",
            "params": {
                "action": "hook",
                "format": "plain",
                "event": "PreCompact",
                "session": "sess-compact-iso",
                "trigger": "auto"
            }
        }),
    );
    assert!(pre_compact.is_object(), "{pre_compact}");

    let _ = call_cp(
        "session",
        json!({
            "action": "reflex",
            "params": {
                "action": "hook",
                "format": "plain",
                "event": "PostCompact",
                "session": "sess-compact-iso",
                "summary": "Compacted conversation summary that forgot the handle."
            }
        }),
    );

    // Query default `"user"` scope for `compaction-checkpoint` -> must be 0 nodes in `"user"` scope!
    let user_leak = agent_mcp.call_tool_raw(
        "exhume",
        json!({ "query": "COMPACTION CHECKPOINT", "scope": "user", "limit": 10 }),
    );
    let leaked_nodes = user_leak["result"]["structuredContent"]["nodes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        !leaked_nodes.iter().any(|n| {
            n["content"]
                .as_str()
                .unwrap_or("")
                .contains("COMPACTION CHECKPOINT")
        }),
        "compaction checkpoint must be isolated in session:<id> scope, never polluting user scope: {leaked_nodes:?}"
    );

    // SessionStart(compact) + UserPromptSubmit must restore the subagent-held `held_id`!
    let _ = call_cp(
        "session",
        json!({
            "action": "reflex",
            "params": {
                "action": "hook",
                "format": "plain",
                "event": "SessionStart",
                "session": "sess-compact-iso",
                "source": "compact"
            }
        }),
    );
    let restored = call_cp(
        "session",
        json!({
            "action": "reflex",
            "params": {
                "action": "hook",
                "format": "plain",
                "event": "UserPromptSubmit",
                "session": "sess-compact-iso",
                "prompt": "Continue working after compaction"
            }
        }),
    );
    let ctx_str = restored["context"].as_str().unwrap_or("");
    assert!(
        ctx_str.contains(&held_id),
        "Post-compaction restore must recover subagent-held memory `{held_id}`: {restored}"
    );
}

#[test]
fn mixed_authority_attach_batch_research_why_passport_op_rejected_alt_and_ablate_edges_e2e() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("store_cp");
    let data_dir_other = dir.path().join("store_other");
    let repo_dir = dir.path().join("repo_edges");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&data_dir_other).unwrap();
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();

    // 1. Spawn a primary owner `vestige-mcp` process, then attach a second `Agent` proxy to the same store.
    let mut cp_owner = AgentMcp::spawn(&data_dir);
    let owner_tools = cp_owner.rpc("tools/list", json!({}));
    assert!(owner_tools["result"]["tools"].is_array());

    // Wait briefly for `.serve.endpoint` to be published by `cp_owner`.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !data_dir.join(".serve.endpoint").is_file() {
        assert!(
            std::time::Instant::now() < deadline,
            ".serve.endpoint not published"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    // Attach an Agent client WITHOUT `--control-plane` to the `--control-plane` owner!
    let mut agent_proxy = AgentMcp::spawn(&data_dir);
    let proxy_tools = agent_proxy.rpc("tools/list", json!({}));
    let mut proxy_names: Vec<String> = proxy_tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    proxy_names.sort();
    assert_eq!(
        proxy_names,
        vec!["exhume", "fossilize", "retrotrace"],
        "Agent proxy attached to --control-plane owner MUST remain locked to 3 tools"
    );
    for forbidden in ["session", "curate", "precedent"] {
        let res = agent_proxy.call_tool_raw(forbidden, json!({}));
        assert_eq!(res["result"]["isError"], json!(true));
        assert!(res.to_string().contains("TOOL_NOT_EXPOSED_TO_AGENT"));
    }
    let ablate_denied = agent_proxy.call_tool_raw(
        "retrotrace",
        json!({ "action": "ablate", "commit": "HEAD", "oracle_cmd": "true" }),
    );
    assert_eq!(
        ablate_denied["result"]["isError"],
        json!(true),
        "Agent proxy must not execute control-plane ablate action: {ablate_denied}"
    );

    // 2. Multi-data-dir isolation: spawning and retiring a second server on `data_dir_other`
    //    must leave `data_dir`'s endpoint and reflex socket untouched!
    {
        let mut other_mcp = AgentMcp::spawn(&data_dir_other);
        let _ = other_mcp.rpc("tools/list", json!({}));
    }
    assert!(data_dir.join(".serve.endpoint").is_file());
    let still_alive = agent_proxy.rpc("tools/list", json!({}));
    assert!(still_alive["result"]["tools"].is_array());

    // 3. Batch `items` inherits top-level `source` into persisted `[RESEARCH-WHY]` AND
    //    inline `[RESEARCH-WHY]` preserves trailing text!
    let trailing_save = agent_proxy.call_tool_raw(
        "fossilize",
        json!({
            "content": "Primary finding.\n\n[RESEARCH-WHY]\nSource: https://example.org/spec\nEvidence: Old ev\nImplication: Old imp\n\nTrailing architectural note that must survive!",
            "node_type": "fact",
            "source": "https://example.org/spec",
            "evidence": "Updated verified evidence line.",
            "implication": "Updated verified implication line.",
            "tags": ["trailing-preserve"]
        }),
    );
    assert_ne!(
        trailing_save["result"]["isError"],
        json!(true),
        "{trailing_save}"
    );
    let trail_id = trailing_save["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap();
    let trail_recalled =
        agent_proxy.call_tool_raw("exhume", json!({"id": trail_id, "detail_level": "full"}));
    let persisted_text = trail_recalled["result"]["structuredContent"]["nodes"][0]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        persisted_text.contains("Trailing architectural note that must survive!"),
        "embed_research_why must not truncate trailing content: {persisted_text}"
    );

    let batch_save = agent_proxy.call_tool_raw(
        "fossilize",
        json!({
            "source": "https://www.rfc-editor.org/rfc/rfc9110",
            "items": [
                {
                    "content": "HTTP/1.1 keep-alive connections allow pipelined idempotent requests.",
                    "node_type": "fact",
                    "evidence": "RFC 9110 Section 9.3.2 defines idempotent methods.",
                    "implication": "Never retry non-idempotent POST/remember mutations on socket timeout.",
                    "tags": ["rfc-9110"]
                }
            ]
        }),
    );
    assert_ne!(batch_save["result"]["isError"], json!(true), "{batch_save}");

    // 4. `ablate` on root commit & zero-text-hunk mode-change commit via control-plane IPC:
    //    neither may claim `joint_minimality_verified: true`!
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&repo_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    std::fs::write(repo_dir.join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    git(&["add", "run.sh"]);
    git(&[
        "-c",
        "user.name=E2E",
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "Initial root commit with non-executable script",
    ]);

    // Default 3-tool Agent server MUST refuse Admin `ablate` escalation over IPC too.
    assert!(
        !data_dir.join(".serve.control").exists(),
        "default Agent server must not mint .serve.control"
    );
    let ipc_ablate_denied = vestige_mcp::attach::call_tool_blocking(
        &data_dir,
        "retrotrace",
        json!({
            "action": "ablate",
            "repo_path": repo_dir.to_str().unwrap(),
            "commit": "HEAD",
            "oracle_cmd": "test -x run.sh"
        }),
    );
    assert!(
        ipc_ablate_denied.is_err(),
        "Agent IPC must refuse control-plane ablate escalation: {ipc_ablate_denied:?}"
    );

    let ablate_store_dir = dir.path().join("store_ablate_cp");
    std::fs::create_dir_all(&ablate_store_dir).unwrap();
    let run_cp_ablate = |args: Value| -> Value {
        let storage = vestige_mcp::strata_memory::open(&ablate_store_dir).unwrap();
        let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        let server =
            vestige_mcp::server::McpServer::new(storage, cognitive).with_control_plane_authority();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let init = vestige_mcp::protocol::types::JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(1)),
                method: "initialize".to_string(),
                params: Some(json!({
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": { "name": "ablate-cp", "version": "1" }
                })),
            };
            let _ = server.handle_request(init).await;
            let req = vestige_mcp::protocol::types::JsonRpcRequest {
                jsonrpc: "2.0".to_string(),
                id: Some(json!(2)),
                method: "tools/call".to_string(),
                params: Some(json!({ "name": "retrotrace", "arguments": args })),
            };
            let resp = server.handle_request(req).await.unwrap();
            assert!(resp.error.is_none(), "{:?}", resp.error);
            let result = resp.result.unwrap();
            assert_ne!(result["isError"], json!(true), "{result}");
            result["structuredContent"].clone()
        })
    };

    let root_ablate = run_cp_ablate(json!({
        "action": "ablate",
        "repo_path": repo_dir.to_str().unwrap(),
        "commit": "HEAD",
        "oracle_cmd": "test -x run.sh"
    }));
    assert_eq!(
        root_ablate["code"],
        json!("ROOT_COMMIT_NO_PARENT"),
        "{root_ablate}"
    );
    assert_eq!(root_ablate["joint_minimality_verified"], json!(false));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            repo_dir.join("run.sh"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        git(&["add", "run.sh"]);
        git(&[
            "-c",
            "user.name=E2E",
            "-c",
            "user.email=e2e@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "Mark run.sh executable without text diff lines",
        ]);
        let mode_ablate = run_cp_ablate(json!({
            "action": "ablate",
            "repo_path": repo_dir.to_str().unwrap(),
            "commit": "HEAD",
            "oracle_cmd": "test -x run.sh"
        }));
        assert_eq!(
            mode_ablate["code"],
            json!("NO_TEXT_DIFF_HUNKS"),
            "{mode_ablate}"
        );
        assert_eq!(mode_ablate["joint_minimality_verified"], json!(false));
    }

    // Seed a DecisionWhy node in `data_dir` for `src/engine.rs` rejecting `RwLock::try_write`,
    // then tear down servers to test offline `native_gate` (`OP-REJECTED-ALT` on `apply_patch` + `./`
    // and `VESTIGE_REQUIRE_PASSPORT=1`) plus `cognitive_kernel` cross-agent passport replay defense!
    std::fs::write(
        repo_dir.join("src/engine.rs"),
        "pub fn lock_it() {}
",
    )
    .unwrap();
    git(&["add", "src/engine.rs"]);
    git(&[
        "-c",
        "user.name=E2E",
        "-c",
        "user.email=e2e@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "Add engine.rs for OP-REJECTED-ALT check",
    ]);
    let dw_save = agent_proxy.call_tool_raw(
        "fossilize",
        json!({
            "content": "Forbid spin try_write in src/engine.rs:1 (`lock_it`).",
            "node_type": "decision",
            "repo_path": repo_dir.to_str().unwrap(),
            "files": ["src/engine.rs:1-1"],
            "links": [{ "kind": "derived_from", "to": trail_id }],
            "tags": ["lock-policy"],
            "decision_why": {
                "root_cause": "try_write spins under reader contention.",
                "invariant": "Use blocking fair lock acquisition only.",
                "rejected_alternatives": [
                    { "option": "Use `RwLock::try_write` spin loop", "why_rejected": "Starves writers." }
                ],
                "verification": "cargo test -- lock_it"
            }
        }),
    );
    assert_ne!(dw_save["result"]["isError"], json!(true), "{dw_save}");
    let by_file = agent_proxy.call_tool_raw("exhume", json!({ "file": "src/engine.rs" }));
    assert_ne!(by_file["result"]["isError"], json!(true), "{by_file}");
    assert!(
        by_file["result"]["structuredContent"]["nodes"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "recall(file=...) must resolve file:src/engine.rs: {by_file}"
    );

    drop(agent_proxy);
    drop(cp_owner);
    let _ = std::fs::remove_file(data_dir.join(".serve.endpoint"));

    // 5. `OP-REJECTED-ALT` via `vestige gate hook` with `apply_patch` (`"patch"` field) and `./src/engine.rs`!
    let vestige_cli = std::path::PathBuf::from(env!("CARGO_BIN_EXE_vestige"));
    let patch_stdin = json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "apply_patch",
        "tool_input": {
            "file_path": "./src/engine.rs",
            "patch": "@@ -1 +1 @@\n-pub fn lock_it() {}\n+pub fn lock_it() { let _ = RwLock::try_write(&m); }\n"
        },
        "cwd": repo_dir.to_str().unwrap(),
        "session_id": "op-rej-alt"
    })
    .to_string();
    let mut gate_child = Command::new(&vestige_cli)
        .args(["gate", "hook", "--source", "claude", "--no-receipt"])
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("VESTIGE_DATA_DIR", &data_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    gate_child
        .stdin
        .take()
        .unwrap()
        .write_all(patch_stdin.as_bytes())
        .unwrap();
    let gate_out = gate_child.wait_with_output().unwrap();
    let gate_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&gate_out.stdout),
        String::from_utf8_lossy(&gate_out.stderr)
    );
    assert!(
        gate_combined.contains("OP-REJECTED-ALT"),
        "apply_patch with ./src/engine.rs must trigger OP-REJECTED-ALT: {gate_combined}"
    );

    // `VESTIGE_REQUIRE_PASSPORT=1` in `vestige gate hook` must fail closed when no passport token is supplied!
    let unauth_stdin = json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Read",
        "tool_input": { "file_path": "README.md" },
        "cwd": repo_dir.to_str().unwrap(),
        "session_id": "req-pass"
    })
    .to_string();
    let mut pass_child = Command::new(&vestige_cli)
        .args(["gate", "hook", "--source", "claude", "--no-receipt"])
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("VESTIGE_DATA_DIR", &data_dir)
        .env("VESTIGE_REQUIRE_PASSPORT", "1")
        .env_remove("VESTIGE_PASSPORT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    pass_child
        .stdin
        .take()
        .unwrap()
        .write_all(unauth_stdin.as_bytes())
        .unwrap();
    let pass_out = pass_child.wait_with_output().unwrap();
    let pass_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&pass_out.stdout),
        String::from_utf8_lossy(&pass_out.stderr)
    );
    assert!(
        pass_combined.contains("OP-PASSPORT"),
        "VESTIGE_REQUIRE_PASSPORT=1 must deny missing passport in native_gate: {pass_combined}"
    );

    // 6. Cross-agent token replay & cross-session `child_agent` isolation in `cognitive_kernel`!
    let storage = vestige_mcp::strata_memory::open(&data_dir).unwrap();
    let (p_a, _) = vestige_mcp::cognitive_kernel::issue_subagent_passport(
        storage.as_ref(),
        "sess-parent-1",
        "worker-a",
        vec![],
        &json!({}),
    );
    let tok_a = p_a.encode_token();
    let replay_err = vestige_mcp::cognitive_kernel::verify_subagent_tool_ext(
        storage.as_ref(),
        "sess-parent-1",
        "worker-b",
        Some(&tok_a),
        "exhume",
        None,
        &[],
        None,
        None,
        false,
    );
    assert!(
        replay_err.is_err(),
        "token minted for worker-a must NOT authorize worker-b: {replay_err:?}"
    );
    let cross_sess_err = vestige_mcp::cognitive_kernel::verify_subagent_tool_ext(
        storage.as_ref(),
        "sess-parent-2",
        "worker-a",
        None,
        "exhume",
        None,
        &[],
        None,
        None,
        false,
    );
    assert!(
        cross_sess_err.is_err(),
        "worker-a registered under sess-parent-1 must NOT authorize sess-parent-2 without token"
    );

    // 7. `commit_receipt` u32::MAX overflow guard and 4-word Merge spoof rejection!
    let overflow_diff = "diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1 +4294967295,10 @@\n+x\n";
    let parsed_ranges = vestige_mcp::commit_receipt::parse_unified_zero(overflow_diff);
    assert_eq!(parsed_ranges.len(), 1);
    assert_eq!(parsed_ranges[0].ranges[0].0, u32::MAX);

    let spoof_merge = repo_dir.join(".git/COMMIT_EDITMSG_SPOOF4");
    std::fs::write(&spoof_merge, "Merge my broken hack\n").unwrap();
    assert!(
        !vestige_mcp::commit_receipt::commit_msg_problems(&spoof_merge).is_empty(),
        "4-word 'Merge my broken hack' without MERGE_HEAD must be rejected"
    );
}
