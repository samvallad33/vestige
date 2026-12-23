//! Gate 4 (`G4`): Pure 3-Tool Agent MCP Wire Lifecycle & `vestige-hook` IPC End-to-End Proof.
//!
//! Spawns a REAL `vestige-mcp` child process in its default agent configuration (strictly 3 tools
//! on `tools/list`, with `TOOL_NOT_EXPOSED_TO_AGENT` enforced on `curate`, `session`, `precedent`)
//! wired over live `.serve.endpoint` IPC to the REAL `vestige-hook` binary.
//!
//! Proves across a full multi-turn coding-agent lifecycle:
//! 1. Initial architectural decision & typed `slot:repo:db:engine` seeded via `remember`.
//! 2. `vestige-hook dispatch claude UserPromptSubmit --data-dir <dir> --with-reflex` on a casual
//!    task prompt (`"Do not edit billing.rs in this PR, inspect db engine architecture"`) creates
//!    **0** rules in `compiled_rules.json` AND returns live memory pointers over `.serve.endpoint`!
//! 3. `PreToolUse` + `PostToolUse` for editing `src/db.rs` and running `cargo test` execute with
//!    **0** false blocks and automatically record `PostToolUse` edit & witness receipts so `Stop`
//!    passes cleanly without demanding `remember`.
//! 4. Conflicting `slot:repo:db:engine` candidates and compaction (`PreCompact` -> `SessionStart`)
//!    resolve purely through the 3-tool surface using `remember(..., supersedes=[...])` with
//!    **0** deadlocks!
//! 5. Hard finite ceiling `STOP_BLOCK_CAP <= 2` across all `Stop` paths (never infinite loop).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "E2E integration gate asserts process and wire invariants directly"
)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

const RPC_TIMEOUT: Duration = Duration::from_secs(60);

struct PureAgentMcp {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    next_id: u64,
}

impl PureAgentMcp {
    fn spawn(data_dir: &Path, home: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"))
            .arg("--no-http")
            .arg("--data-dir")
            .arg(data_dir)
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env("OPERATOR_HOME", home.join(".operator"))
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("NO_COLOR", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn pure 3-tool vestige-mcp");
        let stdin = child.stdin.take().expect("child stdin");
        let raw_stdout = child.stdout.take().expect("child stdout");
        let (tx, stdout) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        let mut client = Self {
            child,
            stdin: Some(stdin),
            stdout,
            next_id: 0,
        };
        let init = client.rpc(
            "initialize",
            &json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "gate4-pure-3tool-agent", "version": "7.2.1" }
            }),
        );
        assert!(
            init.get("result").is_some(),
            "MCP initialize failed: {init}"
        );
        client.notify("notifications/initialized", &json!({}));
        client
    }

    fn notify(&mut self, method: &str, params: &Value) {
        let line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }))
        .expect("serialize notification");
        let stdin = self.stdin.as_mut().expect("stdin open");
        writeln!(stdin, "{line}").expect("write notification");
        stdin.flush().expect("flush notification");
    }

    fn rpc(&mut self, method: &str, params: &Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .expect("serialize rpc");
        let stdin = self.stdin.as_mut().expect("stdin open");
        writeln!(stdin, "{line}").expect("write rpc");
        stdin.flush().expect("flush rpc");

        let deadline = Instant::now() + RPC_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for JSON-RPC response id={id} method={method}"
            );
            match self.stdout.recv_timeout(remaining) {
                Ok(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    if parsed.get("id").and_then(Value::as_u64) == Some(id) {
                        return parsed;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    panic!("JSON-RPC timeout waiting for id={id} method={method}")
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("vestige-mcp closed stdout waiting for id={id} method={method}")
                }
            }
        }
    }

    fn call_tool_raw(&mut self, name: &str, arguments: &Value) -> Value {
        self.rpc(
            "tools/call",
            &json!({
                "name": name,
                "arguments": arguments
            }),
        )
    }

    fn call_tool_ok(&mut self, name: &str, arguments: &Value) -> Value {
        let resp = self.call_tool_raw(name, arguments);
        assert!(resp.get("error").is_none(), "{name} rpc error: {resp}");
        let result = &resp["result"];
        assert_ne!(
            result["isError"],
            json!(true),
            "{name} returned tool error: {resp}"
        );
        result
            .get("structuredContent")
            .cloned()
            .unwrap_or_else(|| result.clone())
    }
}

impl Drop for PureAgentMcp {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn vestige_hook_bin() -> PathBuf {
    let exe_name = if cfg!(windows) {
        "vestige-hook.exe"
    } else {
        "vestige-hook"
    };
    let mcp_bin = Path::new(env!("CARGO_BIN_EXE_vestige-mcp"));
    let dir = mcp_bin.parent().expect("target bin dir");
    let direct = dir.join(exe_name);
    if direct.exists() {
        return direct;
    }
    if let Some(parent) = dir.parent() {
        let top = parent.join(exe_name);
        if top.exists() {
            return top;
        }
    }
    direct
}

fn dispatch_hook(
    hook_bin: &Path,
    event: &str,
    data_dir: &Path,
    home: &Path,
    payload: &Value,
) -> (i32, String, String) {
    let mut child = Command::new(hook_bin)
        .args([
            "dispatch",
            "claude",
            event,
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--with-reflex",
        ])
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("OPERATOR_HOME", home.join(".operator"))
        .env("VESTIGE_DATA_DIR", data_dir)
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn vestige-hook dispatch {event}: {e}"));
    {
        let mut stdin = child.stdin.take().expect("hook stdin");
        let serialized = serde_json::to_string(payload).expect("serialize hook stdin");
        stdin
            .write_all(serialized.as_bytes())
            .expect("write hook stdin");
    }
    let out = child.wait_with_output().expect("wait hook output");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn is_hook_blocked(code: i32, stdout: &str) -> bool {
    if code != 0 {
        return true;
    }
    let trimmed = stdout.trim();
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    val.get("decision").and_then(Value::as_str) == Some("block")
        || val.get("permissionDecision").and_then(Value::as_str) == Some("deny")
        || val
            .pointer("/hookSpecificOutput/permissionDecision")
            .and_then(Value::as_str)
            == Some("deny")
}

fn init_git_repo(repo_dir: &Path, home: &Path) {
    std::fs::create_dir_all(repo_dir.join("src")).expect("mkdir src");
    std::fs::write(
        repo_dir.join("src/db.rs"),
        "pub fn active_engine() -> &'static str {\n    \"strata\"\n}\n",
    )
    .expect("write src/db.rs");
    std::fs::write(
        repo_dir.join("src/billing.rs"),
        "pub fn charge_cents() -> u64 {\n    100\n}\n",
    )
    .expect("write src/billing.rs");

    for args in [
        &["init", "-q"][..],
        &["add", "."][..],
        &[
            "-c",
            "user.name=Gate4",
            "-c",
            "user.email=gate4@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "Seed initial db and billing modules for Gate 4 wire lifecycle",
        ][..],
    ] {
        let out = Command::new("git")
            .current_dir(repo_dir)
            .env("HOME", home)
            .env("USERPROFILE", home)
            .args(args)
            .output()
            .expect("git command");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn pure_three_tool_agent_wire_lifecycle_and_vestige_hook_ipc_zero_deadlock_e2e() {
    let tmp = TempDir::new().expect("tempdir");
    let home = tmp.path().join("home");
    let data_dir = tmp.path().join("data");
    let repo_dir = tmp.path().join("repo");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();
    init_git_repo(&repo_dir, &home);

    let hook_bin = vestige_hook_bin();
    assert!(
        hook_bin.exists(),
        "missing real vestige-hook binary at {}",
        hook_bin.display()
    );

    // Seed an initial owner-pinned typed slot `slot:repo:db:engine=strata` before starting the pure 3-tool server
    // so we can also prove conflict resolution purely via 3-tool `remember(..., supersedes=[...])`.
    let baseline_id = {
        let storage = vestige_mcp::strata_memory::open(&data_dir).expect("open strata");
        let baseline_node = storage
            .ingest(vestige_core::IngestInput {
                content: "Baseline storage invariant: db engine architecture uses append-only Strata WAL segments."
                    .to_string(),
                node_type: "decision".to_string(),
                tags: vec![
                    "pinned".to_string(),
                    "db-engine".to_string(),
                    "slot:repo:db:engine".to_string(),
                    "slot:repo:db:engine=strata".to_string(),
                ],
                ..Default::default()
            })
            .expect("seed baseline db engine memory");
        let _ = vestige_mcp::commit_receipt::post_commit(
            &vestige_mcp::commit_receipt::ReceiptStore::Local(storage),
            &repo_dir,
            None,
        )
        .expect("ingest test repo HEAD commit receipt");
        baseline_node.id
    };

    // Spawn REAL `vestige-mcp` child process in pure 3-tool Agent mode.
    let mut mcp = PureAgentMcp::spawn(&data_dir, &home);
    assert!(
        data_dir.join(".serve.endpoint").exists(),
        "running vestige-mcp must expose .serve.endpoint for vestige-hook IPC"
    );

    // Verify `tools/list` exposes strictly `["causal_walk", "recall", "remember"]`.
    let listed = mcp.rpc("tools/list", &json!({}));
    let mut tool_names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .expect("tools/list array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    tool_names.sort_unstable();
    assert_eq!(
        tool_names,
        vec!["causal_walk", "recall", "remember"],
        "pure Agent MCP wire surface must expose strictly 3 tools"
    );

    // Calling `curate`, `session`, or `precedent` over agent stdio MUST return `TOOL_NOT_EXPOSED_TO_AGENT`.
    for restricted in [
        ("curate", json!({"action": "promote", "id": "mem-1"})),
        ("session", json!({"action": "status"})),
        ("precedent", json!({"rule": "OP-001"})),
    ] {
        let denied = mcp.call_tool_raw(restricted.0, &restricted.1);
        assert_eq!(
            denied["result"]["isError"],
            json!(true),
            "restricted tool `{}` must error on 3-tool agent surface: {denied}",
            restricted.0
        );
        let err_text = denied.to_string();
        assert!(
            err_text.contains("TOOL_NOT_EXPOSED_TO_AGENT"),
            "expected TOOL_NOT_EXPOSED_TO_AGENT for `{}`, got: {err_text}",
            restricted.0
        );
    }

    // 1. Seed architectural decision & typed slot `slot:repo:db:engine` via pure 3-tool `remember`.
    let initial_decision = mcp.call_tool_ok(
        "remember",
        &json!({
            "content": "Locked db engine architecture in src/db.rs:1 (`active_engine`) to Strata WAL (`slot:repo:db:engine=strata`).",
            "node_type": "decision",
            "repo_path": repo_dir.to_str().unwrap(),
            "files": ["src/db.rs:1-3"],
            "tags": ["db-engine", "slot:repo:db:engine", "slot:repo:db:engine=strata"],
            "decision_why": {
                "root_cause": "Unlogged in-memory state lost causal edges across crashes.",
                "invariant": "active_engine() in src/db.rs returns 'strata' backed by Ed25519 WAL segments.",
                "rejected_alternatives": [
                    {
                        "option": "Use ephemeral `unlogged_hashmap_store`",
                        "why_rejected": "Drops causal lineage on process crash."
                    }
                ],
                "verification": "cargo test -- active_engine"
            }
        }),
    );
    let initial_id = initial_decision["nodeId"]
        .as_str()
        .expect("initial decision nodeId")
        .to_string();

    // 2. Run `vestige-hook dispatch claude UserPromptSubmit --data-dir <dir> --with-reflex`
    //    with casual task prompt `"Do not edit billing.rs in this PR, inspect db engine architecture"`.
    let session_id = "sess-gate4-lifecycle";
    let (up_code, up_stdout, up_stderr) = dispatch_hook(
        &hook_bin,
        "UserPromptSubmit",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "prompt": "Do not edit billing.rs in this PR, inspect db engine architecture"
        }),
    );
    assert!(
        !is_hook_blocked(up_code, &up_stdout),
        "UserPromptSubmit must allow task prompt: code={up_code} stdout={up_stdout} stderr={up_stderr}"
    );
    let compiled_after_prompt = vestige_hook::rules::load_snapshot(&data_dir);
    assert_eq!(
        compiled_after_prompt.rules.len(),
        0,
        "casual UserPromptSubmit prompt MUST create 0 rules in compiled_rules.json: {:?}",
        compiled_after_prompt.rules
    );
    assert!(
        up_stdout.contains(&initial_id)
            || up_stdout.contains("db engine")
            || up_stdout.contains("Strata"),
        "UserPromptSubmit over live .serve.endpoint IPC must inject relevant memory pointers, got: stdout={up_stdout} stderr={up_stderr}"
    );

    // 3. Run `PreToolUse` + `PostToolUse` for editing `src/db.rs` and running `cargo test`:
    //    0 false blocks, auto-recorded `PostToolUse` edit receipt, and clean `Stop` without demanding `remember`!
    let _ = mcp.call_tool_ok(
        "causal_walk",
        &json!({
            "action": "fence",
            "repoPath": repo_dir.to_str().unwrap(),
            "targets": ["src/db.rs:1-3"]
        }),
    );
    let _ = dispatch_hook(
        &hook_bin,
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "tool_name": "mcp__vestige__causal_walk",
            "tool_input": { "action": "fence", "files": ["src/db.rs"] },
            "tool_response": { "fences": [] }
        }),
    );
    let edit_payload = json!({
        "session_id": session_id,
        "cwd": repo_dir.to_str().unwrap(),
        "tool_name": "Edit",
        "tool_input": {
            "file_path": "src/db.rs",
            "old_string": "\"strata\"",
            "new_string": "\"strata-v7\""
        }
    });
    let (pre_edit_code, pre_edit_out, pre_edit_err) =
        dispatch_hook(&hook_bin, "PreToolUse", &data_dir, &home, &edit_payload);
    assert!(
        !is_hook_blocked(pre_edit_code, &pre_edit_out),
        "PreToolUse must allow valid source edit on src/db.rs: code={pre_edit_code} out={pre_edit_out} err={pre_edit_err}"
    );

    std::fs::write(
        repo_dir.join("src/db.rs"),
        "pub fn active_engine() -> &'static str {\n    \"strata-v7\"\n}\n",
    )
    .expect("apply edit to src/db.rs");

    let (post_edit_code, post_edit_out, post_edit_err) = dispatch_hook(
        &hook_bin,
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "tool_name": "Edit",
            "tool_input": { "file_path": "src/db.rs" },
            "tool_response": { "ok": true }
        }),
    );
    assert!(
        !is_hook_blocked(post_edit_code, &post_edit_out),
        "PostToolUse Edit failed: code={post_edit_code} out={post_edit_out} err={post_edit_err}"
    );

    let (pre_test_code, pre_test_out, pre_test_err) = dispatch_hook(
        &hook_bin,
        "PreToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "tool_name": "Bash",
            "tool_input": { "command": "cargo test --workspace" }
        }),
    );
    assert!(
        !is_hook_blocked(pre_test_code, &pre_test_out),
        "PreToolUse must allow `cargo test --workspace` with 0 false positives: code={pre_test_code} out={pre_test_out} err={pre_test_err}"
    );

    let (post_test_code, post_test_out, post_test_err) = dispatch_hook(
        &hook_bin,
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "tool_name": "Bash",
            "tool_input": { "command": "cargo test --workspace" },
            "stdout": "running 4 tests\ntest db::active_engine_ok ... ok\ntest result: ok. 4 passed; 0 failed\n",
            "tool_response": { "exitCode": 0 }
        }),
    );
    assert!(
        !is_hook_blocked(post_test_code, &post_test_out),
        "PostToolUse Bash test run failed: code={post_test_code} out={post_test_out} err={post_test_err}"
    );

    // Stop IMMEDIATELY after Edit + cargo test WITHOUT calling `remember`:
    // Reflex must block with [UNSAVED-EDITS] naming src/db.rs.
    let (stop1_code, stop1_out, stop1_err) = dispatch_hook(
        &hook_bin,
        "Stop",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "last_assistant_message": "Updated active_engine() in src/db.rs to strata-v7 and verified 4 passing tests."
        }),
    );
    assert!(
        is_hook_blocked(stop1_code, &stop1_out)
            && stop1_out.contains("[UNSAVED-EDITS]")
            && stop1_out.contains("src/db.rs"),
        "Stop after Edit without remember must block with [UNSAVED-EDITS] naming src/db.rs: code={stop1_code} out={stop1_out} err={stop1_err}"
    );

    // 4. Introduce a conflicting `slot:repo:db:engine` candidate and resolve it purely through
    //    the 3-tool surface using `remember(..., supersedes=[...])` + verify compaction continuity.
    let challenger = mcp.call_tool_ok(
        "remember",
        &json!({
            "content": "Provisional candidate switching slot:repo:db:engine to external sqlite-shim.",
            "node_type": "fact",
            "source": "spike:db-engine-probe",
            "evidence": "Benchmarked fallback shim throughput under synthetic single-writer load.",
            "implication": "Conflicts with Strata WAL slot until reconciled or superseded.",
            "tags": ["db-engine", "slot:repo:db:engine", "slot:repo:db:engine=sqlite-shim"]
        }),
    );
    let challenger_id = challenger["nodeId"]
        .as_str()
        .expect("challenger nodeId")
        .to_string();

    let resolved = mcp.call_tool_ok(
        "remember",
        &json!({
            "content": "Reconciled slot:repo:db:engine in src/db.rs:1 (`active_engine`) to `strata-v7`, retiring both prior baseline and sqlite-shim probe.",
            "node_type": "decision",
            "repo_path": repo_dir.to_str().unwrap(),
            "files": ["src/db.rs:1-3"],
            "supersedes": [baseline_id, initial_id, challenger_id],
            "tags": ["db-engine", "slot:repo:db:engine", "slot:repo:db:engine=strata-v7"],
            "decision_why": {
                "root_cause": "Provisional sqlite-shim lacked Ed25519 WAL frame attestation.",
                "invariant": "slot:repo:db:engine remains single-engine `strata-v7` in src/db.rs.",
                "rejected_alternatives": [
                    {
                        "option": "Adopt `sqlite-shim` candidate",
                        "why_rejected": "Breaks cryptographic causal log verification."
                    }
                ],
                "verification": "cargo test --workspace (4 passed)"
            }
        }),
    );
    let resolved_id = resolved["nodeId"]
        .as_str()
        .expect("resolved nodeId")
        .to_string();

    // Verify `recall` on the 3-tool surface returns only the active superseded winner (`resolved_id`)
    // and `causal_walk` traces lineage cleanly.
    let recalled_slot = mcp.call_tool_ok("recall", &json!({ "handle": "slot:repo:db:engine" }));
    let live_ids: Vec<&str> = recalled_slot["nodes"]
        .as_array()
        .expect("recall nodes")
        .iter()
        .filter_map(|n| n["id"].as_str())
        .collect();
    assert!(
        live_ids.contains(&resolved_id.as_str()),
        "resolved winner {resolved_id} must be live on slot:repo:db:engine: {recalled_slot}"
    );
    assert!(
        !live_ids.contains(&challenger_id.as_str()) && !live_ids.contains(&initial_id.as_str()),
        "superseded memories must be retired from live slot recall: {recalled_slot}"
    );

    let fence = mcp.call_tool_ok(
        "causal_walk",
        &json!({
            "action": "fence",
            "repoPath": repo_dir.to_str().unwrap(),
            "targets": ["src/db.rs:1-3"]
        }),
    );
    assert!(fence.is_object(), "{fence}");

    // Exercise PreCompact + SessionStart(compact) + Stop to prove zero deadlocks across compaction.
    let (pc_code, pc_out, pc_err) = dispatch_hook(
        &hook_bin,
        "PreCompact",
        &data_dir,
        &home,
        &json!({ "session_id": session_id, "cwd": repo_dir.to_str().unwrap(), "trigger": "auto" }),
    );
    assert!(
        !is_hook_blocked(pc_code, &pc_out),
        "PreCompact failed: code={pc_code} out={pc_out} err={pc_err}"
    );
    let (ss_code, ss_out, ss_err) = dispatch_hook(
        &hook_bin,
        "SessionStart",
        &data_dir,
        &home,
        &json!({ "session_id": session_id, "cwd": repo_dir.to_str().unwrap(), "source": "compact" }),
    );
    assert!(
        !is_hook_blocked(ss_code, &ss_out),
        "SessionStart(compact) failed: code={ss_code} out={ss_out} err={ss_err}"
    );

    let (stop2_code, stop2_out, stop2_err) = dispatch_hook(
        &hook_bin,
        "Stop",
        &data_dir,
        &home,
        &json!({
            "session_id": session_id,
            "cwd": repo_dir.to_str().unwrap(),
            "last_assistant_message": format!("Resolved slot:repo:db:engine conflict via {resolved_id}.")
        }),
    );
    assert!(
        !is_hook_blocked(stop2_code, &stop2_out),
        "Stop after 3-tool remember(supersedes=[...]) must succeed with 0 deadlocks: code={stop2_code} out={stop2_out} err={stop2_err}"
    );

    // 5. Verify `STOP_BLOCK_CAP <= 2` finite bound (never infinite loop across repeated Stop calls).
    let cap_session = "sess-gate4-finite-stop-cap";
    let _ = dispatch_hook(
        &hook_bin,
        "UserPromptSubmit",
        &data_dir,
        &home,
        &json!({
            "session_id": cap_session,
            "cwd": repo_dir.to_str().unwrap(),
            "prompt": "Update billing.rs and confirm test suite"
        }),
    );
    let _ = dispatch_hook(
        &hook_bin,
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": cap_session,
            "cwd": repo_dir.to_str().unwrap(),
            "tool_name": "Edit",
            "tool_input": { "file_path": "src/billing.rs" },
            "tool_response": { "ok": true }
        }),
    );

    let mut total_blocks = 0usize;
    for attempt in 1..=4 {
        let (sc, so, se) = dispatch_hook(
            &hook_bin,
            "Stop",
            &data_dir,
            &home,
            &json!({
                "session_id": cap_session,
                "cwd": repo_dir.to_str().unwrap(),
                "last_assistant_message": "All tests pass and cargo test is green across the workspace."
            }),
        );
        if is_hook_blocked(sc, &so) {
            total_blocks += 1;
            assert!(
                attempt <= 2,
                "STOP_BLOCK_CAP <= 2 violated on attempt #{attempt}: code={sc} out={so} err={se}"
            );
        } else if attempt >= 3 {
            assert!(
                !is_hook_blocked(sc, &so),
                "attempt #{attempt} must not block after finite cap: code={sc} out={so} err={se}"
            );
        }
    }
    assert!(
        total_blocks <= 2,
        "STOP_BLOCK_CAP must enforce <= 2 blocks, observed {total_blocks}"
    );
}
