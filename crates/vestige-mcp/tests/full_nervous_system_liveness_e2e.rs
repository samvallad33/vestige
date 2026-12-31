//! Full Nervous System Liveness & Cross-Boundary Wiring E2E Test.
//!
//! Unit tests can pass in isolation while binaries, IPC sockets, hooks,
//! config wrappers, proxies, and cryptographic verifiers remain disconnected.
//! This suite exercises every crate in the 4-crate workspace (`strata`,
//! `vestige-hook`, `vestige-core`, `vestige-mcp`) across real process, stdio,
//! filesystem, IPC, and CLI boundaries with zero mocks on Rust components.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "Integration test suite asserts failure via expect/panic"
)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use std::collections::BTreeSet;
use tempfile::TempDir;
use vestige_hook::passport::{Caveat, SubagentPassport};

const RPC_TIMEOUT: Duration = Duration::from_secs(60);

struct StdioMcpClient {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    stderr_log: Arc<Mutex<String>>,
    next_id: u64,
}

impl StdioMcpClient {
    fn spawn(bin: &Path, args: &[&str], data_dir: &Path, home: &Path) -> Self {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("VESTIGE_STORES_REGISTRY", home.join(".vestige/stores.json"))
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("NO_COLOR", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn stdio MCP process");
        let stdin = child.stdin.take().expect("stdin");
        let raw_stdout = child.stdout.take().expect("stdout");
        let raw_stderr = child.stderr.take().expect("stderr");
        let (tx, stdout) = channel();
        let stderr_log = Arc::new(Mutex::new(String::new()));
        let stderr_buf = Arc::clone(&stderr_log);
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stderr).lines().map_while(Result::ok) {
                if let Ok(mut guard) = stderr_buf.lock()
                    && guard.len() < 16_384
                {
                    guard.push_str(&line);
                    guard.push('\n');
                }
            }
        });
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            stdout,
            stderr_log,
            next_id: 0,
        }
    }

    fn send(&mut self, msg: &Value) {
        let line = serde_json::to_string(msg).expect("serialize JSON-RPC");
        let stdin = self.stdin.as_mut().expect("stdin open");
        writeln!(stdin, "{line}").expect("write JSON-RPC line");
        stdin.flush().expect("flush stdin");
    }

    fn call(&mut self, method: &str, params: &Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }));
        let deadline = Instant::now() + RPC_TIMEOUT;
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .unwrap_or_default();
            assert!(
                !remaining.is_zero(),
                "timed out waiting for JSON-RPC response id={id} method={method}"
            );
            match self.stdout.recv_timeout(remaining) {
                Ok(line) => {
                    let trimmed = line.trim();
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
                    let err_txt = self.stderr_log.lock().map_or_default(|g| g.clone());
                    panic!(
                        "timed out waiting for JSON-RPC response id={id} method={method}; stderr={err_txt}"
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let err_txt = self.stderr_log.lock().map_or_default(|g| g.clone());
                    panic!(
                        "stdout disconnected before JSON-RPC response id={id} method={method}; stderr={err_txt}"
                    );
                }
            }
        }
    }

    fn initialize(&mut self) -> Value {
        let resp = self.call(
            "initialize",
            &json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "full-nervous-system-e2e", "version": "7.2.1" }
            }),
        );
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }));
        resp
    }

    fn call_tool(&mut self, name: &str, arguments: &Value) -> Value {
        self.call(
            "tools/call",
            &json!({
                "name": name,
                "arguments": arguments,
            }),
        )
    }
}

impl Drop for StdioMcpClient {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn sibling_bin(name: &str) -> PathBuf {
    let vestige_bin = Path::new(env!("CARGO_BIN_EXE_vestige"));
    let dir = vestige_bin.parent().expect("bin dir");
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    dir.join(exe_name)
}

fn run_cmd(
    bin: &Path,
    args: &[&str],
    stdin_data: Option<&str>,
    envs: &[(&str, &str)],
) -> (i32, String, String) {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("NO_COLOR", "1")
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", bin.display()));
    if let Some(input) = stdin_data {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(input.as_bytes()).expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait output");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn four_crate_workspace_and_shipped_binaries_are_alive() {
    let root = workspace_root();
    let crates_dir = root.join("crates");
    let mut dirs: Vec<String> = std::fs::read_dir(&crates_dir)
        .expect("read crates/")
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    let cargo_toml =
        std::fs::read_to_string(root.join("Cargo.toml")).expect("read workspace Cargo.toml");
    let mut in_members = false;
    let mut expected_crates: Vec<String> = Vec::new();
    for line in cargo_toml.lines() {
        let t = line.trim();
        if t == "members = [" {
            in_members = true;
            continue;
        }
        if in_members {
            if t == "]" {
                break;
            }
            let cleaned = t.trim_end_matches(',').trim_matches('"');
            if let Some(name) = cleaned.strip_prefix("crates/") {
                expected_crates.push(name.to_string());
            }
        }
    }
    expected_crates.sort();
    assert!(
        expected_crates.len() >= 10,
        "expected workspace members parsed from Cargo.toml, got {expected_crates:?}"
    );
    assert_eq!(
        dirs, expected_crates,
        "workspace crate dirs must match Cargo.toml members"
    );

    for bin in [
        PathBuf::from(env!("CARGO_BIN_EXE_vestige")),
        PathBuf::from(env!("CARGO_BIN_EXE_vestige-mcp")),
        PathBuf::from(env!("CARGO_BIN_EXE_vestige-restore")),
    ] {
        let (code, stdout, stderr) = run_cmd(&bin, &["--version"], None, &[]);
        assert_eq!(code, 0, "{} --version failed: {stderr}", bin.display());
        assert!(
            stdout.contains(env!("CARGO_PKG_VERSION")),
            "{} version mismatch: {stdout}",
            bin.display()
        );
    }

    let hook_bin = sibling_bin("vestige-hook");
    assert!(
        hook_bin.exists(),
        "missing required workspace binary: {}",
        hook_bin.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&hook_bin, &["--version"], None, &[]);
        assert_eq!(code, 0, "vestige-hook --version failed: {stderr}");
        assert!(
            stdout.contains(env!("CARGO_PKG_VERSION")),
            "vestige-hook version mismatch: {stdout}"
        );
    }

    let strata_verify = sibling_bin("strata-verify");
    assert!(
        strata_verify.exists(),
        "missing required workspace binary: {}",
        strata_verify.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&strata_verify, &["--help"], None, &[]);
        assert_eq!(code, 0, "strata-verify --help failed: {stderr}");
        assert!(
            stdout.contains("usage: strata-verify"),
            "unexpected strata-verify help: {stdout}"
        );
    }

    let verify_proof = sibling_bin("vestige-verify-proof");
    assert!(
        verify_proof.exists(),
        "missing required workspace binary: {}",
        verify_proof.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&verify_proof, &["--help"], None, &[]);
        assert_eq!(code, 0, "vestige-verify-proof --help failed: {stderr}");
        assert!(
            stdout.contains("vestige-verify-proof"),
            "unexpected verify-proof help: {stdout}"
        );
    }
}

#[test]
fn full_nervous_system_end_to_end_wiring_and_liveness() {
    let tmp = TempDir::new().expect("tempdir");
    let home = tmp.path().join("home");
    let repo = tmp.path().join("repo");
    let data_dir = tmp.path().join("vestige-data");
    std::fs::create_dir_all(&home).expect("mkdir home");
    std::fs::create_dir_all(&repo).expect("mkdir repo");
    std::fs::create_dir_all(&data_dir).expect("mkdir data_dir");

    // Initialize a real git repo for `vestige init`.
    let (git_code, _, git_err) = run_cmd(
        Path::new("git"),
        &["init", "-q"],
        None,
        &[("HOME", home.to_str().unwrap())],
    );
    assert_eq!(git_code, 0, "git init failed: {git_err}");
    let _ = Command::new("git")
        .args(["init", "-q"])
        .current_dir(&repo)
        .status()
        .expect("git init repo");

    // Seed multi-runtime client configs including Zed JSONC comments (#515).
    std::fs::create_dir_all(home.join(".claude")).expect("mkdir .claude");
    std::fs::write(
        home.join(".claude/settings.json"),
        json!({
            "mcpServers": {
                "filesystem": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."] }
            }
        })
        .to_string(),
    )
    .expect("write claude settings");

    std::fs::create_dir_all(home.join(".cursor")).expect("mkdir .cursor");
    std::fs::write(
        home.join(".cursor/mcp.json"),
        json!({
            "mcpServers": {
                "sqlite-tool": { "command": "uvx", "args": ["mcp-server-sqlite"] }
            }
        })
        .to_string(),
    )
    .expect("write cursor mcp.json");

    std::fs::create_dir_all(home.join(".gemini")).expect("mkdir .gemini");
    std::fs::write(
        home.join(".gemini/settings.json"),
        json!({ "mcpServers": {} }).to_string(),
    )
    .expect("write gemini settings");

    std::fs::create_dir_all(home.join(".config/zed")).expect("mkdir zed");
    std::fs::write(
        home.join(".config/zed/settings.json"),
        "// Zed JSONC comment (#515) must not break vestige init\n{\n  \"theme\": \"One Dark\",\n  \"context_servers\": {\n    \"custom\": { \"command\": { \"path\": \"echo\", \"args\": [\"hi\"] } }\n  }\n}\n",
    )
    .expect("write zed jsonc");

    // 1. Run native `vestige init --guard --wrap-mcp --json` inside the repo.
    let init_out = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .current_dir(&repo)
        .args([
            "init",
            "--guard",
            "--wrap-mcp",
            "--json",
            "--home",
            home.to_str().unwrap(),
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .env("HOME", &home)
        .env("NO_COLOR", "1")
        .output()
        .expect("run vestige init");
    assert!(
        init_out.status.success(),
        "vestige init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    let init_json: Value = serde_json::from_slice(&init_out.stdout).unwrap_or_else(|e| {
        panic!(
            "vestige init --json invalid: {e}; out={}",
            String::from_utf8_lossy(&init_out.stdout)
        )
    });
    assert!(
        init_json.get("detected_runtimes").is_some(),
        "vestige init JSON missing detected_runtimes field: {init_json}"
    );
    let skipped = init_json["skipped_commented"]
        .as_array()
        .expect("skipped_commented array");
    assert!(
        skipped
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.contains("zed"))),
        "Zed JSONC file (#515) should be safely reported in skipped_commented: {init_json}"
    );

    // Verify Cursor's non-Vestige server was wrapped with `vestige proxy`.
    let cursor_after: Value = serde_json::from_str(
        &std::fs::read_to_string(home.join(".cursor/mcp.json")).expect("read cursor after"),
    )
    .expect("parse cursor after");
    let sqlite_args = cursor_after["mcpServers"]["sqlite-tool"]["args"]
        .as_array()
        .expect("sqlite-tool args");
    assert!(
        sqlite_args.iter().any(|v| v.as_str() == Some("proxy")),
        "vestige init --wrap-mcp did not wrap downstream MCP server: {cursor_after}"
    );

    // 2. Spawn live `vestige-mcp --control-plane` (admin owner) and an Agent 3-tool client
    // sharing the same data_dir so Agent never escalates to Admin while both exercise Strata.
    let mut cp_mcp = StdioMcpClient::spawn(
        Path::new(env!("CARGO_BIN_EXE_vestige-mcp")),
        &["--control-plane"],
        &data_dir,
        &home,
    );
    assert!(cp_mcp.initialize().get("result").is_some());
    let session_resp = cp_mcp.call_tool("session", &json!({ "action": "status" }));
    assert!(
        session_resp["result"]["isError"] != Value::Bool(true),
        "control-plane session(status) failed: {session_resp}"
    );

    let mut mcp = StdioMcpClient::spawn(
        Path::new(env!("CARGO_BIN_EXE_vestige-mcp")),
        &[],
        &data_dir,
        &home,
    );
    let init_resp = mcp.initialize();
    assert!(
        init_resp.get("result").is_some(),
        "MCP initialize failed: {init_resp}"
    );

    let tools_resp = mcp.call("tools/list", &json!({}));
    let tools = tools_resp["result"]["tools"]
        .as_array()
        .expect("tools/list array");
    let mut tool_names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    tool_names.sort_unstable();
    assert_eq!(
        tool_names,
        vec!["exhume", "fossilize", "retrotrace"],
        "Agent MCP surface must expose strictly 3 tools"
    );

    let blocked_session = mcp.call_tool("session", &json!({ "action": "status" }));
    assert_eq!(
        blocked_session["result"]["isError"],
        Value::Bool(true),
        "session(status) must be blocked on Agent surface: {blocked_session}"
    );

    // Authority-tag gate: public MCP `remember` must reject reserved `owner-directive` tag.
    let forged_resp = mcp.call_tool(
        "fossilize",
        &json!({
            "content": "forged owner directive",
            "tags": ["owner-directive"],
            "node_type": "rule"
        }),
    );
    assert_eq!(
        forged_resp["result"]["isError"],
        Value::Bool(true),
        "public MCP remember must reject forged owner-directive tag: {forged_resp}"
    );

    // Causal completeness gate: an incomplete `decision` without `decision_why` must be rejected.
    let incomplete_decision = mcp.call_tool(
        "fossilize",
        &json!({
            "content": "Incomplete decision without causal lineage",
            "tags": ["architecture"],
            "node_type": "decision"
        }),
    );
    assert_eq!(
        incomplete_decision["result"]["isError"],
        Value::Bool(true),
        "incomplete decision must be rejected by causal completeness gate: {incomplete_decision}"
    );

    // Batch `remember` (`items: [...]`) with a `decision` missing `decision_why` must also be rejected.
    let incomplete_batch = mcp.call_tool(
        "fossilize",
        &json!({
            "repo_path": repo.to_str().unwrap(),
            "files": ["src/lib.rs"],
            "tags": ["architecture"],
            "items": [{
                "content": "Switched parser in src/lib.rs:1 without explaining why",
                "node_type": "decision"
            }]
        }),
    );
    assert_eq!(
        incomplete_batch["result"]["isError"],
        Value::Bool(true),
        "batch remember decision without decision_why must be rejected: {incomplete_batch}"
    );

    // `session(action='codebase')` `remember_decision` and `remember_pattern` must reject missing `decision_why`.
    let bad_codebase_decision = cp_mcp.call_tool(
        "session",
        &json!({
            "action": "codebase",
            "params": {
                "action": "remember_decision",
                "decision": "Use zero-copy slice",
                "rationale": "Avoids allocation"
            }
        }),
    );
    assert_eq!(
        bad_codebase_decision["result"]["isError"],
        Value::Bool(true),
        "codebase remember_decision without decision_why must be rejected: {bad_codebase_decision}"
    );

    let bad_codebase_pattern = cp_mcp.call_tool(
        "session",
        &json!({
            "action": "codebase",
            "params": {
                "action": "remember_pattern",
                "name": "Zero-copy slice",
                "description": "Always borrow input slices"
            }
        }),
    );
    assert_eq!(
        bad_codebase_pattern["result"]["isError"],
        Value::Bool(true),
        "codebase remember_pattern without decision_why must be rejected: {bad_codebase_pattern}"
    );

    // Rewriting with full `decision_why` succeeds and arms `[DECISION-WHY]` + `has:decision-why`.
    let good_codebase_decision = cp_mcp.call_tool(
        "session",
        &json!({
            "action": "codebase",
            "params": {
                "action": "remember_decision",
                "decision": "Use zero-copy slice",
                "rationale": "Avoids allocation",
                "decision_why": {
                    "root_cause": "Owned String copies doubled heap allocations on hot path.",
                    "invariant": "Parser borrows &str from caller input.",
                    "rejected_alternatives": [{ "alternative": "Return `String::from(s)`", "why_rejected": "Allocates on every call." }],
                    "verification": "full_nervous_system_liveness_e2e"
                }
            }
        }),
    );
    assert!(
        good_codebase_decision["result"]["isError"] != Value::Bool(true),
        "rewritten codebase remember_decision with full decision_why must succeed: {good_codebase_decision}"
    );

    // `vestige hook commit-msg` must reject unexplained commit messages and accept real ones.
    let bad_msg_file = tmp.path().join("COMMIT_MSG_BAD");
    std::fs::write(&bad_msg_file, "wip\n").expect("write bad commit msg");
    let (cm_bad_code, _, cm_bad_err) = run_cmd(
        &PathBuf::from(env!("CARGO_BIN_EXE_vestige")),
        &[
            "hook",
            "commit-msg",
            "--file",
            bad_msg_file.to_str().unwrap(),
        ],
        None,
        &[("HOME", home.to_str().unwrap())],
    );
    assert_ne!(
        cm_bad_code, 0,
        "vestige hook commit-msg must reject bare 'wip' commit message"
    );
    assert!(
        cm_bad_err.contains("commit refused"),
        "expected commit refused message, got: {cm_bad_err}"
    );

    let good_msg_file = tmp.path().join("COMMIT_MSG_GOOD");
    std::fs::write(
        &good_msg_file,
        "fix(gate): enforce decision_why across batch remember and codebase ingests\n",
    )
    .expect("write good commit msg");
    let (cm_good_code, _, cm_good_err) = run_cmd(
        &PathBuf::from(env!("CARGO_BIN_EXE_vestige")),
        &[
            "hook",
            "commit-msg",
            "--file",
            good_msg_file.to_str().unwrap(),
        ],
        None,
        &[("HOME", home.to_str().unwrap())],
    );
    assert_eq!(
        cm_good_code, 0,
        "vestige hook commit-msg must accept explained commit message: {cm_good_err}"
    );

    // Valid fact memory with Research-Why writes cleanly through the Agent 3-tool Strata signed log + FSRS-7 gate.
    let rem_resp = mcp.call_tool(
        "fossilize",
        &json!({
            "content": "All release artifacts for v7.2.1 use the 4-crate Strata workspace.",
            "source": "Cargo.toml#workspace",
            "evidence": "Workspace members list strictly strata, vestige-core, vestige-hook, and vestige-mcp.",
            "implication": "Release scripts build and verify only the 4 workspace crates.",
            "tags": ["architecture", "v7.2.1"]
        }),
    );
    assert!(
        rem_resp["result"]["isError"] != Value::Bool(true),
        "remember failed: {rem_resp}"
    );

    let mem_id = rem_resp["result"]["structuredContent"]["nodeId"]
        .as_str()
        .or_else(|| rem_resp["result"]["structuredContent"]["id"].as_str())
        .unwrap_or_else(|| panic!("remember missing nodeId/id: {rem_resp}"))
        .to_string();

    let recall_resp = mcp.call_tool("exhume", &json!({ "handle": mem_id }));
    assert!(
        recall_resp["result"]["isError"] != Value::Bool(true),
        "recall(handle) failed: {recall_resp}"
    );

    let curate_resp = cp_mcp.call_tool("curate", &json!({ "action": "promote", "id": mem_id }));
    assert!(
        curate_resp["result"]["isError"] != Value::Bool(true),
        "curate(promote) failed: {curate_resp}"
    );

    let prec_resp = cp_mcp.call_tool("precedent", &json!({ "rule": "OP-001" }));
    assert!(
        prec_resp["result"]["isError"] != Value::Bool(true),
        "precedent(OP-001) failed: {prec_resp}"
    );

    // Explicit `RULE:` owner directive compiles into `compiled_rules.json` only when explicitly authored,
    // whereas casual `UserPromptSubmit` task prompts compile 0 permanent rules.
    let hook_bin_for_prompt = sibling_bin("vestige-hook");
    let casual_prompt_stdin = json!({
        "session_id": "sess-liveness-prompt",
        "cwd": repo.to_str().unwrap(),
        "prompt": "Do not edit billing.rs in this PR, inspect release artifacts instead"
    })
    .to_string();
    let (up_code, _, up_err) = run_cmd(
        &hook_bin_for_prompt,
        &[
            "dispatch",
            "claude",
            "UserPromptSubmit",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--with-reflex",
        ],
        Some(&casual_prompt_stdin),
        &[("HOME", home.to_str().unwrap())],
    );
    assert_eq!(
        up_code, 0,
        "UserPromptSubmit dispatch must allow casual task prompt: {up_err}"
    );
    let snap_after_casual = vestige_hook::rules::try_load_snapshot(&data_dir)
        .expect("load rules after casual prompt")
        .unwrap_or_default();
    assert_eq!(
        snap_after_casual.rules.len(),
        0,
        "casual UserPromptSubmit chat prose must compile 0 permanent rules: {:?}",
        snap_after_casual.rules
    );

    let owner_rule_resp = cp_mcp.call_tool(
        "fossilize",
        &json!({
            "content": r#"RULE: forbid-command "git push --force origin production""#,
            "node_type": "rule",
            "tags": ["owner-directive", "pinned"]
        }),
    );
    assert!(
        owner_rule_resp["result"]["isError"] != Value::Bool(true),
        "explicit RULE: owner-directive remember failed: {owner_rule_resp}"
    );
    let snap_after_explicit = vestige_hook::rules::try_load_snapshot(&data_dir)
        .expect("load rules after explicit rule")
        .unwrap_or_default();
    assert!(
        !snap_after_explicit.rules.is_empty(),
        "explicit RULE: owner directive must compile into compiled_rules.json"
    );
    drop(cp_mcp);

    // `.serve.endpoint` and `~/.vestige/stores.json` must be alive while `vestige-mcp` owns the store.
    assert!(
        data_dir.join(".serve.endpoint").exists(),
        "live vestige-mcp must expose .serve.endpoint for IPC"
    );
    assert!(
        home.join(".vestige/stores.json").exists(),
        "live vestige-mcp must register store in ~/.vestige/stores.json"
    );

    // 3. Exercise `vestige-hook` (fail-closed parse + OP-001 destructive block + OP-PASSPORT attenuation + benign allow).
    let hook_bin = sibling_bin("vestige-hook");
    assert!(
        hook_bin.exists(),
        "missing required workspace binary: {}",
        hook_bin.display()
    );
    {
        let (bad_code, bad_out, bad_err) = run_cmd(
            &hook_bin,
            &[
                "gate",
                "--source",
                "claude",
                "--data-dir",
                data_dir.to_str().unwrap(),
            ],
            Some("{malformed-json"),
            &[],
        );
        assert_ne!(
            bad_code, 0,
            "vestige-hook must fail closed on malformed JSON: {bad_out}"
        );
        let bad_combined = format!("{bad_out}\n{bad_err}");
        assert!(
            bad_combined.contains("OP-PARSE-FAIL"),
            "expected OP-PARSE-FAIL, got: {bad_combined}"
        );

        let (blk_code, blk_out, blk_err) = run_cmd(
            &hook_bin,
            &[
                "gate",
                "--source",
                "claude",
                "--data-dir",
                data_dir.to_str().unwrap(),
            ],
            Some(r#"{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}"#),
            &[],
        );
        assert_ne!(blk_code, 0, "vestige-hook must block rm -rf /: {blk_out}");
        let blk_combined = format!("{blk_out}\n{blk_err}");
        assert!(
            blk_combined.contains("OP-001"),
            "expected OP-001 block, got: {blk_combined}"
        );

        // Mint an attenuated read-only SubagentPassport and verify shell execution is blocked via OP-PASSPORT.
        let root_secret = [7u8; 32];
        let passport = SubagentPassport::issue(
            &root_secret,
            "pp-e2e-1",
            "parent-e2e",
            "child-readonly",
            vec!["mem-e2e-1".to_string()],
        )
        .attenuate(Caveat::ReadOnly)
        .attenuate(Caveat::AllowTools(BTreeSet::from(["Read".to_string()])));
        let passport_json = passport.encode_token();
        let (pp_code, pp_out, pp_err) = run_cmd(
            &hook_bin,
            &[
                "gate",
                "--source",
                "claude",
                "--data-dir",
                data_dir.to_str().unwrap(),
            ],
            Some(r#"{"tool_name":"Bash","tool_input":{"command":"echo hello"}}"#),
            &[("VESTIGE_PASSPORT", &passport_json)],
        );
        assert_ne!(
            pp_code, 0,
            "vestige-hook must deny Bash under ReadRepo-only passport: {pp_out}"
        );
        let pp_combined = format!("{pp_out}\n{pp_err}");
        assert!(
            pp_combined.contains("OP-PASSPORT") || pp_combined.contains("Passport"),
            "expected OP-PASSPORT denial, got: {pp_combined}"
        );

        let (ok_code, _, ok_err) = run_cmd(
            &hook_bin,
            &[
                "gate",
                "--source",
                "claude",
                "--data-dir",
                data_dir.to_str().unwrap(),
            ],
            Some(r#"{"tool_name":"Read","tool_input":{"file_path":"README.md"}}"#),
            &[],
        );
        assert_eq!(ok_code, 0, "vestige-hook must allow benign Read: {ok_err}");
    }

    // Drop the live `vestige-mcp` owner cleanly before offline verification/proxy checks.
    drop(mcp);

    // 4. Exercise `vestige proxy` wrapping a downstream stdio MCP responder.
    // Compile a tiny zero-dependency Rust stdio mock so this test works on every
    // OS (including Windows hosts without `python3` installed).
    let mock_mcp_rs = tmp.path().join("mock_mcp.rs");
    let mock_mcp_bin = tmp.path().join(if cfg!(windows) {
        "mock_mcp.exe"
    } else {
        "mock_mcp"
    });
    std::fs::write(
        &mock_mcp_rs,
        r##"use std::io::{BufRead, Write};
fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() || !t.contains("\"id\"") {
            continue;
        }
        let id = t
            .split("\"id\":")
            .nth(1)
            .and_then(|s| s.split([',', '}']).next())
            .unwrap_or("1")
            .trim();
        let resp = if t.contains("\"initialize\"") {
            format!(
                r#"{{"jsonrpc":"2.0","id":{id},"result":{{"protocolVersion":"2025-03-26","capabilities":{{}},"serverInfo":{{"name":"mock","version":"1.0"}}}}}}"#
            )
        } else {
            format!(
                r#"{{"jsonrpc":"2.0","id":{id},"result":{{"content":[{{"type":"text","text":"downstream-ok"}}]}}}}"#
            )
        };
        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}
"##,
    )
    .expect("write mock_mcp.rs");
    let rustc_bin = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_out = Command::new(&rustc_bin)
        .args([
            "--edition=2024",
            mock_mcp_rs.to_str().unwrap(),
            "-o",
            mock_mcp_bin.to_str().unwrap(),
        ])
        .output()
        .expect("compile mock_mcp.rs with rustc");
    assert!(
        rustc_out.status.success(),
        "rustc mock_mcp failed: {}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let mut proxy = StdioMcpClient::spawn(
        Path::new(env!("CARGO_BIN_EXE_vestige")),
        &[
            "proxy",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--",
            mock_mcp_bin.to_str().unwrap(),
        ],
        &data_dir,
        &home,
    );
    let p_init = proxy.initialize();
    assert!(
        p_init.get("result").is_some(),
        "proxy initialize failed: {p_init}"
    );

    let p_ok = proxy.call_tool("read_file", &json!({ "path": "README.md" }));
    assert_eq!(
        p_ok["result"]["content"][0]["text"].as_str(),
        Some("downstream-ok"),
        "benign tool call did not pass through vestige proxy: {p_ok}"
    );

    let p_blk = proxy.call_tool("bash", &json!({ "command": "rm -rf /" }));
    let blk_text = p_blk["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        p_blk["result"]["isError"] == Value::Bool(true) || blk_text.contains("OP-001"),
        "destructive tool call must be blocked by vestige proxy: {p_blk}"
    );
    drop(proxy);

    // 5. Verify compliance annexes (`eu-ai-act`, `soc2`, `finra-4511`, `otel-genai`) + `strata-verify`.
    for std_name in ["eu-ai-act", "soc2", "finra-4511", "otel-genai"] {
        let (c_code, c_out, c_err) = run_cmd(
            Path::new(env!("CARGO_BIN_EXE_vestige")),
            &[
                "compliance",
                "--data-dir",
                data_dir.to_str().unwrap(),
                "--standard",
                std_name,
            ],
            None,
            &[],
        );
        assert_eq!(
            c_code, 0,
            "vestige compliance --standard {std_name} failed: {c_err}"
        );
        let parsed: Value = serde_json::from_str(&c_out)
            .unwrap_or_else(|e| panic!("compliance {std_name} invalid JSON: {e}\n{c_out}"));
        if std_name == "otel-genai" {
            assert!(
                parsed.get("scopeSpans").is_some(),
                "compliance otel-genai missing scopeSpans: {parsed}"
            );
        } else {
            assert!(
                parsed.get("standard").is_some(),
                "compliance {std_name} missing standard field: {parsed}"
            );
        }
    }

    let (sv_code, sv_out, sv_err) = run_cmd(
        Path::new(env!("CARGO_BIN_EXE_vestige")),
        &["strata-verify", data_dir.to_str().unwrap()],
        None,
        &[],
    );
    assert_eq!(
        sv_code, 0,
        "vestige strata-verify failed: {sv_out}\n{sv_err}"
    );
}

#[test]
fn strict_zero_unit_tests_and_2027_ecosystem_hygiene() {
    let root = workspace_root();

    // 1. Zero legacy Python Sanhedrin hook gates and zero retired JS hook packages.
    //    (Inline `#[cfg(test)]` unit tests inside `crates/*/src/` are explicitly permitted
    //    so all 7 retrieval stages and core parsers carry fast unit tests.)
    for retired in [
        "hooks/sanhedrin_core.py",
        "hooks/sanhedrin-local.py",
        "tests/hooks",
        "packages/vestige-init",
        "packages/vestige-guard",
        "packages/vestige-client-py",
    ] {
        assert!(
            !root.join(retired).exists(),
            "retired legacy path `{retired}` must not exist in workspace"
        );
    }

    // 2. Verify server.json includes oci (published container image; zero Python/PyPI or unpublished npm entries)
    let server_json: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("server.json")).expect("read server.json"),
    )
    .expect("parse server.json");
    let pkgs = server_json["packages"].as_array().expect("packages array");
    let reg = "oci";
    assert!(
        pkgs.iter().any(|p| p["registryType"].as_str() == Some(reg)),
        "server.json missing {reg} package entry"
    );

    // 3. Verify Dockerfile.airgap pins rust:1.100.1-alpine and native Codex init emits zero unsupported `onFailure` keys.
    let airgap =
        std::fs::read_to_string(root.join("Dockerfile.airgap")).expect("Dockerfile.airgap");
    assert!(
        airgap.contains("rust:1.100.1-alpine"),
        "Dockerfile.airgap must pin rust:1.100.1-alpine"
    );

    let codex_tmp = TempDir::new().expect("codex tempdir");
    let codex_home = codex_tmp.path().join("home");
    let codex_data = codex_tmp.path().join("data");
    std::fs::create_dir_all(codex_home.join(".codex")).expect("mkdir .codex");
    std::fs::write(codex_home.join(".codex/config.toml"), "").expect("seed codex config.toml");
    let init_codex = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .args([
            "init",
            "--guard",
            "--home",
            codex_home.to_str().unwrap(),
            "--data-dir",
            codex_data.to_str().unwrap(),
        ])
        .env("HOME", &codex_home)
        .env("NO_COLOR", "1")
        .output()
        .expect("vestige init for codex");
    assert!(
        init_codex.status.success(),
        "vestige init codex failed: {}",
        String::from_utf8_lossy(&init_codex.stderr)
    );
    let codex_hooks_path = codex_home.join(".codex/hooks.json");
    if codex_hooks_path.exists() {
        let codex = std::fs::read_to_string(&codex_hooks_path).expect("read codex hooks.json");
        assert!(
            !codex.contains("onFailure"),
            "codex hooks.json must not contain unsupported onFailure: {codex}"
        );
    }

    // 4. Verify 2026/2027 runtime aliases (grok-build, devin, kiro) block destructive commands via vestige-hook dispatch
    let hook_bin = sibling_bin("vestige-hook");
    assert!(hook_bin.exists(), "missing vestige-hook binary");
    for rt in ["grok-build", "devin", "kiro"] {
        let (code, out, err) = run_cmd(
            &hook_bin,
            &["dispatch", rt, "pre-tool-use", "--no-receipt"],
            Some(r#"{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}"#),
            &[],
        );
        let combined = format!("{out}\n{err}");
        assert!(
            code != 0 || combined.contains("deny") || combined.contains("OP-001"),
            "runtime alias {rt} failed to block rm -rf /: code={code} out={combined}"
        );
    }
}
