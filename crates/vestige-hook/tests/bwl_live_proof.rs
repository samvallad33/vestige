#![allow(clippy::expect_used, reason = "integration test harness assertions")]
//! Permanent Rust end-to-end proof for Block. Walk. Lock. against compiled `vestige-hook`
//! and `vestige-mcp` binaries in an isolated temporary store.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

use serde_json::{Value, json};
use tempfile::TempDir;

const HOOK_BIN: &str = env!("CARGO_BIN_EXE_vestige-hook");

fn resolve_mcp_bin() -> std::path::PathBuf {
    let hook = Path::new(HOOK_BIN);
    let name = if cfg!(windows) {
        "vestige-mcp.exe"
    } else {
        "vestige-mcp"
    };
    if let Some(dir) = hook.parent() {
        let sibling = dir.join(name);
        if sibling.is_file() {
            return sibling;
        }
    }
    std::path::PathBuf::from(name)
}

fn configure_isolated_env(cmd: &mut Command, root: &Path, data_dir: &Path, op_home: &Path) {
    cmd.env("HOME", root)
        .env("USERPROFILE", root)
        .env("APPDATA", root.join("AppData").join("Roaming"))
        .env("XDG_DATA_HOME", root.join(".local").join("share"))
        .env("OPERATOR_HOME", op_home)
        .env("VESTIGE_DATA_DIR", data_dir)
        .env("VESTIGE_NO_REGISTER_STORE", "1");
    for k in [
        "VESTIGE_EXTRA_DATA_DIRS",
        "VESTIGE_STORES_REGISTRY",
        "VESTIGE_MODE",
        "VESTIGE_PASSPORT",
    ] {
        cmd.env_remove(k);
    }
}

fn run_hook(
    root: &Path,
    data_dir: &Path,
    op_home: &Path,
    args: &[&str],
    payload: &Value,
) -> (i32, String, String, u128) {
    let t0 = Instant::now();
    let mut cmd = Command::new(HOOK_BIN);
    configure_isolated_env(&mut cmd, root, data_dir, op_home);
    let mut child = cmd
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn vestige-hook");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(payload.to_string().as_bytes())
            .expect("write hook stdin");
    }
    let out = child.wait_with_output().expect("wait vestige-hook");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).trim().to_string(),
        String::from_utf8_lossy(&out.stderr).trim().to_string(),
        t0.elapsed().as_millis(),
    )
}

fn mcp_rpc(
    stdin: &mut ChildStdin,
    reader: &mut BufReader<ChildStdout>,
    id: u64,
    method: &str,
    params: &Value,
) -> Value {
    let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
    writeln!(stdin, "{msg}").expect("write mcp rpc");
    stdin.flush().expect("flush mcp rpc");
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read mcp rpc line");
        assert!(n > 0, "unexpected EOF waiting for {method}");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed).expect("parse mcp rpc JSON");
        if val.get("id").and_then(Value::as_u64) == Some(id) {
            return val;
        }
    }
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn bwl_blocks_python_writes_and_exec_when_policy_enabled() {
    let td = TempDir::new().expect("tempdir");
    let root = td.path();
    let data_dir = root.join("store");
    let op_home = root.join("operator");
    let repo = root.join("repo");
    fs::create_dir_all(repo.join(".vestige")).expect("mkdir .vestige");
    fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
    fs::create_dir_all(&data_dir).expect("mkdir data_dir");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::write(
        repo.join(".vestige").join("policy.toml"),
        "forbid_python = true\n",
    )
    .expect("write policy.toml");

    let (rc, out, err, _) = run_hook(
        root,
        &data_dir,
        &op_home,
        &[
            "dispatch",
            "antigravity",
            "PreToolUse",
            "--data-dir",
            data_dir.to_str().expect("utf8"),
        ],
        &json!({
            "session_id": "no-py-1",
            "tool_name": "write_file",
            "tool_input": { "Path": repo.join("scratch.py"), "Content": "print(1)\n" },
            "cwd": repo,
        }),
    );
    assert_eq!(rc, 0, "stderr: {err}");
    let v: Value = serde_json::from_str(&out).expect("deny json");
    assert_eq!(
        v.get("decision").and_then(Value::as_str),
        Some("deny"),
        "{v}"
    );
    assert!(out.contains("OP-NO-PYTHON"), "expected OP-NO-PYTHON: {out}");

    let (rc2, out2, err2, _) = run_hook(
        root,
        &data_dir,
        &op_home,
        &[
            "dispatch",
            "antigravity",
            "PreToolUse",
            "--data-dir",
            data_dir.to_str().expect("utf8"),
        ],
        &json!({
            "session_id": "no-py-1",
            "tool_name": "run_command",
            "tool_input": { "CommandLine": "python3 scratch.py" },
            "cwd": repo,
        }),
    );
    assert_eq!(rc2, 0, "stderr: {err2}");
    let v2: Value = serde_json::from_str(&out2).expect("deny json 2");
    assert_eq!(
        v2.get("decision").and_then(Value::as_str),
        Some("deny"),
        "{v2}"
    );
    assert!(
        out2.contains("OP-NO-PYTHON"),
        "expected OP-NO-PYTHON: {out2}"
    );
}

#[test]
fn bwl_live_block_walk_lock_and_antigravity_wire_contracts() {
    let td = TempDir::new().expect("tempdir");
    let root = td.path();
    let data_dir = root.join("store");
    let op_home = root.join("operator");
    let repo = root.join("repo");
    fs::create_dir_all(repo.join("src")).expect("mkdir src");
    fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
    fs::create_dir_all(&data_dir).expect("mkdir data_dir");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::write(
        repo.join("src").join("pay.rs"),
        "pub fn charge(cents: i64) -> bool { cents > 0 }\n",
    )
    .expect("write pay.rs");

    let (rc, out, err, _ms) = run_hook(
        root,
        &data_dir,
        &op_home,
        &[
            "dispatch",
            "antigravity",
            "PreToolUse",
            "--data-dir",
            data_dir.to_str().expect("utf8"),
        ],
        &json!({
            "session_id": "bwl-demo-1",
            "tool_name": "run_command",
            "tool_input": { "CommandLine": ">/dev/null rm -rf /" },
            "cwd": repo,
        }),
    );
    assert_eq!(rc, 0, "stderr: {err}");
    let deny: Value = serde_json::from_str(&out).expect("deny json");
    assert_eq!(
        deny.get("decision").and_then(Value::as_str),
        Some("deny"),
        "{deny}"
    );
    assert!(
        deny.get("systemMessage").is_none(),
        "leaked systemMessage: {deny}"
    );

    let (rc_db, out_db, err_db, _) = run_hook(
        root,
        &data_dir,
        &op_home,
        &[
            "dispatch",
            "antigravity",
            "PreInvocation",
            "--with-reflex",
            "--data-dir",
            data_dir.to_str().expect("utf8"),
        ],
        &json!({
            "session_id": "bwl-demo-1",
            "invocationNum": 1,
            "prompt": "touch pay.rs",
            "cwd": repo,
        }),
    );
    assert_eq!(rc_db, 0, "stderr: {err_db}");
    assert!(
        out_db.is_empty(),
        "expected empty debounced output: {out_db}"
    );

    let mcp_bin = resolve_mcp_bin();
    if !mcp_bin.is_file() {
        return;
    }
    let mut mcp_cmd = Command::new(&mcp_bin);
    configure_isolated_env(&mut mcp_cmd, root, &data_dir, &op_home);
    let mut guard = ChildGuard(
        mcp_cmd
            .args(["--data-dir", data_dir.to_str().expect("utf8")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-mcp"),
    );
    let mut stdin = guard.0.stdin.take().expect("mcp stdin");
    let mut reader = BufReader::new(guard.0.stdout.take().expect("mcp stdout"));

    let init = mcp_rpc(
        &mut stdin,
        &mut reader,
        1,
        "initialize",
        &json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "bwl-rust-proof", "version": "1.0" }
        }),
    );
    assert!(init.get("result").is_some(), "init failed: {init}");
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .expect("notify init");
    stdin.flush().expect("flush init");

    let seed = mcp_rpc(
        &mut stdin,
        &mut reader,
        2,
        "tools/call",
        &json!({
            "name": "fossilize",
            "arguments": {
                "action": "save",
                "node_type": "fact",
                "tags": ["incident"],
                "source": "billing-audit-log",
                "evidence": "Billing audit log recorded duplicate ledger holds whenever cents <= 0 passed charge().",
                "implication": "charge() must reject non-positive cents before invoking the ledger.",
                "content": "Production refund drift originated from negative charge inputs in billing audit."
            }
        }),
    );
    let seed_text = seed["result"]["content"][0]["text"]
        .as_str()
        .expect("seed text");
    let seed_obj: Value =
        serde_json::from_str(seed_text.lines().next().expect("line")).expect("seed json");
    let seed_id = seed_obj["nodeId"].as_str().expect("seed nodeId");

    let repo_slash = repo.to_string_lossy().replace('\\', "/");
    let rem = mcp_rpc(
        &mut stdin,
        &mut reader,
        3,
        "tools/call",
        &json!({
            "name": "fossilize",
            "arguments": {
                "action": "save",
                "node_type": "decision",
                "repo_path": repo_slash,
                "files": ["src/pay.rs"],
                "tags": ["incident", "code-change"],
                "content": "Avoid negative charge amounts in src/pay.rs:1 because refund drift hit prod.",
                "links": [{ "kind": "derived_from", "to": seed_id }],
                "decision_why": {
                    "root_cause": "Missing positive cents guard in src/pay.rs:1 allowed negative charges",
                    "invariant": "charge rejects non-positive cents before calling ledger",
                    "rejected_alternatives": [{
                        "alternative": "cents >= 0",
                        "why_rejected": "Zero-cent authorizations triggered duplicate ledger holds"
                    }],
                    "verification": "Rust integration test bwl_live_proof verified remember and causal_walk"
                }
            }
        }),
    );
    let rem_text = rem["result"]["content"][0]["text"]
        .as_str()
        .expect("rem text");
    assert!(rem_text.contains("mem-"), "remember failed: {rem_text}");

    let walk = mcp_rpc(
        &mut stdin,
        &mut reader,
        4,
        "tools/call",
        &json!({
            "name": "retrotrace",
            "arguments": {
                "action": "walk",
                "from_handle": "file:src/pay.rs",
                "repo_path": repo_slash
            }
        }),
    );
    let walk_text = walk["result"]["content"][0]["text"]
        .as_str()
        .expect("walk text");
    assert!(
        walk_text.contains("src/pay.rs") && walk_text.contains("mem-"),
        "causal_walk failed: {walk_text}"
    );
    drop(guard);

    let (rc_pi, out_pi, err_pi, _) = run_hook(
        root,
        &data_dir,
        &op_home,
        &[
            "dispatch",
            "antigravity",
            "PreInvocation",
            "--with-reflex",
            "--data-dir",
            data_dir.to_str().expect("utf8"),
        ],
        &json!({
            "session_id": "bwl-demo-1",
            "invocationNum": 0,
            "prompt": "check pay.rs",
            "cwd": repo,
        }),
    );
    assert_eq!(rc_pi, 0, "stderr: {err_pi}");
    let pi: Value = serde_json::from_str(&out_pi).expect("preinvocation json");
    assert!(
        pi.get("systemMessage").is_none(),
        "leaked systemMessage: {pi}"
    );
    assert!(pi.get("injectSteps").is_some(), "missing injectSteps: {pi}");
}
