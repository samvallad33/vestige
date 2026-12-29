//! `dedup` action `policy` against a default 3-tool `vestige-mcp` server on the 3-tool Agent surface.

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
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[test]
fn dedup_policy_action_completes_against_default_server() {
    if let (Ok(probe_dir), Ok(probe_args)) = (
        std::env::var("VESTIGE_TEST_DEDUP_ENV_PROBE_DIR"),
        std::env::var("VESTIGE_TEST_DEDUP_ENV_PROBE_ARGS"),
    ) {
        let args: Value = serde_json::from_str(&probe_args).expect("parse probe args");
        let out = run_control_plane_dedup(Path::new(&probe_dir), args);
        assert!(out.get("error").is_none(), "{out}");
        #[allow(
            clippy::print_stdout,
            reason = "subprocess env probe hands JSON payload back to parent test"
        )]
        {
            println!("DEDUP_PROBE_JSON:{out}");
        }
        return;
    }

    let defaults = tempfile::tempdir().expect("defaults dir");
    let mut first = Session::spawn(defaults.path(), &[]);
    first.assert_strict_three_tool_agent_surface();
    drop(first);

    let got = run_control_plane_dedup_with_env(defaults.path(), &[], json!({ "action": "policy" }));
    assert!(got.get("error").is_none(), "{got}");
    assert_eq!(got["autoApply"], json!(false));
    assert_close(got["matchThreshold"].as_f64().unwrap(), 0.86);
    assert_close(got["possibleThreshold"].as_f64().unwrap(), 0.72);
    assert_eq!(
        got["note"],
        "Two-threshold merge policy. Pass match_threshold / possible_threshold / auto_apply to change it."
    );
    assert!(got.get("updated").is_none(), "{got}");
    assert!(!defaults.path().join("merge-policy.json").exists());

    let saved = tempfile::tempdir().expect("saved dir");
    let env = [
        ("VESTIGE_MERGE_MATCH_THRESHOLD", "0.50"),
        ("VESTIGE_MERGE_POSSIBLE_THRESHOLD", "0.20"),
        ("VESTIGE_MERGE_AUTO_APPLY", "true"),
    ];
    let env_policy =
        run_control_plane_dedup_with_env(saved.path(), &env, json!({ "action": "policy" }));
    assert_close(env_policy["matchThreshold"].as_f64().unwrap(), 0.50);
    assert_close(env_policy["possibleThreshold"].as_f64().unwrap(), 0.20);
    assert_eq!(env_policy["autoApply"], json!(true));

    let updated = run_control_plane_dedup_with_env(
        saved.path(),
        &env,
        json!({
            "action": "policy",
            "match_threshold": 0.4,
            "possible_threshold": 0.99,
            "auto_apply": false
        }),
    );
    assert_eq!(updated["updated"], json!(true));
    assert_eq!(updated["autoApply"], json!(false));
    assert_close(updated["matchThreshold"].as_f64().unwrap(), 0.4);
    assert_close(updated["possibleThreshold"].as_f64().unwrap(), 0.4);
    assert!(
        updated["note"]
            .as_str()
            .unwrap()
            .starts_with("Policy saved.")
    );

    let persisted =
        run_control_plane_dedup_with_env(saved.path(), &env, json!({ "action": "policy" }));
    assert_eq!(persisted["autoApply"], json!(false));
    assert_close(persisted["matchThreshold"].as_f64().unwrap(), 0.4);
    assert_close(persisted["possibleThreshold"].as_f64().unwrap(), 0.4);
    assert!(persisted.get("updated").is_none(), "{persisted}");

    assert_no_sqlite(defaults.path());
    assert_no_sqlite(saved.path());
}

fn run_control_plane_dedup(data_dir: &Path, args: Value) -> Value {
    let storage = vestige_mcp::strata_memory::open(data_dir).expect("open");
    let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let server =
        vestige_mcp::server::McpServer::new(storage, cognitive).with_control_plane_authority();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio rt");
    rt.block_on(async {
        let init = vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(1)),
            method: "initialize".to_string(),
            params: Some(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "dedup-policy-control", "version": "1"}
            })),
        };
        let _ = server.handle_request(init).await;
        let req = vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(2)),
            method: "tools/call".to_string(),
            params: Some(json!({ "name": "dedup", "arguments": args })),
        };
        let resp = server.handle_request(req).await.expect("response");
        assert!(resp.error.is_none(), "{:?}", resp.error);
        let result = resp.result.expect("result");
        assert_ne!(result["isError"], json!(true), "{result}");
        result["structuredContent"].clone()
    })
}

fn run_control_plane_dedup_with_env(data_dir: &Path, extra: &[(&str, &str)], args: Value) -> Value {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "dedup_policy_action_completes_against_default_server",
        "--nocapture",
    ]);
    for (key, _) in std::env::vars() {
        if key.starts_with("VESTIGE_") || key.starts_with("REDMINE_") || key.starts_with("GITHUB_")
        {
            cmd.env_remove(key);
        }
    }
    cmd.env("VESTIGE_TEST_DEDUP_ENV_PROBE_DIR", data_dir)
        .env("VESTIGE_TEST_DEDUP_ENV_PROBE_ARGS", args.to_string())
        .env("VESTIGE_DASHBOARD_ENABLED", "false")
        .env("VESTIGE_HTTP_ENABLED", "false")
        .env("RUST_LOG", "error");
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn env probe");
    assert!(
        out.status.success(),
        "env probe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("DEDUP_PROBE_JSON:"))
        .unwrap_or_else(|| panic!("missing DEDUP_PROBE_JSON in stdout:\n{stdout}"));
    serde_json::from_str(line).expect("parse probe json")
}

fn assert_close(got: f64, expect: f64) {
    assert!((got - expect).abs() < 1e-5, "{got} != {expect}");
}

fn assert_no_sqlite(dir: &Path) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(path) = stack.pop() {
        for entry in std::fs::read_dir(&path).expect("read dir").flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            assert!(
                !name.ends_with(".sqlite")
                    && !name.ends_with(".sqlite3")
                    && !name.ends_with(".db")
                    && !name.ends_with(".db-wal")
                    && !name.ends_with(".db-shm"),
                "sqlite file: {path:?}"
            );
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
}

struct Session {
    data_dir: PathBuf,
    child: Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    next_id: u64,
}

impl Session {
    fn spawn(data_dir: &Path, extra: &[(&str, &str)]) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"));
        command
            .arg("--no-http")
            .arg("--data-dir")
            .arg(data_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (key, _) in std::env::vars() {
            if key.starts_with("VESTIGE_")
                || key.starts_with("REDMINE_")
                || key.starts_with("GITHUB_")
            {
                command.env_remove(key);
            }
        }
        command
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "false")
            .env("RUST_LOG", "error");
        for (key, value) in extra {
            command.env(key, value);
        }
        let mut child = command.spawn().expect("spawn vestige-mcp");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let mut session = Self {
            data_dir: data_dir.to_path_buf(),
            child,
            stdin,
            stdout,
            next_id: 0,
        };
        session.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "dedup-policy-stdio", "version": "1"}
            }),
        );
        session
            .stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .expect("initialized");
        session.stdin.flush().expect("flush");
        session
    }

    fn assert_strict_three_tool_agent_surface(&mut self) {
        let listed = self.rpc("tools/list", json!({}));
        let mut names: Vec<&str> = listed["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        names.sort_unstable();
        assert_eq!(names, vec!["causal_walk", "recall", "remember"]);

        let agent_denied = self.rpc(
            "tools/call",
            json!({ "name": "dedup", "arguments": { "action": "policy" } }),
        );
        assert_eq!(agent_denied["isError"], json!(true), "{agent_denied}");
        assert!(
            agent_denied
                .to_string()
                .contains("TOOL_NOT_EXPOSED_TO_AGENT"),
            "{agent_denied}"
        );

        assert!(
            !self.data_dir.join(".serve.control").exists(),
            "default Agent server must not publish .serve.control"
        );
        let ipc_denied = vestige_mcp::attach::call_tool_blocking(
            &self.data_dir,
            "dedup",
            json!({ "action": "policy" }),
        );
        assert!(
            ipc_denied.is_err(),
            "Agent IPC must refuse control-plane dedup escalation: {ipc_denied:?}"
        );
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let request = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(self.stdin, "{request}").expect("write rpc");
        self.stdin.flush().expect("flush rpc");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "timed out waiting for {method}");
            let mut line = String::new();
            self.stdout.read_line(&mut line).expect("read stdout");
            assert!(!line.is_empty(), "vestige-mcp exited during {method}");
            let response: Value = serde_json::from_str(&line).expect("json line");
            if response.get("id").and_then(Value::as_u64) == Some(id) {
                assert!(response.get("error").is_none(), "{response}");
                return response["result"].clone();
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
