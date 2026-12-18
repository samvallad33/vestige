//! Real stdio against default 3-tool `vestige-mcp`: a capability this build lacks says so.
//! It never returns an empty-looking success, and a success never carries a field that reads as a
//! failure. Covers `remember` single/batch saves on the 3-tool Agent surface plus `maintain consolidate`,
//! `dedup scan`, `maintain dream`, `maintain dream_compile`, and `memory demote` via local owner IPC.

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
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::Duration;

use serde_json::{Value, json};

struct Server {
    data_dir: PathBuf,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    transcript: Vec<String>,
    next_id: u64,
}

impl Server {
    fn spawn(data_dir: &Path) -> Self {
        let binary = PathBuf::from(env!("CARGO_BIN_EXE_vestige-mcp"));
        let mut child = Command::new(&binary)
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env_remove("RUST_LOG")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|err| panic!("spawn {}: {err}", binary.display()));
        let stdin = child.stdin.take().expect("stdin");
        let raw_stdout = child.stdout.take().expect("stdout");
        let raw_stderr = child.stderr.take().expect("stderr");
        let (tx, stdout) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stderr).lines().map_while(Result::ok) {
                eprintln!("stderr: {line}");
            }
        });
        Self {
            data_dir: data_dir.to_path_buf(),
            child,
            stdin: Some(stdin),
            stdout,
            transcript: Vec::new(),
            next_id: 0,
        }
    }

    fn request(&mut self, method: &str, params: Option<Value>) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let mut message = json!({ "jsonrpc": "2.0", "id": id, "method": method });
        if let Some(params) = params {
            message["params"] = params;
        }
        let line = message.to_string();
        self.transcript.push(format!(">> {line}"));
        let stdin = self.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{line}")
            .and_then(|()| stdin.flush())
            .expect("write");
        loop {
            let line = match self.stdout.recv_timeout(Duration::from_secs(90)) {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => {
                    panic!("stdio timeout\n{}", self.transcript.join("\n"))
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("stdio closed\n{}", self.transcript.join("\n"))
                }
            };
            if line.is_empty() {
                continue;
            }
            self.transcript.push(format!("<< {line}"));
            let value: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
            if value.get("id") == Some(&json!(id)) {
                assert!(value.get("error").is_none(), "{value}");
                return value["result"].clone();
            }
        }
    }

    fn handshake(&mut self) {
        self.request(
            "initialize",
            Some(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "unavailable-stdio", "version": "1" },
            })),
        );
        let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        let stdin = self.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{note}")
            .and_then(|()| stdin.flush())
            .expect("notify");
    }

    fn call_raw(&mut self, name: &str, arguments: Value) -> Value {
        self.request(
            "tools/call",
            Some(json!({ "name": name, "arguments": arguments })),
        )
    }

    fn remember(&mut self, mut arguments: Value) -> Value {
        if arguments.get("outputProfile").is_none() {
            arguments["outputProfile"] = json!("standard");
        }
        let result = self.call_raw("remember", arguments);
        assert_ne!(result["isError"], true, "remember: {result}");
        result["structuredContent"].clone()
    }

    fn admin_ipc(&self, name: &str, arguments: Value) -> Result<Value, String> {
        vestige_mcp::attach::call_tool_blocking(&self.data_dir, name, arguments)
            .map_err(|e| e.to_string())
    }

    fn list_tools(&mut self) -> Vec<Value> {
        self.request("tools/list", None)["tools"]
            .as_array()
            .expect("tools")
            .clone()
    }
}

fn control_plane_call(data_dir: &Path, name: &str, arguments: Value) -> Result<Value, String> {
    let storage = vestige_mcp::strata_memory::open(data_dir).map_err(|e| e.to_string())?;
    let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let server =
        vestige_mcp::server::McpServer::new(storage, cognitive).with_control_plane_authority();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async {
        let init = vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(1)),
            method: "initialize".to_string(),
            params: Some(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "unavailable-control", "version": "1" },
            })),
        };
        let _ = server.handle_request(init).await;
        let req = vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(2)),
            method: "tools/call".to_string(),
            params: Some(json!({ "name": name, "arguments": arguments })),
        };
        let resp = server
            .handle_request(req)
            .await
            .ok_or_else(|| "no json-rpc response".to_string())?;
        if let Some(err) = resp.error {
            return Err(err.message);
        }
        let result = resp.result.unwrap_or(Value::Null);
        if result["isError"] == json!(true) {
            let msg = result["structuredContent"]["error"]
                .as_str()
                .or_else(|| result["content"][0]["text"].as_str())
                .map_or_else(|| result.to_string(), str::to_string);
            return Err(msg);
        }
        Ok(result.get("structuredContent").cloned().unwrap_or(result))
    })
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "vestige-unavailable-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn seed(server: &mut Server, count: usize) {
    for i in 0..count {
        server.remember(json!({
            "content": format!("Probe capability boundary observation number {i}"),
            "node_type": "fact",
            "source": format!("probe-suite:item-{i}"),
            "evidence": "Recorded isolated memory without shared tags for edge-free scan.",
            "implication": "Dream pass must report unavailable discovery when zero edges exist.",
            "tags": [format!("probe-{i}")]
        }));
    }
}

#[test]
fn consolidate_is_withheld_not_a_zero_success() {
    let dir = temp_dir("consolidate");
    let mut server = Server::spawn(&dir);
    server.handshake();
    seed(&mut server, 4);

    let tools = server.list_tools();
    let mut names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    names.sort_unstable();
    assert_eq!(names, vec!["causal_walk", "recall", "remember"]);

    // Agent stdio refuses `maintain` with TOOL_NOT_EXPOSED_TO_AGENT.
    let agent_refused = server.call_raw("maintain", json!({"action": "consolidate"}));
    assert_eq!(agent_refused["isError"], true, "{agent_refused}");
    assert!(
        agent_refused
            .to_string()
            .contains("TOOL_NOT_EXPOSED_TO_AGENT"),
        "{agent_refused}"
    );

    // Default Agent server must not mint `.serve.control` and refuses Admin IPC escalation.
    assert!(
        !dir.join(".serve.control").exists(),
        "default Agent server must not publish .serve.control"
    );
    assert!(
        server
            .admin_ipc("maintain", json!({"action": "consolidate"}))
            .is_err(),
        "Agent IPC must refuse Admin maintain call"
    );
    drop(server);

    // Control-plane still refuses `consolidate` with `unavailable_in_4_0`.
    let text = control_plane_call(&dir, "maintain", json!({"action": "consolidate"}))
        .expect_err("consolidate must be withheld");
    assert!(text.contains("unavailable_in_4_0:"), "{text}");
    assert!(text.contains("maintain action 'consolidate'"), "{text}");
    assert!(
        text.contains("maintain action='dream'"),
        "names what works: {text}"
    );
    assert!(!text.contains("nodesProcessed"), "{text}");

    let alias_text = control_plane_call(&dir, "consolidate", json!({}))
        .expect_err("consolidate alias must be withheld");
    assert!(
        alias_text.contains("unavailable_in_4_0:")
            && alias_text.contains("maintain action 'consolidate'"),
        "{alias_text}"
    );

    let bad_phase = control_plane_call(&dir, "consolidate", json!({"phase": "embeddings"}))
        .expect_err("bad phase must fail");
    assert!(bad_phase.contains("phase must be"), "{bad_phase}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dedup_scan_keeps_the_real_report_and_marks_the_gated_one_unavailable() {
    let dir = temp_dir("dedup");
    {
        let storage = vestige_mcp::strata_memory::open(&dir).expect("open strata");
        for _ in 0..2 {
            storage
                .ingest(vestige_core::IngestInput {
                    content: "the exact same sentence for duplicate cluster scan".to_string(),
                    node_type: "fact".to_string(),
                    tags: vec!["dup-probe".to_string()],
                    ..Default::default()
                })
                .expect("seed exact duplicate");
        }
    }
    let mut server = Server::spawn(&dir);
    server.handshake();
    seed(&mut server, 2);

    assert!(
        server
            .admin_ipc("dedup", json!({"action": "scan"}))
            .is_err(),
        "Agent IPC must refuse Admin dedup call"
    );
    drop(server);

    let scan = control_plane_call(&dir, "dedup", json!({"action": "scan"})).expect("dedup scan");
    let merge = &scan["mergeCandidates"];
    assert_eq!(merge["status"], "unavailable", "{scan}");
    assert_eq!(merge["reason"], "embeddings_unavailable");
    let merge_keys: Vec<&str> = merge
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert!(
        !merge_keys.contains(&"candidates") && !merge_keys.contains(&"error"),
        "an empty candidates list reads as 'looked, found none': {merge}"
    );

    let clusters = &scan["duplicateClusters"];
    assert!(
        clusters["totalClusters"].as_u64().unwrap() >= 1,
        "exact duplicates are still found: {clusters}"
    );

    let next = scan["nextStep"].as_str().unwrap();
    assert!(!next.contains("Use action='plan_merge'"), "{next}");
    assert!(next.contains("duplicateClusters"), "{next}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dream_and_dream_compile_say_what_they_cannot_discover() {
    let dir = temp_dir("dream");
    let mut server = Server::spawn(&dir);
    server.handshake();
    seed(&mut server, 9);

    assert!(
        server
            .admin_ipc("maintain", json!({"action": "dream"}))
            .is_err(),
        "Agent IPC must refuse Admin maintain dream call"
    );
    drop(server);

    let dream =
        control_plane_call(&dir, "maintain", json!({"action": "dream"})).expect("maintain dream");
    assert_eq!(dream["status"], "completed");
    assert_eq!(dream["discovery"]["status"], "unavailable", "{dream}");
    assert_eq!(dream["discovery"]["reason"], "embeddings_unavailable");
    assert!(dream["connectionsFound"].is_number(), "{dream}");
    assert_eq!(dream["edgesConsidered"], 0);
    assert!(
        dream["emptyBecause"]
            .as_str()
            .unwrap()
            .contains("no recorded edge"),
        "{dream}"
    );

    let compile = control_plane_call(&dir, "maintain", json!({"action": "dream_compile"}))
        .expect("maintain dream_compile");
    assert_eq!(compile["status"], "compiled");
    assert_eq!(compile["discovery"]["status"], "unavailable", "{compile}");
    assert!(compile["contradictionsFound"].is_number(), "{compile}");
    assert!(
        compile["emptyBecause"]
            .as_str()
            .unwrap()
            .contains("no recorded edge"),
        "{compile}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dream_with_recorded_edges_does_not_claim_emptiness() {
    let dir = temp_dir("dream-edges");
    vestige_mcp::tools::causal_walk::seed_recorded_cause(&dir).expect("seed strata log");
    let mut server = Server::spawn(&dir);
    server.handshake();
    seed(&mut server, 3);

    assert!(
        server
            .admin_ipc("maintain", json!({"action": "dream"}))
            .is_err(),
        "Agent IPC must refuse Admin maintain dream call"
    );
    drop(server);

    let dream =
        control_plane_call(&dir, "maintain", json!({"action": "dream"})).expect("maintain dream");
    assert_eq!(dream["status"], "completed", "{dream}");
    assert!(
        dream["edgesConsidered"].as_u64().unwrap() >= 1,
        "recorded edges were replayed: {dream}"
    );
    assert!(
        dream["emptyBecause"].is_null(),
        "it did real work, so it must not claim there was nothing: {dream}"
    );
    assert_eq!(dream["discovery"]["status"], "unavailable");

    let compile = control_plane_call(&dir, "maintain", json!({"action": "dream_compile"}))
        .expect("maintain dream_compile");
    assert!(compile["emptyBecause"].is_null(), "{compile}");
    assert_eq!(compile["discovery"]["status"], "unavailable");
    let _ = std::fs::remove_dir_all(&dir);
}

fn error_keys(value: &Value, path: &str, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let here = format!("{path}/{key}");
                if key == "error" {
                    out.push(here.clone());
                }
                error_keys(child, &here, out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                error_keys(child, &format!("{path}/{index}"), out);
            }
        }
        _ => {}
    }
}

#[test]
fn a_successful_save_carries_no_error_shaped_field() {
    let dir = temp_dir("save-parts");
    let mut server = Server::spawn(&dir);
    server.handshake();

    let saved = server.remember(json!({
        "content": "The checkout worker timeout is 8 seconds.",
        "node_type": "fact",
        "source": "service-config:checkout-worker",
        "evidence": "Observed 8s deadline configured in checkout worker supervisor.",
        "implication": "Upstream gateway timeouts must exceed 8 seconds.",
        "tags": ["checkout"]
    }));
    assert_eq!(saved["success"], true, "{saved}");
    assert!(saved["nodeId"].as_str().is_some(), "{saved}");

    let mut errors = Vec::new();
    error_keys(&saved, "", &mut errors);
    assert!(errors.is_empty(), "error keys {errors:?} in {saved}");
    let text = saved.to_string();
    assert!(!text.contains("Initialization error"), "{text}");
    assert!(!text.contains("not committed"), "{text}");

    let tags = &saved["tagSuggestionStatus"];
    assert_eq!(tags["status"], "unavailable", "{saved}");
    assert_eq!(tags["reason"], "similarity_disabled", "{saved}");
    assert_eq!(tags["scope"], "user", "{saved}");
    let capture = &saved["synapticCapture"];
    if !capture.is_null() {
        assert_eq!(capture["status"], "unavailable", "{saved}");
        assert_eq!(capture["reason"], "synaptic_capture_unavailable", "{saved}");
        assert_eq!(capture["durable"], false, "{saved}");
    }

    let batch = server.remember(json!({
        "source": "service-config:checkout-batch",
        "items": [
            {
                "content": "Batch checkout worker queue depth limit is 64.",
                "evidence": "Verified bounded channel capacity in worker pool.",
                "implication": "Backpressure triggers HTTP 429 above 64 concurrent jobs.",
                "tags": ["checkout"]
            },
            {
                "content": "Batch checkout retry backoff starts at 250 milliseconds.",
                "evidence": "Verified jittered exponential backoff base interval.",
                "implication": "Transient downstream spikes recover within 1 second.",
                "tags": ["checkout"]
            }
        ]
    }));
    assert_eq!(batch["success"], true, "{batch}");
    let mut batch_errors = Vec::new();
    error_keys(&batch, "", &mut batch_errors);
    assert!(
        batch_errors.is_empty(),
        "error keys {batch_errors:?} in {batch}"
    );
    assert!(
        !batch.to_string().contains("Initialization error"),
        "{batch}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_demote_explains_why_retrievability_reads_one() {
    let dir = temp_dir("review-shape");
    let mut server = Server::spawn(&dir);
    server.handshake();
    let saved = server.remember(json!({
        "content": "A provisional hypothesis that turned out to be wrong.",
        "node_type": "fact",
        "source": "audit:review-shape",
        "evidence": "Falsified during staging verification.",
        "implication": "Demoting must lower FSRS stability without deleting history.",
        "tags": ["review-shape"]
    }));
    let id = saved["nodeId"].as_str().unwrap().to_string();

    assert!(
        server
            .admin_ipc("curate", json!({"action": "demote", "id": id}))
            .is_err(),
        "Agent IPC must refuse Admin curate demote call"
    );
    drop(server);

    let demoted = control_plane_call(&dir, "curate", json!({"action": "demote", "id": id}))
        .expect("demote via curate");
    assert_eq!(demoted["success"], true, "{demoted}");
    let text = demoted.to_string();
    for stale in ["\"-0.30\"", "\"-0.15\"", "\"0.5x\"", "ranks lower"] {
        assert!(
            !text.contains(stale),
            "{stale} describes the v3 engine: {text}"
        );
    }
    assert!(
        demoted["message"]
            .as_str()
            .unwrap()
            .starts_with("Memory demoted under FSRS-6 (Again)."),
        "{demoted}"
    );
    assert_eq!(demoted["changes"]["lapses"]["after"], 1, "{demoted}");
    let before = demoted["changes"]["stability"]["before"].as_f64().unwrap();
    let after = demoted["changes"]["stability"]["after"].as_f64().unwrap();
    assert!(after < before, "a demote lowers stability: {demoted}");
    let note = demoted["note"].as_str().unwrap();
    assert!(note.contains("not deleted"), "{note}");
    assert!(
        note.contains("Retrievability reads 1.0 right after any review"),
        "{note}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
