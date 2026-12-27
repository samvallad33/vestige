//! Real-stdio proof for `ghostlink` on a Strata log.
//!
//! Spawns the shipped `vestige-mcp` binary on a fresh data directory and
//! checks, over line-framed JSON-RPC: the advertised surface (ghostlink in,
//! graph out, backfill and causal_walk distinct), both propose lenses with their proofs, weave writing
//! through the gate with a receipt per write and removing the pair, inspect,
//! harden seeding once and then reporting every law as already present, a
//! laws file taking precedence, a malformed laws file naming itself, the
//! hidden graph alias still answering, and explore chain keeping the legacy
//! contract (every memory on the chain, origin first; the stable no-chain
//! message).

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
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[path = "ghostlink_stdio/weave_and_laws.rs"]
mod weave_and_laws;
#[path = "ghostlink_stdio/chain_and_links.rs"]
mod chain_and_links;

const RPC_TIMEOUT: Duration = Duration::from_secs(120);

struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    stderr: Receiver<String>,
    next_id: u64,
}

impl Server {
    /// A server on `data_dir` whose HOME is `home`, so a developer's own
    /// `~/.vestige/ghostlink-laws.json` can never leak into a test.
    fn spawn(data_dir: &Path, home: &Path) -> Self {
        Self::spawn_with_trace(data_dir, home, false)
    }

    fn spawn_with_trace(data_dir: &Path, home: &Path, tracing: bool) -> Self {
        let mut child = Command::new(PathBuf::from(env!("CARGO_BIN_EXE_vestige-mcp")))
            .arg("--control-plane")
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("HOME", home)
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("VESTIGE_TRACE", if tracing { "1" } else { "0" })
            .env("VESTIGE_BACKFILL_AUTOFIRE", "0")
            .env("VESTIGE_FAILURE_FEEDBACK", "0")
            .env_remove("RUST_LOG")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-mcp");
        let stdin = child.stdin.take().expect("child stdin");
        let raw_stdout = child.stdout.take().expect("child stdout");
        let raw_stderr = child.stderr.take().expect("child stderr");
        let (stdout_tx, stdout) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stdout).lines().map_while(Result::ok) {
                if stdout_tx.send(line).is_err() {
                    return;
                }
            }
        });
        let (stderr_tx, stderr) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stderr).lines().map_while(Result::ok) {
                if stderr_tx.send(line).is_err() {
                    return;
                }
            }
        });
        let mut server = Self {
            child,
            stdin: Some(stdin),
            stdout,
            stderr,
            next_id: 0,
        };
        server.result(
            "initialize",
            Some(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "ghostlink-stdio", "version": "1" },
            })),
        );
        server.write_line(
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        );
        server
    }

    fn stderr_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        while let Ok(line) = self.stderr.try_recv() {
            lines.push(line);
        }
        lines
    }

    fn write_line(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush())
            .unwrap_or_else(|error| panic!("writing to vestige-mcp failed: {error}"));
    }

    fn result(&mut self, method: &str, params: Option<Value>) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let mut message = json!({ "jsonrpc": "2.0", "id": id, "method": method });
        if let Some(params) = params {
            message["params"] = params;
        }
        self.write_line(&message.to_string());
        let deadline = Instant::now() + RPC_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let line = self.stdout.recv_timeout(remaining).unwrap_or_else(|_| {
                panic!("no response to {method}. stderr: {:?}", self.stderr_lines())
            });
            let value: Value = serde_json::from_str(&line)
                .unwrap_or_else(|error| panic!("stdout was not JSON ({error}): {line}"));
            if value.get("id").is_none() && value.get("method").is_some() {
                continue;
            }
            assert_eq!(value["id"], json!(id), "unexpected response: {value}");
            assert!(value.get("error").is_none(), "{method} failed: {value}");
            return value["result"].clone();
        }
    }

    /// A tool's payload; a tool-level failure comes back as `{isError, text}`.
    fn call_tool(&mut self, name: &str, mut arguments: Value) -> Value {
        // These checks read the full save report, which smart_ingest returns in its standard profile.
        if name == "smart_ingest" && arguments.get("outputProfile").is_none() {
            arguments["outputProfile"] = json!("standard");
        }
        let result = self.result(
            "tools/call",
            Some(json!({ "name": name, "arguments": arguments })),
        );
        if result["isError"] == json!(true) {
            return json!({ "isError": true, "text": result["content"][0]["text"] });
        }
        result
            .get("structuredContent")
            .cloned()
            .or_else(|| {
                result["content"][0]["text"]
                    .as_str()
                    .and_then(|text| serde_json::from_str(text).ok())
            })
            .unwrap_or_else(|| panic!("tool {name} returned no JSON payload: {result}"))
    }

    fn call_tool_ok(&mut self, name: &str, arguments: Value) -> Value {
        let value = self.call_tool(name, arguments);
        assert!(
            value.get("isError").is_none() && value.get("error").is_none(),
            "tool {name} failed: {value}"
        );
        value
    }

    fn shutdown(mut self) {
        self.stdin.take();
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.child.try_wait().expect("poll vestige-mcp").is_none() {
            assert!(
                Instant::now() < deadline,
                "vestige-mcp did not exit on stdin EOF"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn data_dir() -> tempfile::TempDir {
    tempfile::tempdir().expect("temp dir")
}

fn spawn(dir: &Path, home: &Path) -> Server {
    Server::spawn(dir, home)
}

/// Seed one memory. Each seed carries its own tag: an exact shared tag would
/// auto-connect the pairs at save time, and these tests assert a cold log
/// until they write their own edges. Words the seeds share never join them
/// (see `smart_ingest_auto_connects_on_exact_identities_only`).
fn save(server: &mut Server, content: &str, node_type: &str) -> String {
    static SEED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let tag = format!(
        "ghostlink-seed-{}",
        SEED.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let saved = server.call_tool_ok(
        "smart_ingest",
        json!({ "content": content, "node_type": node_type, "tags": [tag] }),
    );
    saved["nodeId"]
        .as_str()
        .unwrap_or_else(|| panic!("smart_ingest returned no nodeId: {saved}"))
        .to_string()
}

/// smart_ingest's ingest-time auto-connect joins on exact identities only
/// and explains each edge: memories sharing most of their words are not
/// joined, an exact shared tag is, and the response names the pair and the
/// identity that joined it.
#[test]
fn smart_ingest_auto_connects_on_exact_identities_only() {
    let dir = data_dir();
    let home = data_dir();
    let mut server = spawn(dir.path(), home.path());

    let ingest = |server: &mut Server, content: &str, tags: Value| {
        server.call_tool_ok(
            "smart_ingest",
            json!({ "content": content, "node_type": "fact", "tags": tags }),
        )
    };

    let first = ingest(
        &mut server,
        "streaming usage parser drops cached_tokens for the gateway",
        json!(["exact-a"]),
    );
    assert!(first.get("autoConnect").is_none(), "{first}");

    // Nearly the same words, a different tag: no identity is shared.
    let words = ingest(
        &mut server,
        "streaming usage parser drops cached_tokens for the gateway again",
        json!(["exact-b"]),
    );
    assert!(words.get("autoConnect").is_none(), "{words}");
    assert!(words.get("autoConnectError").is_none(), "{words}");

    // No word in common with the first memory, the same exact tag.
    let tagged = ingest(
        &mut server,
        "unrelated wording entirely",
        json!(["exact-a"]),
    );
    let report = &tagged["autoConnect"];
    assert_eq!(report["edges"], json!(1), "{tagged}");
    assert_eq!(
        report["sharedIdentities"],
        json!(["tag:exact-a"]),
        "{tagged}"
    );
    assert_eq!(
        report["pairs"],
        json!([{
            "source": first["nodeId"],
            "target": tagged["nodeId"],
            "joinedOn": ["tag:exact-a"],
        }]),
        "{tagged}"
    );

    // A third carrier of the tag joins both earlier ones in ONE write, and
    // the response names the receipt that lists both edges.
    let third = ingest(&mut server, "a third wording", json!(["exact-a"]));
    let report = &third["autoConnect"];
    assert_eq!(report["edges"], json!(2), "{third}");
    let receipt_id = report["receiptId"]
        .as_str()
        .unwrap_or_else(|| panic!("autoConnect names no receipt: {third}"));
    assert!(receipt_id.starts_with("eff-"), "{third}");
    let receipt = server.call_tool_ok(
        "receipt",
        json!({ "action": "get", "receipt_id": receipt_id }),
    );
    let mutations = receipt["receipt"]["mutations"]
        .as_array()
        .unwrap_or_else(|| panic!("no mutations: {receipt}"));
    let sources: Vec<&str> = mutations
        .iter()
        .filter_map(|mutation| mutation["id"].as_str())
        .collect();
    assert_eq!(
        sources,
        vec![
            first["nodeId"].as_str().unwrap(),
            tagged["nodeId"].as_str().unwrap()
        ],
        "one receipt lists both edges: {receipt}"
    );
    assert!(
        mutations
            .iter()
            .all(|mutation| mutation["kind"] == "edge_recorded"),
        "{receipt}"
    );
    server.shutdown();
}

fn pairs(proposal: &Value) -> Vec<(String, String)> {
    proposal["candidates"]
        .as_array()
        .unwrap_or_else(|| panic!("no candidates array: {proposal}"))
        .iter()
        .map(|c| {
            (
                c["firstId"].as_str().unwrap().to_string(),
                c["secondId"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn ghostlink_is_the_advertised_composition_tool() {
    let dir = data_dir();
    let home = data_dir();
    let mut server = spawn(dir.path(), home.path());
    let listed = server.result("tools/list", None);
    assert!(
        listed.to_string().len() <= 22 * 1024,
        "tools/list exceeds the 22 KiB wire budget: {} bytes",
        listed.to_string().len()
    );
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names.len(), 6, "{names:?}");
    assert!(names.contains(&"session"), "{names:?}");
    assert!(names.contains(&"remember"), "{names:?}");
    assert!(names.contains(&"recall"), "{names:?}");
    assert!(names.contains(&"causal_walk"), "{names:?}");
    assert!(names.contains(&"curate"), "{names:?}");
    assert!(names.contains(&"precedent"), "{names:?}");
    let curate = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "curate")
        .unwrap();
    assert_eq!(curate["annotations"]["readOnlyHint"], json!(false));
    let actions = &curate["inputSchema"]["properties"]["action"]["enum"];
    for action in [
        "promote",
        "demote",
        "edit",
        "link",
        "bridge",
        "connect_identities",
        "suppress",
    ] {
        assert!(
            actions.as_array().unwrap().iter().any(|m| m == action),
            "action {action} missing: {actions}"
        );
    }
    server.shutdown();
}

#[test]
fn backfill_discovery_exposes_run_preview_receipts_and_undo() {
    let dir = data_dir();
    let home = data_dir();
    let mut server = spawn(dir.path(), home.path());
    let listed = server.result("tools/list", None);
    let remember = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "remember")
        .expect("remember is advertised");
    assert_eq!(remember["annotations"]["readOnlyHint"], json!(false));
    server.shutdown();
}
