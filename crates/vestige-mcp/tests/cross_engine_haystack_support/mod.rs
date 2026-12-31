//! Shared live-daemon harness and 1,100-memory adversarial Strata haystack seeder
//! for `cross_engine_1000_haystack_reflex_e2e.rs`.

use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use vestige_core::IngestInput;

const RPC_TIMEOUT: Duration = Duration::from_secs(60);
const LEXICAL_DISTRACTORS: usize = 250;
const SUPERSEDED_CHAINS: usize = 50;
const CROSS_REPO_DISTRACTORS: usize = 150;
const ROUTINE_LOG_DISTRACTORS: usize = 600;

pub struct LiveMcp {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Receiver<String>,
    next_id: u64,
}

impl LiveMcp {
    pub fn spawn(data_dir: &Path, home: &Path) -> Result<Self, Box<dyn Error>> {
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
            .spawn()?;
        let stdin = child.stdin.take().ok_or("missing child stdin")?;
        let raw_stdout = child.stdout.take().ok_or("missing child stdout")?;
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
                "clientInfo": { "name": "cross-engine-1000-haystack", "version": "7.3.1" }
            }),
        )?;
        assert!(
            init.get("result").is_some(),
            "MCP initialize failed: {init}"
        );
        client.notify("notifications/initialized", &json!({}))?;
        Ok(client)
    }

    pub fn notify(&mut self, method: &str, params: &Value) -> Result<(), Box<dyn Error>> {
        let line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }))?;
        let stdin = self.stdin.as_mut().ok_or("stdin closed")?;
        writeln!(stdin, "{line}")?;
        stdin.flush()?;
        Ok(())
    }

    pub fn rpc(&mut self, method: &str, params: &Value) -> Result<Value, Box<dyn Error>> {
        self.next_id += 1;
        let id = self.next_id;
        let line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))?;
        let stdin = self.stdin.as_mut().ok_or("stdin closed")?;
        writeln!(stdin, "{line}")?;
        stdin.flush()?;

        let deadline = Instant::now() + RPC_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!("JSON-RPC timeout id={id} method={method}").into());
            }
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
                        return Ok(parsed);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!("JSON-RPC recv timeout id={id} method={method}").into());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("vestige-mcp stdout closed id={id} method={method}").into());
                }
            }
        }
    }

    pub fn call_tool_ok(&mut self, name: &str, arguments: &Value) -> Result<Value, Box<dyn Error>> {
        let resp = self.rpc(
            "tools/call",
            &json!({
                "name": name,
                "arguments": arguments
            }),
        )?;
        assert!(resp.get("error").is_none(), "{name} rpc error: {resp}");
        let result = resp.get("result").ok_or("missing result")?;
        assert_ne!(
            result.get("isError"),
            Some(&json!(true)),
            "{name} tool error: {resp}"
        );
        Ok(result
            .get("structuredContent")
            .cloned()
            .unwrap_or_else(|| result.clone()))
    }
}

impl Drop for LiveMcp {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill(); // SILENT-OK: best-effort test child cleanup on Drop
        let _ = self.child.wait(); // SILENT-OK: best-effort test child cleanup on Drop
    }
}

pub fn vestige_hook_bin() -> Result<PathBuf, Box<dyn Error>> {
    let exe_name = if cfg!(windows) {
        "vestige-hook.exe"
    } else {
        "vestige-hook"
    };
    let mcp_bin = Path::new(env!("CARGO_BIN_EXE_vestige-mcp"));
    let dir = mcp_bin.parent().ok_or("missing target bin dir")?;
    let direct = dir.join(exe_name);
    if direct.exists() {
        return Ok(direct);
    }
    if let Some(parent) = dir.parent() {
        let top = parent.join(exe_name);
        if top.exists() {
            return Ok(top);
        }
    }
    Err(format!("vestige-hook binary not found near {}", mcp_bin.display()).into())
}

pub fn wait_for_endpoint(data_dir: &Path) -> Result<(), Box<dyn Error>> {
    let ep = data_dir.join(".serve.endpoint");
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if ep.is_file() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    Err(format!("timed out waiting for {}", ep.display()).into())
}

pub fn dispatch_hook(
    hook_bin: &Path,
    runtime: &str,
    event: &str,
    data_dir: &Path,
    home: &Path,
    payload: &Value,
) -> Result<(i32, String, String, Duration), Box<dyn Error>> {
    let started = Instant::now();
    let data_dir_str = data_dir.to_str().ok_or("non-utf8 data_dir")?;
    let mut child = Command::new(hook_bin)
        .args([
            "dispatch",
            runtime,
            event,
            "--data-dir",
            data_dir_str,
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
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        let serialized = serde_json::to_string(payload)?;
        stdin.write_all(serialized.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    Ok((code, stdout, stderr, started.elapsed()))
}

pub async fn seed_adversarial_haystack(
    data_dir: &Path,
    repo_beta_name: &str,
) -> Result<(usize, String), Box<dyn Error>> {
    let storage = vestige_mcp::strata_memory::open(data_dir)?;
    let mut count = 0usize;

    // 1. 250 lexical-overlap near-duplicate distractors sharing exact SQLite WAL / pool / lock vocabulary.
    let lexical_templates = [
        "WAL passive checkpoint telemetry #{i}: PRAGMA wal_checkpoint(PASSIVE) returned busy=1 when analytics reader pinned frame {i} in replica_reader.rs.",
        "SQLITE_LOCKED (code 6) note #{i}: intra-process shared-cache table lock conflict in metrics_cache.rs is distinct from multi-connection SQLITE_BUSY.",
        "SQLITE_BUSY_RECOVERY (code 261) note #{i}: transient WAL recovery handshake after cold boot in bootstrap_wal.rs clears automatically.",
        "Connection-local PRAGMA busy_timeout note #{i}: remember busy_timeout must be set on each pooled connection in read_replica_pool.rs.",
        "PRAGMA wal_autocheckpoint={i} tuning note: adjusted checkpoint page threshold on read-heavy archive_store.rs without touching write transactions.",
        "Tokio select! cancellation note #{i}: Receiver::recv and AsyncWriteExt::write_buf remain cancel-safe inside mux_writer.rs.",
        "rusqlite unlock_notify note #{i}: unlock_notify only covers shared-cache table locks in cache_bridge.rs, not cross-process WAL writers.",
    ];
    for i in 0..LEXICAL_DISTRACTORS {
        let tpl = lexical_templates
            .get(i % lexical_templates.len())
            .ok_or("missing lexical template")?;
        let content = tpl.replace("{i}", &i.to_string());
        storage.ingest_in_scope(
            IngestInput {
                content,
                node_type: "fact".to_string(),
                tags: vec![
                    "sqlite".to_string(),
                    "wal".to_string(),
                    format!("distractor-cluster-{}", i % 16),
                ],
                ..Default::default()
            },
            "user",
        )?;
        count += 1;
    }

    // 2. 50 superseded v1 -> v2 decision chains (100 nodes total).
    let mut anchor_v1_id = String::new();
    for i in 0..SUPERSEDED_CHAINS {
        let v1 = storage.ingest_in_scope(
            IngestInput {
                content: format!(
                    "Legacy v1 pool config #{i}: allow PRAGMA busy_timeout = 1000 on legacy_batch_{i}.rs."
                ),
                node_type: "decision".to_string(),
                tags: vec!["legacy-v1".to_string(), format!("slot:legacy:pool:{i}")],
                ..Default::default()
            },
            "user",
        )?;
        if i == 0 {
            anchor_v1_id.clone_from(&v1.id);
        }
        count += 1;
        storage.ingest_in_scope(
            IngestInput {
                content: format!(
                    "Updated v2 pool config #{i}: raised PRAGMA busy_timeout = 5000 on legacy_batch_{i}.rs."
                ),
                node_type: "decision".to_string(),
                tags: vec![
                    "active-v2".to_string(),
                    format!("slot:legacy:pool:{i}"),
                    format!("supersedes:{}", v1.id),
                ],
                ..Default::default()
            },
            "user",
        )?;
        count += 1;
    }

    // 3. 150 cross-repo same-filename distractors anchored to repo-beta/src/storage/wal_pool.rs.
    for i in 0..CROSS_REPO_DISTRACTORS {
        storage.ingest_in_scope(
            IngestInput {
                content: format!(
                    "Repo {repo_beta_name} src/storage/wal_pool.rs routine note #{i}: benchmarked WAL page cache size {i} KiB on isolated analytics shard."
                ),
                node_type: "fact".to_string(),
                tags: vec![
                    format!("repo:{repo_beta_name}"),
                    "file:src/storage/wal_pool.rs".to_string(),
                    "benchmark".to_string(),
                ],
                ..Default::default()
            },
            "user",
        )?;
        count += 1;
    }

    // 4. 600 coherent routine CI/PR engineering logs.
    for i in 0..ROUTINE_LOG_DISTRACTORS {
        storage.ingest_in_scope(
            IngestInput {
                content: format!(
                    "CI build #{i}: cargo test workspace green in 18s; dependabot bumped tracing-subscriber; zero lint regressions in shard {}.",
                    i % 20
                ),
                node_type: "fact".to_string(),
                tags: vec!["ci-log".to_string(), format!("pr-{}", 2000 + i)],
                ..Default::default()
            },
            "user",
        )?;
        count += 1;
    }

    let total = storage.count().await?;
    assert!(
        total >= 1_100,
        "expected >= 1100 seeded Strata nodes, got {total}"
    );
    Ok((count, anchor_v1_id))
}
