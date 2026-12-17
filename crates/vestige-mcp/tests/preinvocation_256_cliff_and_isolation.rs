//! End-to-end regression coverage for Issue #950 against default 3-tool `vestige-mcp`:
//! 1) Morphological stemming above `FULL_ENGINE_NODE_CAP = 256` (`distributing` <-> `distribution`, etc.)
//! 2) Priority-ordered standing directives past the old 24-node oldest-first cap
//! 3) Hard cross-repo isolation (`codebase:*`, `project:*`, `git-root:*`) while preserving unscoped global owner directives
//! 4) Confidence abstention floor eliminating 4-byte prefix collisions (`FALSE POSITIVES` vs `position`) and unrelated noise
//! 5) Active workspace resolution for `"vestige"` and git worktree parent repos.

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
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use vestige_core::IngestInput;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct StoreFixture {
    storage: std::sync::Arc<vestige_core::Storage>,
}

impl StoreFixture {
    fn open(path: &Path) -> TestResult<Self> {
        let storage = vestige_mcp::strata_memory::open(path)?;
        Ok(Self { storage })
    }

    fn ingest_one(&self, item: &Value) -> TestResult<String> {
        let content = item
            .get("content")
            .and_then(Value::as_str)
            .ok_or("missing content")?
            .to_string();
        let node_type = item
            .get("node_type")
            .and_then(Value::as_str)
            .unwrap_or("fact")
            .to_string();
        let tags: Vec<String> = item
            .get("tags")
            .and_then(Value::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            });
        let node = self.storage.ingest(IngestInput {
            content,
            node_type,
            tags,
            ..Default::default()
        })?;
        Ok(node.id)
    }

    fn ingest_batch(&self, items: &[Value]) -> TestResult {
        for item in items {
            let _ = self.ingest_one(item)?;
        }
        Ok(())
    }
}

struct Server {
    data_dir: PathBuf,
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    seq: u64,
}

impl Server {
    fn open(path: &Path) -> TestResult<Self> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"))
            .args(["--no-http", "--data-dir"])
            .arg(path)
            .env("VESTIGE_BACKFILL_AUTOFIRE", "off")
            .env("OPERATOR_HOME", path.join("operator"))
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("VESTIGE_TRACE_ENABLED", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let input = child.stdin.take().ok_or("missing child stdin")?;
        let output = BufReader::new(child.stdout.take().ok_or("missing child stdout")?);
        let mut server = Self {
            data_dir: path.to_path_buf(),
            child,
            input,
            output,
            seq: 0,
        };
        server.rpc(
            "initialize",
            &json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "preinvocation-950", "version": "1" }
            }),
        )?;
        let listed = server.rpc("tools/list", &json!({}))?;
        let mut names: Vec<&str> = listed["tools"]
            .as_array()
            .ok_or("missing tools array")?
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        names.sort_unstable();
        assert_eq!(names, vec!["causal_walk", "recall", "remember"]);
        Ok(server)
    }

    fn rpc(&mut self, method: &str, params: &Value) -> TestResult<Value> {
        self.seq += 1;
        writeln!(
            self.input,
            "{}",
            json!({"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params})
        )?;
        self.input.flush()?;
        loop {
            let mut line = String::new();
            let n = self.output.read_line(&mut line)?;
            assert!(n > 0, "server closed unexpectedly");
            let response: Value = serde_json::from_str(&line)?;
            if response.get("id").and_then(Value::as_u64) == Some(self.seq) {
                assert!(response.get("error").is_none(), "rpc error: {response}");
                return Ok(response.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }

    fn recall_handle(&mut self, id: &str) -> TestResult<Value> {
        let result = self.rpc(
            "tools/call",
            &json!({"name": "recall", "arguments": {"handle": id}}),
        )?;
        assert_ne!(
            result.get("isError").and_then(Value::as_bool),
            Some(true),
            "recall error: {result}"
        );
        Ok(result.get("structuredContent").cloned().unwrap_or(result))
    }

    fn memory_hook(&mut self, prompt: &str, cwd: Option<&str>, limit: u64) -> TestResult<Value> {
        let mut hook = json!({
            "prompt": prompt,
            "limit": limit,
            "session": "preinv-950",
            "host": "antigravity",
            "event": "prompt"
        });
        if let Some(c) = cwd
            && let Some(obj) = hook.as_object_mut()
        {
            obj.insert("cwd".to_string(), json!(c));
        }
        let pkt = vestige_mcp::attach::call_tool_blocking(
            &self.data_dir,
            "session",
            json!({"action": "start", "memory_hook": hook}),
        )?;
        Ok(pkt)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn seed_distractors(seeder: &StoreFixture, count: usize, prefix: &str) -> TestResult {
    let items: Vec<Value> = (0..count)
        .map(|i| {
            json!({
                "content": format!(
                    "{prefix} telemetry snapshot #{i}: quarterly latency histogram bucket {i} recorded 14ms median."
                ),
                "node_type": "fact",
                "tags": ["telemetry", format!("bucket-{i}")]
            })
        })
        .collect();
    seeder.ingest_batch(&items)
}

fn memory_ids(packet: &Value) -> TestResult<Vec<String>> {
    let arr = packet
        .get("memories")
        .and_then(Value::as_array)
        .ok_or("missing memories array")?;
    Ok(arr
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
        .collect())
}

#[test]
fn preinvocation_recalls_morphological_variants_above_256_node_cliff() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (dist, mig, auth, retry) = {
        let seeder = StoreFixture::open(dir.path())?;
        seed_distractors(&seeder, 270, "ordinary")?;

        let dist = seeder.ingest_one(&json!({
            "content": "Owner distribution directive: keep launch prose natural without choppy fragments.",
            "node_type": "decision",
            "tags": ["pinned", "owner-directive", "distribution"]
        }))?;
        let mig = seeder.ingest_one(&json!({
            "content": "Schema migration rule: keep dual-write backfill active before dropping columns.",
            "node_type": "decision",
            "tags": ["migration"]
        }))?;
        let auth = seeder.ingest_one(&json!({
            "content": "Partner webhook authentication rule: accept both current and previous signing keys inside 300s.",
            "node_type": "decision",
            "tags": ["authentication"]
        }))?;
        let retry = seeder.ingest_one(&json!({
            "content": "Settlement retries rule: route exhausted FX callbacks into settlement_dlq.",
            "node_type": "decision",
            "tags": ["retries"]
        }))?;
        (dist, mig, auth, retry)
    };

    let mut s = Server::open(dir.path())?;
    let p_dist = s.memory_hook("how do we start distributing right now?", None, 8)?;
    assert!(
        p_dist
            .get("memory_count")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            >= 274,
        "must cross FULL_ENGINE_NODE_CAP=256: {p_dist}"
    );
    assert!(
        memory_ids(&p_dist)?.contains(&dist),
        "distributing must recall distribution above 256 nodes: {p_dist}"
    );
    let recalled = s.recall_handle(&dist)?;
    assert!(
        recalled["nodes"]
            .as_array()
            .is_some_and(|n| n.iter().any(|item| item["id"] == dist))
    );

    let p_mig = s.memory_hook("help with migrating the database schema", None, 8)?;
    assert!(
        memory_ids(&p_mig)?.contains(&mig),
        "migrating must recall migration above 256 nodes: {p_mig}"
    );

    let p_auth = s.memory_hook("why is authenticating partner webhooks failing?", None, 8)?;
    assert!(
        memory_ids(&p_auth)?.contains(&auth),
        "authenticating must recall authentication above 256 nodes: {p_auth}"
    );

    let p_retry = s.memory_hook("retrying exhausted settlement callbacks", None, 8)?;
    assert!(
        memory_ids(&p_retry)?.contains(&retry),
        "retrying must recall retries above 256 nodes: {p_retry}"
    );
    Ok(())
}

#[test]
fn preinvocation_prioritizes_active_standing_directives_past_24_older_decisions() -> TestResult {
    let dir = tempfile::tempdir()?;
    let active_pin = {
        let seeder = StoreFixture::open(dir.path())?;
        let old_decisions: Vec<Value> = (0..35)
            .map(|i| {
                json!({
                    "content": format!("Legacy archive decision #{i}: historical build note {i}."),
                    "node_type": "decision",
                    "tags": ["legacy-archive", format!("old-{i}")]
                })
            })
            .collect();
        seeder.ingest_batch(&old_decisions)?;
        seed_distractors(&seeder, 240, "midstore")?;

        seeder.ingest_one(&json!({
            "content": "Vestige release freeze: run key-pinned strata-verify before tagging.",
            "node_type": "decision",
            "tags": ["codebase:vestige", "pinned", "owner-directive"]
        }))?
    };

    let mut s = Server::open(dir.path())?;
    let pkt = s.memory_hook(
        "verify release freeze before tagging",
        Some("/work/vestige"),
        8,
    )?;
    let ids = memory_ids(&pkt)?;
    assert_eq!(
        ids.first().map(String::as_str),
        Some(active_pin.as_str()),
        "active repo pinned directive must rank first past 256 nodes and 35 older decisions: {pkt}"
    );
    Ok(())
}

#[test]
fn preinvocation_hard_isolates_foreign_repo_while_keeping_global_directives() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (foreign_stara, foreign_alchemix, vestige_node, global_directive) = {
        let seeder = StoreFixture::open(dir.path())?;
        seed_distractors(&seeder, 265, "baseline")?;

        let foreign_stara = seeder.ingest_one(&json!({
            "content": "Stara distribution and PreInvocation shader rendering note for cosmic heart.",
            "node_type": "decision",
            "tags": ["codebase:stara", "pinned", "distribution"]
        }))?;
        let foreign_alchemix = seeder.ingest_one(&json!({
            "content": "Alchemix distribution liquidity hook packet review.",
            "node_type": "decision",
            "tags": ["project:alchemix", "git-root:/work/alchemix"]
        }))?;
        let vestige_node = seeder.ingest_one(&json!({
            "content": "Vestige PreInvocation hook packet enforces cross-repo isolation.",
            "node_type": "decision",
            "tags": ["codebase:vestige"]
        }))?;
        let global_directive = seeder.ingest_one(&json!({
            "content": "Global owner distribution directive applies to every repository.",
            "node_type": "decision",
            "tags": ["pinned", "owner-directive", "distribution"]
        }))?;
        (
            foreign_stara,
            foreign_alchemix,
            vestige_node,
            global_directive,
        )
    };

    let mut s = Server::open(dir.path())?;
    let pkt = s.memory_hook(
        "check distribution and PreInvocation hook packet",
        Some("/work/vestige"),
        8,
    )?;
    let ids = memory_ids(&pkt)?;
    assert!(
        !ids.contains(&foreign_stara),
        "codebase:stara must never leak into /work/vestige: {pkt}"
    );
    assert!(
        !ids.contains(&foreign_alchemix),
        "project:alchemix must never leak into /work/vestige: {pkt}"
    );
    assert!(
        ids.contains(&vestige_node),
        "codebase:vestige memory must be retrieved: {pkt}"
    );
    assert!(
        ids.contains(&global_directive),
        "unscoped global owner-directive must remain eligible: {pkt}"
    );

    let explicit = s.memory_hook(
        "compare stara cosmic heart shader rendering",
        Some("/work/vestige"),
        8,
    )?;
    assert!(
        memory_ids(&explicit)?.contains(&foreign_stara),
        "explicitly naming stara in the prompt should allow recalling codebase:stara: {explicit}"
    );
    Ok(())
}

#[test]
fn preinvocation_abstains_silently_on_noise_and_four_char_prefix_collisions() -> TestResult {
    let dir = tempfile::tempdir()?;
    {
        let seeder = StoreFixture::open(dir.path())?;
        seed_distractors(&seeder, 265, "corpus")?;
        seeder.ingest_one(&json!({
            "content": "Alchemix CDP position vault liquidity audit findings for collateral ratios.",
            "node_type": "fact",
            "tags": ["solidity", "collateral"]
        }))?;
    }

    let mut s = Server::open(dir.path())?;
    let p_prefix = s.memory_hook("FALSE POSITIVES", Some("/work/vestige"), 8)?;
    assert!(
        memory_ids(&p_prefix)?.is_empty(),
        "4-char prefix collision must abstain silently: {p_prefix}"
    );
    assert_eq!(
        p_prefix.get("selection").and_then(Value::as_str),
        Some("abstained_below_floor")
    );

    let p_noise = s.memory_hook(
        "totally unrelated zyzzyva quokka xylophone",
        Some("/work/vestige"),
        8,
    )?;
    assert!(
        memory_ids(&p_noise)?.is_empty(),
        "zero-match noise prompt must abstain silently: {p_noise}"
    );
    Ok(())
}

#[test]
fn preinvocation_resolves_git_worktree_parent_repo_for_vestige() -> TestResult {
    let dir = tempfile::tempdir()?;
    let wt = dir.path().join("vestige-ci-fix");
    std::fs::create_dir_all(&wt)?;
    std::fs::write(
        wt.join(".git"),
        "gitdir: /work/vestige/.git/worktrees/vestige-ci-fix\n",
    )?;

    let (vestige_rule, foreign_rule) = {
        let seeder = StoreFixture::open(dir.path())?;
        let vestige_rule = seeder.ingest_one(&json!({
            "content": "Vestige hook invariant: fail closed when native gate binary is missing.",
            "node_type": "decision",
            "tags": ["codebase:vestige", "pinned"]
        }))?;
        let foreign_rule = seeder.ingest_one(&json!({
            "content": "Foreign app hook invariant: fail closed when native gate binary is missing.",
            "node_type": "decision",
            "tags": ["codebase:other-app", "pinned"]
        }))?;
        (vestige_rule, foreign_rule)
    };

    let mut s = Server::open(dir.path())?;
    let cwd = wt.to_string_lossy().to_string();
    let pkt = s.memory_hook(
        "hook invariant fail closed native gate binary",
        Some(&cwd),
        8,
    )?;
    let ids = memory_ids(&pkt)?;
    assert!(
        ids.contains(&vestige_rule),
        "git worktree must resolve parent repo vestige without blacklisting it: {pkt}"
    );
    assert!(
        !ids.contains(&foreign_rule),
        "foreign repo must be excluded inside vestige worktree: {pkt}"
    );
    Ok(())
}
