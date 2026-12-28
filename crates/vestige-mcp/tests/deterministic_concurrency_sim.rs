//! Gate #6: Deterministic Async Concurrency Simulation (`SHUTTLE_SEED`).
//!
//! Zero external concurrency-testing dependencies: uses a seeded `SplitMix64`
//! PRNG (`SHUTTLE_SEED`, default `0x2026_1209`; `SHUTTLE_ITERATIONS`, default `8`)
//! to drive a token-gated `tokio::task::yield_now()` schedule interleaver across
//! four critical concurrency invariants:
//!
//! 1. Parallel subagent Strata writes (`remember_unified` + `recall` + `verify_log`)
//! 2. `Arc<tokio::sync::Mutex<CognitiveEngine>>` & `SubagentPassport` quarantine/fold
//!    + cross-session isolation + `kernel_telemetry` invariants
//! 3. Concurrent native gate evaluation + O(1) SHA-256 receipt chain locking
//! 4. Deterministic replay proof: identical `SHUTTLE_SEED` yields identical task
//!    interleaving schedules and observed execution traces.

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
    reason = "integration test helpers panic on fixture setup failure"
)]

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::sync::{Barrier, Mutex};
use vestige_core::{GuardAuthority, GuardDecision, GuardEvalRequest, LinkType, OutputConfig};
use vestige_mcp::cognitive::CognitiveEngine;
use vestige_mcp::cognitive_kernel::{
    fold_subagent_stop, issue_subagent_passport, kernel_telemetry, stage_subagent_write,
    verify_subagent_tool,
};
use vestige_mcp::native_gate::{
    GENESIS_PREV, append_receipt_o1, evaluate_gate_request, read_last_receipt_digest,
    today_receipts_path, verify_receipts_chain,
};
use vestige_mcp::tools::{recall, remember_unified};

#[path = "deterministic_concurrency_sim/gate_replay_lease.rs"]
mod gate_replay_lease;
#[path = "deterministic_concurrency_sim/subagent_quarantine.rs"]
mod subagent_quarantine;

const DEFAULT_SHUTTLE_SEED: u64 = 0x2026_1209_u64;
const DEFAULT_SHUTTLE_ITERATIONS: usize = 8;

/// Deterministic SplitMix64 PRNG for zero-dependency schedule permutation.
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15_u64);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9_u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB_u64);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        let bound = u64::try_from(upper_exclusive).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % bound).unwrap_or(0)
    }
}

fn parse_seed_str(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

fn configured_seed() -> u64 {
    std::env::var("SHUTTLE_SEED")
        .ok()
        .and_then(|raw| parse_seed_str(&raw))
        .unwrap_or(DEFAULT_SHUTTLE_SEED)
}

fn configured_iterations() -> usize {
    std::env::var("SHUTTLE_ITERATIONS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .map_or(DEFAULT_SHUTTLE_ITERATIONS, |n| n.max(1))
}

fn derive_iteration_seed(base_seed: u64, domain: u64, iteration: usize) -> u64 {
    let iter_u64 = u64::try_from(iteration).unwrap_or(u64::MAX);
    let mut rng = SplitMix64::new(
        base_seed
            ^ domain.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64)
            ^ iter_u64.wrapping_mul(0xBF58_476D_1CE4_E5B9_u64),
    );
    rng.next_u64()
}

/// Build a deterministic valid interleaving schedule where each of `task_count`
/// tasks executes exactly `steps_per_task` checkpoints.
fn build_interleaving_schedule(seed: u64, task_count: usize, steps_per_task: usize) -> Vec<usize> {
    let mut schedule = Vec::with_capacity(task_count.saturating_mul(steps_per_task));
    for task_id in 0..task_count {
        for _ in 0..steps_per_task {
            schedule.push(task_id);
        }
    }
    let mut rng = SplitMix64::new(seed);
    for idx in (1..schedule.len()).rev() {
        let swap_idx = rng.next_usize(idx + 1);
        schedule.swap(idx, swap_idx);
    }
    schedule
}

/// Token-gated deterministic async scheduler that forces tasks through exact
/// PRNG-permuted `tokio::task::yield_now()` turn orders.
struct DeterministicScheduler {
    schedule: Vec<usize>,
    cursor: AtomicUsize,
    aborted: AtomicBool,
    trace: std::sync::Mutex<Vec<usize>>,
}

struct TurnGuard {
    scheduler: Arc<DeterministicScheduler>,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.scheduler.aborted.store(true, Ordering::Release);
        }
        self.scheduler.cursor.fetch_add(1, Ordering::AcqRel);
    }
}

impl DeterministicScheduler {
    fn new(seed: u64, task_count: usize, steps_per_task: usize) -> Arc<Self> {
        let schedule = build_interleaving_schedule(seed, task_count, steps_per_task);
        let cap = schedule.len();
        Arc::new(Self {
            schedule,
            cursor: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            trace: std::sync::Mutex::new(Vec::with_capacity(cap)),
        })
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    async fn wait_turn(self: &Arc<Self>, task_id: usize) -> Result<TurnGuard, String> {
        loop {
            if self.aborted.load(Ordering::Acquire) {
                return Err(format!("scheduler aborted while task {task_id} waited"));
            }
            let cur = self.cursor.load(Ordering::Acquire);
            match self.schedule.get(cur) {
                Some(&expected) if expected == task_id => {
                    if let Ok(mut log) = self.trace.lock() {
                        log.push(task_id);
                    }
                    return Ok(TurnGuard {
                        scheduler: Arc::clone(self),
                    });
                }
                Some(_) => {
                    tokio::task::yield_now().await;
                }
                None => {
                    return Err(format!(
                        "scheduler exhausted at cursor {cur} while task {task_id} waited"
                    ));
                }
            }
        }
    }

    fn expected_schedule(&self) -> &[usize] {
        &self.schedule
    }

    fn observed_trace(&self) -> Vec<usize> {
        let guard = self
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clone()
    }
}

fn create_anchor_workspace(root: &Path) -> Result<String, String> {
    let src_dir = root.join("src");
    std::fs::create_dir_all(&src_dir).map_err(|e| format!("create src dir: {e}"))?;
    let anchor_file = src_dir.join("worker_anchor.rs");
    let body = "\
// Synthetic anchored file for deterministic concurrency simulation.\n\
pub fn commit_worker_step(worker: usize, step: usize) -> usize {\n\
    worker.saturating_mul(100).saturating_add(step)\n\
}\n\
";
    std::fs::write(&anchor_file, body).map_err(|e| format!("write anchor file: {e}"))?;
    let git_init = std::process::Command::new("git")
        .current_dir(root)
        .args(["init", "--quiet"])
        .status()
        .map_err(|e| format!("git init: {e}"))?;
    if !git_init.success() {
        return Err("git init failed".to_string());
    }
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["config", "user.name", "Sim"])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["config", "user.email", "sim@example.invalid"])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["add", "src/worker_anchor.rs"])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["commit", "--quiet", "-m", "init"])
        .status();
    Ok(root.to_string_lossy().into_owned())
}

fn extract_node_id(payload: &Value) -> Result<String, String> {
    payload
        .get("nodeId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing nodeId in remember payload: {payload}"))
}

fn self_test_shell_request(cmd: &str, session_id: &str) -> GuardEvalRequest {
    GuardEvalRequest {
        event: "PreToolUse".to_string(),
        runtime: "self-test".to_string(),
        tool_name: "run_command".to_string(),
        command: Some(cmd.to_string()),
        cwd: Some("/workspace".to_string()),
        authority: GuardAuthority::Agent,
        session_id: session_id.to_string(),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_subagent_strata_writes_preserve_unique_ids_and_zero_loss() {
    const WORKER_COUNT: usize = 4;
    const STEPS_PER_WORKER: usize = 2;
    const DOMAIN: u64 = 0x51A7_A001_u64;

    let base_seed = configured_seed();
    let iterations = configured_iterations();

    for iter in 0..iterations {
        let iter_seed = derive_iteration_seed(base_seed, DOMAIN, iter);
        let store_dir = tempdir().expect("create Strata tempdir");
        let repo_dir = tempdir().expect("create anchor repo tempdir");
        let repo_path = create_anchor_workspace(repo_dir.path()).expect("init anchor workspace");
        let storage = vestige_mcp::strata_memory::open(store_dir.path()).expect("open Strata");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
        let output_config = OutputConfig::default();

        // Seed parent lineage node so all anchored worker writes satisfy causal completeness.
        let seed_resp = remember_unified::execute(
            &storage,
            &cognitive,
            Some(json!({
                "content": format!("Simulation lineage seed for iter {iter} seed {iter_seed}"),
                "node_type": "fact",
                "tags": [format!("sim:seed:{iter}")],
                "source": "sim:seed",
                "evidence": format!("Deterministic simulation seed initialized for iter {iter}."),
                "implication": "Provides a parent lineage anchor for parallel worker writes.",
                "scope": "user"
            })),
        )
        .await
        .expect("seed write must succeed");
        let seed_id = extract_node_id(&seed_resp).expect("seed nodeId");

        let scheduler = DeterministicScheduler::new(iter_seed, WORKER_COUNT, STEPS_PER_WORKER);
        let mut handles = Vec::with_capacity(WORKER_COUNT);

        for worker_id in 0..WORKER_COUNT {
            let sto = Arc::clone(&storage);
            let cog = Arc::clone(&cognitive);
            let sched = Arc::clone(&scheduler);
            let repo = repo_path.clone();
            let parent_id = seed_id.clone();

            handles.push(tokio::spawn(async move {
                let mut produced = Vec::with_capacity(STEPS_PER_WORKER);
                for step in 0..STEPS_PER_WORKER {
                    let turn = match sched.wait_turn(worker_id).await {
                        Ok(guard) => guard,
                        Err(err) => {
                            sched.abort();
                            return Err(err);
                        }
                    };
                    let tag = format!("sim:w{worker_id}:s{step}:i{iter}");
                    let content = format!(
                        "Parallel worker {worker_id} step {step} anchored at `src/worker_anchor.rs:2` for seed {iter_seed} iter {iter}."
                    );
                    let res = remember_unified::execute(
                        &sto,
                        &cog,
                        Some(json!({
                            "content": content,
                            "node_type": "fact",
                            "repo_path": repo,
                            "files": ["src/worker_anchor.rs"],
                            "tags": [tag, "sim:parallel-write"],
                            "links": [{ "kind": "derived_from", "to": parent_id }],
                            "decision_why": {
                                "root_cause": format!("Parallel worker {worker_id} step {step} observed contention on src/worker_anchor.rs."),
                                "invariant": "Preserve unique node IDs across concurrent Strata writes.",
                                "rejected_alternatives": [{ "alternative": "`unsynchronized_append`", "why_rejected": "Drops concurrent frames under interleaved scheduling." }],
                                "verification": format!("deterministic_concurrency_sim iter {iter} worker {worker_id} step {step}")
                            },
                            "scope": "user"
                        })),
                    )
                    .await;
                    drop(turn);
                    tokio::task::yield_now().await;

                    let payload = match res {
                        Ok(val) => val,
                        Err(err) => {
                            sched.abort();
                            return Err(format!("worker {worker_id} step {step} failed: {err}"));
                        }
                    };
                    let node_id = extract_node_id(&payload)?;
                    produced.push((node_id, tag, content));
                }
                Ok(produced)
            }));
        }

        let mut all_written = Vec::with_capacity(WORKER_COUNT * STEPS_PER_WORKER);
        for handle in handles {
            let worker_records = handle
                .await
                .expect("worker task must not panic")
                .expect("worker anchored write must succeed");
            all_written.extend(worker_records);
        }

        assert_eq!(
            scheduler.observed_trace(),
            scheduler.expected_schedule(),
            "task interleaving diverged on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
        );
        assert_eq!(
            all_written.len(),
            WORKER_COUNT * STEPS_PER_WORKER,
            "lost parallel writes on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
        );

        let mut unique_ids = BTreeSet::new();
        for (node_id, exact_tag, expected_content) in &all_written {
            assert_ne!(
                node_id, &seed_id,
                "worker write collided with seed id; replay with SHUTTLE_SEED={base_seed}"
            );
            assert!(
                unique_ids.insert(node_id.clone()),
                "duplicate nodeId {node_id} across concurrent writes on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
            );

            let by_id = recall::execute(
                &storage,
                &cognitive,
                &output_config,
                Some(json!({ "handle": node_id, "detail_level": "full" })),
            )
            .await
            .expect("recall by exact nodeId");
            let id_nodes = by_id
                .get("nodes")
                .and_then(Value::as_array)
                .expect("nodes array for exact id");
            assert_eq!(
                id_nodes.len(),
                1,
                "expected 1 node for {node_id}; replay with SHUTTLE_SEED={base_seed}"
            );
            let recalled_content = id_nodes
                .first()
                .and_then(|n| n.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            assert!(
                recalled_content.starts_with(expected_content.as_str())
                    && recalled_content.contains("[DECISION-WHY]"),
                "content mismatch on {node_id}: {recalled_content}; replay with SHUTTLE_SEED={base_seed}"
            );

            let by_tag = recall::execute(
                &storage,
                &cognitive,
                &output_config,
                Some(json!({ "handle": exact_tag, "detail_level": "full" })),
            )
            .await
            .expect("recall by exact worker tag");
            let tag_nodes = by_tag
                .get("nodes")
                .and_then(Value::as_array)
                .expect("nodes array for exact tag");
            assert_eq!(
                tag_nodes.len(),
                1,
                "expected 1 node for tag {exact_tag}; replay with SHUTTLE_SEED={base_seed}"
            );
            assert_eq!(
                tag_nodes
                    .first()
                    .and_then(|n| n.get("id"))
                    .and_then(Value::as_str),
                Some(node_id.as_str()),
                "tag {exact_tag} resolved wrong node; replay with SHUTTLE_SEED={base_seed}"
            );
        }

        let log_check = vestige_mcp::strata_memory::verify_log(storage.as_ref())
            .expect("Strata log hash chain must remain valid after concurrent writes");
        assert!(
            log_check.frames > 0,
            "expected admitted frames after parallel writes; replay with SHUTTLE_SEED={base_seed}"
        );
    }
}
