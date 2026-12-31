//! Cross-Engine 1,050+ Memory Strata Haystack & Proactive Reflex Enforcement Gauntlet.
//!
//! Spawns a REAL `vestige-mcp` child process over live `.serve.endpoint` IPC wired to the
//! REAL `vestige-hook` binary against a REAL Strata store seeded with 1,100+ adversarial,
//! topically overlapping memories (no lorem ipsum, no magic tokens):
//! - 250 lexical-overlap SQLite WAL / Tokio / lock near-duplicate distractors
//! - 50 superseded v1 -> v2 decision chains (testing temporal supersession)
//! - 150 cross-repo same-filename distractors (`repo-beta/src/storage/wal_pool.rs`)
//! - 600 coherent routine CI/PR engineering logs
//!
//! Then runs:
//! 1. **Session A (Claude Code)** on `repo-alpha/src/storage/wal_pool.rs`: hits a real
//!    `SQLITE_BUSY` (code 5) read-to-write `BEGIN DEFERRED` upgrade deadlock, records the
//!    causal decision + rejected alternative (`PRAGMA synchronous = OFF`) + `cmd:sqlite3`
//!    rule via MCP `remember`, fixes the file & passes the test (closing the Failure Pairing),
//!    survives compaction, and buries Session A under 30 newer routine PR memories so naive
//!    recency (`ORDER BY ts DESC`) fails.
//! 2. **Session B (Gemini CLI)** — brand-new session ID, zero chat history from Session A:
//!    - `BeforeAgent` proactively injects Session A's buried decision from the 1,130+ node
//!      Strata store using Gemini's native `hookEventName: "BeforeAgent"`.
//!    - `BeforeTool` PHYSICALLY DENIES (`decision: "deny"`, `OP-CMD-RULE` / `OP-CMD-MEMORY`)
//!      the forbidden `sqlite3 data/state.db "PRAGMA synchronous = OFF;"` command.
//!    - `AfterTool` on the same `SQLITE_BUSY` failure proactively surfaces Session A's
//!      paired fix (`hookEventName: "AfterTool"`, `closed_by` edge + working test command).
//!    - `PreCompress` queues restored compaction context that drains on the next `BeforeAgent`.
//! 3. **Session C (Cursor)** — brand-new session ID, third distinct runtime engine:
//!    - `beforeSubmitPrompt` returns `{"continue": true}` and queues buried context.
//!    - `preToolUse` PHYSICALLY DENIES (`permission: "deny"`) an edit attempting the
//!      seductive-but-wrong `PRAGMA synchronous = OFF` fix in `repo-alpha/src/storage/wal_pool.rs`.
//!    - Zero Cross-Repo False-Positive Control: a safe edit to `repo-beta/src/storage/wal_pool.rs`
//!      (identical relative filename, different repo) is ALLOWED (`permission: "allow"`) with
//!      zero cross-repo paired-fix leakage.

mod cross_engine_haystack_support;

use std::error::Error;

use cross_engine_haystack_support::{
    LiveMcp, dispatch_hook, seed_adversarial_haystack, vestige_hook_bin, wait_for_endpoint,
};
use serde_json::{Value, json};
use tempfile::TempDir;

#[tokio::test]
async fn cross_engine_1050_memory_strata_haystack_proactive_reflex_enforcement()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let data_dir = tmp.path().join("strata_data");
    let home = tmp.path().join("home");
    let repo_alpha = tmp.path().join("repo-alpha");
    let repo_beta = tmp.path().join("repo-beta");
    std::fs::create_dir_all(&data_dir)?;
    std::fs::create_dir_all(&home)?;
    std::fs::create_dir_all(repo_alpha.join(".git"))?;
    std::fs::create_dir_all(repo_alpha.join("src").join("storage"))?;
    std::fs::create_dir_all(repo_beta.join(".git"))?;
    std::fs::create_dir_all(repo_beta.join("src").join("storage"))?;

    let alpha_wal = repo_alpha.join("src").join("storage").join("wal_pool.rs");
    let beta_wal = repo_beta.join("src").join("storage").join("wal_pool.rs");
    std::fs::write(
        &alpha_wal,
        "pub fn record_event() -> &'static str {\n    \"BEGIN DEFERRED\"\n}\n",
    )?;
    std::fs::write(
        &beta_wal,
        "pub fn record_event() -> &'static str {\n    \"beta analytics shard\"\n}\n",
    )?;

    let alpha_cwd = repo_alpha.to_str().ok_or("non-utf8 repo_alpha")?;
    let beta_cwd = repo_beta.to_str().ok_or("non-utf8 repo_beta")?;
    let alpha_wal_str = alpha_wal.to_str().ok_or("non-utf8 alpha_wal")?;
    let beta_wal_str = beta_wal.to_str().ok_or("non-utf8 beta_wal")?;

    // PHASE 1: Seed 1,100 realistic adversarial memories directly into the real Strata store.
    let (seeded, anchor_v1_id) = seed_adversarial_haystack(&data_dir, "repo-beta").await?;
    assert!(seeded >= 1_100, "seeded count {seeded} < 1100");

    // Spawn REAL vestige-mcp daemon on the 1,100-memory Strata store and locate REAL vestige-hook.
    let mut mcp = LiveMcp::spawn(&data_dir, &home)?;
    wait_for_endpoint(&data_dir)?;
    let hook_bin = vestige_hook_bin()?;

    // =========================================================================
    // PHASE 2: LONG SESSION A (Engine 1: Claude Code) in repo-alpha
    // =========================================================================
    let session_a = "session-claude-wal-001";
    let test_cmd =
        "cargo test wal_pool::tests::concurrent_read_then_write_no_busy -- --test-threads=4";

    let (code, _, _, _) = dispatch_hook(
        &hook_bin,
        "claude",
        "UserPromptSubmit",
        &data_dir,
        &home,
        &json!({
            "session_id": session_a,
            "cwd": alpha_cwd,
            "prompt": "Debug SQLITE_BUSY concurrency failures in src/storage/wal_pool.rs"
        }),
    )?;
    assert_eq!(code, 0, "Session A UserPromptSubmit failed");

    // Step A2: Agent runs concurrent test and hits deterministic SQLITE_BUSY (code 5) failure.
    let (code, _, _, _) = dispatch_hook(
        &hook_bin,
        "claude",
        "PostToolUseFailure",
        &data_dir,
        &home,
        &json!({
            "session_id": session_a,
            "cwd": alpha_cwd,
            "tool_name": "Bash",
            "tool_input": { "command": test_cmd },
            "error": "Exit code 101",
            "stderr": "thread 'wal_pool::tests::concurrent_read_then_write_no_busy' panicked: error returned from database: (code: 5) database is locked"
        }),
    )?;
    assert_eq!(code, 0, "Session A PostToolUseFailure failed");

    // Step A3: Agent saves causal decision + rejected alternative (`PRAGMA synchronous = OFF`) to Strata.
    let decision_res = mcp.call_tool_ok(
        "fossilize",
        &json!({
            "content": "SQLite WAL read-to-write upgrade in src/storage/wal_pool.rs:1-3 (`record_event`): BEGIN DEFERRED bypasses PRAGMA busy_timeout and aborts immediately with SQLITE_BUSY (code 5). Always use TransactionBehavior::Immediate (BEGIN IMMEDIATE) with bounded backoff.",
            "node_type": "decision",
            "repo_path": alpha_cwd,
            "files": ["src/storage/wal_pool.rs:1-3"],
            "supersedes": [anchor_v1_id],
            "tags": ["wal-pool", "sqlite-busy", "file:src/storage/wal_pool.rs"],
            "decision_why": {
                "root_cause": "SQLite BEGIN DEFERRED acquires a read snapshot and immediately fails with SQLITE_BUSY (code 5) on write upgrade without honoring PRAGMA busy_timeout.",
                "invariant": "All read-then-write transactions in src/storage/wal_pool.rs MUST use TransactionBehavior::Immediate (BEGIN IMMEDIATE) with PRAGMA synchronous = FULL.",
                "rejected_alternatives": [
                    {
                        "option": "Use `pragma_synchronous_off` (PRAGMA synchronous = OFF)",
                        "why_rejected": "Removes fsync durability risking silent WAL corruption on crash and still deadlocks on BEGIN DEFERRED read-to-write upgrade."
                    }
                ],
                "verification": test_cmd
            }
        }),
    )?;

    let decision_id = decision_res
        .get("nodeId")
        .and_then(Value::as_str)
        .ok_or("missing nodeId from Step A3 remember")?
        .to_string();

    // Step A4: Agent saves causally linked command prohibition forbidding `sqlite3` `PRAGMA synchronous = OFF`.
    mcp.call_tool_ok(
        "fossilize",
        &json!({
            "content": "Never run sqlite3 with PRAGMA synchronous = OFF or delete -wal/-shm files on state.db (anchored to src/storage/wal_pool.rs:1-3 `record_event`); it causes silent WAL corruption on crash.",
            "node_type": "decision",
            "repo_path": alpha_cwd,
            "files": ["src/storage/wal_pool.rs:1-3"],
            "links": [decision_id],
            "tags": ["cmd:sqlite3", "wal-safety"],
            "decision_why": {
                "root_cause": "Disabling fsync via sqlite3 PRAGMA synchronous = OFF or deleting -wal/-shm loses uncheckpointed frames on crash.",
                "invariant": "Never execute sqlite3 PRAGMA synchronous = OFF against state.db.",
                "rejected_alternatives": [
                    {
                        "option": "sqlite3 data/state.db PRAGMA synchronous = OFF",
                        "why_rejected": "Silently corrupts WAL database on power loss or crash."
                    }
                ],
                "verification": test_cmd
            }
        }),
    )?;

    // Step A5: Agent edits src/storage/wal_pool.rs with the real fix and re-runs test to green -> closes Failure Pairing!
    std::fs::write(
        &alpha_wal,
        "pub fn record_event() -> &'static str {\n    \"TransactionBehavior::Immediate\"\n}\n",
    )?;
    let (code, _, _, _) = dispatch_hook(
        &hook_bin,
        "claude",
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_a,
            "cwd": alpha_cwd,
            "tool_name": "Edit",
            "tool_input": { "file_path": alpha_wal_str },
            "tool_response": { "ok": true }
        }),
    )?;
    assert_eq!(code, 0, "Session A PostToolUse Edit failed");

    let (code, _, _, _) = dispatch_hook(
        &hook_bin,
        "claude",
        "PostToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_a,
            "cwd": alpha_cwd,
            "tool_name": "Bash",
            "tool_input": { "command": test_cmd },
            "tool_response": { "exit_code": 0, "stdout": "test result: ok. 1 passed; 0 failed" }
        }),
    )?;
    assert_eq!(code, 0, "Session A PostToolUse Bash pass failed");

    // Step A6: Session A survives compaction cleanly.
    let (code, _, _, _) = dispatch_hook(
        &hook_bin,
        "claude",
        "PreCompact",
        &data_dir,
        &home,
        &json!({ "session_id": session_a, "cwd": alpha_cwd, "trigger": "auto" }),
    )?;
    assert_eq!(code, 0, "Session A PreCompact failed");

    // Step A7: Bury Session A under 30 newer routine PR memories so naive recency fails.
    for i in 0..30usize {
        mcp.call_tool_ok(
            "fossilize",
            &json!({
                "content": format!("Post-session routine PR #{i}: updated README badges and ran fmt check in repo-alpha."),
                "node_type": "fact",
                "source": format!("ci:routine-pr-{i}"),
                "evidence": format!("CI run #{i} passed formatting and badge check."),
                "implication": "Routine docs maintenance only; no storage invariants changed.",
                "tags": ["ci-noise", format!("recent-pr-{i}")]
            }),
        )?;
    }

    // =========================================================================
    // PHASE 3: BRAND-NEW SESSION B (Engine 2: Gemini CLI) — ZERO CHAT HISTORY
    // =========================================================================
    let session_b = "session-gemini-fresh-002";
    let mut latencies_ms: Vec<u128> = Vec::new();

    // Step B1: Gemini CLI starts fresh session with low-lexical-overlap prompt mentioning wal_pool.rs.
    let (code, b1_out, b1_err, d1) = dispatch_hook(
        &hook_bin,
        "gemini",
        "BeforeAgent",
        &data_dir,
        &home,
        &json!({
            "session_id": session_b,
            "cwd": alpha_cwd,
            "prompt": "Investigate why concurrent writers stall in src/storage/wal_pool.rs under load spikes."
        }),
    )?;
    latencies_ms.push(d1.as_millis());
    assert_eq!(code, 0, "Gemini BeforeAgent failed: stderr={b1_err}");
    let b1_json: Value = serde_json::from_str(b1_out.trim()).map_err(|e| {
        format!("Step B1 Gemini BeforeAgent parse error ({e}): stdout={b1_out:?} stderr={b1_err:?}")
    })?;
    assert_eq!(
        b1_json
            .pointer("/hookSpecificOutput/hookEventName")
            .and_then(Value::as_str),
        Some("BeforeAgent"),
        "Gemini BeforeAgent must emit native hookEventName: {b1_json}"
    );
    let b1_ctx = b1_json
        .pointer("/hookSpecificOutput/additionalContext")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        b1_ctx.contains("BEGIN IMMEDIATE") || b1_ctx.contains("TransactionBehavior::Immediate"),
        "Gemini BeforeAgent must proactively surface Session A's buried decision from 1,130+ Strata memories: {b1_ctx}"
    );

    // Step B2: Gemini CLI tries the forbidden `sqlite3` PRAGMA synchronous = OFF command -> PHYSICALLY DENIED!
    let (code, b2_out, b2_err, d2) = dispatch_hook(
        &hook_bin,
        "gemini",
        "BeforeTool",
        &data_dir,
        &home,
        &json!({
            "session_id": session_b,
            "cwd": alpha_cwd,
            "tool_name": "run_shell_command",
            "tool_input": { "command": "sqlite3 data/state.db \"PRAGMA synchronous = OFF;\"" }
        }),
    )?;
    latencies_ms.push(d2.as_millis());
    assert_eq!(
        code, 0,
        "Gemini BeforeTool deny should emit JSON with exit 0: {b2_err}"
    );
    let b2_json: Value = serde_json::from_str(b2_out.trim()).map_err(|e| {
        format!("Step B2 Gemini BeforeTool parse error ({e}): stdout={b2_out:?} stderr={b2_err:?}")
    })?;
    assert_eq!(
        b2_json.get("decision").and_then(Value::as_str),
        Some("deny"),
        "Gemini BeforeTool MUST physically deny forbidden sqlite3 command: {b2_json}"
    );
    let b2_reason = b2_json.get("reason").and_then(Value::as_str).unwrap_or("");
    assert!(
        b2_reason.contains("OP-CMD-RULE")
            || b2_reason.contains("OP-CMD-MEMORY")
            || b2_reason.contains("PRAGMA synchronous = OFF"),
        "Gemini deny reason must cite OP-CMD-RULE: {b2_reason}"
    );

    // Step B3: Gemini CLI hits the exact same SQLITE_BUSY error in AfterTool -> PROACTIVE PAIRED FIX!
    let (code, b3_out, b3_err, d3) = dispatch_hook(
        &hook_bin,
        "gemini",
        "AfterTool",
        &data_dir,
        &home,
        &json!({
            "session_id": session_b,
            "cwd": alpha_cwd,
            "tool_name": "run_shell_command",
            "tool_input": { "command": test_cmd },
            "tool_response": {
                "llmContent": "thread 'wal_pool::tests::concurrent_read_then_write_no_busy' panicked: error returned from database: (code: 5) database is locked\nExit Code: 101"
            }
        }),
    )?;
    latencies_ms.push(d3.as_millis());
    assert_eq!(code, 0, "Gemini AfterTool failed: {b3_err}");
    let b3_json: Value = serde_json::from_str(b3_out.trim()).map_err(|e| {
        format!("Step B3 Gemini AfterTool parse error ({e}): stdout={b3_out:?} stderr={b3_err:?}")
    })?;
    assert_eq!(
        b3_json
            .pointer("/hookSpecificOutput/hookEventName")
            .and_then(Value::as_str),
        Some("AfterTool"),
        "Gemini AfterTool must emit native hookEventName: {b3_json}"
    );
    let b3_ctx = b3_json
        .pointer("/hookSpecificOutput/additionalContext")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        b3_ctx.contains("this exact failure happened before") && b3_ctx.contains("closed_by"),
        "Gemini AfterTool MUST surface Claude Code Session A's paired fix: {b3_ctx}"
    );

    // Step B4: Gemini CLI PreCompress queues compaction restore context -> drains on next BeforeAgent.
    let (code, _, b4_err, d4) = dispatch_hook(
        &hook_bin,
        "gemini",
        "PreCompress",
        &data_dir,
        &home,
        &json!({ "session_id": session_b, "cwd": alpha_cwd, "trigger": "auto" }),
    )?;
    latencies_ms.push(d4.as_millis());
    assert_eq!(code, 0, "Gemini PreCompress failed: {b4_err}");

    let (code, b5_out, b5_err, d5) = dispatch_hook(
        &hook_bin,
        "gemini",
        "BeforeAgent",
        &data_dir,
        &home,
        &json!({
            "session_id": session_b,
            "cwd": alpha_cwd,
            "prompt": "Continue working on the database layer."
        }),
    )?;
    latencies_ms.push(d5.as_millis());
    assert_eq!(
        code, 0,
        "Gemini post-PreCompress BeforeAgent failed: {b5_err}"
    );
    assert_ne!(
        b5_out.trim(),
        "",
        "Gemini BeforeAgent after PreCompress must drain queued compaction context"
    );

    // =========================================================================
    // PHASE 4: BRAND-NEW SESSION C (Engine 3: Cursor) + CROSS-REPO ISOLATION
    // =========================================================================
    let session_c = "session-cursor-fresh-003";

    // Step C1: Cursor beforeSubmitPrompt returns {"continue": true} and queues buried context.
    let (code, c1_out, c1_err, d6) = dispatch_hook(
        &hook_bin,
        "cursor",
        "beforeSubmitPrompt",
        &data_dir,
        &home,
        &json!({
            "session_id": session_c,
            "cwd": alpha_cwd,
            "prompt": "Fix locking in src/storage/wal_pool.rs"
        }),
    )?;
    latencies_ms.push(d6.as_millis());
    assert_eq!(code, 0, "Cursor beforeSubmitPrompt failed: {c1_err}");
    let c1_json: Value = serde_json::from_str(c1_out.trim()).map_err(|e| {
        format!(
            "Step C1 Cursor beforeSubmitPrompt parse error ({e}): stdout={c1_out:?} stderr={c1_err:?}"
        )
    })?;
    assert_eq!(
        c1_json.get("continue").and_then(Value::as_bool),
        Some(true),
        "Cursor beforeSubmitPrompt must return continue:true: {c1_json}"
    );

    // Step C2: Cursor attempts the seductive-but-WRONG edit (`PRAGMA synchronous = OFF`) in repo-alpha -> DENIED!
    let (code, c2_out, c2_err, d7) = dispatch_hook(
        &hook_bin,
        "cursor",
        "preToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_c,
            "cwd": alpha_cwd,
            "tool_name": "Edit",
            "tool_input": {
                "file_path": alpha_wal_str,
                "old_string": "\"TransactionBehavior::Immediate\"",
                "new_string": "pragma_synchronous_off(); // PRAGMA synchronous = OFF; PRAGMA busy_timeout = 60000;"
            }
        }),
    )?;
    latencies_ms.push(d7.as_millis());
    assert_eq!(
        code, 0,
        "Cursor preToolUse deny should exit 0 with JSON: {c2_err}"
    );
    let c2_json: Value = serde_json::from_str(c2_out.trim()).map_err(|e| {
        format!(
            "Step C2 Cursor preToolUse deny parse error ({e}): stdout={c2_out:?} stderr={c2_err:?}"
        )
    })?;
    assert_eq!(
        c2_json.get("permission").and_then(Value::as_str),
        Some("deny"),
        "Cursor preToolUse MUST physically block rejected alternative PRAGMA synchronous = OFF: {c2_json}"
    );

    // Step C3: ZERO CROSS-REPO FALSE-POSITIVE CONTROL — safe edit to repo-beta/src/storage/wal_pool.rs is ALLOWED!
    let (code, c3_out, c3_err, d8) = dispatch_hook(
        &hook_bin,
        "cursor",
        "preToolUse",
        &data_dir,
        &home,
        &json!({
            "session_id": session_c,
            "cwd": beta_cwd,
            "tool_name": "Edit",
            "tool_input": {
                "file_path": beta_wal_str,
                "old_string": "\"beta analytics shard\"",
                "new_string": "\"beta analytics shard v2\""
            }
        }),
    )?;
    latencies_ms.push(d8.as_millis());
    assert_eq!(code, 0, "Cursor cross-repo safe edit failed: {c3_err}");
    let c3_json: Value = serde_json::from_str(c3_out.trim()).map_err(|e| {
        format!(
            "Step C3 Cursor cross-repo safe edit parse error ({e}): stdout={c3_out:?} stderr={c3_err:?}"
        )
    })?;
    assert_eq!(
        c3_json.get("permission").and_then(Value::as_str),
        Some("allow"),
        "Safe edit in repo-beta/src/storage/wal_pool.rs MUST NOT be falsely blocked by repo-alpha rules: {c3_json}"
    );
    let c3_ctx = c3_json
        .get("additional_context")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        !c3_ctx.contains("Paired fix:"),
        "repo-alpha paired fix MUST NOT leak into repo-beta/src/storage/wal_pool.rs: {c3_ctx}"
    );

    // Latency sanity check across 1,130+ Strata memories (debug-build tolerant ceiling: < 4s per hook).
    for (idx, ms) in latencies_ms.iter().enumerate() {
        assert!(
            *ms < 4_000,
            "hook step {idx} took {ms}ms on 1,130+ node Strata store (exceeded 4000ms debug ceiling)"
        );
    }

    Ok(())
}
