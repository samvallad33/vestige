//! Gate #5 deterministic crash-consistency, failpoint, and Windows lock contention suite.
//!
//! Designed to run cleanly under `--test-threads=1` on both Windows and Linux:
//! 1. Append-only Strata log torn-tail recovery and mid-frame tampering fail-closed detection.
//! 2. SHA-256 receipt chain torn-JSONL detection, byte/link tamper detection, and 8x5
//!    concurrent multi-threaded append contention.
//! 3. Corrupt `compiled_rules.json` recovery and sibling-store merge resilience.
//! 4. Corrupt `reflex/kernel-runtime.json`, `lease.json`, `steer.json`, and `cmd_mutex.json`
//!    crash recovery without panics.
//! 5. Open read-handle sharing and orphaned `.tmp` mid-rename crash simulation on Windows/Linux.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration test helpers panic on fixture setup failure"
)]

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use serde_json::{Value, json};
use vestige_core::{GuardAuthority, GuardEvalRequest, IngestInput};
use vestige_hook::rules::{
    CompiledRuleSet, RULES_SCHEMA_VERSION, rules_snapshot_path, try_load_merged_snapshot,
    try_load_snapshot, upsert_memory_rules,
};
use vestige_mcp::cognitive_kernel::{
    fold_subagent_stop, issue_subagent_passport, verify_subagent_tool,
};
use vestige_mcp::native_gate::{
    GENESIS_PREV, append_receipt_o1, evaluate_gate_request, today_receipts_path,
    verify_receipts_chain,
};
use vestige_mcp::strata_memory;
use vestige_mcp::tools::reflex::lease::{
    ExecutionLease, PostBatchCheck, PreToolCheck, check_post_batch, check_pre_tool,
    consume_steers_for_session, lease_path, load_lease, load_mutex, load_steer_queue, mutex_path,
    push_steer, save_lease, set_emergency_halt, steer_path,
};

#[path = "crash_consistency_and_locks/runtime_state_recovery.rs"]
mod runtime_state_recovery;

fn find_active_strata_segment(data_dir: &Path) -> PathBuf {
    let mut candidates = Vec::new();
    let dirs_to_scan = [data_dir.join("log"), data_dir.to_path_buf()];
    for scan_dir in &dirs_to_scan {
        if let Ok(entries) = fs::read_dir(scan_dir) {
            for entry in entries.filter_map(Result::ok) {
                let path = entry.path();
                if path.is_file()
                    && path
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("seg"))
                {
                    candidates.push(path);
                }
            }
        }
    }
    candidates.sort();
    candidates
        .pop()
        .expect("strata store must create at least one .seg log segment")
}

fn self_test_shell_request(cmd: &str) -> GuardEvalRequest {
    GuardEvalRequest {
        event: "PreToolUse".to_string(),
        runtime: "self-test".to_string(),
        tool_name: "Bash".to_string(),
        command: Some(cmd.to_string()),
        cwd: Some("/workspace".to_string()),
        authority: GuardAuthority::Agent,
        ..Default::default()
    }
}

#[test]
fn strata_log_torn_tail_recovers_prior_records_without_corruption() {
    let dir = tempfile::tempdir().expect("temp strata dir");

    let (id1, id2, id3) = {
        let storage = strata_memory::open(dir.path()).expect("open fresh strata store");
        let n1 = storage
            .ingest_in_scope(
                IngestInput {
                    content: "Crash test record one: account lock ordering invariant".to_string(),
                    tags: vec!["crash-test".to_string(), "rec-1".to_string()],
                    ..Default::default()
                },
                "user",
            )
            .expect("ingest record 1");
        let n2 = storage
            .ingest_in_scope(
                IngestInput {
                    content: "Crash test record two: deterministic hash chain anchor".to_string(),
                    tags: vec!["crash-test".to_string(), "rec-2".to_string()],
                    ..Default::default()
                },
                "user",
            )
            .expect("ingest record 2");
        let n3 = storage
            .ingest_in_scope(
                IngestInput {
                    content: "Crash test record three: durable commit watermark".to_string(),
                    tags: vec!["crash-test".to_string(), "rec-3".to_string()],
                    ..Default::default()
                },
                "user",
            )
            .expect("ingest record 3");

        let clean_check =
            strata_memory::verify_log(storage.as_ref()).expect("clean log verification");
        assert!(clean_check.frames >= 3);
        (n1.id, n2.id, n3.id)
    };

    // Simulate power loss mid-append: append a partial frame whose declared payload length (64B)
    // exceeds the available trailing bytes above the durable watermark.
    let seg_path = find_active_strata_segment(dir.path());
    let mut partial_tail = vec![0x40_u8, 0x00, 0x00, 0x00, 0x20];
    partial_tail.extend_from_slice(b"torn-write");
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&seg_path)
            .expect("open active segment for torn tail injection");
        f.write_all(&partial_tail).expect("append torn bytes");
        f.sync_all().expect("sync torn bytes");
    }

    // Reopen: Strata must cleanly truncate the unacked torn tail while preserving every
    // committed record bit-for-bit, or fail closed if unable to verify.
    let reopened = strata_memory::open(dir.path()).expect("recover cleanly from unacked torn tail");
    let r1 = reopened
        .get_node(&id1)
        .expect("read record 1")
        .expect("record 1 must survive torn tail recovery");
    let r2 = reopened
        .get_node(&id2)
        .expect("read record 2")
        .expect("record 2 must survive torn tail recovery");
    let r3 = reopened
        .get_node(&id3)
        .expect("read record 3")
        .expect("record 3 must survive torn tail recovery");

    assert_eq!(
        r1.content,
        "Crash test record one: account lock ordering invariant"
    );
    assert_eq!(
        r2.content,
        "Crash test record two: deterministic hash chain anchor"
    );
    assert_eq!(
        r3.content,
        "Crash test record three: durable commit watermark"
    );
    strata_memory::verify_log(reopened.as_ref())
        .expect("reopened log must pass full hash verification");

    // Subsequent writes after recovery must succeed cleanly.
    let n4 = reopened
        .ingest_in_scope(
            IngestInput {
                content: "Post-recovery write four succeeds cleanly".to_string(),
                tags: vec!["crash-test".to_string(), "rec-4".to_string()],
                ..Default::default()
            },
            "user",
        )
        .expect("post-recovery ingest");
    assert!(reopened.get_node(&n4.id).expect("read record 4").is_some());
}

#[test]
fn strata_log_mid_frame_tampering_fails_closed() {
    let dir = tempfile::tempdir().expect("temp strata tamper dir");

    {
        let storage = strata_memory::open(dir.path()).expect("open strata store");
        storage
            .ingest_in_scope(
                IngestInput {
                    content: "Committed immutable fact one for tamper verification".to_string(),
                    tags: vec!["tamper-test".to_string()],
                    ..Default::default()
                },
                "user",
            )
            .expect("ingest committed fact 1");
        storage
            .ingest_in_scope(
                IngestInput {
                    content: "Committed immutable fact two for tamper verification".to_string(),
                    tags: vec!["tamper-test".to_string()],
                    ..Default::default()
                },
                "user",
            )
            .expect("ingest committed fact 2");
    }

    // Flip a byte inside a committed frame's verified region.
    let seg_path = find_active_strata_segment(dir.path());
    let mut bytes = fs::read(&seg_path).expect("read active segment bytes");
    let tamper_idx = bytes.len().saturating_sub(40);
    if let Some(target) = bytes.get_mut(tamper_idx) {
        *target ^= 0xFF;
    }
    fs::write(&seg_path, &bytes).expect("write tampered segment");

    let reopened = strata_memory::open(dir.path());
    assert!(
        reopened.is_err(),
        "mid-frame byte tampering in committed Strata segment must fail closed"
    );
}

#[test]
fn receipt_chain_detects_torn_trailing_jsonl_and_byte_tampering() {
    // 1. Torn trailing JSONL line must fail closed during chain audit.
    let torn_dir = tempfile::tempdir().expect("temp torn receipts dir");
    let torn_path = today_receipts_path(torn_dir.path());

    for cmd in ["git status", "rm -rf /", "git diff --stat"] {
        let req = self_test_shell_request(cmd);
        let verdict = evaluate_gate_request(req.clone());
        let _ = append_receipt_o1(&torn_path, &req, &verdict).expect("append clean receipt");
    }
    let (clean_checked, clean_breaks) = verify_receipts_chain(torn_dir.path());
    assert_eq!(clean_checked, 3);
    assert!(
        clean_breaks.is_empty(),
        "expected clean chain: {clean_breaks:?}"
    );

    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(&torn_path)
            .expect("open receipts for torn append");
        f.write_all(
            b"{\"ts\":\"2026-12-09T00:00:00Z\",\"prev\":\"deadbeef\",\"decision\":\"STOP\"",
        )
        .expect("write torn jsonl line");
    }
    let (torn_checked, torn_breaks) = verify_receipts_chain(torn_dir.path());
    assert_eq!(torn_checked, 4);
    assert!(
        torn_breaks.iter().any(|b| b.contains("invalid JSON")),
        "torn trailing JSONL must be reported as invalid JSON, got: {torn_breaks:?}"
    );

    // 2. Single-byte tamper in an earlier receipt's `why` field must break digest verification.
    let tamper_dir = tempfile::tempdir().expect("temp tamper receipts dir");
    let tamper_path = today_receipts_path(tamper_dir.path());

    for cmd in ["rm -rf /", "git status", "git push --force origin main"] {
        let req = self_test_shell_request(cmd);
        let verdict = evaluate_gate_request(req.clone());
        let _ = append_receipt_o1(&tamper_path, &req, &verdict).expect("append receipt");
    }

    let raw = fs::read_to_string(&tamper_path).expect("read receipts");
    let mut lines: Vec<String> = raw.lines().map(str::to_string).collect();
    let first_line = lines.first().cloned().expect("first receipt line");
    let mut parsed_first: Value = serde_json::from_str(&first_line).expect("parse first receipt");
    if let Some(obj) = parsed_first.as_object_mut() {
        obj.insert(
            "why".to_string(),
            Value::String("Tampered reason!".to_string()),
        );
    }
    if let Some(slot) = lines.first_mut() {
        *slot = serde_json::to_string(&parsed_first).expect("serialize tampered receipt");
    }
    fs::write(&tamper_path, format!("{}\n", lines.join("\n"))).expect("write tampered receipts");

    let (tamper_checked, tamper_breaks) = verify_receipts_chain(tamper_dir.path());
    assert_eq!(tamper_checked, 3);
    assert!(
        tamper_breaks.iter().any(|b| b.contains("digest mismatch")),
        "byte tamper in earlier receipt must trigger digest mismatch, got: {tamper_breaks:?}"
    );

    // 3. Rewriting `prev` digest on receipt #2 must break chain continuity (`prev mismatch`).
    let prev_dir = tempfile::tempdir().expect("temp prev tamper dir");
    let prev_path = today_receipts_path(prev_dir.path());

    for cmd in ["git status", "rm -rf /"] {
        let req = self_test_shell_request(cmd);
        let verdict = evaluate_gate_request(req.clone());
        let _ = append_receipt_o1(&prev_path, &req, &verdict).expect("append receipt");
    }

    let raw_prev = fs::read_to_string(&prev_path).expect("read prev receipts");
    let mut prev_lines: Vec<String> = raw_prev.lines().map(str::to_string).collect();
    let second_line = prev_lines.get(1).cloned().expect("second receipt line");
    let mut parsed_second: Value =
        serde_json::from_str(&second_line).expect("parse second receipt");
    if let Some(obj) = parsed_second.as_object_mut() {
        obj.insert("prev".to_string(), Value::String(GENESIS_PREV.to_string()));
    }
    if let Some(slot) = prev_lines.get_mut(1) {
        *slot = serde_json::to_string(&parsed_second).expect("serialize forged prev receipt");
    }
    fs::write(&prev_path, format!("{}\n", prev_lines.join("\n"))).expect("write forged prev");

    let (prev_checked, prev_breaks) = verify_receipts_chain(prev_dir.path());
    assert_eq!(prev_checked, 2);
    assert!(
        prev_breaks.iter().any(|b| b.contains("prev mismatch")),
        "forged prev link must trigger prev mismatch, got: {prev_breaks:?}"
    );
}

#[test]
fn concurrent_multithreaded_receipt_appends_preserve_intact_chain() {
    let dir = tempfile::tempdir().expect("temp concurrent receipts dir");
    let receipts_path = Arc::new(today_receipts_path(dir.path()));
    let thread_count = 8usize;
    let appends_per_thread = 5usize;
    let barrier = Arc::new(Barrier::new(thread_count));

    let mut handles = Vec::with_capacity(thread_count);
    for tid in 0..thread_count {
        let path_clone = Arc::clone(&receipts_path);
        let barrier_clone = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier_clone.wait();
            for seq in 0..appends_per_thread {
                let cmd = if seq.is_multiple_of(2) {
                    format!("git status --short # t{tid}-{seq}")
                } else {
                    format!("rm -rf /workspace/t{tid}-{seq}")
                };
                let req = self_test_shell_request(&cmd);
                let verdict = evaluate_gate_request(req.clone());
                let receipt = append_receipt_o1(&path_clone, &req, &verdict)
                    .expect("concurrent append_receipt_o1 must succeed without sharing violation");
                assert_ne!(receipt.digest, "");
            }
        }));
    }

    for handle in handles {
        handle
            .join()
            .expect("concurrent receipt writer thread must not panic");
    }

    let (checked, breaks) = verify_receipts_chain(dir.path());
    assert_eq!(checked, thread_count * appends_per_thread);
    assert!(
        breaks.is_empty(),
        "concurrent 8x5 receipt appends must preserve unbroken SHA-256 chain: {breaks:?}"
    );
}
