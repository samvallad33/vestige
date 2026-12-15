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
    RULES_SCHEMA_VERSION, load_merged_snapshot, load_snapshot, rules_snapshot_path,
    upsert_memory_rules,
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

#[test]
fn corrupt_compiled_rules_snapshot_recovers_cleanly_without_panic() {
    let primary = tempfile::tempdir().expect("temp primary rules dir");
    let secondary = tempfile::tempdir().expect("temp secondary rules dir");

    let owner_tags = vec!["owner-directive".to_string(), "pinned".to_string()];
    let sec_rules = upsert_memory_rules(
        secondary.path(),
        "mem-sec-1",
        "Never use `forbidden-sibling-token` in prose.",
        "decision",
        &owner_tags,
        "user",
        1_700_000_000_000,
    )
    .expect("upsert secondary rule");
    assert!(!sec_rules.is_empty());

    let primary_snap = rules_snapshot_path(primary.path());
    if let Some(parent) = primary_snap.parent() {
        fs::create_dir_all(parent).expect("create rules dir");
    }

    // 1. Truncated JSON snapshot must fail cleanly to an empty rule set without panic.
    fs::write(
        &primary_snap,
        r#"{"schema_version":3,"revision":7,"rules":[{"rule_id":"r-trunc""#,
    )
    .expect("write truncated rules json");
    assert!(load_snapshot(primary.path()).rules.is_empty());

    // Sibling store merge must still yield valid rules despite corrupt primary snapshot.
    let merged = load_merged_snapshot(primary.path(), &[secondary.path().to_path_buf()]);
    assert!(
        !merged.rules.is_empty(),
        "valid sibling store rules must survive a corrupt primary compiled_rules.json"
    );

    // 2. Raw binary garbage must not panic.
    fs::write(&primary_snap, [0xFF_u8, 0xFE, 0x00, 0x80, 0x7B]).expect("write binary garbage");
    assert!(load_snapshot(primary.path()).rules.is_empty());

    // 3. Stale schema_version must be ignored cleanly.
    fs::write(
        &primary_snap,
        json!({
            "schema_version": 1,
            "revision": 1,
            "updated_at_ms": 0,
            "sha256": "",
            "rules": []
        })
        .to_string(),
    )
    .expect("write stale schema rules");
    assert!(load_snapshot(primary.path()).rules.is_empty());

    // 4. Subsequent atomic upsert must self-heal the snapshot cleanly.
    let healed = upsert_memory_rules(
        primary.path(),
        "mem-heal-1",
        "Never use `legacy-broken-token` in prose.",
        "decision",
        &owner_tags,
        "user",
        1_700_000_000_123,
    )
    .expect("self-heal rules snapshot");
    assert!(!healed.is_empty());

    let loaded = load_snapshot(primary.path());
    assert_eq!(loaded.schema_version, RULES_SCHEMA_VERSION);
    assert_eq!(loaded.sha256.len(), 64);
    assert!(!loaded.rules.is_empty());
}

#[test]
fn corrupt_kernel_runtime_and_lease_files_recover_without_panic() {
    let dir = tempfile::tempdir().expect("temp reflex recovery dir");
    let reflex_dir = dir.path().join("reflex");
    fs::create_dir_all(&reflex_dir).expect("create reflex dir");

    // Corrupt all four reflex state files with truncated JSON simulating mid-write crash.
    let runtime_path = reflex_dir.join("kernel-runtime.json");
    fs::write(
        &runtime_path,
        r#"{"passports":{"child-a":{"passport_id":"pass-broken"#,
    )
    .expect("write corrupt kernel-runtime.json");
    fs::write(
        lease_path(dir.path()),
        r#"{"id":"lease-corrupt","active":true,"halted":"#,
    )
    .expect("write corrupt lease.json");
    fs::write(
        steer_path(dir.path()),
        r#"{"items":[{"id":"steer-1","message":"#,
    )
    .expect("write corrupt steer.json");
    fs::write(
        mutex_path(dir.path()),
        r#"{"session":"sess-x","expires_at":"#,
    )
    .expect("write corrupt cmd_mutex.json");

    // Lease subsystem must fall back cleanly without panicking.
    assert!(load_lease(dir.path()).is_none());
    assert_eq!(load_steer_queue(dir.path()).items.len(), 0);
    assert!(load_mutex(dir.path()).is_none());

    let pre = check_pre_tool(&PreToolCheck {
        data_dir: dir.path(),
        session: "sess-crash",
        is_edit: true,
        is_shell: false,
        file: "src/lib.rs",
        extra_files: &[],
        has_dynamic_write: false,
        command: "",
        tool_calls_this_turn: 1,
        last_fail_key: "",
        consecutive_same_fail: 0,
        current_fail_key: "",
    });
    assert!(
        pre.deny_reason
            .as_deref()
            .is_some_and(|r| r.contains("CORRUPT-STATE")),
        "corrupt lease.json / steer.json MUST fail closed on PreToolUse, got: {pre:?}"
    );
    assert!(pre.halt_loop);

    let post = check_post_batch(&PostBatchCheck {
        data_dir: dir.path(),
        session: "sess-crash",
        tool_calls_this_turn: 1,
        consecutive_same_fail: 0,
        last_fail_key: "",
    });
    assert!(
        post.deny_reason
            .as_deref()
            .is_some_and(|r| r.contains("CORRUPT-STATE")),
        "corrupt lease.json / steer.json MUST fail closed on PostToolBatch, got: {post:?}"
    );
    assert!(post.halt_loop);

    // Repair steer.json before testing set_emergency_halt recovery, then verify corrupt cmd_mutex.json fails closed too.
    fs::remove_file(steer_path(dir.path())).expect("remove corrupt steer.json");

    // Atomic rewrite recovers lease enforcement and steer queue cleanly.
    let halted = set_emergency_halt(dir.path(), "crash recovery halt", None)
        .expect("recover lease with emergency halt");
    assert!(halted.halted);
    let halted_verdict = check_pre_tool(&PreToolCheck {
        data_dir: dir.path(),
        session: "sess-crash",
        is_edit: false,
        is_shell: true,
        file: "",
        extra_files: &[],
        has_dynamic_write: false,
        command: "ls",
        tool_calls_this_turn: 1,
        last_fail_key: "",
        consecutive_same_fail: 0,
        current_fail_key: "",
    });
    assert!(halted_verdict.halt_loop);
    assert!(halted_verdict.deny_reason.is_some());

    let _ = push_steer(dir.path(), "verify post-crash state", false, None)
        .expect("recover steer queue");
    let (lines, _) = consume_steers_for_session(dir.path(), "sess-crash");
    assert_eq!(lines.len(), 1);

    // Cognitive kernel must survive corrupt kernel-runtime.json and recover atomically.
    let storage = strata_memory::open(dir.path()).expect("open strata storage");
    let pre_verify = verify_subagent_tool(
        storage.as_ref(),
        "child-a",
        "Read",
        Some("src/lib.rs"),
        None,
        false,
    );
    assert!(
        pre_verify.is_err(),
        "unregistered subagent must fail closed without panicking after corrupt kernel-runtime.json"
    );

    let (_passport, branch) = issue_subagent_passport(
        storage.as_ref(),
        "sess-crash",
        "child-a",
        Vec::new(),
        &json!({ "read_only": true }),
    );
    assert_eq!(branch, "branch:child-a");

    let allowed_read = verify_subagent_tool(
        storage.as_ref(),
        "child-a",
        "Read",
        Some("src/lib.rs"),
        None,
        false,
    );
    assert!(
        allowed_read.is_ok(),
        "registered read-only passport must allow Read after recovery"
    );

    // Read-only passport must now block mutations and persist valid JSON to kernel-runtime.json.
    let denied_mutation = verify_subagent_tool(
        storage.as_ref(),
        "child-a",
        "Write",
        Some("src/lib.rs"),
        None,
        true,
    );
    assert!(
        denied_mutation.is_err(),
        "read-only passport must block mutating tool call after recovery"
    );

    let healed_runtime = fs::read_to_string(&runtime_path).expect("read healed kernel-runtime");
    let parsed_runtime: Value = serde_json::from_str(&healed_runtime)
        .expect("healed kernel-runtime.json must be valid JSON");
    assert!(parsed_runtime.get("passports").is_some());

    let fold = fold_subagent_stop(storage.as_ref(), "child-a");
    assert!(fold.is_some());
}

#[test]
fn windows_open_read_handle_sharing_during_receipt_and_state_writes() {
    let dir = tempfile::tempdir().expect("temp handle-sharing dir");

    // 1. Hold an open read handle on today's receipt file while appending additional receipts.
    let receipts_path = today_receipts_path(dir.path());
    for cmd in ["git status", "rm -rf /"] {
        let req = self_test_shell_request(cmd);
        let verdict = evaluate_gate_request(req.clone());
        let _ = append_receipt_o1(&receipts_path, &req, &verdict).expect("initial receipt");
    }

    let mut receipt_reader = File::open(&receipts_path).expect("hold open receipt read handle");
    for seq in 0..5usize {
        let cmd = format!("git diff --stat # shared-handle-{seq}");
        let req = self_test_shell_request(&cmd);
        let verdict = evaluate_gate_request(req.clone());
        let _ = append_receipt_o1(&receipts_path, &req, &verdict)
            .expect("append while reader handle is open must succeed");
    }
    let mut reader_buf = String::new();
    receipt_reader
        .read_to_string(&mut reader_buf)
        .expect("read through held receipt handle");
    assert_ne!(reader_buf, "");
    drop(receipt_reader);

    let (checked, breaks) = verify_receipts_chain(dir.path());
    assert_eq!(checked, 7);
    assert!(
        breaks.is_empty(),
        "receipt chain must remain unbroken under open read handles: {breaks:?}"
    );

    // 2. Hold open read handles on lease.json and compiled_rules.json during atomic updates,
    //    plus verify orphaned mid-rename `.tmp` files never corrupt committed reads.
    let lease_v1 = ExecutionLease {
        id: "lease-v1".to_string(),
        active: true,
        denied_command_patterns: vec!["legacy_bench".to_string()],
        ..ExecutionLease::default()
    };
    save_lease(dir.path(), &lease_v1).expect("save lease v1");

    let owner_tags = vec!["owner-directive".to_string(), "pinned".to_string()];
    let _ = upsert_memory_rules(
        dir.path(),
        "mem-v1",
        "Never use `old-ban-word` in prose.",
        "decision",
        &owner_tags,
        "user",
        1_700_000_000_000,
    )
    .expect("save rules v1");

    let lp = lease_path(dir.path());
    let rp = rules_snapshot_path(dir.path());
    let lease_reader = File::open(&lp).expect("hold open read handle on lease.json");
    let rules_reader = File::open(&rp).expect("hold open read handle on compiled_rules.json");

    // Simulate orphaned temp files left behind by a mid-rename crash.
    let orphan_lease_tmp = lp.with_extension("tmp.999999");
    let orphan_rules_tmp = rp.with_file_name("compiled_rules.json.tmp.999999.42");
    fs::write(&orphan_lease_tmp, "{truncated-orphan").expect("write orphan lease tmp");
    fs::write(&orphan_rules_tmp, "{truncated-orphan").expect("write orphan rules tmp");

    let lease_v2 = ExecutionLease {
        id: "lease-v2".to_string(),
        active: true,
        denied_command_patterns: vec!["legacy_bench".to_string(), "slow_bench".to_string()],
        ..ExecutionLease::default()
    };
    save_lease(dir.path(), &lease_v2)
        .expect("save_lease must succeed even while read handle is held open");

    let _ = upsert_memory_rules(
        dir.path(),
        "mem-v2",
        "Never use `new-ban-word` in prose.",
        "decision",
        &owner_tags,
        "user",
        1_700_000_000_001,
    )
    .expect("upsert_memory_rules must succeed even while read handle is held open");

    drop(lease_reader);
    drop(rules_reader);

    let reloaded_lease = load_lease(dir.path()).expect("committed lease must stay valid");
    assert_eq!(reloaded_lease.id, "lease-v2");
    assert_eq!(reloaded_lease.denied_command_patterns.len(), 2);

    let reloaded_rules = load_snapshot(dir.path());
    assert_eq!(reloaded_rules.schema_version, RULES_SCHEMA_VERSION);
    assert!(
        reloaded_rules.rules.len() >= 2,
        "both prior and updated rules must be intact after open-handle swap"
    );
}
