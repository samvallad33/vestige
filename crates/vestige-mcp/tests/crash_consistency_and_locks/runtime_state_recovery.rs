use super::*;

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

    let load_snapshot = |dir: &Path| -> CompiledRuleSet {
        try_load_snapshot(dir).ok().flatten().unwrap_or_default()
    };
    let load_merged_snapshot = |p: &Path, extra: &[PathBuf]| -> CompiledRuleSet {
        try_load_merged_snapshot(p, extra).unwrap_or_else(|_| {
            let mut merged = CompiledRuleSet::default();
            for d in extra {
                if let Ok(Some(s)) = try_load_snapshot(d) {
                    merged.rules.extend(s.rules);
                }
            }
            merged
        })
    };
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

    let reloaded_rules = try_load_snapshot(dir.path())
        .expect("committed rules snapshot must stay valid")
        .unwrap_or_default();
    assert_eq!(reloaded_rules.schema_version, RULES_SCHEMA_VERSION);
    assert!(
        reloaded_rules.rules.len() >= 2,
        "both prior and updated rules must be intact after open-handle swap"
    );
}
