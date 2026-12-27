use super::*;

#[test]
fn unified_ghostcurrent_circuit_returns_proofs_conflicts_and_back_emf() {
    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    let m1 = save_raw(
        storage,
        "Gateway auth token TTL is configured to 60 minutes in auth.rs",
        "decision",
        &["auth", "file:src/auth.rs"],
    );
    let m2 = save_raw(
        storage,
        "Legacy gateway auth token TTL was 15 minutes in auth.rs",
        "fact",
        &["auth", "file:src/auth.rs"],
    );
    let now = Utc::now();
    storage
        .save_connection(&ConnectionRecord {
            source_id: m1.clone(),
            target_id: m2.clone(),
            link_type: "corrects".to_string(),
            strength: 0.95,
            activation_count: 1,
            created_at: now,
            last_activated: now,
        })
        .expect("save corrects edge");

    let labile = HashSet::new();
    let resp = query_circuit(
        storage,
        &CircuitQuery {
            query: "gateway auth token ttl nonexistent_quantum_token",
            scope: Some("user"),
            include_superseded: false,
            valid_at: None,
            top_k: 5,
            labile_ids: &labile,
        },
    );

    assert!(
        !resp.hits.is_empty(),
        "circuit must retrieve grounded auth hits"
    );
    assert!(resp.hits[0].proof.current_q16 > 0);
    assert!(!resp.hits[0].proof.path_witness.is_empty());
    assert!(
        !resp.conflicts.is_empty(),
        "AC Belnap interference must surface explicit contradicts pair"
    );
    assert!(
        resp.epistemic
            .missing_premises
            .contains(&"nonexistent_quantum_token".to_string()),
        "Open-Circuit Back-EMF must report uncovered premise"
    );
    assert!(resp.epistemic.back_emf_q16 > 0);
}

#[test]
fn strata_intake_compiles_exclusive_slots_owner_holds_and_9h_synaptic_capture() {
    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    // 1. Two working notes enter the 9-hour synaptic tag window.
    let n1 = save_raw(
        storage,
        "Investigated port binding failure on staging",
        "note",
        &["deploy"],
    );
    let _ = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &n1,
            content: "Investigated port binding failure on staging",
            node_type: "note",
            tags: &["deploy".to_string()],
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    let n2_tags = vec![
        "deploy".to_string(),
        "slot:user:deploy:port=8080".to_string(),
    ];
    let n2 = save_raw(
        storage,
        "slot:user:deploy:port = 8080\ndeploy.port = 8080",
        "fact",
        &["deploy", "slot:user:deploy:port=8080"],
    );
    let r2 = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &n2,
            content: "slot:user:deploy:port = 8080\ndeploy.port = 8080",
            node_type: "fact",
            tags: &n2_tags,
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        r2.extracted_slots
            .iter()
            .any(|s| s.contains("deploy") && s.contains("port")),
        "expected typed deploy:port slot extraction, got {:?}",
        r2.extracted_slots
    );
    assert!(r2.auto_superseded_ids.is_empty());

    // 2. Owner-pinned decision updates the same exclusive slot -> auto-supersedes n2 AND
    //    triggers 9-hour Synaptic Tagging & Capture linking prior window notes!
    let n3_tags = vec![
        "pinned".to_string(),
        "owner-directive".to_string(),
        "deploy".to_string(),
        "slot:user:deploy:port=9090".to_string(),
    ];
    let n3 = save_raw(
        storage,
        "slot:user:deploy:port = 9090\ndeploy.port = 9090",
        "decision",
        &[
            "pinned",
            "owner-directive",
            "deploy",
            "slot:user:deploy:port=9090",
        ],
    );
    let r3 = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &n3,
            content: "slot:user:deploy:port = 9090\ndeploy.port = 9090",
            node_type: "decision",
            tags: &n3_tags,
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        r3.auto_superseded_ids.contains(&n2),
        "new slot value must auto-supersede prior slot owner: {r3:?}"
    );
    assert!(
        r3.synaptic_captured_handles.contains(&n1),
        "PRP shock decision must retroactively capture 9h synaptic window note: {r3:?}"
    );

    // 3. Unapproved Agent tries to overwrite Owner-pinned slot -> HoldConflict!
    let n4_tags = vec![
        "deploy".to_string(),
        "slot:user:deploy:port=7777".to_string(),
    ];
    let n4 = save_raw(
        storage,
        "slot:user:deploy:port = 7777\ndeploy.port = 7777",
        "fact",
        &["deploy", "slot:user:deploy:port=7777"],
    );
    let r4 = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &n4,
            content: "slot:user:deploy:port = 7777\ndeploy.port = 7777",
            node_type: "fact",
            tags: &n4_tags,
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        !r4.conflict_holds.is_empty(),
        "non-owner must not silently overwrite Owner-pinned exclusive slot"
    );
}

#[test]
fn anchor_watch_detects_code_drift_and_shunts_ghostcurrent() {
    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();
    let src_file = dir.path().join("auth.rs");
    std::fs::write(&src_file, b"pub fn verify() -> bool { true }\n").expect("write v1");

    let mem_id = save_raw(
        storage,
        "verify() in auth.rs always checks Ed25519 signature",
        "decision",
        &["file:auth.rs"],
    );
    let rep = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &mem_id,
            content: "verify() in auth.rs always checks Ed25519 signature",
            node_type: "decision",
            tags: &["file:auth.rs".to_string()],
            scope: "user",
            repo_path: Some(dir.path().to_str().unwrap()),
            files: &["auth.rs".to_string()],
        },
    );
    assert_eq!(rep.anchored_files, vec!["auth.rs".to_string()]);

    // Mutate file on disk without curate -> Anchor Watch marks memory Labile!
    std::fs::write(&src_file, b"pub fn verify() -> bool { false }\n").expect("write v2");
    let alerts = anchor_watch_lines(storage, Some("auth.rs"));
    assert_eq!(alerts.len(), 1);
    assert!(alerts[0].contains(&mem_id));

    let labile = labile_memory_ids(storage);
    assert!(labile.contains(&mem_id));

    // Unified GhostCurrent circuit must shunt and label the drifted anchor!
    let resp = query_circuit(
        storage,
        &CircuitQuery {
            query: "verify auth.rs Ed25519",
            scope: Some("user"),
            include_superseded: false,
            valid_at: None,
            top_k: 5,
            labile_ids: &labile,
        },
    );
    let hit = resp
        .hits
        .iter()
        .find(|h| h.id == mem_id)
        .expect("hit present");
    assert!(hit.proof.labile_drifted);
    assert_eq!(hit.proof.polarity_phase, "labile_drifted_shunt");
}

#[test]
fn subagent_passport_branch_dag_and_correction_ripple_enforce_swarm_isolation() {
    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    let (passport, branch) = issue_subagent_passport(
        storage,
        "sess-parent-1",
        "worker-readonly",
        vec!["mem-00000000000000a1".to_string()],
        &json!({
            "read_only": true,
            "allow_path_prefixes": ["crates/vestige-core/"],
            "allow_tools": ["read_file", "recall", "edit_file"]
        }),
    );
    assert_eq!(branch, "branch:worker-readonly");
    assert_eq!(passport.caveats.len(), 4);

    // Allowed read inside permitted prefix passes.
    assert!(
        verify_subagent_tool(
            storage,
            "worker-readonly",
            "read_file",
            Some("crates/vestige-core/src/lib.rs"),
            None,
            false
        )
        .is_ok()
    );
    // Mutation blocked by ReadOnly caveat.
    assert!(
        verify_subagent_tool(
            storage,
            "worker-readonly",
            "edit_file",
            Some("crates/vestige-core/src/lib.rs"),
            None,
            true
        )
        .unwrap_err()
        .contains("MutationDeniedByReadOnlyCaveat")
    );
    // Out-of-scope path blocked by AllowPathPrefixes caveat.
    assert!(
        verify_subagent_tool(
            storage,
            "worker-readonly",
            "read_file",
            Some("crates/vestige-mcp/src/main.rs"),
            None,
            false
        )
        .unwrap_err()
        .contains("PathDeniedByCaveat")
    );

    // Speculative branch write + clean fold on SubagentStop.
    stage_subagent_write(storage, "worker-readonly", "mem-00000000000000b2");
    let fold = fold_subagent_stop(storage, "worker-readonly").expect("fold report");
    assert!(fold.branch_merged);
    assert_eq!(fold.merged_count, 1);
    assert_eq!(fold.trail_edges.len(), 1);

    // Poisoned speculative branch write is quarantined by guarded_merge!
    let _ = issue_subagent_passport(storage, "sess-parent-1", "worker-bad", vec![], &json!({}));
    stage_subagent_write(storage, "worker-bad", "UNVERIFIED:hallucinated-claim");
    let bad_fold = fold_subagent_stop(storage, "worker-bad").expect("bad fold");
    assert!(!bad_fold.branch_merged);
    assert!(bad_fold.merge_error.is_some());

    // Correction ripple locates sibling agents holding a superseded handle.
    let mut manifests = BTreeMap::new();
    manifests.insert(
        "sess-1:worker-a".to_string(),
        BTreeSet::from(["mem-00000000000000a1".to_string()]),
    );
    manifests.insert(
        "sess-2:main".to_string(),
        BTreeSet::from(["mem-00000000000000ff".to_string()]),
    );
    assert_eq!(
        compute_correction_ripple("mem-00000000000000a1", &manifests),
        vec!["sess-1:worker-a".to_string()]
    );
}
