use super::*;

#[test]
fn strict_rejection_of_unverified_receipts_in_carry_forward_writes_zero_closes_edges() {
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();
    let mut cog = CognitiveEngine::new();

    let stopped_id = ingest_scoped(
        s,
        "team-a",
        "Repeated panic on empty batch slice in batch_worker.rs",
        "note",
        &["reflex-failure", "fail-batch-empty"],
    );
    let unverified_note = ingest_scoped(
        s,
        "team-a",
        "Plain unverified scratch note pretending to be a witness",
        "note",
        &["scratch-note"],
    );
    let foreign_witness = ingest_scoped(
        s,
        "team-b",
        "Real witness recorded inside team-b scope only",
        "event",
        &["reflex-witness", "verified"],
    );
    let valid_team_a_witness = ingest_scoped(
        s,
        "team-a",
        "Real witness recorded inside team-a scope: cargo test batch_worker ok",
        "event",
        &["reflex-witness", "verified"],
    );

    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "open",
            "referent_handle": stopped_id,
            "anchor_instance": "batch_worker.rs:44 index out of bounds",
            "crux_tension": "Zero-length batch reaches chunk_exact(0)"
        }),
    )
    .expect("open");
    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "propose_handle",
            "referent_handle": stopped_id,
            "candidate_id": "cand-guard",
            "phrasing": "Return early when batch.is_empty()"
        }),
    )
    .expect("propose_handle");
    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "attach_facet",
            "referent_handle": stopped_id,
            "facet_id": "facet-1",
            "observation": "Empty batch test reproduces panic before early return",
            "witness_handles": ["src/batch_worker.rs", stopped_id],
            "supports": true,
            "reconciled": true
        }),
    )
    .expect("attach_facet");

    // Every unverified or cross-scope receipt MUST be rejected with 0 `Closes` / `closed_by` edges!
    for bad_receipt in [
        "fabricated-rcpt-does-not-exist",
        stopped_id.as_str(),
        unverified_note.as_str(),
        foreign_witness.as_str(),
    ] {
        let attempt = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "carry_forward",
                "referent_handle": stopped_id,
                "execution_receipt": bad_receipt,
                "statement": "Return early on empty batch slice"
            }),
        );
        assert!(
            attempt.is_err(),
            "unverified or foreign receipt `{bad_receipt}` MUST fail carry_forward, got: {attempt:?}"
        );

        let edges = s
            .get_connections_for_memory(&stopped_id)
            .expect("read edges for stopped_id");
        let closes_edges: Vec<&ConnectionRecord> = edges
            .iter()
            .filter(|e| e.link_type == "closes" || e.link_type == "closed_by")
            .collect();
        assert!(
            closes_edges.is_empty(),
            "failed carry_forward with `{bad_receipt}` MUST write 0 Closes/closed_by edges, found: {closes_edges:?}"
        );
    }

    // Supplying the genuine `team-a` witness receipt succeeds and writes the `closed_by` edge!
    let ok_cf = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "carry_forward",
            "referent_handle": stopped_id,
            "execution_receipt": valid_team_a_witness,
            "statement": "Return early on empty batch slice in src/batch_worker.rs"
        }),
    )
    .expect("verified same-scope receipt must carry forward");
    assert_eq!(ok_cf["receiptVerified"], json!(true), "{ok_cf}");

    let edges_after = s
        .get_connections_for_memory(&stopped_id)
        .expect("edges after verified carry_forward");
    assert!(
        edges_after
            .iter()
            .any(|e| e.link_type == "closes" || e.link_type == "closed_by"),
        "verified carry_forward must close stopped_id via Closes/closed_by edge: {edges_after:?}"
    );
}

#[test]
fn v9_04_and_v11_04_zero_fp_invariants_allow_fixing_single_test_failure_on_heavily_anchored_file() {
    let dir = tempdir().expect("tempdir");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    let target_rel = "src/critical_router.rs";
    let target_abs = repo_dir.join(target_rel);
    std::fs::write(
        &target_abs,
        "pub fn route_request(path: &str) -> u16 {\n    if path.is_empty() { 400 } else { 200 }\n}\n",
    )
    .unwrap();

    let storage = open_store(&dir.path().join("store"));
    let s = storage.as_ref();

    // Seed 8 anchored non-drifted memories on `src/critical_router.rs` + 1 recent open test failure!
    for idx in 0..8usize {
        let mem_id = ingest_scoped(
            s,
            "user",
            &format!(
                "Router invariant #{idx} on {target_rel}: preserve deterministic status codes."
            ),
            "decision",
            &["router", &format!("file:{target_rel}")],
        );
        let rep = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &mem_id,
                content: &format!(
                    "Router invariant #{idx} on {target_rel}: preserve deterministic status codes."
                ),
                node_type: "decision",
                tags: &["router".into(), format!("file:{target_rel}")],
                scope: "user",
                repo_path: Some(repo_dir.to_str().unwrap()),
                files: &[target_rel.to_string()],
            },
        );
        assert_eq!(rep.anchored_files, vec![target_rel.to_string()]);
    }
    let _single_open_failure = ingest_scoped(
        s,
        "user",
        "TOOL FAILURE: cargo test router_trailing_slash failed with 1 assertion mismatch",
        "note",
        &[
            "reflex-failure",
            "fail-router-slash",
            &format!("file:{target_rel}"),
        ],
    );

    // Confirm blast radius sees all 8 anchored memories and 0 drifted anchors!
    let blast = simulate_edit_blast_radius(s, target_rel, Some(&repo_dir));
    assert_eq!(blast.anchored_memories.len(), 8, "{blast:?}");
    assert!(
        blast.labile_drifted_memories.is_empty(),
        "non-drifted file must have 0 labile drifted memories: {blast:?}"
    );

    // 1. Live `evaluate_danger_costimulation` with `has_open_danger_signal = true` (1 recent failure)
    //    on a file with 8 non-drifted memories MUST return `None` (NOT blocked!).
    let costim_block = evaluate_danger_costimulation(s, target_rel, Some(&repo_dir), true);
    assert!(
        costim_block.is_none(),
        "V11-04 must NOT deadlock editing `{target_rel}` to fix 1 test failure when 8 memories have 0 drift: {costim_block:?}"
    );

    // 2. `evaluate_cognitive_governors` with `target_out_degree = 8`, `drifted_fences = 0`,
    //    `open_failures = 1`, and a focused 1-test run after a 200-test suite (`expected_min_tests = 200`,
    //    `executed_tests = 1`, `pytest -q` dot stdout `"."`) MUST NOT fire V9-01, V9-04, or V11-04!
    let focused_fix_report = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 200,
        executed_tests: 1,
        exit_code: 0,
        stdout: b"........ 1 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 0,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    let fired_codes: Vec<&str> = focused_fix_report
        .receipts
        .iter()
        .map(|r| r.governor_code)
        .collect();
    assert_eq!(
        focused_fix_report.highest_decision,
        CognitiveDecision::Allow,
        "8 non-drifted memories + 1 open failure + focused 1-test run must Allow edit, fired={fired_codes:?}: {focused_fix_report:?}"
    );
    assert!(
        !fired_codes.contains(&"V9-01")
            && !fired_codes.contains(&"V9-04")
            && !fired_codes.contains(&"V11-04"),
        "zero-FP invariant violated; unexpected governor fired: {fired_codes:?}"
    );

    // 3. Mutate `src/critical_router.rs` on disk to create REAL anchor drift:
    //    - Without `has_walk_proof`, V9-04 fires `RequireInspection`.
    //    - Once `causal_walk` proof is established (`has_walk_proof = true`), `drifted_fences`
    //      discounts to 0 so the developer is unblocked (`Allow`)!
    std::fs::write(
        &target_abs,
        "pub fn route_request(_path: &str) -> u16 {\n    500\n}\n",
    )
    .unwrap();
    let drift_alerts = anchor_watch_lines(s, Some(target_rel));
    assert!(
        !drift_alerts.is_empty(),
        "AnchorWatch must detect disk drift"
    );

    let unwalked_drift = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 4,
        executed_tests: 4,
        exit_code: 0,
        stdout: b"4 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert!(
        unwalked_drift
            .receipts
            .iter()
            .any(|r| r.governor_code == "V9-04"),
        "real unwalked drift must fire V9-04 inspection requirement: {unwalked_drift:?}"
    );

    let walked_drift = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 4,
        executed_tests: 4,
        exit_code: 0,
        stdout: b"4 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: true,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert_eq!(
        walked_drift.highest_decision,
        CognitiveDecision::Allow,
        "has_walk_proof=true must discount drifted_fences to 0 and unblock editing: {walked_drift:?}"
    );

    // 4. Genuine multi-signal rupture (`executed_tests == 0`, unwalked drift, `open_failures >= 2`,
    //    `signal2_damage_active = true`, `falsified_streak = 3`) triggers V9-01, V9-04, V11-04, and V13-06!
    let genuine_rupture = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 5,
        executed_tests: 0,
        exit_code: 0,
        stdout: b"0 passed; 0 failed".to_vec(),
        open_failures: 3,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: true,
        falsified_streak: 3,
    });
    assert_eq!(genuine_rupture.highest_decision, CognitiveDecision::Block);
    let rupture_codes: Vec<&str> = genuine_rupture
        .receipts
        .iter()
        .map(|r| r.governor_code)
        .collect();
    for expected_code in ["V9-01", "V9-04", "V11-04", "V13-06"] {
        assert!(
            rupture_codes.contains(&expected_code),
            "expected governor `{expected_code}` on genuine rupture, got {rupture_codes:?}"
        );
    }
}
