use super::*;

#[test]
fn blast_radius_output_operator_prospective_push_and_sleep_law_inducer_work_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    // Seed 3 recurring failure episodes sharing rule:OP-001 + file:scripts/deploy.sh.
    let f1 = save_raw(
        storage,
        "OP-001 stopped deploy.sh subshell command",
        "event",
        &["operator-stop", "rule:OP-001", "file:scripts/deploy.sh"],
    );
    let f2 = save_raw(
        storage,
        "OP-001 stopped second deploy.sh subshell call",
        "event",
        &["operator-stop", "rule:OP-001", "file:scripts/deploy.sh"],
    );
    let f3 = save_raw(
        storage,
        "OP-001 stopped third deploy.sh subshell call",
        "event",
        &["operator-stop", "rule:OP-001", "file:scripts/deploy.sh"],
    );
    let rule_mem = save_raw(
        storage,
        "Never use raw shell substitution in deploy.sh",
        "decision",
        &[
            "pinned",
            "file:scripts/deploy.sh",
            "forbid:rm -rf /tmp/prod",
        ],
    );

    // 1. Prefrontal Blast-Radius Simulator computes Ochiai risk before editing deploy.sh!
    let blast = simulate_edit_blast_radius(storage, "scripts/deploy.sh", None);
    assert!(blast.ochiai_risk_score > 0.5);
    assert_eq!(blast.historical_failures.len(), 3);
    assert!(blast.anchored_memories.contains(&rule_mem));
    assert!(blast.summary_line.is_some());

    // 2. Output Operator blocks forged test-pass claims, false abstention, and forbid violations.
    let held: HashSet<String> = [rule_mem.clone(), f1, f2, f3].into_iter().collect();
    let forged = audit_stop_output(
        storage,
        "Done! All tests pass and clippy clean.",
        &held,
        &["scripts/deploy.sh".to_string()],
        &[],
        "update deploy.sh",
    );
    assert!(
        forged
            .iter()
            .any(|r| r.contains("ForgedReasoningMissingExecutionReceipt")),
        "unwitnessed test-pass claim after edit must block: {forged:?}"
    );

    // Honest abstention ("I don't know...") must NEVER be false-blocked on 1-word prompt overlap.
    let abstained = audit_stop_output(
        storage,
        "I don't know whether an external load balancer rewrites deploy.sh environment variables.",
        &held,
        &[],
        &[],
        "How should deploy.sh avoid shell substitution?",
    );
    assert!(
        !abstained.iter().any(|r| r.contains("false abstention")),
        "honest abstention must not trigger false-abstention Stop block: {abstained:?}"
    );

    let forbidden = audit_stop_output(
        storage,
        "Run rm -rf /tmp/prod to reset state.",
        &held,
        &[],
        &[],
        "reset state",
    );
    assert!(
        forbidden.iter().any(|r| r.contains("pinned forbid rule")),
        "forbid rule violation must block: {forbidden:?}"
    );

    // 3. Prospective push bridges Autopilot due triggers -> Reflex live injection.
    push_due_intentions(
        storage,
        &[(
            "int-1".to_string(),
            "Verify production backup checksum".to_string(),
        )],
    );
    let drained = drain_due_intention_lines(storage);
    assert_eq!(drained.len(), 1);
    assert!(drained[0].contains("int-1"));
    assert!(drain_due_intention_lines(storage).is_empty());

    // 4. Overnight Sleep Law Inducer compiles the 3 recurring stops into 1 provable Candidate Law!
    let laws = induce_standing_laws(storage, "user", true).expect("induce laws");
    assert!(
        !laws.is_empty(),
        "3 recurring failure episodes must cross titration threshold and induce a candidate law"
    );
    assert!(laws[0].promoted_by_titration);
    assert!(
        laws[0]
            .trigger_attributes
            .contains(&"rule:OP-001".to_string())
    );
    assert!(
        laws[0]
            .trigger_attributes
            .contains(&"file:scripts/deploy.sh".to_string())
    );
    assert!(laws[0].saved_proposal_id.is_some());
}

#[tokio::test]
async fn focusing_tangle_survives_restart_and_resolves_via_three_tool_remember_supersedes() {
    use tokio::sync::Mutex;
    use vestige_mcp::cognitive::CognitiveEngine;
    use vestige_mcp::cognitive_kernel::build_focusing_inventory;

    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    // 1. Owner pins exclusive slot; non-owner attempts conflicting overwrite -> HoldConflict.
    let owner_id = save_raw(
        storage,
        "slot:user:deploy:port = 8080\ndeploy.port = 8080",
        "decision",
        &[
            "pinned",
            "owner-directive",
            "deploy",
            "slot:user:deploy:port=8080",
        ],
    );
    let _ = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &owner_id,
            content: "slot:user:deploy:port = 8080\ndeploy.port = 8080",
            node_type: "decision",
            tags: &[
                "pinned".into(),
                "owner-directive".into(),
                "deploy".into(),
                "slot:user:deploy:port=8080".into(),
            ],
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );

    let challenger_id = save_raw(
        storage,
        "slot:user:deploy:port = 7777\ndeploy.port = 7777",
        "fact",
        &["deploy", "slot:user:deploy:port=7777"],
    );
    let r_conflict = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &challenger_id,
            content: "slot:user:deploy:port = 7777\ndeploy.port = 7777",
            node_type: "fact",
            tags: &["deploy".into(), "slot:user:deploy:port=7777".into()],
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(!r_conflict.conflict_holds.is_empty(), "{r_conflict:?}");
    assert!(
        !r_conflict.facet_crossings.is_empty(),
        "slot collision must compute and return TAE FacetCrossing: {r_conflict:?}"
    );

    // 2. Output Operator blocks Stop via [FOCUSING-TANGLE] with Cornell untangling synthesis.
    let held: HashSet<String> = [owner_id.clone(), challenger_id.clone()]
        .into_iter()
        .collect();
    let stop_blocks = audit_stop_output(
        storage,
        "Updated deployment port cleanly.",
        &held,
        &[],
        &[],
        "update port",
    );
    assert!(
        stop_blocks
            .iter()
            .any(|r| r.contains("[FOCUSING-TANGLE]") && r.contains(&challenger_id)),
        "active HoldConflict must block Stop via [FOCUSING-TANGLE]: {stop_blocks:?}"
    );

    // 3. Clearing a Space surfaces the persisted Strata `corrects` tension pair across cold restart.
    let inv = build_focusing_inventory(storage, Some("user"), 8).expect("focusing inventory");
    let parked = inv["clearingSpace"]["parked"].as_array().expect("parked");
    assert!(
        parked.iter().any(|p| p["handle"] == challenger_id
            && p["kind"] == "tangle_conflict"
            && p["counterpart_handle"] == owner_id),
        "HoldConflict must appear as tangle_conflict with counterpart {owner_id}: {inv}"
    );

    let restart_dir = tempdir().expect("restart tempdir");
    let restart_store = open_test_store(restart_dir.path());
    let rs = restart_store.as_ref();
    let r_owner = save_raw(
        rs,
        "slot:user:cache:mode = strict\ncache.mode = strict",
        "decision",
        &["pinned", "slot:user:cache:mode=strict"],
    );
    let r_challenger = save_raw(
        rs,
        "slot:user:cache:mode = loose\ncache.mode = loose",
        "decision",
        &["cache", "slot:user:cache:mode=loose"],
    );
    rs.save_connection(&vestige_core::ConnectionRecord {
        source_id: r_challenger.clone(),
        target_id: r_owner.clone(),
        strength: 0.9,
        link_type: "corrects".to_string(),
        created_at: chrono::Utc::now(),
        last_activated: chrono::Utc::now(),
        activation_count: 1,
    })
    .expect("Strata accepts owner-approved corrects tension edge");
    let restart_inv =
        build_focusing_inventory(rs, Some("user"), 8).expect("post-restart inventory");
    let restart_parked = restart_inv["clearingSpace"]["parked"]
        .as_array()
        .expect("parked");
    assert!(
        restart_parked.iter().any(|p| p["handle"] == r_challenger
            && p["kind"] == "tangle_conflict"
            && p["counterpart_handle"] == r_owner),
        "persisted Strata corrects tension edge must survive restart: {restart_inv}"
    );

    // 4. Owner supersedes the slot -> conflict_holds clears symmetrically and Stop unblocks!
    let resolved_id = save_raw(
        storage,
        "slot:user:deploy:port = 9090\ndeploy.port = 9090",
        "decision",
        &[
            "pinned",
            "owner-directive",
            "verified",
            "deploy",
            "slot:user:deploy:port=9090",
        ],
    );
    let r_resolved = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &resolved_id,
            content: "slot:user:deploy:port = 9090\ndeploy.port = 9090",
            node_type: "decision",
            tags: &[
                "pinned".into(),
                "owner-directive".into(),
                "verified".into(),
                "deploy".into(),
                "slot:user:deploy:port=9090".into(),
            ],
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        !r_resolved.carried_forward.is_empty(),
        "Owner supersession must reconcile talk-back and emit CarryingForwardOutcome: {r_resolved:?}"
    );
    let after_blocks = audit_stop_output(
        storage,
        "Owner updated deploy.port to 9090.",
        &held,
        &[],
        &[],
        "update port",
    );
    assert!(
        !after_blocks.iter().any(|r| r.contains("[FOCUSING-TANGLE]")),
        "owner supersession must clear [FOCUSING-TANGLE] Stop block: {after_blocks:?}"
    );

    // 5. Pure 3-tool `remember(..., supersedes=[chall_2])` conflict resolution (zero hidden `curate` needed!):
    //    Retiring a conflicting challenger via agent `remember(supersedes=[...])` immediately untangles Stop!
    let chall_2 = save_raw(
        storage,
        "slot:user:deploy:port = 6666\ndeploy.port = 6666",
        "fact",
        &["deploy", "slot:user:deploy:port=6666"],
    );
    let r_conf_2 = compile_ingest_write(
        storage,
        &IntakeWriteRequest {
            node_id: &chall_2,
            content: "slot:user:deploy:port = 6666\ndeploy.port = 6666",
            node_type: "fact",
            tags: &["deploy".into(), "slot:user:deploy:port=6666".into()],
            scope: "user",
            repo_path: None,
            files: &[],
        },
    );
    assert!(!r_conf_2.conflict_holds.is_empty(), "{r_conf_2:?}");
    let pre_supersede = audit_stop_output(storage, "test", &held, &[], &[], "test");
    assert!(
        pre_supersede
            .iter()
            .any(|r| r.contains("[FOCUSING-TANGLE]") && r.contains(&chall_2)),
        "second challenger must arm [FOCUSING-TANGLE] before 3-tool supersession: {pre_supersede:?}"
    );

    let cog = Arc::new(Mutex::new(CognitiveEngine::new()));
    let agent_resolution = vestige_mcp::tools::remember_unified::execute(
        &storage_arc,
        &cog,
        Some(json!({
            "content": "Retracted unverified port 6666 probe after confirming owner pinned port 9090.",
            "node_type": "fact",
            "supersedes": [chall_2],
            "source": "config:deploy-manifest",
            "evidence": "Owner directive explicitly locked deploy port to 9090.",
            "implication": "Keep production listener bound to 9090 and retire challenger 6666.",
            "tags": ["deploy", "port-reconciled"]
        })),
    )
    .await
    .expect("3-tool agent remember(supersedes=[chall_2]) must succeed without curate");
    assert!(
        agent_resolution.get("nodeId").is_some(),
        "{agent_resolution}"
    );

    let post_supersede = audit_stop_output(storage, "test", &held, &[], &[], "test");
    assert!(
        !post_supersede
            .iter()
            .any(|r| r.contains("[FOCUSING-TANGLE]")),
        "3-tool remember(supersedes=[...]) must clear [FOCUSING-TANGLE] without deadlock: {post_supersede:?}"
    );
}

#[test]
fn focusing_blocks_supersedes_receipt_fraud_enforces_quota_priority_and_detects_reopened_fix() {
    use vestige_mcp::cognitive_kernel::build_focusing_inventory;

    let dir = tempdir().expect("tempdir");
    let storage_arc = open_test_store(dir.path());
    let storage = storage_arc.as_ref();

    // 1. Seed an older unclosed repeated failure + OVERDUE stop debt.
    let old_fail_1 = save_raw(
        storage,
        "OP-001 blocked unverified deploy command (attempt 1)",
        "note",
        &["reflex-failure", "fail-quota-test", "OVERDUE"],
    );
    let _old_fail_2 = save_raw(
        storage,
        "OP-001 blocked unverified deploy command (attempt 2)",
        "note",
        &["reflex-failure", "fail-quota-test"],
    );

    // 2. Unverified decision trying to fake a receipt via `supersedes` + outgoing `evidence_of`.
    let old_note = save_raw(storage, "Historical baseline note", "note", &["baseline"]);
    let fake_decision = save_raw(
        storage,
        "Hallucinated decision claiming settled without witness receipt",
        "decision",
        &["speculative"],
    );
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: fake_decision.clone(),
            target_id: old_note.clone(),
            strength: 1.0,
            link_type: "supersedes".to_string(),
            created_at: chrono::Utc::now(),
            last_activated: chrono::Utc::now(),
            activation_count: 1,
        })
        .expect("supersedes edge");
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: fake_decision.clone(),
            target_id: old_fail_1.clone(),
            strength: 1.0,
            link_type: "evidence_of".to_string(),
            created_at: chrono::Utc::now(),
            last_activated: chrono::Utc::now(),
            activation_count: 1,
        })
        .expect("outgoing evidence_of edge");

    // 3. Add 25 newer verified pinned rules to prove quota starvation cannot hide older stoppages.
    for idx in 0..25 {
        let _ = save_raw(
            storage,
            &format!("Verified standing policy rule #{idx}"),
            "rule",
            &["pinned", "verified"],
        );
    }

    let inv = build_focusing_inventory(storage, Some("user"), 8).expect("focusing inventory");
    assert_eq!(
        inv["expSummary"]["structureBoundLoopCount"], 2,
        "25 newer rules must never starve older repeated failures out of expSummary: {inv}"
    );
    assert!(
        inv["expSummary"]["prematureClosureCount"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "unverified decision with supersedes + outgoing evidence_of must register prematureClosureRisk: {inv}"
    );
    assert!(
        inv["expSummary"]["enforcementGapCount"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "unverified decision while OVERDUE stop debt is open must flag enforcementGapCount: {inv}"
    );
    assert!(
        inv["expSummary"]["deepeningQueue"]
            .as_array()
            .expect("deepeningQueue")
            .iter()
            .any(|item| item["handle"] == fake_decision
                && item["prematureClosureRisk"] == true
                && item["enforcementGapRisk"] == true),
        "fake_decision must appear in deepeningQueue, never Stage6FeltShift: {inv}"
    );

    // 4. Test Strata's real `closed_by` orientation + `reopened` regression falsification.
    let fix_dir = tempdir().expect("fix tempdir");
    let fix_store = open_test_store(fix_dir.path());
    let fs = fix_store.as_ref();
    let f_id = save_raw(fs, "Initial crash on parser", "note", &["fail-parser-1"]);
    let fix_id = save_raw(fs, "Fixed parser bounds check", "decision", &["parser"]);
    // Strata persists `remember(node=fix, links=[{kind:"closes", to:fail}])` as `fail -closed_by-> fix`.
    fs.save_connection(&vestige_core::ConnectionRecord {
        source_id: f_id.clone(),
        target_id: fix_id.clone(),
        strength: 1.0,
        link_type: "closed_by".to_string(),
        created_at: chrono::Utc::now(),
        last_activated: chrono::Utc::now(),
        activation_count: 1,
    })
    .expect("closed_by edge");

    let closed_inv = build_focusing_inventory(fs, Some("user"), 8).expect("closed inventory");
    assert_eq!(closed_inv["clearingSpace"]["total_unresolved"], 0);
    assert_eq!(
        closed_inv["expSummary"]["prematureClosureCount"], 0,
        "fix closing a failure via Strata closed_by edge earns real receipt without needing verified tag: {closed_inv}"
    );
    assert!(
        closed_inv["expSummary"]["focusingAlphaCount"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "{closed_inv}"
    );

    // Reopen regression: `reg -reopened-> fix_id` falsifies the earlier Felt Shift!
    let reg_id = save_raw(
        fs,
        "Parser crashed again on empty UTF-8 slice",
        "note",
        &["parser"],
    );
    fs.save_connection(&vestige_core::ConnectionRecord {
        source_id: reg_id.clone(),
        target_id: fix_id.clone(),
        strength: 1.0,
        link_type: "reopened".to_string(),
        created_at: chrono::Utc::now(),
        last_activated: chrono::Utc::now(),
        activation_count: 1,
    })
    .expect("reopened edge");

    let reg_inv = build_focusing_inventory(fs, Some("user"), 8).expect("reopened inventory");
    let reg_parked = reg_inv["clearingSpace"]["parked"]
        .as_array()
        .expect("parked");
    assert!(
        reg_parked.iter().any(|p| p["handle"] == reg_id
            && p["kind"] == "stopped_process"
            && p["repeat_count"] == 2),
        "reopened regression must surface as stopped_process with repeat_count >= 2: {reg_inv}"
    );
    assert!(
        reg_parked
            .iter()
            .any(|p| p["handle"] == fix_id && p["kind"] == "open_felt_crux"),
        "falsified fix must resurface as open_felt_crux after reopened edge: {reg_inv}"
    );
    assert_eq!(
        reg_inv["expSummary"]["focusingAlphaCount"], 0,
        "reopened regression must revoke focusingAlphaCount on falsified fix: {reg_inv}"
    );
}
