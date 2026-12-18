use std::collections::{BTreeMap, BTreeSet};

use vestige_core::cognitive::v9_phenomenology::{
    AffordanceMask, ApertureTier, MaximalGripAperture, ProtentionalEnvelope,
    ZuhandenBreakdownRouter,
};
use vestige_core::cognitive::v10_cybernetics::{
    AshbyUltrastableRegulator, BernsteinDofGovernor, DofPhase, EssentialVariables,
    FROZEN_MAX_FILES_ALLOWED, RELEASED_MAX_FILES_ALLOWED,
};
use vestige_core::cognitive::v11_activity::{
    AcceptorVerdict, ActeDeTriomphe, ActionResultAcceptor, DangerCoStimulator, DangerSignals,
    EfferenceDiffIsolator, GalperinObaCard, JanetFixedIdeaLiquidator, ObaStage,
    OvsiankinaResumeQuarantine, OvsiankinaSnapshot, ResumeVerdict,
};
use vestige_core::cognitive::{CognitiveDecision, CognitiveSuiteInput, evaluate_cognitive_suite};

#[test]
fn v9_phenomenology_protention_withdrawal_grip_and_affordances_enforce_boundaries() {
    let env = ProtentionalEnvelope::new(2, 65_536, 1);
    let false_green = env.evaluate(0, 0, b"test result: ok. 0 passed; 0 failed", 1);
    assert!(false_green.ruptured);
    assert_eq!(false_green.reason, "vacuous_zero_tests_executed");

    let real_green = env.evaluate(
        0,
        4,
        b"running 4 tests: beta_alpha_gamma_delta_verify ok 0.01s",
        1,
    );
    assert!(!real_green.ruptured);

    // FP-59: `pytest -q` / `cargo test -q` dot output `"......."` and multi-crate output with
    // one binary/doctest printing `0 passed; 0 failed` alongside 240 passing tests must NEVER rupture!
    let quiet_dots = env.evaluate(0, 24, b"........................", 1);
    assert!(
        !quiet_dots.ruptured,
        "quiet dot output ruptured: {}",
        quiet_dots.reason
    );
    let mixed_workspace = env.evaluate(
        0,
        240,
        b"test result: ok. 240 passed; 0 failed\nDoc-tests: test result: ok. 0 passed; 0 failed",
        1,
    );
    assert!(
        !mixed_workspace.ruptured,
        "workspace doctest 0 passed alongside 240 passed ruptured: {}",
        mixed_workspace.reason
    );

    assert_eq!(ZuhandenBreakdownRouter::advisory_token_budget(0, 0, 0), 0);
    assert!(ZuhandenBreakdownRouter::advisory_token_budget(1, 0, 0) >= 64);
    assert_eq!(
        ZuhandenBreakdownRouter::route(true, false, false).1,
        "causal_walk"
    );
    assert_eq!(
        ZuhandenBreakdownRouter::route(false, true, false).1,
        "recall"
    );
    assert_eq!(
        ZuhandenBreakdownRouter::route(false, false, true).1,
        "curate_or_reroute"
    );

    let leaf = MaximalGripAperture::build_envelope("crates/core/leaf.rs", 10_000, 1, false, false);
    assert_eq!(leaf.aperture, ApertureTier::TightLeaf);
    assert!(leaf.write_unlocked);

    let hub_locked =
        MaximalGripAperture::build_envelope("crates/core/hub.rs", 150_000, 10, false, false);
    assert_eq!(hub_locked.aperture, ApertureTier::WideHub);
    assert!(!hub_locked.write_unlocked);

    let fenced = AffordanceMask::project(true, false, false);
    assert!(fenced.can_read && fenced.can_walk && !fenced.can_edit);
    let proved = AffordanceMask::project(true, true, false);
    assert!(proved.can_edit && proved.can_commit);
}

#[test]
fn v10_cybernetics_bernstein_dof_and_ashby_ultrastable_regulate_deterministically() {
    let mut gov = BernsteinDofGovernor::new(3);
    assert_eq!(gov.state_for("mod_a").phase, DofPhase::Frozen);
    assert_eq!(
        gov.state_for("mod_a").max_files_allowed,
        FROZEN_MAX_FILES_ALLOWED
    );
    assert!(
        gov.permits_file_count("mod_a", 4),
        "paired .h/.cpp + test <= 4 files permitted"
    );
    gov.record_outcome("mod_a", true);
    gov.record_outcome("mod_a", true);
    let released = gov.record_outcome("mod_a", true);
    assert_eq!(released.phase, DofPhase::Released);
    assert_eq!(released.max_files_allowed, RELEASED_MAX_FILES_ALLOWED);
    let snapped = gov.record_outcome("mod_a", false);
    assert_eq!(snapped.phase, DofPhase::Frozen);
    assert_eq!(snapped.max_files_allowed, FROZEN_MAX_FILES_ALLOWED);

    let mut ashby = AshbyUltrastableRegulator::new();
    let (p0, changed0) = ashby.evaluate(EssentialVariables {
        gate_thrash_q16: 5_000,
        handle_entropy_q16: 100_000,
        turns_to_green_q16: 65_536,
    });
    assert!(!changed0);
    assert_eq!(p0.lattice_level, 0);

    let (p1, changed1) = ashby.evaluate(EssentialVariables {
        gate_thrash_q16: 35_000,
        handle_entropy_q16: 100_000,
        turns_to_green_q16: 65_536,
    });
    assert!(changed1);
    assert_eq!(p1.lattice_level, 1);

    // FP-62: V10-02 steps down cleanly on recovery.
    let (p_rec, stepped_down) = ashby.evaluate(EssentialVariables {
        gate_thrash_q16: 5_000,
        handle_entropy_q16: 100_000,
        turns_to_green_q16: 65_536,
    });
    assert!(stepped_down);
    assert_eq!(p_rec.lattice_level, 0);
}

#[test]
fn v11_activity_theory_resume_acceptor_reafference_danger_galperin_and_janet_hold() {
    let mut snap_files = BTreeMap::new();
    snap_files.insert("src/a.rs".to_string(), [1_u8; 32]);
    let snap = OvsiankinaSnapshot {
        head_sha: "abc1234".to_string(),
        file_digests: snap_files.clone(),
        unresolved_failures: Vec::new(),
    };
    assert_eq!(
        OvsiankinaResumeQuarantine::verify_resume(&snap, "abc1234", &snap_files),
        ResumeVerdict::Clean
    );
    snap_files.insert("src/a.rs".to_string(), [2_u8; 32]);
    assert!(matches!(
        OvsiankinaResumeQuarantine::verify_resume(&snap, "abc1234", &snap_files),
        ResumeVerdict::Quarantined { .. }
    ));

    let acc = ActionResultAcceptor {
        min_tests: 2,
        expected_exit: 0,
        min_entropy_q16: 32_768,
    };
    assert_eq!(
        acc.verify_afference(0, 0, b"ok"),
        AcceptorVerdict::OrientingLock
    );
    assert_eq!(
        acc.verify_afference(0, 3, b"..."),
        AcceptorVerdict::Confirmed
    );

    let declared = BTreeSet::from(["src/a.rs".to_string()]);
    let pre = BTreeMap::from([
        ("src/a.rs".to_string(), [1_u8; 32]),
        ("Cargo.lock".to_string(), [5_u8; 32]),
    ]);
    let post = BTreeMap::from([
        ("src/a.rs".to_string(), [2_u8; 32]),
        ("Cargo.lock".to_string(), [6_u8; 32]),
    ]);
    let diff = EfferenceDiffIsolator::subtract(&declared, &pre, &post);
    assert_eq!(diff.intended_files, vec!["src/a.rs"]);
    assert_eq!(diff.collateral_exafference, vec!["Cargo.lock"]);

    assert!(!DangerCoStimulator::evaluate(true, &DangerSignals::default()).revoked);
    // FP-60: A single open failure (`unclosed_failure_burst == 1`) must NOT block the edit needed to fix it!
    assert!(
        !DangerCoStimulator::evaluate(
            true,
            &DangerSignals {
                unclosed_failure_burst: 1,
                ..DangerSignals::default()
            }
        )
        .revoked
    );
    assert!(
        DangerCoStimulator::evaluate(
            true,
            &DangerSignals {
                assertion_drop: true,
                ..DangerSignals::default()
            }
        )
        .revoked
    );

    let mut card = GalperinObaCard::new("law:fence".to_string(), 2);
    assert_eq!(card.record_verification(true), ObaStage::MaterializedCard);
    assert_eq!(card.record_verification(true), ObaStage::AbbreviatedO1Rule);
    assert_eq!(card.record_verification(false), ObaStage::MaterializedCard);

    let mut janet = JanetFixedIdeaLiquidator::new();
    janet.observe_failure("e0502_borrow");
    assert!(janet.liquidate(None).is_err());
    assert_eq!(janet.active_count(), 1);
    assert!(
        janet
            .liquidate(Some(&ActeDeTriomphe {
                tree_digest: [9_u8; 32],
                passed_assertions: 4,
                failure_signature: "e0502_borrow".to_string(),
            }))
            .is_ok()
    );
    assert_eq!(janet.active_count(), 0);

    let report = evaluate_cognitive_suite(&CognitiveSuiteInput {
        expected_min_tests: 2,
        executed_tests: 0,
        exit_code: 0,
        stdout: b"0 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 1,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: true,
        falsified_streak: 3,
    });
    assert_eq!(report.highest_decision, CognitiveDecision::Block);
    assert!(report.receipts.len() >= 3);

    // FP-60: Focused single-test run (`executed_tests = 1` vs `expected_min_tests = 200`),
    // `open_failures = 1`, `target_out_degree = 10` with 0 drift (or `has_walk_proof = true`)
    // must Allow edits cleanly with 0 deadlock!
    let focused_fix_edit = evaluate_cognitive_suite(&CognitiveSuiteInput {
        expected_min_tests: 200,
        executed_tests: 1,
        exit_code: 0,
        stdout: b".".to_vec(),
        open_failures: 1,
        drifted_fences: 2,
        target_out_degree: 10,
        has_walk_proof: true,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert_eq!(focused_fix_edit.highest_decision, CognitiveDecision::Allow);

    // Audit regression: 10 passed; 0 failed must not false-trigger vacuous "0 passed; 0 failed".
    let env_ten = ProtentionalEnvelope::new(2, 65_536, 1);
    let ten_ok = env_ten.evaluate(
        0,
        10,
        b"test result: ok. 10 passed; 0 failed; alpha beta gamma",
        1,
    );
    assert!(
        !ten_ok.ruptured,
        "10 passed misclassified: {}",
        ten_ok.reason
    );

    // Audit regression: int_log2_q16 must not overflow u64 for values >= 2^48.
    let huge_log = vestige_core::cognitive::int_log2_q16((1_u64 << 50) + (1_u64 << 49));
    assert!(huge_log > (50_u64 << 16));

    // Audit regression: quarantined low-degree file still emits V9-04 Quarantine.
    let low_deg_q = evaluate_cognitive_suite(&CognitiveSuiteInput {
        expected_min_tests: 1,
        executed_tests: 2,
        exit_code: 0,
        stdout: b"ok beta gamma delta verified 2 tests passed".to_vec(),
        open_failures: 0,
        drifted_fences: 0,
        target_out_degree: 2,
        has_walk_proof: true,
        signal2_damage_active: false,
        falsified_streak: 3,
    });
    assert_eq!(low_deg_q.highest_decision, CognitiveDecision::Quarantine);
}
