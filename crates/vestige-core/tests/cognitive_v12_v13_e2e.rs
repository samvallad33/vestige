use std::collections::{BTreeMap, BTreeSet};

use vestige_core::cognitive::v12_ecology::{
    BartlettAnomalyPin, BehaviorSettingSynomorph, BehaviorZone, DistinctiveFeatureDifferentiator,
    DunckerRoleUnfixer, GoldsteinMilieuGovernor, OrthogeneticDiffAuditor, UmweltSignExtinguisher,
};
use vestige_core::cognitive::v13_boundaries::{
    BatesonDoubleBindSolver, BerlyneExplorationGate, ChoicePointVteSimulator, EthologyVerdict,
    ExplorationKind, PicoeconomicPrecedentBundler, RasmussenBoundaryMonitor, SafetyMarginVector,
    TinbergenEthologyGuard, WeickDropToolsReset,
};

#[test]
fn v12_ecology_milieu_synomorph_umwelt_differentiator_ortho_duncker_and_bartlett_hold() {
    let mut milieu = GoldsteinMilieuGovernor::new();
    assert!(milieu.permits_edit("crates/a.rs"));
    milieu.record_failure("crates/b.rs", "crates/root.rs");
    milieu.record_failure("crates/c.rs", "crates/root.rs");
    let st = milieu.record_failure("crates/d.rs", "crates/root.rs");
    assert!(st.catastrophic_reaction);
    assert!(milieu.permits_edit("crates/root.rs"));
    assert!(!milieu.permits_edit("crates/b.rs"));
    milieu.record_green_recovery();
    assert!(milieu.permits_edit("crates/b.rs"));

    assert_eq!(
        BehaviorSettingSynomorph::classify_path("crates/vestige-hook/src/main.rs"),
        BehaviorZone::SecurityGate
    );
    assert!(
        BehaviorSettingSynomorph::verify_program("crates/vestige-hook/src/main.rs", false, false)
            .is_err()
    );
    assert!(
        BehaviorSettingSynomorph::verify_program("crates/vestige-hook/src/main.rs", true, true)
            .is_ok()
    );
    // FP-62: `docs/` and `.md` paths never trigger `Migrations` / `SecurityGate` vetoes!
    assert_eq!(
        BehaviorSettingSynomorph::classify_path("docs/migrations/guide.md"),
        BehaviorZone::GeneralCode
    );
    assert!(
        BehaviorSettingSynomorph::verify_program("docs/migrations/guide.md", false, false).is_ok()
    );

    let mut umwelt = UmweltSignExtinguisher::new();
    umwelt.extinguish("fail-op004", [4_u8; 32]);
    let filtered = umwelt.filter_packet(&["fail-op004".to_string(), "mem-other".to_string()]);
    assert_eq!(filtered, vec!["mem-other"]);
    umwelt.reopen("fail-op004");
    assert_eq!(umwelt.filter_packet(&["fail-op004".to_string()]).len(), 1);

    let fa = BTreeMap::from([
        ("OP-004".to_string(), 90_000),
        ("shared".to_string(), 10_000),
    ]);
    let fb = BTreeMap::from([
        ("OP-005".to_string(), 95_000),
        ("shared".to_string(), 10_000),
    ]);
    let sep = DistinctiveFeatureDifferentiator::differentiate(&fa, &fb, 2);
    assert_eq!(sep.only_in_a, vec!["OP-004"]);
    assert_eq!(sep.only_in_b, vec!["OP-005"]);

    let ortho = OrthogeneticDiffAuditor::audit(
        &[
            "crates/vestige-hook/src/main.rs".to_string(),
            "apps/dashboard/foo.svelte".to_string(),
            "README.md".to_string(),
        ],
        &[],
        1,
    );
    assert!(ortho.syncretic_fusion_detected);
    assert_eq!(ortho.component_count, 3);

    let stalled = BTreeSet::from(["lock:chain".to_string(), "blake3:tail".to_string()]);
    let analogues = DunckerRoleUnfixer::find_analogues(
        &stalled,
        &[(
            "crates/strata/src/log.rs".to_string(),
            BTreeSet::from(["lock:chain".to_string(), "blake3:tail".to_string()]),
        )],
        2,
    );
    assert_eq!(
        analogues.first().map(|a| a.handle.as_str()),
        Some("crates/strata/src/log.rs")
    );

    let pins = BartlettAnomalyPin::extract_pins(
        "OP-004 blocked 78dde8db9ec34631 in crates/strata/src/log.rs",
    );
    assert!(
        BartlettAnomalyPin::verify_conservation(
            &pins,
            "Fixed OP-004 78dde8db9ec34631 at crates/strata/src/log.rs"
        )
        .is_ok()
    );
    assert!(BartlettAnomalyPin::verify_conservation(&pins, "Cleaned up git push error").is_err());

    // FP-62: Standard technical tokens & small hex literals are excluded from V12-07 anomaly pins.
    let no_fp_pins = BartlettAnomalyPin::extract_pins(
        "Updated CI/CD and/or Ed25519 SHA-256 UTF-8 0xdeadbeef deadbeef cafebabe",
    );
    assert!(
        no_fp_pins.is_empty(),
        "standard technical tokens must not be pinned: {no_fp_pins:?}"
    );
}

#[test]
fn v13_boundaries_berlyne_tolman_tinbergen_bateson_pico_weick_and_rasmussen_hold() {
    let mut berlyne = BerlyneExplorationGate::new(BTreeSet::from(["src/conflict.rs".to_string()]));
    assert_eq!(
        berlyne.admit_read("src/conflict.rs", 1).unwrap(),
        ExplorationKind::SpecificEpistemic
    );
    assert_eq!(
        berlyne.admit_read("src/noise1.rs", 1).unwrap(),
        ExplorationKind::Diversive
    );
    assert!(berlyne.admit_read("src/noise2.rs", 1).is_err());

    let mut tolman = ChoicePointVteSimulator::new();
    for i in 0..5 {
        tolman.record_co_touch("src/hub.rs", &format!("src/caller_{i}.rs"));
    }
    assert!(
        tolman
            .check_choice_point("src/hub.rs", 4, false)
            .vte_pause_required
    );
    assert!(
        !tolman
            .check_choice_point("src/hub.rs", 4, true)
            .vte_pause_required
    );
    assert!(
        !tolman
            .check_choice_point("src/caller_0.rs", 4, false)
            .vte_pause_required
    );

    assert_eq!(
        TinbergenEthologyGuard::inspect(10, 6, false, false, true, false),
        EthologyVerdict::SupernormalDecoyBlocked
    );
    assert_eq!(
        TinbergenEthologyGuard::inspect(10, 10, false, true, false, true),
        EthologyVerdict::DisplacementActivityBlocked
    );
    assert_eq!(
        TinbergenEthologyGuard::inspect(10, 10, false, true, true, false),
        EthologyVerdict::GenuineAction
    );

    let db = BatesonDoubleBindSolver::analyze(0b0011, 0b1100, 0b1111, 3);
    assert!(db.double_bind_detected);
    assert!(db.schismogenesis_damped);

    let mut pico = PicoeconomicPrecedentBundler::new();
    let (cnt1, ttl1) = pico.record_exception("OP-005", "crates/vestige-mcp", 1600);
    let (cnt2, ttl2) = pico.record_exception("OP-005", "crates/vestige-mcp", 1600);
    assert_eq!((cnt1, cnt2), (1, 2));
    assert!(ttl2 < ttl1);

    let weick = WeickDropToolsReset::evaluate(3, 5, 250);
    assert!(weick.reset_required);
    assert!(!weick.safe_action.contains("--hard"));

    let drift = RasmussenBoundaryMonitor::evaluate_drift(&[
        SafetyMarginVector {
            assertion_density_q16: 65_536,
            coupling_fanout_q16: 65_536,
            hook_p99_us: 400,
        },
        SafetyMarginVector {
            assertion_density_q16: 32_768,
            coupling_fanout_q16: 131_072,
            hook_p99_us: 1_550,
        },
    ]);
    assert!(drift.counter_gradient_required);
    assert!(drift.assertion_slope_q16 < 0);

    // FP-62: 20ms (`20_000us <= 50_000us`) OS jitter without assertion erosion must NOT trigger V13-07.
    let jitter_ok = RasmussenBoundaryMonitor::evaluate_drift(&[
        SafetyMarginVector {
            assertion_density_q16: 65_536,
            coupling_fanout_q16: 65_536,
            hook_p99_us: 1_000,
        },
        SafetyMarginVector {
            assertion_density_q16: 65_536,
            coupling_fanout_q16: 65_536,
            hook_p99_us: 21_000,
        },
    ]);
    assert!(!jitter_ok.counter_gradient_required);

    // Audit regression: WeickDropToolsReset is monotonic on clean (3, 0, 0) vs dirty workspaces.
    assert!(!WeickDropToolsReset::evaluate(3, 0, 0).reset_required);
    assert!(!WeickDropToolsReset::evaluate(3, 1, 50).reset_required);
    assert!(WeickDropToolsReset::evaluate(5, 0, 0).reset_required);

    // Audit regression: Bateson 3-way deadlock attributes all 3 planes when all pairs overlap.
    let three_way = BatesonDoubleBindSolver::analyze(0b0011, 0b0101, 0b0110, 0);
    assert!(three_way.double_bind_detected);
    assert_eq!(three_way.conflicting_planes.len(), 3);
}
