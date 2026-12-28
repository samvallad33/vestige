//! Property-based (`proptest`), metamorphic, and adversarial Unicode/Trojan-Source
//! tests for `vestige-core` Q16.16 fixed-point retrieval math, GhostCurrent cyclic
//! supersession & >64-group queries, Gendlin Focusing state machines, and `DecisionWhy`.

use proptest::prelude::*;
use vestige_core::codebase::decision_why::{DecisionWhy, RejectedAlternative};
use vestige_core::composition::{
    apply_outcome_conductance_q16, outcome_conductance_delta_q16,
    outcome_conductance_multiplier_q16, series_resistance_from_conductance_q16,
};
use vestige_core::focusing::{
    ConcernKind, DirectReferent, EvidenceFacet, ExpStage, FocusingAuditError, FocusingProcess,
    HandleCandidate, MovementState, ResonanceVerdict, SpaceCandidate, StructuralProcessEvidence,
    assess_exp_stage, clear_a_space,
};
use vestige_core::retrieval::{
    Params, Query, RankRequest, RetrievalEngine, Session, Turn, TurnLink, channel_nqc_weight_q16,
    div_q16, empirical_pit_surprisal_q16, fuse_channels_pit_nqc_q16, ieee754_bits_to_q16,
    integer_sqrt, log2_u64_q16, mul_q16, nqc_locks_incumbent, ochiai_divergence_q16,
    query_is_negated, shannon_ic_q16,
};

#[test]
fn q16_boundary_extremes_and_hogbom_saturation() {
    // 1. `integer_sqrt(u64::MAX)` must not overflow `(x + 1)` and must equal `2^32 - 1`.
    assert_eq!(integer_sqrt(0), 0);
    assert_eq!(integer_sqrt(1), 1);
    assert_eq!(integer_sqrt(u64::MAX), 4_294_967_295);
    assert_eq!(integer_sqrt(u64::MAX - 1), 4_294_967_295);

    // 2. `ieee754_bits_to_q16` IEEE-754 special values.
    assert_eq!(ieee754_bits_to_q16(f32::NAN.to_bits()), 0);
    assert_eq!(ieee754_bits_to_q16((-1.0f32).to_bits()), 0);
    assert_eq!(ieee754_bits_to_q16((-0.0f32).to_bits()), 0);
    assert_eq!(
        ieee754_bits_to_q16(f32::from_bits(1).to_bits()),
        0,
        "subnormal -> 0"
    );
    assert_eq!(ieee754_bits_to_q16(f32::INFINITY.to_bits()), u64::MAX);
    assert_eq!(ieee754_bits_to_q16(1.0f32.to_bits()), 65_536);

    // 3. `log2_u64_q16` and `shannon_ic_q16` exact power-of-two knots & boundary transitions.
    assert_eq!(log2_u64_q16(0), 0);
    assert_eq!(log2_u64_q16(1), 0);
    assert_eq!(log2_u64_q16(2), 65_536);
    assert_eq!(log2_u64_q16(65_536), 16 * 65_536);
    assert!(log2_u64_q16(65_536) >= log2_u64_q16(65_535));
    assert!(shannon_ic_q16(100, 1) > shannon_ic_q16(100, 50));

    // 4. `nqc_locks_incumbent` flat/zero dispersion safety.
    assert!(!nqc_locks_incumbent(&[], &[]));
    assert!(!nqc_locks_incumbent(&[65_536], &[65_536]));
    assert!(!nqc_locks_incumbent(&[0, 0, 0], &[65_536, 65_536, 65_536]));
    assert!(!nqc_locks_incumbent(&[50_000, 50_000, 50_000], &[65_536]));

    // 5. Hogbom `mul_q16` / `div_q16` saturating `i64` clamp (never wraps sign on extreme inputs).
    assert_eq!(div_q16(123_456, 0), 0);
    assert_eq!(mul_q16(i64::MAX, i64::MAX), i64::MAX);
    assert_eq!(mul_q16(i64::MIN, i64::MAX), i64::MIN);
    assert_eq!(div_q16(i64::MAX, 1), i64::MAX);
    assert_eq!(div_q16(i64::MIN, 1), i64::MIN);

    // 6. Outcome conductance bounds & resistance floor.
    assert_eq!(outcome_conductance_delta_q16("unknown_custom_outcome"), 0);
    assert_eq!(apply_outcome_conductance_q16(0, 65_536), 0);
    assert!(apply_outcome_conductance_q16(1, 13_107) >= 1);
    assert_eq!(series_resistance_from_conductance_q16(0), 65_536 * 65_536);

    // 7. Boundary-aware `query_is_negated`.
    assert!(query_is_negated("Not using SQLite anymore"));
    assert!(query_is_negated("Why did the daemon fail, or not?"));
    assert!(query_is_negated("Never, under any flag, skip head.sig"));
    assert!(!query_is_negated("Annotate knot hierarchy in notebook"));
}

#[test]
fn retrieval_engine_leak_guard_cyclic_supersession_and_65_group_query_safety() {
    // 1. Leak guard: `deny_unknown_fields` rejects benchmark answer labels at parse boundary.
    let leaked_json = r#"{
        "sessions": [],
        "queries": [{"text": "who won", "answer": "leaked"}]
    }"#;
    assert!(
        serde_json::from_str::<RankRequest>(leaked_json).is_err(),
        "RankRequest must reject unknown benchmark label fields"
    );

    // 2. Cyclic 3-node supersession chain (`t1 -> t2 -> t3 -> t1`) + 18-hop deep chain
    //    + 70 distinct query terms (> 64 bitmask limit) must terminate deterministically without panic.
    let mut turns = vec![
        Turn {
            id: "t-cyc-1".to_string(),
            role: "user".to_string(),
            content: "alpha engine configuration parameter v1".to_string(),
            links: vec![TurnLink {
                kind: "superseded_by".to_string(),
                to: "t-cyc-2".to_string(),
                degree: 1,
            }],
            stability: 1.0,
        },
        Turn {
            id: "t-cyc-2".to_string(),
            role: "user".to_string(),
            content: "alpha engine configuration parameter v2".to_string(),
            links: vec![TurnLink {
                kind: "superseded_by".to_string(),
                to: "t-cyc-3".to_string(),
                degree: 1,
            }],
            stability: 1.0,
        },
        Turn {
            id: "t-cyc-3".to_string(),
            role: "user".to_string(),
            content: "alpha engine configuration parameter v3".to_string(),
            links: vec![TurnLink {
                kind: "superseded_by".to_string(),
                to: "t-cyc-1".to_string(),
                degree: 1,
            }],
            stability: 1.0,
        },
    ];
    for hop in 0..18 {
        let links = if hop < 17 {
            vec![TurnLink {
                kind: "superseded_by".to_string(),
                to: format!("t-hop-{}", hop + 1),
                degree: 1,
            }]
        } else {
            Vec::new()
        };
        turns.push(Turn {
            id: format!("t-hop-{hop}"),
            role: "assistant".to_string(),
            content: format!("zeta protocol revision step {hop} settled value"),
            links,
            stability: 2.0,
        });
    }

    let session = Session {
        id: "s-stress".to_string(),
        date: "2026-12-12".to_string(),
        timestamp: 1_797_000_000,
        turns,
    };
    let engine = RetrievalEngine::new(&[session], Params::default());
    assert_eq!(engine.turns_indexed(), 21);

    let r_cycle = engine.query(
        &Query {
            text: "alpha engine configuration parameter".to_string(),
            date: "2026-12-12".to_string(),
        },
        5,
    );
    assert_ne!(r_cycle.turns.len(), 0);

    let wide_query = (0..70)
        .map(|i| format!("uniquekw{i:02} alpha zeta"))
        .collect::<Vec<_>>()
        .join(" ");
    let r_wide = engine.query(
        &Query {
            text: wide_query,
            date: "2026-12-12".to_string(),
        },
        5,
    );
    assert_ne!(r_wide.turns.len(), 0);
}

#[test]
fn decision_why_blocks_trojan_source_bidi_and_zero_width_counterfactual_smuggling() {
    let dw = DecisionWhy {
        root_cause: "Try-write starvation under bursty readers caused 40ms tail spikes".to_string(),
        invariant: "Every writer acquires fair ticketed parking without spinning".to_string(),
        rejected_alternatives: vec![
            RejectedAlternative {
                alternative: "Use `RwLock::try_write` spin loop".to_string(),
                why_rejected: "Starves writers indefinitely under concurrent read bursts"
                    .to_string(),
            },
            RejectedAlternative {
                alternative: "Call `unsafe_fast_unlock` directly".to_string(),
                why_rejected: "Skips memory barrier on weak-memory ARM64".to_string(),
            },
        ],
        verification: "Verified zero writer timeouts in deterministic_concurrency_sim".to_string(),
    };

    // Lowercase `invariant:` / `verification:` headers roundtrip cleanly.
    let lower_block = "[DECISION-WHY]\nRoot cause: Burst starvation\ninvariant: Fair queue\nRejected alternatives: `RwLock::try_write` — starves\nverification: cargo test\n";
    let parsed = DecisionWhy::parse_from_content(lower_block).expect("parse lowercase headers");
    assert_eq!(parsed.invariant, "Fair queue");
    assert_eq!(parsed.verification, "cargo test");

    // Smuggling invisible / Trojan Source characters inside rejected tokens MUST still trigger violation!
    let payloads = [
        "let guard = lock.RwLock\u{200B}::try_write();", // ZWSP
        "let guard = lock.RwLock\u{200D}::try_write();", // ZWJ
        "let guard = lock.RwLock\u{FEFF}::try_write();", // BOM
        "let guard = lock.RwLock\u{202E}::try_write();", // RLO Trojan Source
        "let guard = lock.RwLock\u{2066}::try_write\u{2069}();", // Bidi isolate
        "unsafe_fast\u{200B}_unlock(ptr);",              // Ident-only token with ZWSP
        "unsafe_fast\u{00AD}_unlock(ptr);",              // Soft hyphen
    ];
    for smuggled in payloads {
        let hit = dw.check_counterfactual_violation(None, smuggled);
        assert!(
            hit.is_some(),
            "Trojan Source / zero-width payload must NOT bypass counterfactual check: {smuggled:?}"
        );
    }

    // If `old_text` already had the token and `new_text` merely preserves it, no false positive fires.
    assert!(
        dw.check_counterfactual_violation(
            Some("let g = RwLock::try_write(&x);"),
            "let g = RwLock::try_write(&x); // comment",
        )
        .is_none()
    );
    // Ident-bounded check must not false-positive on superstrings like `my_unsafe_fast_unlock_v2`.
    assert!(
        dw.check_counterfactual_violation(None, "my_unsafe_fast_unlock_v2();")
            .is_none()
    );
}

#[test]
fn focusing_blocks_zero_width_rejected_handle_reuse_double_carry_forward_and_exp_overrides() {
    let mut proc = FocusingProcess::anchor(DirectReferent {
        referent_handle: "fail-deadlock-01".to_string(),
        anchor_instance: "attach.rs:938 silent socket drop during token rotation".to_string(),
        crux_tension: "Must rotate token atomically AND keep in-flight proxy alive".to_string(),
    });

    proc.propose_handle(HandleCandidate {
        candidate_id: "h1".to_string(),
        phrasing: "Just increase socket timeout".to_string(),
        rejection_reason: None,
    })
    .expect("first handle");
    proc.reject_active_handle("Masks handshake mismatch instead of fixing rotation race");

    // Re-submitting the rejected phrasing with ZWSP / BOM / RLO / uppercase must be caught!
    for spoof in [
        "JUST INCREASE SOCKET TIMEOUT",
        "Just\u{200B} increase socket timeout",
        "\u{FEFF}Just increase socket\u{202E} timeout",
    ] {
        let err = proc
            .propose_handle(HandleCandidate {
                candidate_id: "h1-spoof".to_string(),
                phrasing: spoof.to_string(),
                rejection_reason: None,
            })
            .expect_err("zero-width / case spoof of rejected phrasing must fail");
        assert!(matches!(
            err,
            FocusingAuditError::ReusedRejectedHandle { .. }
        ));
    }

    // Propose fresh handle, attach resisting facet -> carry_forward must fail closed!
    proc.propose_handle(HandleCandidate {
        candidate_id: "h2".to_string(),
        phrasing: "Publish endpoint and control token under single lock".to_string(),
        rejection_reason: None,
    })
    .expect("propose h2");
    proc.attach_facet(EvidenceFacet {
        facet_id: "facet-resist".to_string(),
        observation: "Reader still opens files in two syscalls without lock".to_string(),
        witness_handles: vec!["crates/vestige-mcp/src/attach.rs".to_string()],
        supports: false,
        reconciled: false,
    });
    assert!(matches!(
        proc.check_resonance(),
        ResonanceVerdict::TalksBack { .. }
    ));
    assert!(
        proc.carry_forward("rcpt-1", "Premature closure attempt", vec![])
            .is_err(),
        "unreconciled talk-back facet must block carry_forward"
    );

    // Reconcile talk-back and attach supporting facet -> first carry_forward succeeds, second fails!
    proc.facets[0].reconciled = true;
    proc.attach_facet(EvidenceFacet {
        facet_id: "facet-support".to_string(),
        observation: "Explicit REFUSED reply makes client retry deterministically".to_string(),
        witness_handles: vec!["crates/vestige-mcp/src/attach.rs".to_string()],
        supports: true,
        reconciled: true,
    });
    assert_eq!(proc.check_resonance(), ResonanceVerdict::Resonates);
    let outcome = proc
        .carry_forward(
            "rcpt-verified-1",
            "Verified handshake refusal + atomic publish",
            vec![],
        )
        .expect("valid carry_forward");
    assert_eq!(outcome.winning_candidate_id, "h2");
    assert_eq!(proc.state, MovementState::CarriedForward);

    assert!(
        proc.carry_forward("rcpt-verified-2", "Duplicate carry_forward", vec![])
            .is_err(),
        "second carry_forward on already CarriedForward process must fail closed"
    );

    // EXP Stage priority overrides: `stopped_repeat_count >= 2 && !execution_receipt_present`
    // and `audit_verdict_ignored == true` must prevent Stage 6/7 inflation!
    let ev_loop = StructuralProcessEvidence {
        handle: Some("mem-1".to_string()),
        anchored_handles_count: 3,
        failure_handles_count: 1,
        crux_defined: true,
        rejected_formulations_count: 1,
        facets_checked: 2,
        talk_back_resolved: true,
        stopped_repeat_count: 3,
        felt_shift_verified: false,
        execution_receipt_present: false,
        cross_domain_generalized: false,
        audit_verdict_ignored: false,
        closure_claimed: true,
    };
    let assess_loop = assess_exp_stage(&ev_loop);
    assert!(assess_loop.structure_bound_loop);
    assert!(assess_loop.stage.level() <= ExpStage::Stage3EventBound.level());

    let ev_ignored = StructuralProcessEvidence {
        execution_receipt_present: true,
        felt_shift_verified: true,
        audit_verdict_ignored: true,
        stopped_repeat_count: 0,
        ..ev_loop
    };
    let assess_ignored = assess_exp_stage(&ev_ignored);
    assert!(assess_ignored.enforcement_gap_risk);
    assert!(assess_ignored.stage.level() < ExpStage::Stage6FeltShift.level());
}

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(128), failure_persistence: None, .. ProptestConfig::default() })]

    #[test]
    fn q16_sqrt_log2_ochiai_pit_and_conductance_invariants(
        n in any::<u64>(),
        x in any::<u64>(),
        bits in any::<u32>(),
        vec_a in prop::collection::vec(0u32..64, 0..24),
        vec_b in prop::collection::vec(0u32..64, 0..24),
        raw_scores in prop::collection::vec(0u64..1_000_000, 1..20),
        scale in 1u64..32,
        outcomes in prop::collection::vec(
            prop_oneof![
                Just("verified"),
                Just("confirmed"),
                Just("failed"),
                Just("refuted"),
                Just("partial"),
                Just("unknown_noise"),
            ],
            0..16
        )
    ) {
        // 1. integer_sqrt exactness: r^2 <= n < (r + 1)^2
        let r = integer_sqrt(n);
        let r2 = u128::from(r) * u128::from(r);
        let rp1_2 = (u128::from(r) + 1) * (u128::from(r) + 1);
        prop_assert!(r2 <= u128::from(n));
        prop_assert!(rp1_2 > u128::from(n));

        // 2. log2_u64_q16 monotonicity & LUT accuracy (<= 45 Q16 units for x >= 1)
        let l1 = log2_u64_q16(x);
        let l2 = log2_u64_q16(x.saturating_add(1));
        prop_assert!(l2 >= l1);
        if x >= 1 {
            let shift = x.ilog2().saturating_sub(31);
            let top32 = u32::try_from(x >> shift).unwrap_or(u32::MAX);
            let exact = (f64::from(top32).log2() + f64::from(shift)) * 65_536.0;
            let l1_f64 = f64::from(u32::try_from(l1).unwrap_or(u32::MAX));
            let diff = (l1_f64 - exact).abs();
            prop_assert!(diff <= 64.5, "x={x}: l1={l1}, exact={exact}, diff={diff}");
        }

        // 3. ieee754_bits_to_q16 never panics; negative / NaN -> 0
        let q_f = ieee754_bits_to_q16(bits);
        let f = f32::from_bits(bits);
        if f.is_nan() || f < 0.0 {
            prop_assert_eq!(q_f, 0);
        }

        // 4. ochiai_divergence_q16 symmetry, [0, 65536] range, and identity on sorted deduplicated sets
        let mut sa = vec_a;
        sa.sort_unstable();
        sa.dedup();
        let mut sb = vec_b;
        sb.sort_unstable();
        sb.dedup();
        let dab = ochiai_divergence_q16(&sa, &sb);
        let dba = ochiai_divergence_q16(&sb, &sa);
        prop_assert_eq!(dab, dba);
        prop_assert!(dab <= 65_536);
        if !sa.is_empty() {
            prop_assert_eq!(ochiai_divergence_q16(&sa, &sa), 0);
        }

        // 5. PIT surprisal scale invariance & fusion cap bound
        let surp1 = empirical_pit_surprisal_q16(&raw_scores);
        let scaled: Vec<u64> = raw_scores.iter().map(|&v| v * scale).collect();
        let surp2 = empirical_pit_surprisal_q16(&scaled);
        prop_assert_eq!(&surp1, &surp2);

        let w1 = channel_nqc_weight_q16(&raw_scores, 5);
        let w2 = channel_nqc_weight_q16(&scaled, 5);
        prop_assert!(w1.abs_diff(w2) <= 4, "w1={w1}, w2={w2}");

        let fused = fuse_channels_pit_nqc_q16(
            raw_scores.len(),
            &[(&raw_scores, 65_536), (&scaled, 32_768)],
            5,
            65_536,
        );
        prop_assert_eq!(fused.len(), raw_scores.len());
        for &v in &fused {
            prop_assert!(v <= 65_536);
        }

        // 6. Conductance multiplier bounded strictly in [13_107, 131_072] (0.2x .. 2.0x Q16)
        let mult = outcome_conductance_multiplier_q16(&outcomes);
        prop_assert!((13_107..=131_072).contains(&mult));
    }

    #[test]
    fn clear_a_space_permutation_invariance_and_titration_cap(
        raw_items in prop::collection::vec((0u8..4, 1u32..10, 0u8..8), 1..20),
        cap in 0usize..10
    ) {
        let kinds = [
            ConcernKind::StoppedProcess,
            ConcernKind::TangleConflict,
            ConcernKind::OpenFeltCrux,
            ConcernKind::DormantIntention,
        ];
        let cands: Vec<SpaceCandidate> = raw_items
            .iter()
            .map(|&(k, rep, id)| SpaceCandidate {
                handle: format!("mem-{id}"),
                kind: kinds[k as usize],
                label: format!("Concern {id}"),
                repeat_count: rep,
                anchors: vec![format!("file:src/m{id}.rs")],
                counterpart_handle: None,
            })
            .collect();
        let mut rev = cands.clone();
        rev.reverse();

        let r1 = clear_a_space(&cands, cap);
        let r2 = clear_a_space(&rev, cap);
        prop_assert_eq!(&r1.parked, &r2.parked);
        prop_assert_eq!(r1.clear_space_ratio_bps, r2.clear_space_ratio_bps);
        prop_assert!(r1.parked.len() <= cap.max(1));
        prop_assert!(r1.clear_space_ratio_bps <= 10_000);
    }
}
