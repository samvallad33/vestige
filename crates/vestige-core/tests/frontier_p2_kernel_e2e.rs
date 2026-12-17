#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Phase P2 kernel E2E test assertions"
)]
//! Phase P2 Strata Kernel Unification & Determinism E2E verification suite.

use std::collections::BTreeSet;

use chrono::{Duration, Utc};
use vestige_core::causal::{
    CausalEdge, CausalGraph, CausalNode, CompletenessWatermark, FORGOTTEN_THRESHOLD_Q16,
    WalkDirection, WhyNotReason, downstream_end, evaluate_forgotten_at, upstream_end,
};
use vestige_core::codebase::{AnchorDraft, AnchorStatus, capture_anchor, verify_anchor};
use vestige_core::intention_graph::{Command, EvidenceValue, IntentionGraph};
use vestige_core::projection;
use vestige_core::retrieval::materialized_view::{
    BitemporalIntervalIndex, GroupMask, MaterializedRetrievalView, Q16_ONE, Rac1NeighborFade,
    RestoreEvent, SIF_LABILE_WINDOW_MS, SIF_PENALTY_CAP_Q16, SessionInput, SuppressionEvent,
    TensionKind, ValidityInterval, ViewDelta, ZSet, reversible_sif_factor_q16,
    sessionize_timestamps_q16,
};
use vestige_core::retrieval::utterance_is_standing_policy;

#[test]
fn materialized_view_10k_zset_and_bmw_parity() {
    let mut z: ZSet<&str> = ZSet::new();
    z.insert("alpha", 3);
    z.insert("alpha", -3);
    assert!(z.is_empty(), "zero-weight entries must be pruned");

    let mut view = MaterializedRetrievalView::new();
    let vocab = [
        "strata", "blake3", "kernel", "receipt", "quorum", "wal", "fsrs", "anchor", "causal",
        "merkle", "index", "fence",
    ];
    let mut lsn: u64 = 0;

    for i in 0..10_000usize {
        lsn += 1;
        let scope = if i % 5 == 0 { "other" } else { "user" };
        let mut tokens = vec![
            vocab[i % vocab.len()].to_string(),
            vocab[(i * 7 + 3) % vocab.len()].to_string(),
        ];
        if i % 101 == 0 {
            tokens.push("needle_rare".to_string());
        }
        if i % 997 == 0 {
            tokens.push("needle_rare".to_string());
            tokens.push("strata".to_string());
            tokens.push("blake3".to_string());
        }
        let applied = view
            .apply_delta(
                lsn,
                ViewDelta::Upsert {
                    doc_id: format!("doc-{i:05}"),
                    scope: scope.to_string(),
                    tokens,
                    created_at_ms: 1_700_000_000_000 + i64::try_from(i).unwrap_or(0) * 1000,
                },
            )
            .expect("apply upsert");
        assert!(applied);
    }

    // Idempotent replay at old LSN must be a no-op.
    assert!(
        !view
            .apply_delta(
                lsn,
                ViewDelta::Delete {
                    doc_id: "doc-00000".to_string()
                }
            )
            .expect("idempotent replay")
    );
    assert_eq!(view.doc_count(), 10_000);

    // Delete one matching doc and upsert another to exercise ZSet retraction.
    lsn += 1;
    view.apply_delta(
        lsn,
        ViewDelta::Delete {
            doc_id: "doc-00997".to_string(),
        },
    )
    .expect("delete");
    assert_eq!(view.doc_count(), 9_999);

    let query = vec![
        "needle_rare".to_string(),
        "strata".to_string(),
        "blake3".to_string(),
    ];
    let bmw = view.search_bmw("user", &query, 15);
    let exhaustive = view.search_exhaustive("user", &query, 15);
    assert_eq!(bmw.len(), 15);
    assert_eq!(
        bmw, exhaustive,
        "128-doc Block-Max WAND must match exhaustive Q16.16 BM25 bit-identically"
    );
    assert!(
        !bmw.iter().any(|h| h.doc_id == "doc-00997"),
        "deleted document must not appear"
    );
}

#[test]
fn otsu_sessionizer_prevents_utc_collapse_and_group_mask_unbounded() {
    // Three distinct 5-minute conversation bursts separated by 6-hour gaps, all within 1 UTC day.
    let base = 1_734_000_000_000i64;
    let mut inputs = Vec::new();
    for burst in 0..3i64 {
        let burst_start = base + burst * 6 * 3_600_000;
        for msg in 0..5i64 {
            inputs.push(SessionInput {
                doc_id: format!("b{burst}-m{msg}"),
                explicit_session_id: None,
                timestamp_ms: burst_start + msg * 30_000,
            });
        }
    }
    // Add Tier-1 explicit session group.
    inputs.push(SessionInput {
        doc_id: "exp-1".to_string(),
        explicit_session_id: Some("sess-alpha".to_string()),
        timestamp_ms: base + 1000,
    });
    inputs.push(SessionInput {
        doc_id: "exp-2".to_string(),
        explicit_session_id: Some("sess-alpha".to_string()),
        timestamp_ms: base + 2000,
    });

    let buckets = sessionize_timestamps_q16(&inputs);
    let explicit_count = buckets
        .iter()
        .filter(|b| b.session_key == "explicit:sess-alpha")
        .count();
    let otsu_count = buckets
        .iter()
        .filter(|b| b.session_key.starts_with("otsu:"))
        .count();
    assert_eq!(explicit_count, 1);
    assert_eq!(
        otsu_count, 3,
        "Otsu 1D Q16.16 variance sessionizer must split 3 intra-day bursts into 3 sessions, not collapse to ns=1"
    );

    // Unbounded GroupMask beyond 62 and 128 bits.
    let mut m1 = GroupMask::new();
    let mut m2 = GroupMask::new();
    for bit in [0usize, 61, 62, 63, 127, 128, 255] {
        m1.set(bit);
    }
    for bit in [62usize, 128, 255, 300] {
        m2.set(bit);
    }
    assert!(m1.contains(62));
    assert!(m1.contains(128));
    assert!(m1.contains(255));
    assert!(!m1.contains(300));
    assert_eq!(m1.bitand_count(&m2), 3);
    m1.or_assign(&m2);
    assert!(m1.contains(300));
    assert_eq!(m1.count_ones(), 8);
}

#[test]
fn reversible_sif_attenuation_cap_and_restore_recovery() {
    let t0 = 1_700_000_000_000i64;
    let suppressions = vec![
        SuppressionEvent {
            node_id: "mem-a".to_string(),
            timestamp_ms: t0,
            penalty_q16: 40_000,
            reason: "noisy".to_string(),
        },
        SuppressionEvent {
            node_id: "mem-a".to_string(),
            timestamp_ms: t0 + 1_000,
            penalty_q16: 40_000,
            reason: "repeated".to_string(),
        },
    ];
    let fades = vec![Rac1NeighborFade {
        neighbor_id: "mem-a".to_string(),
        source_suppression_ms: t0,
        fade_q16: 9_830,
    }];

    // Within 24h labile window: still capped at SIF_PENALTY_CAP_Q16 (floor = 13_107).
    let factor_labile = reversible_sif_factor_q16(&suppressions, &[], &fades, t0 + 3_600_000);
    assert_eq!(factor_labile, Q16_ONE - SIF_PENALTY_CAP_Q16);

    // Single fresh labile suppression applies at 75% weight (`40_000 * 3 / 4 = 30_000`).
    let single_labile = reversible_sif_factor_q16(&suppressions[..1], &[], &[], t0 + 10_000);
    let single_consolidated = reversible_sif_factor_q16(
        &suppressions[..1],
        &[],
        &[],
        t0 + SIF_LABILE_WINDOW_MS + 10_000,
    );
    assert_eq!(single_labile, Q16_ONE - 30_000);
    assert_eq!(single_consolidated, Q16_ONE - 40_000);

    // RestoreEvent at t_restore >= t_suppress fully restores factor to Q16_ONE!
    let restores = vec![RestoreEvent {
        node_id: "mem-a".to_string(),
        timestamp_ms: t0 + 2_000,
        recovery_q16: Q16_ONE,
    }];
    let restored = reversible_sif_factor_q16(
        &suppressions,
        &restores,
        &fades,
        t0 + SIF_LABILE_WINDOW_MS + 5_000,
    );
    assert_eq!(restored, Q16_ONE);
}

#[test]
fn bitemporal_allen_interval_supersedes_vs_contradicts() {
    let mut idx = BitemporalIntervalIndex::new();
    for i in 0..500i64 {
        idx.upsert(ValidityInterval {
            node_id: format!("bg-{i}"),
            scope: "user".to_string(),
            valid_from_ms: i * 1_000,
            valid_until_ms: Some((i + 1) * 1_000),
            tx_time_ms: i * 1_000,
            superseded_by: None,
        });
    }
    // Active overlapping pair in `[1_000_000, +inf)`: old -> superseded by head, rival contradicts head.
    idx.upsert(ValidityInterval {
        node_id: "mem-old".to_string(),
        scope: "user".to_string(),
        valid_from_ms: 1_000_000,
        valid_until_ms: None,
        tx_time_ms: 1_000_000,
        superseded_by: None,
    });
    idx.upsert(ValidityInterval {
        node_id: "mem-head".to_string(),
        scope: "user".to_string(),
        valid_from_ms: 1_005_000,
        valid_until_ms: None,
        tx_time_ms: 1_005_000,
        superseded_by: None,
    });
    idx.upsert(ValidityInterval {
        node_id: "mem-rival".to_string(),
        scope: "user".to_string(),
        valid_from_ms: 1_006_000,
        valid_until_ms: None,
        tx_time_ms: 1_006_000,
        superseded_by: None,
    });

    assert!(idx.record_supersedes("user", "mem-head", "mem-old", 1_005_000));
    let old = idx.get("user", "mem-old").expect("old interval");
    assert_eq!(old.valid_until_ms, Some(1_005_000));
    assert_eq!(old.superseded_by.as_deref(), Some("mem-head"));

    let delta = idx.emit_head_delta("mem-head");
    assert_eq!(delta.head_id, "mem-head");
    assert_eq!(delta.deltas.len(), 1);
    assert_eq!(delta.deltas[0].superseded_id, "mem-old");

    let live = idx.query_live_contradictions("user", "mem-head");
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].0.node_id, "mem-rival");
    assert_eq!(live[0].1, TensionKind::Contradicts);
}

#[test]
fn canonical_causal_engine_edge_rules_frontier_whynot_and_bitemporal_forgotten() {
    // Single EDGE_RULES symmetry check.
    assert_eq!(
        upstream_end("derived_from", "child", "parent", "child"),
        Some("parent")
    );
    assert_eq!(
        downstream_end("derived_from", "child", "parent", "parent"),
        Some("child")
    );
    assert_eq!(upstream_end("evidence_of", "ev", "sym", "sym"), Some("ev"));
    assert_eq!(
        downstream_end("evidence_of", "ev", "sym", "ev"),
        Some("sym")
    );
    assert_eq!(upstream_end("corrects", "rev", "bad", "rev"), Some("bad"));
    assert_eq!(
        upstream_end("corrects", "lesson", "fail", "fail"),
        Some("lesson")
    );

    let mk = |id: &str, scope: &str, salience: i32, valid_until: Option<i64>, sup: Option<&str>| {
        CausalNode {
            id: id.to_string(),
            scope: scope.to_string(),
            created_at_ms: 1_000,
            tx_time_ms: 1_000,
            valid_from_ms: Some(1_000),
            valid_until_ms: valid_until,
            superseded_by: sup.map(str::to_string),
            suppressed: false,
            salience_q16: salience,
            stability_days: 1.0,
            last_accessed_ms: 1_000,
            tags: vec!["lesson".to_string()],
            anchors: vec!["src/auth.rs".to_string()],
        }
    };

    let mut g = CausalGraph::new();
    g.add_node(mk("sym", "user", 50_000, None, None));
    g.add_node(mk("high_cause", "user", 90_000, None, None));
    g.add_node(mk("low_cause", "user", 10_000, None, None));
    g.add_node(mk("other_scope", "other", 50_000, None, None));
    g.add_node(mk("expired", "user", 50_000, Some(2_000), None));
    g.add_node(mk("superseded", "user", 50_000, None, Some("sym")));
    g.add_node(mk("downstream_only", "user", 50_000, None, None));
    g.add_node(mk("isolated", "user", 50_000, None, None));

    g.add_edge(CausalEdge {
        source_id: "sym".to_string(),
        target_id: "high_cause".to_string(),
        link_type: "derived_from".to_string(),
    });
    g.add_edge(CausalEdge {
        source_id: "sym".to_string(),
        target_id: "low_cause".to_string(),
        link_type: "derived_from".to_string(),
    });
    g.add_edge(CausalEdge {
        source_id: "downstream_only".to_string(),
        target_id: "sym".to_string(),
        link_type: "derived_from".to_string(),
    });

    // Rank-preserving BinaryHeap cap=1 MUST select high_cause over low_cause and mark PartialRankPreserved!
    let capped = g.walk_best_first(
        &["sym".to_string()],
        "user",
        WalkDirection::Backward,
        8,
        1,
        Some(5_000),
    );
    assert_eq!(
        capped.watermark,
        CompletenessWatermark::PartialRankPreserved
    );
    assert_eq!(capped.reached.len(), 1);
    assert_eq!(capped.reached[0].id, "high_cause");

    // All 6 WhyNotReason tiers + Reached.
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "high_cause",
            "user",
            WalkDirection::Backward,
            8,
            1,
            Some(5_000)
        )
        .reason,
        WhyNotReason::Reached
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "other_scope",
            "user",
            WalkDirection::Backward,
            8,
            10,
            Some(5_000)
        )
        .reason,
        WhyNotReason::NodeMissingOrOutOfScope
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "expired",
            "user",
            WalkDirection::Backward,
            8,
            10,
            Some(5_000)
        )
        .reason,
        WhyNotReason::TemporallyInvalidAtT
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "superseded",
            "user",
            WalkDirection::Backward,
            8,
            10,
            Some(5_000)
        )
        .reason,
        WhyNotReason::SuppressedOrSuperseded
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "downstream_only",
            "user",
            WalkDirection::Backward,
            8,
            10,
            Some(5_000)
        )
        .reason,
        WhyNotReason::DirectionReversedObstruction
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "low_cause",
            "user",
            WalkDirection::Backward,
            8,
            1,
            Some(5_000)
        )
        .reason,
        WhyNotReason::CutByRankCap
    );
    assert_eq!(
        g.diagnose_why_not(
            "sym",
            "isolated",
            "user",
            WalkDirection::Backward,
            8,
            10,
            Some(5_000)
        )
        .reason,
        WhyNotReason::DisconnectedComponent
    );

    // Bitemporal evaluate_forgotten_at: old decayed lesson flagged; post-failure & fresh nodes excluded.
    let t_fail = 1_000 + 200 * 86_400_000i64; // 200 days later (stability=1 day -> FSRS-6 R < 0.5)
    let mut future_node = mk("post_fail", "user", 50_000, None, None);
    future_node.tx_time_ms = t_fail + 10_000;
    future_node.created_at_ms = t_fail + 10_000;
    let mut fresh_lesson = mk("fresh_lesson", "user", 50_000, None, None);
    fresh_lesson.last_accessed_ms = t_fail - 3_600_000; // accessed 1 hour before failure -> R > 0.99
    let old_lesson = mk("old_lesson", "user", 50_000, None, None);

    let anchors = BTreeSet::from(["src/auth.rs".to_string()]);
    let forgotten = evaluate_forgotten_at(
        &[old_lesson, fresh_lesson, future_node],
        t_fail,
        &anchors,
        true,
    );
    assert_eq!(forgotten.len(), 1);
    assert_eq!(forgotten[0].node_id, "old_lesson");
    assert!(forgotten[0].retrievability_q16 < FORGOTTEN_THRESHOLD_Q16);
}

#[test]
fn anchor_confinement_string_aware_braces_and_3tier_relocator() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("mkdir");
    let file = src_dir.join("engine.rs");

    // Braces inside string literals and comments must NOT terminate `verify_jwt` early!
    let original = r#"pub fn verify_jwt(token: &str) -> bool {
    let fake_close = "}";
    // comment with stray }
    /* multi-line
       stray } inside comment */
    let ok = !token.is_empty() && fake_close == "}";
    ok
}
"#;
    std::fs::write(&file, original).expect("write");

    let draft = AnchorDraft::parse("src/engine.rs#verify_jwt");
    let anchor = capture_anchor("mem-1", dir.path(), &draft);
    assert_eq!(anchor.start_line, Some(1));
    assert_eq!(
        anchor.end_line,
        Some(8),
        "string/comment-aware brace matching must cover full function body"
    );

    // Move function down by 12 lines -> Tier-2 symbol-definition jump finds it immediately as Moved!
    let moved = format!("{}{original}", "\n".repeat(12));
    std::fs::write(&file, moved).expect("rewrite");
    let v = verify_anchor(&anchor, dir.path());
    assert_eq!(v.status, AnchorStatus::Moved);
    assert_eq!(v.current_line, Some(13));

    // Traversal escape outside repo root must be rejected as Unverifiable by strict-path confinement!
    let escape_anchor = capture_anchor("mem-esc", dir.path(), &AnchorDraft::parse("../outside.rs"));
    assert!(escape_anchor.content_hash.is_none());
    let v_esc = verify_anchor(&escape_anchor, dir.path());
    assert_eq!(v_esc.status, AnchorStatus::Unverifiable);
}

#[test]
fn intention_graph_compaction_past_watermark_without_bricking() {
    let mut graph = IntentionGraph::default();
    let base = Utc::now();
    // Run 12,350 observations (past 12,288 75% high watermark) and verify compaction triggers cleanly
    // without bricking or crashing, using Arc<Box<RawValue>> fast clones.
    for i in 1..=12_350u64 {
        let cmd = Command::Observe {
            event_id: format!("ev-{i:06}"),
            source_key: "ci.status".to_string(),
            source_revision: i,
            value: Some(EvidenceValue::Integer(i.cast_signed())),
            observed_events: Vec::new(),
            covered_events: Vec::new(),
            coverage_start: None,
            coverage_end: None,
        };
        let ts = base + Duration::milliseconds(i.cast_signed());
        graph
            .apply(cmd, ts)
            .expect("observe succeeds past watermark");
    }
    assert!(
        graph.archived_receipts_count >= 4_000,
        "expected 75% watermark compaction to spill oldest receipts; got archived={}",
        graph.archived_receipts_count
    );
    assert!(
        graph.observation_receipts.len() < 12_288,
        "hot receipts map must stay bounded below high watermark"
    );
}

#[test]
fn policy_morphophonology_zero_wordlist_and_projection_cas() {
    // Base verbs ending in `-ed` and phrasal imperatives MUST match.
    assert!(utterance_is_standing_policy(
        "Always embed schema versions in receipts."
    ));
    assert!(utterance_is_standing_policy(
        "Never push to main without review."
    ));
    assert!(utterance_is_standing_policy(
        "Do not write into system directories."
    ));
    assert!(utterance_is_standing_policy(
        "Please always proceed with atomic writes."
    ));

    // Regular past-tense `-ed` narratives and non-directives MUST stay rejected.
    assert!(!utterance_is_standing_policy(
        "Always pushed to main back in 2024."
    ));
    assert!(!utterance_is_standing_policy(
        "Never walked past the bridge yesterday."
    ));
    assert!(!utterance_is_standing_policy(
        "Don't worry about that later."
    ));

    // Projection BLAKE3 CAS mismatch refusal.
    let dir = tempfile::tempdir().expect("tempdir");
    let target = dir.path().join("AGENTS.md");
    std::fs::write(&target, "human header\n").expect("write");
    let err = projection::write_projection(&target, Some("stale snapshot\n"), "new content\n")
        .expect_err("BLAKE3 CAS mismatch must reject stale write");
    assert!(
        err.to_string().contains("BLAKE3 CAS mismatch"),
        "unexpected error: {err}"
    );
    projection::write_projection(&target, Some("human header\n"), "updated content\n")
        .expect("matching CAS succeeds");
    assert_eq!(
        std::fs::read_to_string(&target).expect("read"),
        "updated content\n"
    );
}
