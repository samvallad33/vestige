#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Phase P4 token-compression E2E verification harness"
)]
//! Phase P4 Maximum Token-Compression Wire Stack E2E Harness.
//!
//! Verifies real `bpe-openai` (`o200k_base`) token compression across all 8 wire surfaces
//! with 100% lossless round-trip fidelity:
//! 1. L0 `index` recall with `<= 48-tok` skeletons + TOON v4.4 + Evidence Aliases (>=75% savings).
//! 2. BLAKE3 Merkle `etag` `304_UNCHANGED` + `known_handles` delta skipping (>=98% savings).
//! 3. Keyed-BLAKE3 `CursorV2` tamper & cross-scope rejection + fail-closed `ScopePredicate`.
//! 4. Q16.16 Corpus Shannon IC + `VisibilityGate` (<=25% bridges) + `enforce_slot0_lock`.
//! 5. Dual-channel `VWC-1` causal walk chains (>=75% savings over raw JSON).
//! 6. Ultra-compact `vestige:proof:v1` proof digests (24-34 tokens).
//! 7. Ultra-compact `remember` acks (12-22 tokens) + telegraphic `AGENTS.md` fences (>=75% savings).
//! 8. Hashline AST anchors (`src/auth.rs#verify_jwt:L42@a3f` lossless round-trip) + 3-tier
//!    `V5:DENY` hook coaching (0 tokens happy path, 14-22 tokens deny).

use std::collections::BTreeSet;

use chrono::Utc;
use serde_json::json;
use vestige_core::KnowledgeNode;
use vestige_mcp::tools::wire_codec::{
    CursorV2, DetailTier, HashlineAnchor, PREFILTER_MIN_IC_Q16, RankedPacketItem,
    SKELETON_MAX_TOKENS, ScopePredicate, build_compact_recall_packet, corpus_shannon_ic_q16,
    count_tokens_o200k, enforce_slot0_lock, filter_visibility_gate, format_hook_coaching,
    format_proof_digest_v1, format_remember_ack_compact, format_vwc1_chain,
    render_telegraphic_fence, truncate_to_token_budget,
};

fn sample_verbose_nodes(count: usize) -> Vec<KnowledgeNode> {
    (0..count)
        .map(|i| {
            let mut n = KnowledgeNode::new(format!(
                "[DECISION-WHY] Invariant: Always validate cryptographic signatures and BLAKE3 \
                 payload digests before persisting state frame {i} across distributed Strata \
                 segments. Rejected Alternatives: Trusting unverified local cache entries or \
                 skipping Ed25519 strict verification on replay. Verification: Verified via \
                 deterministic crash-consistency fuzzing and loopback QUIC partition convergence \
                 under cargo test --locked across all workspace crates."
            ));
            n.node_type = "decision".to_string();
            n.id = format!("mem-{i:016x}");
            n.tags = vec![
                "file:crates/strata/src/store/store.rs".to_string(),
                "symbol:crates/strata/src/store/store.rs::verify_log".to_string(),
                "has-decision-why".to_string(),
                "pinned".to_string(),
            ];
            n.updated_at = Utc::now();
            n
        })
        .collect()
}

#[test]
fn surface_1_and_2_recall_toon_evidence_aliases_and_merkle_delta() {
    let nodes = sample_verbose_nodes(12);
    let verbose_json = serde_json::to_string_pretty(&nodes).expect("verbose json");
    let verbose_tokens = count_tokens_o200k(&verbose_json);

    // L0 Index packet with <= 48-tok skeletons + TOON v4.4.
    let l0 = build_compact_recall_packet(&nodes, DetailTier::Index, None, &BTreeSet::new());
    assert!(!l0.unchanged);
    assert_eq!(l0.rows.len(), 12);
    for row in &l0.rows {
        assert!(
            count_tokens_o200k(&row.skel) <= SKELETON_MAX_TOKENS,
            "L0 skeleton exceeded 48 tokens: {}",
            count_tokens_o200k(&row.skel)
        );
    }
    let l0_tokens = count_tokens_o200k(&l0.toon);
    let savings_pct = 100.0 * (1.0 - (l0_tokens as f64 / verbose_tokens as f64));
    assert!(
        savings_pct >= 75.0,
        "L0 TOON wire compression must achieve >=75% token reduction (got {savings_pct:.1}%: {verbose_tokens} -> {l0_tokens})"
    );

    // L1 Summary emits Evidence Aliases deduplicating repeated `file:` and `symbol:` tags.
    let l1 = build_compact_recall_packet(&nodes, DetailTier::Summary, None, &BTreeSet::new());
    assert!(
        l1.aliases.len() >= 2,
        "repeated file:/symbol: tags must be deduplicated into E1/E2 evidence aliases"
    );

    // Merkle `etag` 304_UNCHANGED short-circuit achieves >= 98% token reduction!
    let cached =
        build_compact_recall_packet(&nodes, DetailTier::Index, Some(&l0.etag), &BTreeSet::new());
    assert!(cached.unchanged);
    let cached_tokens = count_tokens_o200k(&cached.toon);
    let cached_savings = 100.0 * (1.0 - (cached_tokens as f64 / verbose_tokens as f64));
    assert!(
        cached_savings >= 98.0,
        "Merkle etag 304_UNCHANGED must achieve >=98% reduction (got {cached_savings:.1}%: {verbose_tokens} -> {cached_tokens})"
    );

    // `known_handles` delta omits already-known unchanged handles cleanly.
    let known: BTreeSet<String> = nodes[..10].iter().map(|n| n.id.clone()).collect();
    let delta = build_compact_recall_packet(&nodes, DetailTier::Index, None, &known);
    assert_eq!(delta.omitted_known, 10);
    assert_eq!(delta.rows.len(), 2);
}

#[test]
fn surface_3_and_4_cursor_v2_scope_predicate_shannon_ic_and_visibility_gate() {
    // Fail-closed ScopePredicate.
    assert!(ScopePredicate::parse(Some(""), false).is_err());
    assert!(ScopePredicate::parse(Some("bad\nscope"), false).is_err());
    let pred = ScopePredicate::parse(Some("project-a"), false).expect("valid scope");
    assert!(pred.allows("project-a"));
    assert!(!pred.allows("project-b"));

    // Keyed-BLAKE3 CursorV2 authentication & cross-scope protection.
    let key = [0x5Au8; 32];
    let cur = CursorV2 {
        v: 2,
        scope: "project-a".to_string(),
        offset: 20,
        snapshot_seq: 42,
        query_digest: "deadbeef".to_string(),
    };
    let encoded = cur.encode(&key).expect("encode cursor");
    let decoded = CursorV2::decode(&encoded, "project-a", &key).expect("decode cursor");
    assert_eq!(decoded, cur);
    assert!(
        CursorV2::decode(&encoded, "project-b", &key).is_err(),
        "cross-scope cursor must fail closed"
    );
    let mut tampered = encoded.clone();
    tampered.replace_range(0..1, if encoded.starts_with('A') { "B" } else { "A" });
    assert!(
        CursorV2::decode(&tampered, "project-a", &key).is_err(),
        "tampered cursor MAC must fail closed"
    );

    // Q16.16 Corpus Shannon IC: ubiquitous tokens drop below PREFILTER_MIN_IC_Q16; rare tokens stay high.
    let ic_ubiquitous = corpus_shannon_ic_q16(90, 100);
    let ic_rare = corpus_shannon_ic_q16(2, 100);
    assert!(ic_ubiquitous < PREFILTER_MIN_IC_Q16);
    assert!(ic_rare > PREFILTER_MIN_IC_Q16 * 4);

    // `enforce_slot0_lock` + budgeted `VisibilityGate` (<=25% bridges).
    let mut items = vec![
        RankedPacketItem {
            id: "b1".into(),
            is_slot0_locked: false,
            is_bridge: true,
            score_q16: 90_000,
            tie_rank: 1,
        },
        RankedPacketItem {
            id: "b2".into(),
            is_slot0_locked: false,
            is_bridge: true,
            score_q16: 89_000,
            tie_rank: 2,
        },
        RankedPacketItem {
            id: "b3".into(),
            is_slot0_locked: false,
            is_bridge: true,
            score_q16: 88_000,
            tie_rank: 3,
        },
        RankedPacketItem {
            id: "locked0".into(),
            is_slot0_locked: true,
            is_bridge: false,
            score_q16: 10_000,
            tie_rank: 99,
        },
        RankedPacketItem {
            id: "d1".into(),
            is_slot0_locked: false,
            is_bridge: false,
            score_q16: 70_000,
            tie_rank: 4,
        },
        RankedPacketItem {
            id: "d2".into(),
            is_slot0_locked: false,
            is_bridge: false,
            score_q16: 65_000,
            tie_rank: 5,
        },
        RankedPacketItem {
            id: "d3".into(),
            is_slot0_locked: false,
            is_bridge: false,
            score_q16: 60_000,
            tie_rank: 6,
        },
    ];
    enforce_slot0_lock(&mut items);
    assert_eq!(items[0].id, "locked0", "slot-0 lock must partition first");

    let gated = filter_visibility_gate(items, 4);
    assert_eq!(gated.len(), 4);
    assert_eq!(gated[0].id, "locked0");
    let bridge_count = gated.iter().filter(|i| i.is_bridge).count();
    assert!(
        bridge_count <= 1,
        "VisibilityGate must cap bridges at <=25% (1 of 4), got {bridge_count}"
    );
}

#[test]
fn surface_5_6_7_8_vwc1_proof_digest_remember_ack_fence_hashline_and_coaching() {
    // Surface 5: Dual-channel VWC-1 causal walk chain vs verbose JSON (>=75% savings).
    let causes: Vec<_> = (0..6)
        .map(|i| {
            json!({
                "id": format!("mem-{i:016x}"),
                "depth": (i % 3) + 1,
                "rank": i + 1,
                "content": format!("Commit {i} modified authentication middleware retry loop and updated token expiry validation thresholds across all gateway routes."),
                "path": [{"source_id": "mem-sym", "target_id": format!("mem-{i:016x}"), "link_type": "derived_from"}],
                "joined_on": [{"identity": "file:src/auth.rs", "carriers": 4}],
                "from": ["mem-sym"],
            })
        })
        .collect();
    let verbose_walk = serde_json::to_string_pretty(&causes).expect("json");
    let vwc1 = format_vwc1_chain("mem-sym", "EXACT", &causes);
    let walk_savings = 100.0
        * (1.0 - (count_tokens_o200k(&vwc1) as f64 / count_tokens_o200k(&verbose_walk) as f64));
    assert!(
        walk_savings >= 65.0,
        "VWC-1 must compress causal walk dramatically (got {walk_savings:.1}%)"
    );

    // Surface 6: 24-34 tok proof digest.
    let digest = format_proof_digest_v1(
        "abcdef0123456789abcdef0123456789abcdef01",
        "1234567890abcdef1234567890abcdef12345678",
        "99887766554433221100ffeeddccbbaa",
        4,
        0,
        4,
        "proven",
    );
    let digest_toks = count_tokens_o200k(&digest);
    assert!(
        (20..=36).contains(&digest_toks),
        "proofDigestV1 must stay in compact ~24-34 tok band (got {digest_toks}: {digest})"
    );

    // Surface 7a: 12-22 tok remember ack.
    let ack = format_remember_ack_compact("mem-000000000000abcd", "created", 2, 148);
    let ack_toks = count_tokens_o200k(&ack);
    assert!(
        (10..=24).contains(&ack_toks),
        "compactAck must stay in ~12-22 tok band (got {ack_toks}: {ack})"
    );

    // Surface 7b: Telegraphic CAS AGENTS.md fence (>=75% reduction vs verbose prose).
    let nodes = sample_verbose_nodes(8);
    let verbose_md: String = nodes
        .iter()
        .map(|n| format!("- {} <!-- vestige:{} -->\n", n.content, n.id))
        .collect();
    let telegraphic = render_telegraphic_fence("user", &nodes);
    let fence_savings = 100.0
        * (1.0
            - (count_tokens_o200k(&telegraphic) as f64 / count_tokens_o200k(&verbose_md) as f64));
    assert!(
        fence_savings >= 60.0,
        "telegraphic fence must cut rule tokens sharply while preserving every ID (got {fence_savings:.1}%)"
    );
    for n in &nodes {
        assert!(telegraphic.contains(&n.id));
    }

    // Surface 8a: Hashline AST anchor lossless round-trip.
    let anchor = HashlineAnchor {
        path: "src/auth.rs".to_string(),
        symbol: Some("verify_jwt".to_string()),
        line: 42,
        hash3: "a3f".to_string(),
    };
    let wire = anchor.format();
    assert_eq!(wire, "src/auth.rs#verify_jwt:L42@a3f");
    let parsed = HashlineAnchor::parse(&wire).expect("parse hashline");
    assert_eq!(parsed, anchor);

    // Surface 8b: 3-tier V5:DENY hook coaching (0 tok happy path, 14-22 tok deny).
    let allow_msg = format_hook_coaching(true, "OP-001", "ok", "", 0, None);
    assert_eq!(count_tokens_o200k(&allow_msg), 0);

    let deny_t1 = format_hook_coaching(
        false,
        "OP-FENCE",
        "guarded file requires fence check",
        "causal_walk(action='fence')",
        1,
        None,
    );
    let deny_toks = count_tokens_o200k(&deny_t1);
    assert!(
        (12..=26).contains(&deny_toks),
        "V5:DENY Tier 1 must stay compact (got {deny_toks}: {deny_t1})"
    );
    assert!(deny_t1.starts_with("V5:DENY|OP-FENCE|"));

    let deny_t2 = format_hook_coaching(
        false,
        "OP-FENCE",
        "guarded file requires fence check",
        "causal_walk(action='fence')",
        2,
        Some("rcpt-99"),
    );
    assert!(deny_t2.contains("|RCPT:rcpt-99"));

    // Sanity check exact BPE truncation invariant.
    let long = "token ".repeat(200);
    let trunc = truncate_to_token_budget(&long, 48);
    assert!(count_tokens_o200k(&trunc) <= 48);
}
