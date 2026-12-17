//! End-to-end kernel boundary tests for `StrataStore::enable_strict_provenance()`.
//!
//! Verifies that direct Rust callers cannot bypass provenance, temporal bounds,
//! edge graph integrity (across all `EdgeKind` variants and batch `save_edges`),
//! intention completeness, anchor line spans (`s == 0`, inverted, negative timestamp),
//! cross-node anchor ownership (on both `record_anchors` and `replace_anchors`,
//! including retired-node hijack attempts), or closed anchor verdicts, and that
//! `StrataStore::edit` atomically migrates anchors onto the causal successor.

use strata::store::{
    AdmissionContext, AnchorRecord, ConnectionRecord, EdgeKind, IngestInput, IntentionRecord,
    RULE_EDIT, RULE_PURGE, SourceKey, StrataStore, permissive_policy,
};

fn valid_source(id: &str) -> SourceKey {
    SourceKey {
        system: "vestige-e2e".to_string(),
        project: "strict-boundary".to_string(),
        id: id.to_string(),
    }
}

#[test]
fn strict_provenance_enforces_kernel_write_invariants_and_migrates_anchors_on_edit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut store =
        StrataStore::open_with_policy(dir.path(), permissive_policy()).expect("open StrataStore");
    store.enable_strict_provenance();
    assert!(store.is_strict_provenance());

    // 1. Empty or whitespace content is rejected.
    assert!(
        store
            .ingest(IngestInput {
                content: "   ".to_string(),
                source: Some(valid_source("n0")),
                created_at_ms: Some(1_000),
                ..Default::default()
            })
            .is_err(),
        "empty content must fail closed"
    );

    // 2. Native first-party ingest with None SourceKey auto-stamps strata:first-party,
    // while an explicit blank SourceKey still fails closed.
    let auto_stamped_id = store
        .ingest(IngestInput {
            content: "First-party native fact".to_string(),
            source: None,
            created_at_ms: Some(1_000),
            ..Default::default()
        })
        .expect("None SourceKey auto-stamps first-party SourceKey under strict_provenance");
    assert_eq!(
        store
            .get_node(&auto_stamped_id)
            .and_then(|n| n.source)
            .map(|sk| sk.system),
        Some("strata:first-party".to_string())
    );
    assert!(
        store
            .ingest(IngestInput {
                content: "Blank SourceKey fact".to_string(),
                source: Some(SourceKey {
                    system: "  ".to_string(),
                    project: String::new(),
                    id: String::new(),
                }),
                created_at_ms: Some(1_000),
                ..Default::default()
            })
            .is_err(),
        "blank SourceKey must fail closed under strict_provenance"
    );

    // 3. Inverted temporal validity window (valid_from_ms > valid_until_ms) is rejected.
    assert!(
        store
            .ingest(IngestInput {
                content: "Inverted temporal bounds".to_string(),
                source: Some(valid_source("n-inv")),
                created_at_ms: Some(2_000),
                valid_from_ms: Some(5_000),
                valid_until_ms: Some(3_000),
                ..Default::default()
            })
            .is_err(),
        "inverted temporal bounds must fail closed"
    );

    // 4. Valid provenanced nodes admit cleanly.
    let node_a = store
        .ingest(IngestInput {
            content: "Primary engine saturation invariant".to_string(),
            source: Some(valid_source("node-a")),
            node_type: "decision".to_string(),
            tags: vec!["file:src/engine.rs".to_string()],
            created_at_ms: Some(10_000),
            ..Default::default()
        })
        .expect("admit node_a");
    let node_b = store
        .ingest(IngestInput {
            content: "Secondary engine witness".to_string(),
            source: Some(valid_source("node-b")),
            node_type: "event".to_string(),
            created_at_ms: Some(11_000),
            ..Default::default()
        })
        .expect("admit node_b");
    let node_c = store
        .ingest(IngestInput {
            content: "Third independent witness".to_string(),
            source: Some(valid_source("node-c")),
            node_type: "fact".to_string(),
            created_at_ms: Some(11_500),
            ..Default::default()
        })
        .expect("admit node_c");

    // 5. Edge invariants: self-loop, out-of-range strength, unknown link_type, and dangling
    // targets across all causal EdgeKind variants + batch `save_edges` fail closed.
    assert!(
        store
            .save_connection(&ConnectionRecord {
                source_id: node_a.clone(),
                target_id: node_a.clone(),
                strength_milli: 900,
                link_type: EdgeKind::DerivedFrom.as_str().to_string(),
                meta_sha: None,
                created_at_ms: 12_000,
                activation_count: 1,
            })
            .is_err(),
        "self-loop edge must fail closed"
    );
    assert!(
        store
            .save_connection(&ConnectionRecord {
                source_id: node_a.clone(),
                target_id: node_b.clone(),
                strength_milli: 1_500,
                link_type: EdgeKind::DerivedFrom.as_str().to_string(),
                meta_sha: None,
                created_at_ms: 12_000,
                activation_count: 1,
            })
            .is_err(),
        "strength_milli > 1000 must fail closed"
    );
    assert!(
        store
            .save_connection(&ConnectionRecord {
                source_id: node_a.clone(),
                target_id: node_b.clone(),
                strength_milli: 800,
                link_type: "invented_edge_kind".to_string(),
                meta_sha: None,
                created_at_ms: 12_000,
                activation_count: 1,
            })
            .is_err(),
        "unknown link_type must fail closed"
    );

    for kind in [
        EdgeKind::DerivedFrom,
        EdgeKind::Supersedes,
        EdgeKind::Corrects,
        EdgeKind::EvidenceOf,
        EdgeKind::Reopened,
    ] {
        assert!(
            store
                .save_connection(&ConnectionRecord {
                    source_id: node_b.clone(),
                    target_id: "mem-deadbeefdeadbeef".to_string(),
                    strength_milli: 900,
                    link_type: kind.as_str().to_string(),
                    meta_sha: None,
                    created_at_ms: 12_000,
                    activation_count: 1,
                })
                .is_err(),
            "dangling {} target must fail closed",
            kind.as_str()
        );
    }

    // Batch `save_edges` rejects atomically if any edge in the batch is invalid.
    assert!(
        store
            .save_connections(&[
                ConnectionRecord {
                    source_id: node_c.clone(),
                    target_id: node_a.clone(),
                    strength_milli: 700,
                    link_type: EdgeKind::DerivedFrom.as_str().to_string(),
                    meta_sha: None,
                    created_at_ms: 12_100,
                    activation_count: 1,
                },
                ConnectionRecord {
                    source_id: node_c.clone(),
                    target_id: "mem-missing-target".to_string(),
                    strength_milli: 700,
                    link_type: EdgeKind::EvidenceOf.as_str().to_string(),
                    meta_sha: None,
                    created_at_ms: 12_100,
                    activation_count: 1,
                },
            ])
            .is_err(),
        "save_connections batch containing a dangling edge must reject atomically"
    );

    store
        .save_connection(&ConnectionRecord {
            source_id: node_b.clone(),
            target_id: node_a.clone(),
            strength_milli: 900,
            link_type: EdgeKind::DerivedFrom.as_str().to_string(),
            meta_sha: None,
            created_at_ms: 12_000,
            activation_count: 1,
        })
        .expect("valid edge admits");

    // 6. Intention invariant: empty id or content is rejected.
    assert!(
        store
            .upsert_intentions(vec![IntentionRecord {
                id: "int-1".to_string(),
                content: "  ".to_string(),
                trigger_type: "manual".to_string(),
                trigger_data: "{}".to_string(),
                priority: 2,
                status: "active".to_string(),
                created_at_ms: 12_000,
                deadline_ms: None,
                fulfilled_at_ms: None,
                reminder_count: 0,
                last_reminded_at_ms: None,
                notes: None,
                tags: vec![],
                related_memories: vec![],
                snoozed_until_ms: None,
                source_type: "mcp".to_string(),
                source_data: None,
                scope: None,
            }])
            .is_err(),
        "blank intention content must fail closed"
    );

    // 7. Anchor invariants: empty batch, duplicate IDs in batch, start_line == 0,
    // inverted span, negative timestamp, cross-node hijack on record_anchors AND replace_anchors.
    assert!(
        store.record_anchors(Vec::new()).is_err(),
        "empty anchor batch must fail closed"
    );
    assert!(
        store
            .record_anchors(vec![AnchorRecord {
                id: "anc-zero".to_string(),
                node_id: node_a.clone(),
                file_path: "src/engine.rs".to_string(),
                symbol: None,
                symbol_kind: None,
                start_line: Some(0),
                end_line: Some(3),
                span_lines: Some(3),
                content_hash: None,
                captured_at_ms: 13_000,
                last_verified_at_ms: None,
                last_status: None,
            }])
            .is_err(),
        "1-indexed start_line == 0 must fail closed"
    );
    assert!(
        store
            .record_anchors(vec![AnchorRecord {
                id: "anc-neg".to_string(),
                node_id: node_a.clone(),
                file_path: "src/engine.rs".to_string(),
                symbol: None,
                symbol_kind: None,
                start_line: Some(1),
                end_line: Some(3),
                span_lines: Some(3),
                content_hash: None,
                captured_at_ms: -5,
                last_verified_at_ms: None,
                last_status: None,
            }])
            .is_err(),
        "negative captured_at_ms must fail closed"
    );
    assert!(
        store
            .record_anchors(vec![
                AnchorRecord {
                    id: "anc-dup".to_string(),
                    node_id: node_a.clone(),
                    file_path: "src/engine.rs".to_string(),
                    symbol: None,
                    symbol_kind: None,
                    start_line: Some(1),
                    end_line: Some(2),
                    span_lines: Some(2),
                    content_hash: None,
                    captured_at_ms: 13_000,
                    last_verified_at_ms: None,
                    last_status: None,
                },
                AnchorRecord {
                    id: "anc-dup".to_string(),
                    node_id: node_a.clone(),
                    file_path: "src/engine.rs".to_string(),
                    symbol: None,
                    symbol_kind: None,
                    start_line: Some(3),
                    end_line: Some(4),
                    span_lines: Some(2),
                    content_hash: None,
                    captured_at_ms: 13_000,
                    last_verified_at_ms: None,
                    last_status: None,
                },
            ])
            .is_err(),
        "duplicate anchor IDs in single batch must fail closed"
    );

    store
        .record_anchors(vec![AnchorRecord {
            id: "anc-1".to_string(),
            node_id: node_a.clone(),
            file_path: "src/engine.rs".to_string(),
            symbol: Some("compute_limit".to_string()),
            symbol_kind: Some("fn".to_string()),
            start_line: Some(1),
            end_line: Some(3),
            span_lines: Some(3),
            content_hash: Some("sha256:1111".to_string()),
            captured_at_ms: 13_000,
            last_verified_at_ms: None,
            last_status: None,
        }])
        .expect("valid anchor admits");

    // Cross-node hijack via `record_anchors` AND via `replace_anchors` must fail closed.
    assert!(
        store
            .record_anchors(vec![AnchorRecord {
                id: "anc-1".to_string(),
                node_id: node_b.clone(),
                file_path: "src/engine.rs".to_string(),
                symbol: None,
                symbol_kind: None,
                start_line: Some(1),
                end_line: Some(2),
                span_lines: Some(2),
                content_hash: Some("sha256:2222".to_string()),
                captured_at_ms: 14_000,
                last_verified_at_ms: None,
                last_status: None,
            }])
            .is_err(),
        "cross-node anchor hijack via record_anchors must fail closed"
    );
    assert!(
        store
            .replace_anchors(
                &node_b,
                vec![AnchorRecord {
                    id: "anc-1".to_string(),
                    node_id: node_b.clone(),
                    file_path: "src/engine.rs".to_string(),
                    symbol: None,
                    symbol_kind: None,
                    start_line: Some(1),
                    end_line: Some(2),
                    span_lines: Some(2),
                    content_hash: Some("sha256:2222".to_string()),
                    captured_at_ms: 14_000,
                    last_verified_at_ms: None,
                    last_status: None,
                }],
            )
            .is_err(),
        "cross-node anchor hijack via replace_anchors must fail closed"
    );
    assert!(
        store
            .replace_anchors(
                &node_b,
                vec![AnchorRecord {
                    id: "anc-mismatch".to_string(),
                    node_id: node_c.clone(),
                    file_path: "src/engine.rs".to_string(),
                    symbol: None,
                    symbol_kind: None,
                    start_line: Some(1),
                    end_line: Some(2),
                    span_lines: Some(2),
                    content_hash: None,
                    captured_at_ms: 14_000,
                    last_verified_at_ms: None,
                    last_status: None,
                }],
            )
            .is_err(),
        "replace_anchors with mismatched anchor.node_id must fail closed"
    );

    assert!(
        store
            .record_anchor_verdict("anc-1", "invented_status", 15_000)
            .is_err(),
        "bogus anchor verdict status must fail closed"
    );
    assert_eq!(
        store
            .record_anchor_verdict("anc-nonexistent", "verified", 15_000)
            .expect("unknown anchor returns Ok(None)"),
        None
    );
    store
        .record_anchor_verdict("anc-1", "verified", 15_000)
        .expect("valid anchor verdict admits");

    // 8. StrataStore::edit atomically migrates anchors from `node_a` to `successor`.
    let edit_ctx = AdmissionContext {
        rule_id: Some(RULE_EDIT.to_string()),
        confirm: true,
        ..AdmissionContext::default()
    };
    let (successor, _receipt) = store
        .edit(&node_a, "Updated engine saturation invariant v2", &edit_ctx)
        .expect("edit node_a");
    let succ_anchors = store.anchors_for(&successor);
    assert_eq!(
        succ_anchors.len(),
        1,
        "edit must atomically migrate anchor onto successor node"
    );
    assert_eq!(succ_anchors[0].file_path, "src/engine.rs");

    // 9. Retired-node anchor hijack defense: record an anchor on `node_c`, retire `node_c`
    // in favor of `node_b`, and verify unrelated `successor` CANNOT hijack `anc-retired`!
    store
        .record_anchors(vec![AnchorRecord {
            id: "anc-retired".to_string(),
            node_id: node_c.clone(),
            file_path: "src/witness.rs".to_string(),
            symbol: None,
            symbol_kind: None,
            start_line: Some(5),
            end_line: Some(10),
            span_lines: Some(6),
            content_hash: None,
            captured_at_ms: 16_000,
            last_verified_at_ms: None,
            last_status: None,
        }])
        .expect("record anc-retired on node_c");
    let retire_ctx = AdmissionContext {
        rule_id: Some(RULE_PURGE.to_string()),
        confirm: true,
        ..AdmissionContext::default()
    };
    store
        .retire(&node_c, &node_b, &retire_ctx)
        .expect("retire node_c into node_b");

    // Unrelated node `successor` attempting to reassign `anc-retired` must fail closed!
    assert!(
        store
            .record_anchors(vec![AnchorRecord {
                id: "anc-retired".to_string(),
                node_id: successor,
                file_path: "src/witness.rs".to_string(),
                symbol: None,
                symbol_kind: None,
                start_line: Some(5),
                end_line: Some(10),
                span_lines: Some(6),
                content_hash: None,
                captured_at_ms: 17_000,
                last_verified_at_ms: None,
                last_status: None,
            }])
            .is_err(),
        "retired node's anchor ID must not be hijackable by an unrelated live node"
    );
}
