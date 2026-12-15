//! End-to-end tests for HyperAST + LZ-End zero-decompression structural history.

use std::time::Instant;
use strata::hyperast_lzend::{AstNodeId, HyperAstStore, LzEndLog};

#[test]
fn hyperast_achieves_over_90_percent_cross_commit_dedup_and_preserves_birth_commit() {
    let mut store = HyperAstStore::new();

    // Build a realistic module AST containing 50 leaf helper nodes across 20 commits where only 1 leaf changes.
    let mut base_children: Vec<AstNodeId> = Vec::with_capacity(50);
    for idx in 0..50_usize {
        let id = store.intern_subtree(
            "fn_item",
            &format!("helper_fn_{idx}_logic_token"),
            &[],
            "commit-0001-genesis",
        );
        base_children.push(id);
    }
    let root_v1 = store.intern_subtree("module", "core_mod", &base_children, "commit-0001-genesis");
    assert!(store.may_contain_token(&root_v1, "helper_fn_42_logic_token"));
    assert!(!store.may_contain_token(&root_v1, "nonexistent_z9_symbol_xyz"));

    // Simulate 24 follow-up commits mutating only element 0 while re-interning all 50 functions.
    for rev in 2..=25_usize {
        let rev_sha = format!("commit-{rev:04}");
        let mut next_children = Vec::with_capacity(50);
        let edited_leaf = store.intern_subtree(
            "fn_item",
            &format!("helper_fn_0_logic_v{rev}"),
            &[],
            &rev_sha,
        );
        next_children.push(edited_leaf);
        for idx in 1..50_usize {
            let untouched = store.intern_subtree(
                "fn_item",
                &format!("helper_fn_{idx}_logic_token"),
                &[],
                &rev_sha,
            );
            next_children.push(untouched);
        }
        let _root_rev = store.intern_subtree("module", "core_mod", &next_children, &rev_sha);
    }

    assert_eq!(
        store.birth_commit(base_children.get(42).unwrap()),
        Some("commit-0001-genesis"),
        "unchanged AST subtree must retain its original birth commit"
    );
    assert!(
        store.dedup_ratio_bps() >= 9_000,
        "cross-commit AST dedup must save >= 90%, got {} bps (unique={} logical={})",
        store.dedup_ratio_bps(),
        store.unique_node_count(),
        store.logical_intern_count()
    );
}

#[test]
fn lzend_log_extracts_historical_slice_without_decompressing_from_byte_zero() {
    let mut log = LzEndLog::new();
    let mut expected_all = Vec::new();

    // Append >1 MB of structured Strata commit turns with periodic variations.
    for turn in 0..8_192_usize {
        let frame = format!(
            "{{\"turn\":{:05},\"actor\":\"vestige-agent\",\"status\":\"VERIFIED_ANCHOR\"}}\n",
            turn % 64
        );
        log.append_segment(frame.as_bytes());
        expected_all.extend_from_slice(frame.as_bytes());
    }
    assert!(log.verify_merkle_chain());
    assert!(log.total_uncompressed_bytes() > 500_000);

    // Strip encoder buffer completely so extraction can ONLY consult compressed LZ-End phrases.
    log.seal_for_read_only();
    assert!(
        log.phrase_count() < expected_all.len() / 5,
        "LZ-End must compress repetitive logs heavily: phrases={} bytes={}",
        log.phrase_count(),
        expected_all.len()
    );

    let slice_start = expected_all.len() - 190_000;
    let slice_len = 256;
    let started = Instant::now();
    let extracted = log.extract_slice(slice_start, slice_len);
    let elapsed = started.elapsed();

    assert_eq!(
        extracted.as_slice(),
        &expected_all[slice_start..slice_start + slice_len]
    );
    assert!(
        elapsed.as_millis() < 25,
        "random-access extraction took too long: {:?}",
        elapsed
    );

    // Audit regression: sealed log rejects post-seal appends and keeps total_uncompressed_bytes monotonic.
    let bytes_before = log.total_uncompressed_bytes();
    assert!(log.is_sealed());
    assert!(log.try_append_segment(b"tamper").is_err());
    assert_eq!(log.total_uncompressed_bytes(), bytes_before);
}
