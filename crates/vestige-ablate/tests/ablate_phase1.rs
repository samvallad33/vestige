use std::collections::BTreeSet;
use std::fs;

use tempfile::TempDir;
use vestige_ablate::atomic::blake3_hex;
use vestige_ablate::deny::{
    has_python_blindspot, has_rust_blindspot_attr, scarf_ident_in_string_literal,
};
use vestige_ablate::ledger::{TouchedEntry, record_touched_entry};
use vestige_ablate::receipt::ReceiptEnvelope;
use vestige_ablate::tier0::run_tier0_on_file;
use vestige_ablate::{
    AblateConfig, AblateMode, Harness, format_stop_feedback, run_ablate, should_short_circuit_stop,
    undo_receipt,
};

#[test]
fn tier0_strips_slop_inside_touched_ranges_only_and_preserves_untouched() {
    let src = "\
// Updated to use fast path
fn legacy_untouched() {
    // Changed from old impl
    let x = 1;
    let _ = x;
}
fn agent_fn() {
    // as requested
    // count value 42
    let count_value = 42;
    assert!(true);
    let _ = count_value;
}
";
    let out = run_tier0_on_file("src/main.rs", src, &[(7, 13)], &BTreeSet::new(), false);
    assert!(out.after_source.contains("// Changed from old impl"));
    assert!(out.after_source.contains("// Updated to use fast path"));
    assert!(!out.after_source.contains("// as requested"));
    assert!(!out.after_source.contains("// count value 42"));
    assert!(!out.after_source.contains("assert!(true);"));
    assert!(out.stripped.len() >= 3, "got {:?}", out.stripped);
}

#[test]
fn red_team_vetoes_protect_safety_attrs_and_scarf() {
    assert!(has_rust_blindspot_attr(
        "#[cfg(windows)]\nfn foo() {}",
        false
    ));
    assert!(has_rust_blindspot_attr(
        "#[repr(C)]\nstruct Bar { a: u8 }",
        false
    ));
    assert!(has_rust_blindspot_attr("extern \"C\" fn cb() {}", false));
    assert!(has_rust_blindspot_attr("pub fn exported() {}", true));
    assert!(has_python_blindspot("@route('/')\ndef index(): pass"));
    assert!(scarf_ident_in_string_literal(
        "my_handler",
        "routes = ['my_handler']"
    ));

    let src = "// SAFETY: invariant holds across threads\nunsafe { std::ptr::null::<u8>(); }\n";
    let out = run_tier0_on_file("src/lib.rs", src, &[(1, 2)], &BTreeSet::new(), true);
    assert_eq!(out.after_source, src);
    assert_eq!(out.stripped, []);
}

#[test]
fn dirty_file_skipped_without_mutation() {
    let td = TempDir::new().expect("tempdir");
    let repo = td.path();
    fs::create_dir_all(repo.join("src")).expect("mkdir");
    let file = repo.join("src/app.rs");
    let agent_src = "// as requested\nfn ok() {}\n";
    fs::write(&file, agent_src).expect("write agent");
    record_touched_entry(
        repo,
        "s1",
        &TouchedEntry {
            path: "src/app.rs".into(),
            touched_line_ranges: vec![(1, 2)],
            post_write_blake3: blake3_hex(agent_src.as_bytes()),
            created_symbols: Vec::new(),
            timestamp_ms: 1,
        },
    )
    .expect("record");

    let human_src = "// human edited this\nfn ok() {}\n";
    fs::write(&file, human_src).expect("human edit");
    let res = run_ablate(
        repo,
        &AblateConfig {
            mode: AblateMode::Auto,
            session_id: "s1".into(),
            ..AblateConfig::default()
        },
    )
    .expect("run_ablate");
    assert_eq!(res.skipped_dirty_files, vec!["src/app.rs"]);
    assert_eq!(fs::read_to_string(&file).expect("read"), human_src);
}

#[test]
fn loop_guard_and_harness_stop_schemas() {
    let td = TempDir::new().expect("tempdir");
    assert!(should_short_circuit_stop(td.path(), "s1", true, 0, None));
    assert!(should_short_circuit_stop(td.path(), "s1", false, 1, None));
    assert!(should_short_circuit_stop(
        td.path(),
        "s1",
        false,
        0,
        Some("aborted")
    ));
    assert!(should_short_circuit_stop(
        td.path(),
        "empty-sess",
        false,
        0,
        None
    ));

    let fake = vestige_ablate::AblateResult {
        short_id: "abc123def456".into(),
        mode: AblateMode::Auto,
        elapsed_ms: 4,
        files_modified: 1,
        lines_removed: 2,
        stripped: vec![vestige_ablate::tier0::StrippedHunk {
            hunk_id: "t0-1".into(),
            file: "src/a.rs".into(),
            line_range: (1, 2),
            category: "meta_comment".into(),
            lines_removed: 2,
            snippet: "// as requested".into(),
        }],
        ..vestige_ablate::AblateResult::default()
    };
    let codex = format_stop_feedback(Harness::Codex, &fake).expect("codex json");
    assert!(codex.get("systemMessage").is_some());
    assert!(codex.get("hookSpecificOutput").is_none());

    let cursor = format_stop_feedback(Harness::Cursor, &fake).expect("cursor json");
    assert_eq!(cursor, serde_json::json!({}));

    let claude = format_stop_feedback(Harness::Claude, &fake).expect("claude json");
    assert!(claude.get("hookSpecificOutput").is_some());
}

#[test]
fn transactional_auto_ablate_receipt_and_undo_round_trip() {
    let td = TempDir::new().expect("tempdir");
    let repo = td.path();
    fs::create_dir_all(repo.join("src")).expect("mkdir");
    let file = repo.join("src/pay.rs");
    let orig =
        "fn charge(c: i64) -> bool {\n    // as requested\n    assert!(true);\n    c > 0\n}\n";
    fs::write(&file, orig).expect("write");
    record_touched_entry(
        repo,
        "undo-sess",
        &TouchedEntry {
            path: "src/pay.rs".into(),
            touched_line_ranges: vec![(1, 5)],
            post_write_blake3: blake3_hex(orig.as_bytes()),
            created_symbols: Vec::new(),
            timestamp_ms: 10,
        },
    )
    .expect("ledger");

    let res = run_ablate(
        repo,
        &AblateConfig {
            mode: AblateMode::Auto,
            session_id: "undo-sess".into(),
            ..AblateConfig::default()
        },
    )
    .expect("ablate auto");
    assert_eq!(res.files_modified, 1);
    assert!(res.lines_removed >= 2);
    let after = fs::read_to_string(&file).expect("after");
    assert!(!after.contains("// as requested"));
    assert!(!after.contains("assert!(true);"));

    let env = res.envelope.expect("receipt envelope");
    match env {
        ReceiptEnvelope::Unsigned { payload } => {
            assert!(!payload.signed);
            let digest = &payload.statement.subject[0].digest;
            assert!(digest.contains_key("blake3"));
            assert!(digest.contains_key("sha256"));
        }
        ReceiptEnvelope::Dsse { .. } => panic!("expected unsigned without signer"),
    }

    let restored_tree = undo_receipt(repo, &res.short_id, false).expect("undo");
    assert_ne!(restored_tree, "");
    assert_eq!(fs::read_to_string(&file).expect("restored"), orig);
}

#[test]
fn tier1_parse_ruff_json_filters_safe_and_touched_ranges() {
    let source = "import os\nimport sys\nprint(1)\n";
    let ruff_json = serde_json::json!([
        {
            "code": "F401",
            "fix": {
                "applicability": "safe",
                "edits": [{
                    "content": "",
                    "location": {"row": 1, "column": 1},
                    "end_location": {"row": 2, "column": 1}
                }]
            }
        },
        {
            "code": "F401",
            "fix": {
                "applicability": "unsafe",
                "edits": [{
                    "content": "",
                    "location": {"row": 2, "column": 1},
                    "end_location": {"row": 3, "column": 1}
                }]
            }
        },
        {
            "code": "E701",
            "fix": {
                "applicability": "safe",
                "edits": [{
                    "content": "pass\n",
                    "location": {"row": 3, "column": 1},
                    "end_location": {"row": 3, "column": 9}
                }]
            }
        }
    ])
    .to_string();

    let edits =
        vestige_ablate::tier1::parse_ruff_json_edits(ruff_json.as_bytes(), source, &[(1, 2)]);
    assert_eq!(edits.len(), 1);
    assert_eq!(edits[0].rule, "F401");
    assert_eq!(edits[0].start, 0);
    assert_eq!(edits[0].end, "import os\n".len());
}

#[test]
fn tier1_apply_reverse_byte_edits_skips_overlaps_and_keeps_offsets() {
    let source = "alpha beta gamma";
    let edits = vec![
        vestige_ablate::tier1::ByteEdit {
            start: 0,
            end: 5,
            replacement: "A".into(),
            rule: "r1".into(),
        },
        vestige_ablate::tier1::ByteEdit {
            start: 6,
            end: 10,
            replacement: "B".into(),
            rule: "r2".into(),
        },
        // Overlaps with [6, 10) and must be skipped.
        vestige_ablate::tier1::ByteEdit {
            start: 8,
            end: 12,
            replacement: "X".into(),
            rule: "r3".into(),
        },
        vestige_ablate::tier1::ByteEdit {
            start: 11,
            end: 16,
            replacement: "G".into(),
            rule: "r4".into(),
        },
    ];
    let (out, applied) = vestige_ablate::tier1::apply_reverse_byte_edits(source, edits);
    assert_eq!(applied, 3);
    assert_eq!(out, "A B G");
}

#[test]
fn tier2_parse_lcov_uncovered_lines_and_hunk_protection() {
    let lcov = "\
TN:
SF:crates\\demo\\src\\lib.rs
DA:1,3
DA:2,0
DA:5,0
end_of_record
SF:crates/other/src/main.rs
DA:3,0
end_of_record
";
    let uncov = vestige_ablate::tier2::parse_lcov_uncovered_lines(lcov, "crates/demo/src/lib.rs");
    assert_eq!(uncov, BTreeSet::from([2usize, 5usize]));
    assert!(vestige_ablate::tier2::is_hunk_coverage_protected(
        (1, 2),
        &uncov
    ));
    assert!(vestige_ablate::tier2::is_hunk_coverage_protected(
        (4, 6),
        &uncov
    ));
    assert!(!vestige_ablate::tier2::is_hunk_coverage_protected(
        (3, 4),
        &uncov
    ));
}

#[test]
fn p0_ast_dead_branch_multiline_crlf_and_python_pass_safety() {
    let rust_src = "fn demo(false_flag: bool) -> i32 {\r\n    let s = \"line1\r\n// as requested\r\nassert!(true);\";\r\n    if false_flag {\r\n        return 1;\r\n    }\r\n    if false {\r\n        return 2;\r\n    } else {\r\n        return 3;\r\n    }\r\n}\r\n";
    let out = run_tier0_on_file("src/demo.rs", rust_src, &[(1, 20)], &BTreeSet::new(), false);
    assert_eq!(
        out.after_source, rust_src,
        "live code / multiline string / CRLF must be preserved"
    );

    let py_src = "def f():\n    assert True\n";
    let py_out = run_tier0_on_file("app.py", py_src, &[(1, 2)], &BTreeSet::new(), false);
    assert!(
        py_out.after_source.contains("pass"),
        "sole assert True in Python block must keep valid indent: {:?}",
        py_out.after_source
    );
}

#[test]
fn p0_path_traversal_and_undo_human_edit_refusal() {
    assert!(vestige_ablate::ledger::validate_snapshot_id("../evil").is_err());
    assert!(vestige_ablate::ledger::validate_snapshot_id("abc/def").is_err());
    assert!(vestige_ablate::ledger::validate_snapshot_id("abc-123_def").is_ok());

    let td = TempDir::new().expect("tempdir");
    let repo = td.path();
    assert!(vestige_ablate::ledger::ensure_contained_path(repo, "../escape.rs").is_err());

    fs::create_dir_all(repo.join("src")).expect("mkdir");
    let file = repo.join("src/p.rs");
    let orig = "fn p() {\n    // as requested\n    let x = 1;\n    let _ = x;\n}\n";
    fs::write(&file, orig).expect("write");
    record_touched_entry(
        repo,
        "s-undo-safe",
        &TouchedEntry {
            path: "src/p.rs".into(),
            touched_line_ranges: vec![(1, 5)],
            post_write_blake3: blake3_hex(orig.as_bytes()),
            created_symbols: Vec::new(),
            timestamp_ms: 1,
        },
    )
    .expect("ledger");
    let res = run_ablate(
        repo,
        &AblateConfig {
            mode: AblateMode::Auto,
            session_id: "s-undo-safe".into(),
            ..AblateConfig::default()
        },
    )
    .expect("ablate");
    let human = "fn p() { /* human edit */ }\n";
    fs::write(&file, human).expect("human edit");
    assert!(
        undo_receipt(repo, &res.short_id, false).is_err(),
        "undo without --force must refuse human edits"
    );
    assert_eq!(fs::read_to_string(&file).expect("still human"), human);
    assert!(
        undo_receipt(repo, &res.short_id, true).is_ok(),
        "undo --force must succeed"
    );
    assert_eq!(fs::read_to_string(&file).expect("restored"), orig);
}
