#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Gate 8 integration test suite assertions"
)]
//! Gate 8 Referee-Lock Integration Suite:
//! 10-Year Virtual-Clock FSRS-7 Sweeps, Stopword-Immune RSB, Lexer-Tokenized `DecisionWhy`,
//! Multi-Language Lexer `anchor.rs` Relocation, and Zero-FP `security.rs` / `provenance.rs`.

use serde_json::json;
use tempfile::TempDir;
use vestige_core::advanced::retroactive_backfill::{
    BackfillCandidate, ExcludedCandidate, FailureEvent, IdentifierTier, RetroactiveBackfill,
    extract_entities, identifier_tier,
};
use vestige_core::codebase::{
    AnchorDraft, AnchorStatus, DecisionWhy, capture_anchor, verify_anchor,
};
use vestige_core::fsrs::{
    MAX_DIFFICULTY, MAX_STABILITY, MIN_DIFFICULTY, MIN_STABILITY, Rating, initial_state_fsrs7,
    next_interval_fsrs7, next_state_fsrs7, retrievability_fsrs7,
};
use vestige_core::provenance::ActorHlcClockTable;
use vestige_core::security::{SecretConfidence, SecretKind, scan_secrets};

#[test]
fn fsrs7_ten_year_virtual_clock_monotonicity_bounds_and_lapse_recovery() {
    let mut state = initial_state_fsrs7(Rating::Good);
    assert!(state.s_long >= MIN_STABILITY && state.s_long <= MAX_STABILITY);
    assert!(state.s_short >= MIN_STABILITY && state.s_short <= 0.8 * state.s_long + 1e-9);
    assert!(state.difficulty >= MIN_DIFFICULTY && state.difficulty <= MAX_DIFFICULTY);

    // 1. Strict forgetting-curve monotonicity across 10 years (0.1d .. 3,650d) on fixed state.
    let checkpoints = [0.1_f64, 1.0, 7.0, 30.0, 180.0, 365.0, 1_825.0, 3_650.0];
    let mut prev_r = 1.0_f64;
    for &day in &checkpoints {
        let r = retrievability_fsrs7(state, day);
        assert!(
            r.is_finite() && (0.0..=1.0).contains(&r),
            "retrievability out of [0, 1] at day {day}: {r}"
        );
        assert!(
            r < prev_r,
            "FSRS-7 forgetting curve must strictly decrease: R({day}) = {r} >= prev {prev_r}"
        );
        prev_r = r;
    }

    // 2. Virtual-clock 10-year (3,652.5d) spaced-review simulation at 90% target retention.
    let mut virtual_day = 0.0_f64;
    let mut review_count = 0usize;
    while virtual_day < 3_652.5 {
        let interval = next_interval_fsrs7(state, 0.90).max(1.0);
        assert!(interval.is_finite() && interval <= MAX_STABILITY);
        let next = next_state_fsrs7(state, interval, Rating::Good);
        assert!(
            next.s_long > state.s_long || (MAX_STABILITY - state.s_long) < 1.0,
            "Good review at virtual day {virtual_day:.1} must grow S_long: {} -> {}",
            state.s_long,
            next.s_long
        );
        assert!(next.s_short <= 0.8 * next.s_long + 1e-9);
        assert!((MIN_DIFFICULTY..=MAX_DIFFICULTY).contains(&next.difficulty));
        state = next;
        virtual_day += interval;
        review_count += 1;
        assert!(review_count <= 256, "review loop must advance across 10yr");
    }
    assert!(review_count >= 5);
    assert!(state.s_long > 180.0);

    // 3. Lapse (`Rating::Again`) after 10 years strictly drops long-term stability without NaN/underflow.
    let pre_lapse = state.s_long;
    let lapsed = next_state_fsrs7(state, 90.0, Rating::Again);
    assert!(lapsed.s_long.is_finite() && lapsed.s_long >= MIN_STABILITY);
    assert!(
        lapsed.s_long < pre_lapse,
        "Rating::Again lapse must reduce S_long: {} vs {}",
        lapsed.s_long,
        pre_lapse
    );
}

#[test]
fn rsb_filters_closed_class_stopwords_and_counts_excluded_before_truncation() {
    for stop in [
        "that", "with", "from", "because", "should", "would", "their", "about", "which", "where",
        "these", "those", "while", "through",
    ] {
        assert_eq!(
            identifier_tier(stop),
            None,
            "closed-class stopword '{stop}' must never enter IdentifierTier::Word"
        );
    }
    assert_eq!(
        identifier_tier("strata_wal_commit"),
        Some(IdentifierTier::Code)
    );
    assert_eq!(
        identifier_tier("src/retrieval/mod.rs"),
        Some(IdentifierTier::Path)
    );
    assert_eq!(identifier_tier("1.4.2"), Some(IdentifierTier::Version));

    let prose_a = "Because that would have been with their other system while going through these";
    let prose_b = "Should that also have been from their other component while going through those";
    let ents_a = extract_entities(prose_a, &[]);
    let ents_b = extract_entities(prose_b, &[]);
    assert!(!ents_a.contains(&"because".to_string()));
    assert!(!ents_a.contains(&"their".to_string()));
    assert!(!ents_b.contains(&"should".to_string()));

    let engine = RetroactiveBackfill {
        max_rejections: 3,
        ..RetroactiveBackfill::default()
    };

    // Stopword-only candidate must NOT link, whereas real technical handle `strata_wal_commit` MUST link.
    let failure = FailureEvent {
        id: "fail-1".to_string(),
        content: "Panic during strata_wal_commit because their buffer would overflow".to_string(),
        entities: extract_entities(
            "Panic during strata_wal_commit because their buffer would overflow",
            &[],
        ),
        tags: vec!["failure".to_string()],
        prediction_error: 0.92,
        manual: false,
    };
    let candidates = vec![
        BackfillCandidate {
            id: "mem-prose-noise".to_string(),
            content: prose_a.to_string(),
            entities: vec![
                "because".to_string(),
                "their".to_string(),
                "would".to_string(),
            ],
            age_days_before_failure: 2.0,
            stability: 4.0,
            via_supersession_of: None,
            is_change_record: false,
        },
        BackfillCandidate {
            id: "mem-real-cause".to_string(),
            content: "Adjusted strata_wal_commit fsync batch threshold".to_string(),
            entities: extract_entities("Adjusted strata_wal_commit fsync batch threshold", &[]),
            age_days_before_failure: 3.0,
            stability: 4.0,
            via_supersession_of: None,
            is_change_record: true,
        },
    ];
    let res = engine.run(&failure, &candidates);
    assert!(res.triggered);
    assert_eq!(res.causes.len(), 1);
    assert_eq!(res.causes[0].memory_id, "mem-real-cause");
    assert!(res.causes[0].promoted_stability > 4.0);

    // Pre-truncation `matched_but_excluded` verification: 5 excluded records with max_rejections = 3.
    let excluded: Vec<ExcludedCandidate> = (0..5)
        .map(|i| ExcludedCandidate {
            candidate: BackfillCandidate {
                id: format!("excl-{i}"),
                content: "strata_wal_commit excluded record".to_string(),
                entities: vec!["strata_wal_commit".to_string()],
                age_days_before_failure: 1.0,
                stability: 2.0,
                via_supersession_of: None,
                is_change_record: false,
            },
            reason: "quarantined".to_string(),
        })
        .collect();
    let gap_res = engine.run_trail(&failure, &[], &excluded);
    assert_eq!(gap_res.causes.len(), 0);
    assert_eq!(gap_res.rejected.len(), 3);
    let gap_note = gap_res.gap.expect("gap must be reported").note;
    assert!(
        gap_note.starts_with("5 record(s) share entities"),
        "matched_but_excluded must be counted BEFORE max_rejections truncation, got: {gap_note}"
    );
}

#[test]
fn lexer_tokenized_decision_why_zero_comment_fp_and_comment_to_code_promotion_block() {
    let raw_content = "\
Keep HTTP transport zero-dependency in vestige-core.

[DECISION-WHY]
Root Cause: Pulling async HTTP runtime clients bloats static binaries and violates offline airgap guarantees.
Invariant: Zero external network client crates or boxed fixed-array indirections in core crates.
Rejected Alternatives: `Box<[u8; 32]>` => REJECTED: unnecessary heap allocation on 32-byte digest; `fn() -> Result<T, E>` -> REJECTED: dynamic function pointer indirection; `reqwest` => REJECTED: forbidden network client dependency
Verification: cargo tree -p vestige-core --edges normal
";

    let dw = DecisionWhy::validate_required_ext(&json!({}), raw_content, true)
        .expect("backticked Rust types containing ';' and '->' must parse intact");
    assert_eq!(dw.rejected_alternatives.len(), 3);
    assert_eq!(dw.rejected_alternatives[0].alternative, "`Box<[u8; 32]>`");
    assert_eq!(
        dw.rejected_alternatives[1].alternative,
        "`fn() -> Result<T, E>`"
    );
    assert_eq!(dw.rejected_alternatives[2].alternative, "`reqwest`");

    // 1. Mentioning rejected identifiers inside //, /* */, # comments, or string/raw-string literals => 0 blocks.
    let safe_comment_and_strings = r##"
        // WARNING: never reintroduce reqwest or Box<[u8; 32]> in this module!
        /* Historical note:
           reqwest::Client::new() was removed in v7.2.
        */
        # Python helper comment mentioning reqwest
        pub fn transport_banner<'a>(label: &'a str) -> &'static str {
            let _msg = "reqwest is banned by Gate 2 wiring audit";
            let _raw = r#"do not call reqwest::get("https://example.com")"#;
            let _ = label;
            "offline-only"
        }
    "##;
    assert_eq!(
        dw.check_counterfactual_violation(None, safe_comment_and_strings),
        None,
        "comments, raw strings, and lifetimes must produce 0 false counterfactual violations"
    );

    // 2. Comment-to-code promotion MUST be 100% caught and blocked!
    let old_with_comment_only = "\
// Architecture invariant: do not call reqwest anywhere in vestige-core.
pub fn fetch_manifest() -> Result<Vec<u8>, String> {
    Ok(Vec::new())
}
";
    let new_promoting_to_code = "\
// Architecture invariant: do not call reqwest anywhere in vestige-core.
pub fn fetch_manifest() -> Result<Vec<u8>, String> {
    let body = reqwest::blocking::get(\"http://localhost\")?;
    Ok(body)
}
";
    let violation = dw
        .check_counterfactual_violation(Some(old_with_comment_only), new_promoting_to_code)
        .expect("promoting reqwest from a comment in old_text into executable code in new_text MUST block");
    assert_eq!(violation.0, "reqwest");

    // 3. Backticked compound Rust type `Box<[u8; 32]>` promoted into executable code MUST block even with extra spacing.
    let new_boxed_digest = "pub struct KeyWrap { inner: Box< [u8; 32] > }";
    let type_violation = dw
        .check_counterfactual_violation(Some("pub struct KeyWrap { inner: [u8; 32] }"), new_boxed_digest)
        .expect("reintroducing rejected Box<[u8; 32]> type must block");
    assert_eq!(type_violation.0, "Box<[u8; 32]>");
}

#[test]
fn anchor_lexer_handles_doc_comments_raw_strings_multiline_comments_python_and_ts_relocation() {
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path();

    // 1. Rust file with doc-comment mentioning `fn verify_seal()`, multiline comment with `{`, and raw string with `"{"`.
    let rs_initial = r##"//! Seal verifier module.
/// Example usage:
/// ```
/// fn verify_seal() {}
/// ```
/*
   fn verify_seal() {
       unclosed brace in block comment: {{{
*/
pub fn verify_seal(payload: &[u8]) -> bool {
    let _ unbalanced_raw = r#"{{{ fn verify_seal() not_a_brace"#;
    !payload.is_empty()
}
"##;
    std::fs::write(root.join("seal.rs"), rs_initial).expect("write seal.rs");
    let rs_anchor = capture_anchor(
        "node-rs",
        root,
        &AnchorDraft::parse("seal.rs#verify_seal"),
    );
    assert_eq!(
        rs_anchor.start_line,
        Some(10),
        "doc-comment and block-comment mentions must never hijack real fn definition at line 10"
    );
    assert_eq!(rs_anchor.end_line, Some(13));
    assert_eq!(
        verify_anchor(&rs_anchor, root).status,
        AnchorStatus::Verified
    );

    // Relocate `verify_seal` down by inserting preamble functions above it.
    let rs_moved = format!(
        "// Added preamble\npub fn helper_a() -> u32 {{\n    42\n}}\n\n{rs_initial}"
    );
    std::fs::write(root.join("seal.rs"), rs_moved).expect("rewrite seal.rs");
    let rs_verdict = verify_anchor(&rs_anchor, root);
    assert_eq!(rs_verdict.status, AnchorStatus::Moved);
    assert_eq!(rs_verdict.current_line, Some(15));

    // 2. Python `def` containing nested dict literal `{...}` and multiline `"""..."""` docstring.
    let py_src = "\
def compute_budget(config):
    \"\"\"
    def compute_budget(fake):
        pass
    \"\"\"
    defaults = {
        \"max_tokens\": 4096,
        \"strict\": True,
    }
    return config.get(\"max_tokens\", defaults[\"max_tokens\"])

def trailing_fn():
    return 0
";
    std::fs::write(root.join("budget.py"), py_src).expect("write budget.py");
    let py_anchor = capture_anchor(
        "node-py",
        root,
        &AnchorDraft::parse("budget.py#compute_budget"),
    );
    assert_eq!(py_anchor.start_line, Some(1));
    assert_eq!(
        py_anchor.end_line,
        Some(10),
        "Python dict literal braces must not truncate indentation-scoped def block early"
    );
    assert_eq!(
        verify_anchor(&py_anchor, root).status,
        AnchorStatus::Verified
    );

    // 3. TypeScript function with inline `{ ... }` parameter AND return-type annotation before body `{`.
    let ts_src = "\
export function parseEnvelope(
    opts: { strict: boolean; maxBytes: number },
): { accepted: boolean; code: number } {
    if (!opts.strict) {
        return { accepted: true, code: 200 };
    }
    return { accepted: opts.maxBytes > 0, code: 202 };
}
";
    std::fs::write(root.join("envelope.ts"), ts_src).expect("write envelope.ts");
    let ts_anchor = capture_anchor(
        "node-ts",
        root,
        &AnchorDraft::parse("envelope.ts#parseEnvelope"),
    );
    assert_eq!(ts_anchor.start_line, Some(1));
    assert_eq!(
        ts_anchor.end_line,
        Some(8),
        "TS inline object parameter/return types must not close function span before line 8"
    );
    assert_eq!(
        verify_anchor(&ts_anchor, root).status,
        AnchorStatus::Verified
    );
}

#[test]
fn security_zero_fp_corpus_and_provenance_actor_hlc_skew_tolerance() {
    // 1. Enterprise developer false-positive corpus MUST produce 0 secret findings.
    let benign_inputs = [
        r#"const PEM_HEADER: &str = "-----BEGIN PRIVATE KEY-----";"#,
        r#"if line.starts_with("-----BEGIN RSA PRIVATE KEY-----") { parse_pem(); }"#,
        "mod password_reset_token_verification_v2_handler;",
        "crates/auth/src/password_reset_token_verification_v2_handler.rs",
        "Country code lookup matched SLOVAKIA and ASIA_PACIFIC_REGION in table.",
        "git checkout -b fix/task-123-build-sk-1234",
        "AWS docs placeholder: AKIAIOSFODNN7EXAMPLE and AKIA0000000000000000",
        "sha512-NhX4k0AKIA9f8d2m3n4p5q6r7s8t9u0v1w2x3y4z5A6B7C8D9E0F1G2H3I4J5K6L==",
    ];
    for sample in benign_inputs {
        let findings = scan_secrets(sample);
        assert!(
            findings.is_empty(),
            "false-positive secret trigger on benign developer text `{sample}`: {findings:?}"
        );
    }

    // 2. Genuine high-entropy PEM private key and token-bounded AWS key MUST block ingestion.
    let real_pem = "\
-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC9x8mP2kL7vQ4n
R3tW6yZ1cH5jF8dG0sA4bN9vM2pX7qK3wE6rT1yU8iO5pA2sD9fG4hJ7kL0zX3cV
-----END PRIVATE KEY-----";
    let pem_findings = scan_secrets(real_pem);
    assert!(
        pem_findings
            .iter()
            .any(|f| f.kind == SecretKind::PemPrivateKey
                && f.confidence == SecretConfidence::Blocking),
        "real high-entropy PEM key with footer must block: {pem_findings:?}"
    );

    let real_aws = "export AWS_ACCESS_KEY_ID=AKIA9R4X7M2Q8K5P3W6N";
    let aws_findings = scan_secrets(real_aws);
    assert!(
        aws_findings
            .iter()
            .any(|f| f.kind == SecretKind::AwsAccessKeyId
                && f.confidence == SecretConfidence::Blocking),
        "token-bounded high-entropy AWS key must block: {aws_findings:?}"
    );

    // 3. Per-actor HLC skew tolerance (`<= 5,000ms` allowed; `> 5,000ms` rejected; multi-tab isolated).
    let mut clocks = ActorHlcClockTable::with_capacity_and_skew(16, 5_000);
    let t0 = 1_765_900_000_000_u64;
    assert!(clocks.observe("tab-a", t0).is_ok());
    // 4.5s NTP/WSL2 backward jitter on same actor is tolerated and advances logical counter.
    let hlc_jitter = clocks
        .observe("tab-a", t0 - 4_500)
        .expect("4.5s backward jitter within 5,000ms tolerance must pass");
    assert_eq!(hlc_jitter.wall_ms, t0);
    assert_eq!(hlc_jitter.logical, 1);
    // Independent IDE tab with earlier timestamp never collides with tab-a's watermark.
    assert!(clocks.observe("tab-b", t0 - 60_000).is_ok());
    // Backward spoof > 5,000ms on tab-a is deterministically rejected.
    let spoof_err = clocks
        .observe("tab-a", t0 - 6_500)
        .expect_err(">5s backward clock spoof must be rejected");
    assert!(spoof_err.to_string().contains("CLOCK_SPOOF_REJECTED"));
}
