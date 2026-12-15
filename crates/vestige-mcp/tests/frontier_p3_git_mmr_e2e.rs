#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Phase P3 pure-Rust Git, sandboxed ablation & MMR proof E2E tests"
)]
//! Phase P3 Verification Suite (Modules 3A & 3C).
//!
//! Verifies:
//! 1. Pure-Rust `gix` in-process blame against a real live Git repository (`engine == "gix"`).
//! 2. Complete Git C-quoted path unescaping (UTF-8 octal sequences + escapes).
//! 3. Pure-Rust order-independent `stable_patch_id_native` matching across reordered files & whitespace shifts.
//! 4. Sandboxed `Vec<String>` argv parser (blocking shell metacharacters `|`, `;`, `&&`, `$(`, `>`),
//!    `env_clear()` secret isolation, 4KB head/tail `RingCapture`, and `process-wrap` execution.
//! 5. Pure in-memory byte-slice unified hunk patching (forward & reverse, zero `git apply`).
//! 6. 2-stage deterministic `ddmin` + `ProbDD` counterfactual minimizer isolating 2 interacting
//!    hunks out of 32 in O(log m) oracle calls.
//! 7. Native BLAKE3 MMR (`0x00` leaf / `0x01` merge) inclusion proofs + `VerifiedTip` O(Delta) cache.
//! 8. RFC 8785 JCS DSSE + C2SP `signed-note` v1.1.0 with `ed25519-dalek` `verify_strict`.
//! 9. UUIDv7 chronological receipt IDs, cycle-guarded `resolve_active_node`, and token-boundary
//!    keyed-BLAKE3 `redact_memory_ids`.

use std::collections::BTreeMap;
use std::process::Command;
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use serde_json::json;
use vestige_mcp::tools::git_native::{
    RING_CAPTURE_HALF_BYTES, RingCapture, apply_hunks_in_memory, blame_lines_native,
    canonical_repo_path, minimize_causal_hunks_ddmin_probdd, parse_oracle_argv,
    parse_unified_hunks, run_sandboxed_oracle, stable_patch_id_native, unquote_git_c_path,
};
use vestige_mcp::tools::mmr_proof::{
    Blake3Mmr, VerifiedTip, format_c2sp_signed_note, new_receipt_id_v7, redact_memory_ids,
    resolve_active_node, sign_jcs_dsse, verify_c2sp_signed_note_strict, verify_jcs_dsse_strict,
};

fn init_temp_git_repo() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let run = |args: &[&str]| {
        let status = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args(args)
            .status()
            .expect("spawn git");
        assert!(status.success(), "git {args:?} failed");
    };
    run(&["init", "-q"]);
    run(&["config", "user.name", "Vestige Tester"]);
    run(&["config", "user.email", "tester@vestige.local"]);

    std::fs::create_dir_all(dir.path().join("src")).expect("mkdir");
    std::fs::write(
        dir.path().join("src/auth.rs"),
        "pub fn verify(tok: &str) -> bool {\n    !tok.is_empty()\n}\n",
    )
    .expect("write");
    run(&["add", "."]);
    run(&["commit", "-q", "-m", "feat: add verify"]);
    dir
}

#[test]
fn pure_rust_gix_blame_c_unquote_and_stable_patch_id() {
    let repo = init_temp_git_repo();
    let clean_root = canonical_repo_path(repo.path()).expect("dunce canonicalize");
    assert!(
        !clean_root.to_string_lossy().starts_with(r"\\?\"),
        "dunce must strip Windows UNC verbatim prefix"
    );

    let blamed = blame_lines_native(&clean_root, "HEAD", "src/auth.rs", Some(1), Some(3))
        .expect("native gix blame");
    assert_eq!(blamed.len(), 1);
    assert_eq!(
        blamed[0].engine, "gix",
        "must execute in-process via pure-Rust gix, not git subprocess"
    );
    assert_eq!(blamed[0].author, "Vestige Tester");
    assert_eq!(blamed[0].lines_blamed, 3);

    // Complete Git C-path unquoting (UTF-8 octal bytes `\303\251` -> `é`).
    assert_eq!(
        unquote_git_c_path(r#""src/caf\303\251\tfile\\name.rs""#),
        "src/café\tfile\\name.rs"
    );
    assert_eq!(unquote_git_c_path("src/plain.rs"), "src/plain.rs");

    // Pure-Rust order-independent `stable_patch_id_native`.
    let diff_ab = "\
diff --git a/a.rs b/a.rs
index 1111111..2222222 100644
--- a/a.rs
+++ b/a.rs
@@ -1,2 +1,2 @@
-let x = 1;
+let x = 2;
diff --git a/b.rs b/b.rs
index 3333333..4444444 100644
--- a/b.rs
+++ b/b.rs
@@ -10,2 +10,2 @@
-let y = 3;
+let y = 4;
";
    let diff_ba_shifted = "\
diff --git a/b.rs b/b.rs
index 9999999..aaaaaaa 100644
--- a/b.rs
+++ b/b.rs
@@ -42,2 +42,2 @@
-let   y   =   3;
+let   y   =   4;
diff --git a/a.rs b/a.rs
index bbbbbbb..ccccccc 100644
--- a/a.rs
+++ b/a.rs
@@ -99,2 +99,2 @@
-let x = 1;
+let x = 2;
";
    let pid1 = stable_patch_id_native(diff_ab).expect("pid1");
    let pid2 = stable_patch_id_native(diff_ba_shifted).expect("pid2");
    assert_eq!(pid1.len(), 40);
    assert_eq!(
        pid1, pid2,
        "pure-Rust stable_patch_id must be invariant to file order, line numbers, and whitespace"
    );
}

#[test]
fn sandboxed_oracle_argv_firewall_ring_capture_and_in_memory_hunk_patch() {
    // Shell metacharacters MUST be rejected before any process spawn.
    assert!(parse_oracle_argv("cargo test; whoami").is_err());
    assert!(parse_oracle_argv("cargo test | cat").is_err());
    assert!(parse_oracle_argv("cargo test && echo pwn").is_err());
    assert!(parse_oracle_argv("cargo test $(id)").is_err());
    assert!(parse_oracle_argv("cargo test > out.txt").is_err());

    let parsed = parse_oracle_argv("git --version").expect("direct argv");
    assert_eq!(parsed, vec!["git", "--version"]);

    // Execute real sandboxed `git --version` via `process-wrap` + `env_clear()`.
    let repo = init_temp_git_repo();
    let res = run_sandboxed_oracle(
        repo.path(),
        &parsed,
        Duration::from_secs(10),
        Instant::now() + Duration::from_secs(30),
    )
    .expect("sandboxed oracle");
    assert!(res.passed, "expected git --version to pass: {res:?}");
    assert!(
        res.stdout_excerpt
            .to_ascii_lowercase()
            .contains("git version")
    );

    // Bounded 4KB head + 4KB tail RingCapture.
    let mut ring = RingCapture::default();
    let head_marker = "HEAD_START_".repeat(500);
    let mid_noise = "M".repeat(20_000);
    let tail_marker = "_TAIL_END".repeat(500);
    ring.push_chunk(head_marker.as_bytes());
    ring.push_chunk(mid_noise.as_bytes());
    ring.push_chunk(tail_marker.as_bytes());
    assert!(ring.is_truncated());
    assert_eq!(
        ring.total_bytes(),
        head_marker.len() + mid_noise.len() + tail_marker.len()
    );
    let rendered = ring.render();
    assert!(rendered.starts_with("HEAD_START_"));
    assert!(rendered.ends_with("_TAIL_END"));
    assert!(rendered.len() <= RING_CAPTURE_HALF_BYTES * 2 + 128);

    // Pure in-memory byte-slice unified hunk patching (forward & reverse).
    let base = "line1\nline2\nline3\nline4\n";
    let patch = "\
@@ -2,2 +2,2 @@
-line2
+line2_fixed
 line3
";
    let hunks = parse_unified_hunks(patch).expect("parse hunks");
    let patched = apply_hunks_in_memory(base, &hunks, false).expect("forward patch");
    assert_eq!(patched, "line1\nline2_fixed\nline3\nline4\n");
    let reverted = apply_hunks_in_memory(&patched, &hunks, true).expect("reverse patch");
    assert_eq!(reverted, base);
}

#[test]
fn ddmin_probdd_minimizes_interacting_hunks_deterministically() {
    // Suppose hunks 7 and 23 out of 32 are jointly required to pass the oracle.
    let res = minimize_causal_hunks_ddmin_probdd(32, |subset| {
        Ok(subset.contains(&7) && subset.contains(&23))
    })
    .expect("minimize");
    assert_eq!(res.minimal_indices, vec![7, 23]);
    assert!(
        res.oracle_calls < 60,
        "2-stage ddmin+ProbDD must beat brute force; took {} calls",
        res.oracle_calls
    );
}

#[test]
fn blake3_mmr_verified_tip_dsse_c2sp_uuidv7_cycles_and_redaction() {
    // 1. Native BLAKE3 MMR + inclusion proofs across 19 leaves (non-power-of-two multi-mountain).
    let mut mmr = Blake3Mmr::new();
    let payloads: Vec<Vec<u8>> = (0..19u32)
        .map(|i| format!("strata-frame-{i:04}").into_bytes())
        .collect();
    for p in &payloads {
        mmr.append(p);
    }
    for (idx, p) in payloads.iter().enumerate() {
        let proof = mmr.inclusion_proof(idx as u64).expect("proof");
        assert!(
            Blake3Mmr::verify_inclusion(p, &proof),
            "inclusion proof failed for leaf {idx}"
        );
        // Tampered leaf MUST fail verification.
        assert!(!Blake3Mmr::verify_inclusion(b"tampered", &proof));
    }

    // 2. Incremental `VerifiedTip` cache produces exact same MMR root as full rebuild!
    let mut partial = Blake3Mmr::new();
    for p in &payloads[..12] {
        partial.append(p);
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let tip12 = VerifiedTip::from_mmr(&partial, 12, 1_700_000_000_000);
    tip12.save_atomic(dir.path()).expect("save tip");
    let loaded = VerifiedTip::load(dir.path()).expect("load tip");
    let delta: Vec<(u64, &[u8])> = payloads[12..]
        .iter()
        .enumerate()
        .map(|(i, b)| ((13 + i) as u64, b.as_slice()))
        .collect();
    let tip19 = loaded
        .advance_delta(&delta, 1_700_000_001_000)
        .expect("advance delta");
    assert_eq!(tip19.last_verified_seq, 19);
    assert_eq!(tip19.mmr_root_hex, mmr.root_hex());

    // 3. RFC 8785 JCS DSSE + C2SP signed-note v1.1.0 with strict Ed25519 verification.
    let sk = SigningKey::from_bytes(&[0x42u8; 32]);
    let vk = sk.verifying_key();
    let stmt = json!({"z": 1, "a": "vestige", "mmr": mmr.root_hex()});
    let env = sign_jcs_dsse(&stmt, &sk, "did:key:vestige-test").expect("sign dsse");
    let verified_payload = verify_jcs_dsse_strict(&env, &vk).expect("verify dsse strict");
    // RFC 8785 JCS orders keys lexicographically (`a` before `mmr` before `z`).
    let canonical_str = String::from_utf8(verified_payload).expect("utf8");
    assert!(canonical_str.starts_with(r#"{"a":"vestige","mmr":"#));

    let note = format_c2sp_signed_note(
        "vestige.local",
        &format!("vestige:proof:v1\nroot={}\n", mmr.root_hex()),
        &sk,
    )
    .expect("format c2sp");
    let verified_note =
        verify_c2sp_signed_note_strict(&note, "vestige.local", &vk).expect("verify c2sp");
    assert!(verified_note.contains(&mmr.root_hex()));
    // Tampering note body MUST fail strict verification!
    let tampered_note = note.replace("root=", "root=X");
    assert!(verify_c2sp_signed_note_strict(&tampered_note, "vestige.local", &vk).is_err());

    // 4. UUIDv7 chronological receipt IDs.
    let id1 = new_receipt_id_v7();
    std::thread::sleep(Duration::from_millis(2));
    let id2 = new_receipt_id_v7();
    assert!(id1.starts_with("rcpt_"));
    assert!(
        id2 > id1,
        "UUIDv7 receipt IDs must be chronologically sortable"
    );

    // 5. Cycle-guarded `resolve_active_node`.
    let mut sup = BTreeMap::new();
    sup.insert("a".to_string(), "b".to_string());
    sup.insert("b".to_string(), "c".to_string());
    sup.insert("c".to_string(), "a".to_string()); // cycle!
    let (_term, cyclic) = resolve_active_node("a", &sup);
    assert!(cyclic, "supersession cycle must be detected and terminated");

    let mut chain = BTreeMap::new();
    for i in 0..10 {
        chain.insert(format!("n{i}"), format!("n{}", i + 1));
    }
    let (term, cyclic) = resolve_active_node("n0", &chain);
    assert!(!cyclic);
    assert_eq!(
        term, "n10",
        "deep chain past 5 hops must resolve completely"
    );

    // 6. Token-boundary keyed-BLAKE3 `redact_memory_ids`.
    let key = [0x99u8; 32];
    let text = "See mem-000000000000abcd and (mem-000000000000abcd), but keep xmem-000000000000abcd and mem-000000000000abcdz untouched.";
    let redacted = redact_memory_ids(text, &key);
    assert!(!redacted.contains("See mem-000000000000abcd"));
    assert!(redacted.contains("xmem-000000000000abcd"));
    assert!(redacted.contains("mem-000000000000abcdz"));
    // Both bounded occurrences must map to the exact same pseudonym!
    let pseudos: Vec<&str> = redacted
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|tok| tok.starts_with("mem-redacted-"))
        .collect();
    assert_eq!(pseudos.len(), 2);
    assert_eq!(pseudos[0], pseudos[1]);
}
