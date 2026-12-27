use super::*;

#[test]
fn honest_log_prints_the_pinned_fingerprint() {
    let tmp = tempfile::tempdir().unwrap();
    let log_dir = tmp.path().join("strata");
    let seed = [9u8; 32];
    build_log(&log_dir, seed);
    let expected = fingerprint(&SigningKey::from_bytes(&seed).verifying_key().to_bytes());
    let report = strata::verify::verify_path(&log_dir);
    assert!(report.ok, "{}", report.json);
    assert_eq!(report.key_fingerprint, expected);
    assert!(report.json.contains("\"key_pin\": \"receipt-signing.key\""));

    let output = run_verify(env!("CARGO_BIN_EXE_strata-verify"), &log_dir, None, false);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains(&format!("key fingerprint: {expected}")));
    vestige_if_set(&log_dir, None, true);
    vestige_if_set(&log_dir, Some(&expected), true);
}

#[test]
fn resigned_embedded_key_fails_the_folder_pin() {
    let tmp = tempfile::tempdir().unwrap();
    let log_dir = tmp.path().join("strata");
    let original = [9u8; 32];
    build_log(&log_dir, original);
    let original_fp = fingerprint(&SigningKey::from_bytes(&original).verifying_key().to_bytes());
    let fresh = SigningKey::from_bytes(&[4u8; 32]);
    resign_receipt(&log_dir, &fresh);

    let report = strata::verify::verify_path(&log_dir);
    assert!(!report.ok, "rewritten receipt must fail: {}", report.json);
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.contains("does not match pinned receipt-signing.key")),
        "{:?}",
        report.failures
    );
    vestige_if_set(&log_dir, None, false);

    let fresh_fp = fingerprint(&fresh.verifying_key().to_bytes());
    // Folder key swapped to the new signer: the pin matches, --expect-key of
    // the original fingerprint still fails, and the new fingerprint passes.
    std::fs::write(tmp.path().join("receipt-signing.key"), [4u8; 32]).unwrap();
    let swapped = strata::verify::verify_path(&log_dir);
    assert!(
        swapped.ok,
        "swapped pin matches the new embedded key: {}",
        swapped.json
    );
    assert_eq!(swapped.key_fingerprint, fresh_fp);

    let rejected = run_verify(
        env!("CARGO_BIN_EXE_strata-verify"),
        &log_dir,
        Some(&original_fp),
        false,
    );
    assert!(!rejected.status.success());
    let err = String::from_utf8_lossy(&rejected.stderr);
    assert!(
        err.contains("does not match --expect-key"),
        "{err}\n{}",
        String::from_utf8_lossy(&rejected.stdout)
    );
    vestige_if_set(&log_dir, Some(&original_fp), false);

    let accepted = run_verify(
        env!("CARGO_BIN_EXE_strata-verify"),
        &log_dir,
        Some(&fresh_fp),
        false,
    );
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stdout)
    );
    vestige_if_set(&log_dir, Some(&fresh_fp), true);
}

/// A store opened by the real stdio server has no migration receipt and no
/// `receipt-signing.key`. The folder pin is `log/strata.key`. The active
/// segment is unsealed, so it carries no embedded verifying key. Signing
/// that segment with a different key fails the pin; swapping `strata.key`
/// afterwards still fails `--expect-key` of the original fingerprint.
#[test]
fn live_stdio_store_pins_strata_key() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let nodes = write_live_store(dir);
    assert!(nodes.len() >= 2, "gated writes: {nodes:?}");
    assert!(
        !dir.join("receipt-signing.key").exists(),
        "a live store must not mint a migration receipt key"
    );
    let log_dir = dir.join("log");
    let seed: [u8; 32] = std::fs::read(log_dir.join("strata.key"))
        .unwrap()
        .try_into()
        .unwrap();
    let original_fp = fingerprint(&SigningKey::from_bytes(&seed).verifying_key().to_bytes());

    let honest = run_verify(&vestige_bin().to_string_lossy(), dir, None, true);
    let stdout = String::from_utf8_lossy(&honest.stdout);
    let stderr = String::from_utf8_lossy(&honest.stderr);
    eprintln!("--- live strata-verify ---\n{stdout}{stderr}");
    assert!(honest.status.success(), "{stdout}{stderr}");
    assert!(stdout.contains(&format!("key fingerprint: {original_fp}")));
    assert!(stdout.contains("\"key_pin\": \"strata.key\""));
    let report = strata::verify::verify_path(dir);
    assert!(report.ok, "{}", report.json);
    assert_eq!(report.key_fingerprint, original_fp);

    let fresh = SigningKey::from_bytes(&[4u8; 32]);
    sign_unsealed_segment(&log_dir, &fresh);
    let resigned = strata::verify::verify_path(dir);
    assert!(!resigned.ok, "foreign trailer must fail: {}", resigned.json);
    assert!(
        resigned
            .failures
            .iter()
            .any(|f| f.contains("does not match pinned strata.key")),
        "{:?}",
        resigned.failures
    );
    let rejected_bin = run_verify(&vestige_bin().to_string_lossy(), dir, None, true);
    assert!(!rejected_bin.status.success());

    std::fs::write(log_dir.join("strata.key"), fresh.to_bytes()).unwrap();
    let fresh_fp = fingerprint(&fresh.verifying_key().to_bytes());
    let swapped = strata::verify::verify_path(dir);
    assert!(
        swapped.ok,
        "swapped strata.key matches the new trailer: {}",
        swapped.json
    );
    assert_eq!(swapped.key_fingerprint, fresh_fp);
    let expect_old = run_verify(
        &vestige_bin().to_string_lossy(),
        dir,
        Some(&original_fp),
        true,
    );
    let err = String::from_utf8_lossy(&expect_old.stderr);
    assert!(
        !expect_old.status.success(),
        "{}",
        String::from_utf8_lossy(&expect_old.stdout)
    );
    assert!(
        err.contains("does not match --expect-key"),
        "{err}\n{}",
        String::from_utf8_lossy(&expect_old.stdout)
    );
    let expect_new = run_verify(&vestige_bin().to_string_lossy(), dir, Some(&fresh_fp), true);
    assert!(
        expect_new.status.success(),
        "{}",
        String::from_utf8_lossy(&expect_new.stdout)
    );
}
