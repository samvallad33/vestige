//! Pure-Rust, zero-debug live nervous system contract suite.
//!
//! Exercises the compiled release trio (`vestige`, `vestige-mcp`, `vestige-hook`)
//! end-to-end inside an isolated `VESTIGE_HOME` sandbox with `env_clear()`.

#[path = "nervous_system_live_contract/gates_1_3.rs"]
mod gates_1_3;
#[path = "nervous_system_live_contract/gates_4_6.rs"]
mod gates_4_6;
#[path = "nervous_system_live_contract/harness.rs"]
mod harness;

#[test]
fn gate_1_sha_parity_and_cold_mismatch() {
    let sha = gates_1_3::run_gate_1();
    assert!(!sha.is_empty(), "gate1 must verify non-empty git SHA");
}

#[test]
fn gate_2_multistore_plain_english_reflex_under_100ms() {
    let p50 = gates_1_3::run_gate_2();
    assert!(p50 < 100.0, "gate2 warm p50 {p50:.2}ms exceeded 100ms");
}

#[test]
fn gate_3_clean_stop_legacy_waivers_and_ablate_undo() {
    let stop_p50 = gates_1_3::run_gate_3();
    let limit = if cfg!(windows) { 100.0 } else { 15.0 };
    assert!(
        stop_p50 < limit,
        "gate3 clean Stop p50 {stop_p50:.2}ms exceeded {limit:.1}ms"
    );
}

#[test]
fn gate_4_benign_vs_attack_replay() {
    let (benign, attacks) = gates_4_6::run_gate_4();
    assert_eq!((benign, attacks), (16, 5));
}

#[test]
fn gate_5_strata_verify_integrity_and_tamper_detection() {
    let tamper_exit = gates_4_6::run_gate_5();
    assert_ne!(tamper_exit, 0, "tampered store must fail verification");
}

#[test]
fn gate_6_sanhedrin_loopback_airlock() {
    let seen = gates_4_6::run_gate_6();
    assert!(seen >= 1, "loopback SEED stub must receive >= 1 request");
}
