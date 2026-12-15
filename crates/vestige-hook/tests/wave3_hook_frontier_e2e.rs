//! End-to-end tests for Wave 3A (#933, #934, #926) in vestige-hook:
//! 128B FastIPC framing + ring backpressure, ROBDD policy conflict proofs, and Q16.16 binary forensics.

use std::time::Instant;
use vestige_hook::binary_forensics::{
    BinaryFormat, PACKED_ENTROPY_THRESHOLD_Q16, inspect_binary_bytes, shannon_entropy_q16,
};
use vestige_hook::fast_ipc::{ContainmentProfile, FastIpcFrame, FastIpcRing};
use vestige_hook::rules::robdd::Robdd;

#[test]
fn fast_ipc_encodes_decodes_sub_200us_detects_tamper_and_tracks_drops() {
    let t0 = Instant::now();
    let mut ring = FastIpcRing::with_capacity(2);
    for seq in 1..=3_u64 {
        let f = FastIpcFrame::new(seq, 7, format!("gate-event-{seq}").as_bytes());
        let raw = f.encode_bytes();
        let decoded = FastIpcFrame::decode_bytes(&raw).unwrap();
        assert_eq!(decoded, f);
        ring.push_frame(decoded);
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_micros() < 200,
        "IPC frame roundtrip exceeded 200 us budget: {:?}",
        elapsed
    );

    assert_eq!(ring.dropped_count(), 1);
    assert_eq!(ring.len(), 2);
    assert_eq!(ring.pop_frame().unwrap().seq, 2);

    // Checksum tamper detection fails closed.
    let mut tampered = FastIpcFrame::new(9, 1, b"hello").encode_bytes();
    tampered[20] ^= 0xFF;
    assert!(FastIpcFrame::decode_bytes(&tampered).is_err());

    let profile = ContainmentProfile {
        allow_network: false,
        allow_exec: false,
        allowed_roots: vec!["/workspace/repo".into()],
    };
    assert!(profile.check_access("fs_read", "/workspace/repo/src/lib.rs"));
    assert!(!profile.check_access("fs_read", "/workspace/repo/../etc/passwd"));
    assert!(!profile.check_access("net", "1.1.1.1"));
}

#[test]
fn robdd_proves_rule_conflicts_and_subsumption_tautologies_deterministically() {
    let mut bdd = Robdd::new();
    let is_shell = bdd.var(0);
    let touches_env = bdd.var(1);
    let owner_permit = bdd.var(2);

    // Rule A: allow if is_shell && owner_permit
    let allow = bdd.and(is_shell, owner_permit);
    // Rule B: deny if is_shell && touches_env
    let deny = bdd.and(is_shell, touches_env);
    // Notice (is_shell=1, touches_env=1, owner_permit=1) conflicts!
    assert!(bdd.rules_conflict(allow, deny));

    // Rule C: deny_no_permit = deny && !owner_permit -> disjoint from allow!
    let no_permit = bdd.not(owner_permit);
    let deny_no_permit = bdd.and(deny, no_permit);
    assert!(!bdd.rules_conflict(allow, deny_no_permit));

    // Subsumption check: `is_shell && touches_env` implies `is_shell`.
    assert!(bdd.rule_subsumes(is_shell, deny));
    assert!(!bdd.rule_subsumes(deny, is_shell));
}

#[test]
fn binary_forensics_classifies_formats_and_blocks_packed_entropy_sub_5ms() {
    assert_eq!(shannon_entropy_q16(&[0x41_u8; 256]), 0);

    // Construct benign ELF with repeated NOPs/zeroes -> low entropy -> allowed.
    let mut benign_elf = vec![0x7F, b'E', b'L', b'F'];
    benign_elf.extend(std::iter::repeat_n(0x00_u8, 512));
    let clean_report = inspect_binary_bytes(&benign_elf);
    assert_eq!(clean_report.format, BinaryFormat::Elf);
    assert!(!clean_report.high_entropy_packed);
    assert!(!clean_report.blocked);

    // Construct uniform 256-byte distribution PE (exact 8.0 bits/byte entropy) + UPX marker.
    let mut packed_pe = vec![b'M', b'Z'];
    for rep in 0..8_usize {
        for b in 0..=255_u8 {
            packed_pe.push(b ^ u8::try_from(rep).unwrap_or(0));
        }
    }
    packed_pe.extend_from_slice(b"UPX!");

    let t0 = Instant::now();
    let packed_report = inspect_binary_bytes(&packed_pe);
    let elapsed = t0.elapsed();

    assert_eq!(packed_report.format, BinaryFormat::Pe);
    assert!(packed_report.entropy_q16 >= PACKED_ENTROPY_THRESHOLD_Q16);
    assert!(packed_report.high_entropy_packed);
    assert!(packed_report.suspicious_markers.contains(&"UPX!"));
    assert!(packed_report.blocked);
    assert!(
        elapsed.as_millis() < 5,
        "binary forensics exceeded 5ms budget: {:?}",
        elapsed
    );
}
