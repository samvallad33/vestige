//! End-to-end tests for Master v2 Phase 5 (#941): VWC-2 pipe wire format,
//! Gear-Hash CDC delta deduplication, conditional 304 reads, 36-byte CompactPassport,
//! StrataAbsenceOracle, and KV-cache prefix determinism.

use std::time::Instant;
use vestige_mcp::tools::vwc2_wire::{
    CompactPassport, GearCdcIndex, StrataAbsenceOracle, Vwc2Entry, conditional_read_304,
    decode_vwc2_slate, emit_patch_or_full, encode_vwc2_slate, verify_kv_prefix_determinism,
};

#[test]
fn vwc2_wire_roundtrips_and_cuts_payload_footprint_by_over_50_percent_vs_json() {
    let entries = vec![
        Vwc2Entry {
            score_q16: 62_259,
            dt_secs: 12,
            summary: "Fixed 104-byte torn-write trailer framing inside strata log recovery".into(),
        },
        Vwc2Entry {
            score_q16: 58_327,
            dt_secs: -45,
            summary: "Enforced 3-tool SurfaceAuthority::Agent isolation | with audit receipt"
                .into(),
        },
        Vwc2Entry {
            score_q16: 49_152,
            dt_secs: 300,
            summary: "Anchored Wave 5 Q16.16 retrieval kernels in materialized ZSet view".into(),
        },
    ];

    let vwc2 = encode_vwc2_slate(&entries);
    let json_equiv = serde_json::json!({
        "results": entries.iter().enumerate().map(|(i, e)| serde_json::json!({
            "handle": format!("@{i}"),
            "relevanceScoreQ16": e.score_q16,
            "relativeTimestampSeconds": e.dt_secs,
            "memorySummaryText": e.summary,
        })).collect::<Vec<_>>()
    })
    .to_string();

    assert!(
        vwc2.len() * 2 <= json_equiv.len(),
        "VWC-2 must cut bytes by >= 50%: vwc2={} json={}",
        vwc2.len(),
        json_equiv.len()
    );

    let decoded = decode_vwc2_slate(&vwc2);
    assert_eq!(decoded.len(), entries.len());
    assert_eq!(decoded[0].summary, entries[0].summary);
    assert_eq!(decoded[1].summary, entries[1].summary);
    assert_eq!(decoded[1].dt_secs, -45);
}

#[test]
fn gear_cdc_deduplicates_repeated_chunks_and_patch_gates_small_diffs() {
    let mut cdc = GearCdcIndex::new();
    let payload =
        "vestige-strata-deterministic-segment-turn-payload-alpha-beta-gamma-0123456789\n".repeat(6);

    let first_pass = cdc.ingest_or_ref(payload.as_bytes());
    assert!(first_pass.iter().any(|t| t.starts_with("@new:")));

    let second_pass = cdc.ingest_or_ref(payload.as_bytes());
    assert!(
        second_pass.iter().any(|t| t.starts_with("@ref:c")),
        "second pass must emit @ref:c back-references: {second_pass:?}"
    );

    let old_doc = "line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n";
    let new_doc = "line1\nline2\nline3_updated\nline4\nline5\nline6\nline7\nline8\n";
    let patch = emit_patch_or_full(old_doc, new_doc);
    assert!(patch.starts_with("@patch\n"));
    assert!(patch.contains("-line3\n+line3_updated"));
}

#[test]
fn compact_passport_conditional_304_absence_oracle_and_kv_determinism() {
    assert_eq!(
        conditional_read_304("etag-abc", 99, Some("etag-abc")),
        Some("304:etag-abc@99".into())
    );
    assert_eq!(conditional_read_304("etag-abc", 99, Some("other")), None);

    let secret = [0x5A_u8; 32];
    let pp = CompactPassport::issue(&secret, 777, 2_000_000_000, 0b1011);
    assert!(pp.verify(&secret, 1_900_000_000));
    assert!(!pp.verify(&secret, 2_000_000_001));

    let tok = pp.to_compact_token();
    assert_eq!(tok.len(), 48);
    let parsed = CompactPassport::from_compact_token(&tok).unwrap();
    assert_eq!(parsed, pp);

    let mut tampered = parsed;
    tampered.bytes[35] ^= 0x01;
    assert!(!tampered.verify(&secret, 1_900_000_000));

    let keys: Vec<String> = (0..64).map(|i| format!("mem-{i:016x}")).collect();
    let key_refs: Vec<&[u8]> = keys.iter().map(String::as_bytes).collect();
    let oracle = StrataAbsenceOracle::build(&key_refs);
    for k in &key_refs {
        assert!(oracle.might_contain(k), "zero false negatives allowed");
    }

    let t0 = Instant::now();
    let mut absent_hits = 0_usize;
    for miss in 0..1000_usize {
        if !oracle.might_contain(format!("absent-{miss:08x}").as_bytes()) {
            absent_hits += 1;
        }
    }
    let elapsed_ns = t0.elapsed().as_nanos() / 1000;
    assert!(absent_hits > 950);
    assert!(elapsed_ns < 25_000);
    assert_eq!(StrataAbsenceOracle::format_absence_404(42), "404:empty@42");

    let kv_digest = verify_kv_prefix_determinism(
        || "header:vestige-v7.2.1\nsurface:3-tool\nmode:strict".to_string(),
        5,
    )
    .unwrap();
    assert_ne!(kv_digest, [0_u8; 32]);

    // Audit regressions: trailing spaces round-trip in VWC-2 and zero-expiry passports are rejected at t=0.
    let space_entries = vec![Vwc2Entry {
        score_q16: 65_536,
        dt_secs: 5,
        summary: "trailing space preserved  ".into(),
    }];
    let encoded_sp = encode_vwc2_slate(&space_entries);
    let decoded_sp = decode_vwc2_slate(&encoded_sp);
    assert_eq!(decoded_sp.len(), 1);
    assert_eq!(decoded_sp[0].summary, "trailing space preserved  ");

    let zero_exp = CompactPassport::issue(&secret, 1, 0, 1);
    assert!(!zero_exp.verify(&secret, 0));
}
