#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "integration test assertions"
)]

use bytemuck::Zeroable;
use vestige_telemetry::*;

#[test]
fn frame_size_and_roundtrip() {
    assert_eq!(size_of::<TelemetryHeader>(), 24);
    assert_eq!(size_of::<TelemetryFrame>(), TELEMETRY_FRAME_BYTES);
    assert!(size_of::<RsbHydrationPayload>() <= 232);
    assert_eq!(size_of::<OperatorPreToolUsePayload>(), 232);
    assert_eq!(size_of::<OperatorPostToolUsePayload>(), 232);
    assert!(size_of::<StrataCommitPayload>() <= 232);
    assert!(size_of::<PassportLifecyclePayload>() <= 232);
    assert!(size_of::<EventsDroppedPayload>() <= 232);

    let mut pre = OperatorPreToolUsePayload::zeroed();
    pre.runtime_id = RuntimeKind::from_label("cursor-ide") as u8;
    pre.verdict = GateVerdict::Block as u8;
    pre.block_reason = BlockReason::VestigeRules as u8;
    pre.latency_us = 1_240;
    pre.session_hash = fnv1a_64(b"sess-live-01");
    pre.tool_label_len =
        u8::try_from(copy_truncated_utf8(b"Bash", &mut pre.tool_label)).expect("label fits u8");
    pre.set_rule_id("OP-004");
    pre.set_owasp_asi("ASI01");
    pre.set_target_preview(b"git push --force origin main");
    pre.receipt_digest =
        decode_hex_32("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    let frame = TelemetryFrame::from_pre_tool_use(42, 1_700_000_000_000_000, &pre);
    let bytes = frame.as_bytes();
    let decoded = TelemetryFrame::from_bytes(bytes).expect("valid frame");
    assert_eq!(decoded.header.seq, 42);
    assert_eq!(decoded.kind(), EventKind::OperatorPreToolUse);
    let p = decoded.as_pre_tool_use().expect("pre tool use payload");
    assert_eq!(p.verdict, GateVerdict::Block as u8);
    assert_eq!(p.runtime_id, RuntimeKind::Cursor as u8);
    assert_eq!(p.latency_us, 1_240);
    assert_eq!(&p.rule_id[..usize::from(p.rule_id_len)], b"OP-004");
    assert_eq!(&p.owasp_asi[..usize::from(p.owasp_asi_len)], b"ASI01");
    assert_eq!(p.receipt_digest[0], 0xe3);
    let (preview, plen) = p.target_preview_flat();
    assert_eq!(&preview[..plen], b"git push --force origin main");
}

#[test]
fn utf8_truncation_respects_codepoint_boundary() {
    let s = "αβγδεζηθ"; // 2 bytes per Greek char
    let mut dst = [0u8; 5];
    let n = copy_truncated_utf8(s.as_bytes(), &mut dst);
    assert_eq!(n, 4);
    assert_eq!(core::str::from_utf8(&dst[..n]).ok(), Some("αβ"));
}

#[test]
fn all_24_runtimes_roundtrip() {
    for id in 1..=24u8 {
        let rt = RuntimeKind::from_u8(id);
        assert_ne!(rt, RuntimeKind::Unknown);
        assert_ne!(rt.display_name(), "Unknown");
    }
}

#[test]
fn passport_lifecycle_binary_itc_hex_roundtrip() {
    let binary_itc: [u8; 32] = [
        0xFF, 0x80, 0xFE, 0xC0, 0xED, 0xA0, 0x80, 0x9F, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD,
        0xEF, 0xF0, 0x90, 0x28, 0xBC, 0xE2, 0x28, 0xA1, 0xFF, 0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE,
        0xBA, 0xBE,
    ];
    let payload = PassportLifecyclePayload {
        lifecycle_kind: PassportEventKind::Fork as u8,
        _pad: [0; 3],
        status_code: 201,
        branch_id: 0x99AA_BBCC_DDEE_FF01,
        parent_branch_id: 0x1122_3344_5566_7788,
        itc_pair_bytes: binary_itc,
    };
    let frame = TelemetryFrame::from_passport_lifecycle(7, 42_000, &payload);
    let parsed = TelemetryFrame::from_bytes(frame.as_bytes()).expect("valid 256B frame");
    let json_str = parsed.to_json_fallback();
    assert!(!json_str.contains('\u{FFFD}'));
    assert!(json_str.contains(&encode_hex_32(&binary_itc)));
    assert!(json_str.contains("201"));
}
