#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "Gate 10 live hook UDP -> WS -> WASM LiveBridge and WGSL shader validation integration tests"
)]

use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytemuck::Zeroable;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use vestige_observatory::gpu_types::{
    EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK, NODE_KIND_DIRECTIVE,
    NODE_KIND_INTERCEPT, NODE_KIND_MEMORY, NODE_KIND_PASSPORT,
};
use vestige_observatory::live_bridge::{LiveBridge, decode_frame_summary};
use vestige_observatory::renderer::{ObservatoryGpuCore, aligned_bytes_per_row};
use vestige_observatory::shaders;
use vestige_telemetry::{
    BlockReason, EventKind, GateVerdict, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
    PassportEventKind, PassportLifecyclePayload, RsbHydrationPayload, RuntimeKind,
    TELEMETRY_FRAME_BYTES, TELEMETRY_MAGIC, TELEMETRY_VERSION, TelemetryFrame, copy_truncated_utf8,
    encode_hex_32, fnv1a_64, q16_from_int,
};

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_source_files(&path, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext, "rs" | "ts" | "js" | "svelte" | "wgsl" | "slang")
        {
            out.push(path);
        }
    }
}

fn udp_roundtrip_frame(tx: &UdpSocket, rx: &UdpSocket, frame: &TelemetryFrame) -> [u8; 256] {
    let wire = frame.as_bytes();
    assert_eq!(wire.len(), TELEMETRY_FRAME_BYTES);
    let sent = tx.send(wire).expect("UDP send 256B TelemetryFrame");
    assert_eq!(sent, TELEMETRY_FRAME_BYTES);

    let mut recv_buf = [0_u8; 512];
    let (n, _peer) = rx
        .recv_from(&mut recv_buf)
        .expect("UDP recv 256B TelemetryFrame");
    assert_eq!(
        n, TELEMETRY_FRAME_BYTES,
        "wire datagram must be fixed 256-byte TelemetryFrame"
    );
    let mut exact = [0_u8; TELEMETRY_FRAME_BYTES];
    exact.copy_from_slice(&recv_buf[..TELEMETRY_FRAME_BYTES]);
    exact
}

#[test]
fn gate10_zero_mock_idle_honesty_and_source_hygiene() {
    // 1. Brand-new LiveBridge starts 100% calm and empty: zero fake nodes, zero fake edges,
    //    zero synthetic hashes, zero artificial pulse flux.
    let mut bridge = LiveBridge::new();
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.nodes().len(), 0);
    assert_eq!(bridge.edges().len(), 0);
    assert_eq!(bridge.nodes_bytes(), &[] as &[u8]);
    assert_eq!(bridge.edges_bytes(), &[] as &[u8]);
    assert_eq!(bridge.pass_count(), 0);
    assert_eq!(bridge.block_count(), 0);
    assert_eq!(bridge.passport_count(), 0);
    assert_eq!(bridge.commit_count(), 0);
    assert_eq!(bridge.events_dropped(), 0);
    assert_eq!(bridge.ring_frame_count(), 0);
    assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(bridge.uniforms().counts, [0, 0, 0, 0]);

    // Stepping an idle LiveBridge must never synthesize background demo nodes or motion flux.
    for _ in 0..10 {
        bridge.step(0.05);
    }
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);

    // 2. Legacy 64-byte packets, truncated packets, oversized packets, and bad headers are rejected.
    let mut legacy_64 = [0_u8; 64];
    legacy_64[0..4].copy_from_slice(&TELEMETRY_MAGIC);
    legacy_64[4] = TELEMETRY_VERSION;
    legacy_64[5] = EventKind::OperatorPreToolUse as u8;
    assert!(!bridge.ingest_bytes(&[]));
    assert!(!bridge.ingest_bytes(&legacy_64));
    assert!(decode_frame_summary(&legacy_64).is_none());
    assert!(!bridge.ingest_bytes(&[0_u8; 255]));
    assert!(!bridge.ingest_bytes(&[0_u8; 257]));

    let mut bad_magic = [0_u8; TELEMETRY_FRAME_BYTES];
    bad_magic[0..4].copy_from_slice(b"FAKE");
    bad_magic[4] = TELEMETRY_VERSION;
    assert!(!bridge.ingest_bytes(&bad_magic));
    assert!(decode_frame_summary(&bad_magic).is_none());

    let mut bad_version = [0_u8; TELEMETRY_FRAME_BYTES];
    bad_version[0..4].copy_from_slice(&TELEMETRY_MAGIC);
    bad_version[4] = 99;
    assert!(!bridge.ingest_bytes(&bad_version));
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.ring_frame_count(), 0);

    // 3. Static hygiene scan across owned Observatory & Dashboard sources:
    //    zero synthetic hash prefixes, zero burst simulators, zero scan-suppression comments, zero 64B checks.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let scan_roots = [
        manifest_dir.join("src"),
        repo_root.join("apps/dashboard/src"),
    ];
    let mut files = Vec::new();
    for root in &scan_roots {
        collect_source_files(root, &mut files);
    }
    assert!(
        !files.is_empty(),
        "expected observatory and dashboard source files to exist"
    );

    let forbidden_markers = [
        ["strata", "-sim-"].concat(),
        ["simulate", "Burst"].concat(),
        ["// ", "hardcode", "-scan:"].concat(),
        ["byteLength", " !== 64"].concat(),
        ["byteLength", "!==64"].concat(),
    ];

    for path in &files {
        let Ok(contents) = std::fs::read_to_string(path) else {
            continue;
        };
        for needle in &forbidden_markers {
            assert!(
                !contents.contains(needle),
                "forbidden mock/legacy marker `{needle}` found in {}",
                path.display()
            );
        }
    }
}

#[test]
fn gate10_udp_to_ws_256b_four_column_progression_preserves_hydrated_graph() {
    let rx = UdpSocket::bind("127.0.0.1:0").expect("bind UDP collector");
    rx.set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set UDP read timeout");
    let collector_addr = rx.local_addr().expect("collector local_addr");

    let tx = UdpSocket::bind("127.0.0.1:0").expect("bind UDP hook emitter");
    tx.connect(collector_addr).expect("connect UDP emitter");

    let mut bridge = LiveBridge::new();

    // Bootstrap real Column 0 Strata directive rule `OP-004` (`fnv1a_64(b"OP-004")`)
    let op004_uid = fnv1a_64(b"OP-004");
    let op004_lo = (op004_uid & 0xFFFF_FFFF) as u32;
    let op004_hi = (op004_uid >> 32) as u32;
    let rule_idx = bridge.upsert_strata_node(
        op004_lo,
        op004_hi,
        18.0,
        0.99,
        NODE_KIND_DIRECTIVE,
        1,
        false,
    );
    assert!(rule_idx >= 0);
    bridge.set_node_column_and_group(rule_idx as u32, 0, 1, false);
    bridge.solve_strata_layout(16);

    let session_hash: u64 = 0x5E55_1044_0000_0042;
    // Simulate >200-node Strata store winners recalled dynamically by RsbHydration
    let recalled_uid_a: u64 = 0xCAFE_0001_0000_0250;
    let recalled_uid_b: u64 = 0xCAFE_0001_0000_0251;

    // Step 1: RsbHydration over UDP -> frame parser -> LiveBridge
    let rsb_payload = RsbHydrationPayload {
        query_anchor: [
            q16_from_int(1),
            q16_from_int(0),
            q16_from_int(0),
            q16_from_int(1),
        ],
        candidate_count: 312,
        winning_count: 2,
        winning_node_ids: [recalled_uid_a, recalled_uid_b, 0, 0],
        fsrs_stability_deltas: [q16_from_int(4), q16_from_int(3), 0, 0],
        retroactive_salience_boost: q16_from_int(1),
        _pad: (session_hash & 0xFFFF_FFFF) as u32,
        query_hash: 0x9988_7766_5544_3322,
    };
    let rsb_wire = udp_roundtrip_frame(
        &tx,
        &rx,
        &TelemetryFrame::from_rsb_hydration(1, 1_000_000, &rsb_payload),
    );
    let rsb_summary = bridge
        .ingest_and_summarize(&rsb_wire)
        .expect("valid 256B RsbHydration");
    assert_eq!(rsb_summary.focus_kind, "memory");
    assert_eq!(rsb_summary.decision, "RECALLED");
    assert!(rsb_summary.process_spawned);
    assert_eq!(bridge.block_count(), 0);

    let mem_a_idx = bridge
        .find_node_by_uid(
            (recalled_uid_a & 0xFFFF_FFFF) as u32,
            (recalled_uid_a >> 32) as u32,
        )
        .expect("hydrated memory A materialized in Column 0");
    let mem_b_idx = bridge
        .find_node_by_uid(
            (recalled_uid_b & 0xFFFF_FFFF) as u32,
            (recalled_uid_b >> 32) as u32,
        )
        .expect("hydrated memory B materialized in Column 0");
    assert!(
        (bridge.nodes()[mem_a_idx].pos_stability[0] - (-3.6)).abs() < 1e-3,
        "Column 0 memory slab must sit at x = -3.6"
    );
    assert!(
        (bridge.nodes()[mem_b_idx].pos_stability[0] - (-3.6)).abs() < 1e-3,
        "Column 0 memory slab must sit at x = -3.6"
    );

    // Step 2: OperatorPreToolUse ALLOW (`rg` search command)
    let allow_target_id = fnv1a_64(b"crates/vestige-observatory/src/live_bridge.rs");
    let mut pre_allow = OperatorPreToolUsePayload::zeroed();
    pre_allow.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre_allow.verdict = GateVerdict::Pass as u8;
    pre_allow.block_reason = BlockReason::None as u8;
    pre_allow.latency_us = 118;
    pre_allow.tool_name_hash = fnv1a_64(b"Bash");
    pre_allow.target_resource_id = allow_target_id;
    pre_allow.tool_label_len = copy_truncated_utf8(b"Bash", &mut pre_allow.tool_label) as u8;
    pre_allow.session_hash = session_hash;
    pre_allow.set_target_preview(b"rg --line-number strata_sim crates/vestige-observatory");

    let pre_allow_wire = udp_roundtrip_frame(
        &tx,
        &rx,
        &TelemetryFrame::from_pre_tool_use(2, 1_000_120, &pre_allow),
    );
    let pre_allow_summary = bridge
        .ingest_and_summarize(&pre_allow_wire)
        .expect("valid 256B PreToolUse ALLOW");
    assert_eq!(pre_allow_summary.focus_kind, "allow");
    assert!(pre_allow_summary.process_spawned);
    assert_eq!(pre_allow_summary.decision, "ALLOW");
    assert_eq!(pre_allow_summary.runtime_name, "Claude Code");
    assert_eq!(pre_allow_summary.tool_label, "Bash");
    assert_eq!(bridge.pass_count(), 1);
    assert_eq!(bridge.block_count(), 0);

    let intent_uid = pre_allow_summary.intent_uid.expect("intent_uid");
    let allow_gate_uid = pre_allow_summary.gate_uid.expect("allow gate_uid");

    let intent_idx = bridge
        .find_node_by_uid((intent_uid & 0xFFFF_FFFF) as u32, (intent_uid >> 32) as u32)
        .expect("Column 1 Agent Intent slab");
    let allow_gate_idx = bridge
        .find_node_by_uid(
            (allow_gate_uid & 0xFFFF_FFFF) as u32,
            (allow_gate_uid >> 32) as u32,
        )
        .expect("Column 2 Allow Gate Monolith");
    let target_idx = bridge
        .find_node_by_uid(
            (allow_target_id & 0xFFFF_FFFF) as u32,
            (allow_target_id >> 32) as u32,
        )
        .expect("Column 3 Target Resource slab");

    // Verify exact 4-column X coordinates: -3.6 -> -1.2 -> +1.2 -> +3.6
    let nodes = bridge.nodes();
    assert!((nodes[mem_a_idx].pos_stability[0] - (-3.6)).abs() < 1e-3);
    assert!((nodes[intent_idx].pos_stability[0] - (-1.2)).abs() < 1e-3);
    assert!((nodes[allow_gate_idx].pos_stability[0] - 1.2).abs() < 1e-3);
    assert!((nodes[target_idx].pos_stability[0] - 3.6).abs() < 1e-3);
    assert_eq!(nodes[mem_a_idx].node_kind(), NODE_KIND_MEMORY);
    assert_eq!(nodes[intent_idx].node_kind(), NODE_KIND_PASSPORT);
    assert_eq!(nodes[allow_gate_idx].node_kind(), NODE_KIND_INTERCEPT);
    assert!(
        nodes[allow_gate_idx].visual_state[2] > 0.5,
        "Allowed Gate Monolith must have positive allow verdict state"
    );

    // Verify full 4-column causal edge chain: Col 0 (Mem) -> Col 1 (Intent) -> Col 2 (Gate) -> Col 3 (Target)
    let has_mem_to_intent = bridge.edges().iter().any(|e| {
        e.src_idx == mem_a_idx as u32
            && e.dst_idx == intent_idx as u32
            && e.edge_kind == EDGE_KIND_CAUSAL
    });
    let has_intent_to_gate = bridge.edges().iter().any(|e| {
        e.src_idx == intent_idx as u32
            && e.dst_idx == allow_gate_idx as u32
            && e.edge_kind == EDGE_KIND_CAUSAL
    });
    let has_gate_to_target = bridge.edges().iter().any(|e| {
        e.src_idx == allow_gate_idx as u32
            && e.dst_idx == target_idx as u32
            && e.edge_kind == EDGE_KIND_CAUSAL
    });
    assert!(has_mem_to_intent, "missing Col 0 -> Col 1 hydration edge");
    assert!(has_intent_to_gate, "missing Col 1 -> Col 2 intent edge");
    assert!(has_gate_to_target, "missing Col 2 -> Col 3 execution edge");

    // Step 3: OperatorPostToolUse with exit_code = 0 AND exit_code = 1 (e.g. `rg` 0 matches)
    for (seq, exit_code, out_slice) in [
        (3_u64, 0_i32, &b"0 errors"[..]),
        (4_u64, 1_i32, &b"(no matches)"[..]),
    ] {
        let mut post = OperatorPostToolUsePayload::zeroed();
        post.runtime_id = RuntimeKind::ClaudeCode as u8;
        post.exit_code = exit_code;
        post.tool_name_hash = fnv1a_64(b"Bash");
        post.target_resource_id = allow_target_id;
        post.touched_count = 1;
        post.touched_node_ids[0] = recalled_uid_a;
        post.slice_len = copy_truncated_utf8(out_slice, &mut post.stdout_diff_slice) as u16;
        post.session_hash = session_hash;
        post.tool_label_len = copy_truncated_utf8(b"Bash", &mut post.tool_label) as u8;

        let post_wire = udp_roundtrip_frame(
            &tx,
            &rx,
            &TelemetryFrame::from_post_tool_use(seq, 1_000_500 + seq * 100, &post),
        );
        let post_summary = bridge
            .ingest_and_summarize(&post_wire)
            .expect("valid 256B PostToolUse");
        assert_eq!(
            post_summary.focus_kind, "allow",
            "PostToolUse exit_code={exit_code} must never fabricate crimson STOP"
        );
        assert!(
            post_summary.process_spawned,
            "PostToolUse means the process WAS spawned"
        );
        assert_eq!(post_summary.decision, "ALLOW");
        assert_eq!(
            post_summary.rule_id, "",
            "PostToolUse exit_code={exit_code} must not overload rule_id with exit+1"
        );
        assert_eq!(post_summary.exit_code, Some(exit_code));
        assert_eq!(bridge.block_count(), 0);
    }

    // Step kinetic decay slightly, then emit a subsequent PreToolUse DENY/STOP frame.
    // Prior hydrated Column 0 nodes, Column 3 target node, and hydration edges MUST persist (never wiped!).
    bridge.step(0.032);
    let node_count_before_second_pre = bridge.node_count();

    let blocked_target_id = fnv1a_64(b"git push --force origin main");
    let mut pre_deny = OperatorPreToolUsePayload::zeroed();
    pre_deny.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre_deny.verdict = GateVerdict::Block as u8;
    pre_deny.block_reason = BlockReason::VestigeRules as u8;
    pre_deny.latency_us = 64;
    pre_deny.tool_name_hash = fnv1a_64(b"Bash");
    pre_deny.target_resource_id = blocked_target_id;
    pre_deny.tool_label_len = copy_truncated_utf8(b"Bash", &mut pre_deny.tool_label) as u8;
    pre_deny.session_hash = session_hash;
    pre_deny.set_rule_id("OP-004");
    pre_deny.set_owasp_asi("ASI02");
    pre_deny.receipt_digest = [0xAB; 32];
    pre_deny.set_target_preview(b"git push --force origin main");

    let pre_deny_wire = udp_roundtrip_frame(
        &tx,
        &rx,
        &TelemetryFrame::from_pre_tool_use(5, 1_001_000, &pre_deny),
    );
    let pre_deny_summary = bridge
        .ingest_and_summarize(&pre_deny_wire)
        .expect("valid 256B PreToolUse BLOCK");
    assert_eq!(pre_deny_summary.focus_kind, "stop");
    assert!(!pre_deny_summary.process_spawned);
    assert_eq!(pre_deny_summary.decision, "STOP");
    assert_eq!(pre_deny_summary.rule_id, "OP-004");
    assert_eq!(pre_deny_summary.owasp_asi, "ASI02");
    assert_eq!(pre_deny_summary.receipt_digest_hex, "ab".repeat(32));
    assert_eq!(bridge.pass_count(), 1);
    assert_eq!(bridge.block_count(), 1);
    assert!(
        bridge.node_count() > node_count_before_second_pre,
        "subsequent PreToolUse must append the new gate monolith without wiping prior graph nodes"
    );

    // Prior hydrated Column 0 nodes & prior allowed Column 3 target node must STILL exist!
    assert!(
        bridge
            .find_node_by_uid(
                (recalled_uid_a & 0xFFFF_FFFF) as u32,
                (recalled_uid_a >> 32) as u32
            )
            .is_some(),
        "hydrated memory A must survive subsequent PreToolUse frames"
    );
    assert!(
        bridge
            .find_node_by_uid(
                (recalled_uid_b & 0xFFFF_FFFF) as u32,
                (recalled_uid_b >> 32) as u32
            )
            .is_some(),
        "hydrated memory B must survive subsequent PreToolUse frames"
    );
    assert!(
        bridge
            .find_node_by_uid(
                (allow_target_id & 0xFFFF_FFFF) as u32,
                (allow_target_id >> 32) as u32
            )
            .is_some(),
        "prior Column 3 outcome slab must survive subsequent PreToolUse frames"
    );

    let deny_gate_uid = pre_deny_summary.gate_uid.expect("deny gate_uid");
    let deny_gate_idx = bridge
        .find_node_by_uid(
            (deny_gate_uid & 0xFFFF_FFFF) as u32,
            (deny_gate_uid >> 32) as u32,
        )
        .expect("Column 2 Deny Gate Monolith");
    assert!((bridge.nodes()[deny_gate_idx].pos_stability[0] - 1.2).abs() < 1e-3);
    assert!(
        (bridge.nodes()[deny_gate_idx].visual_state[2] - (-1.0)).abs() < 1e-4,
        "Blocked Gate Monolith must carry crimson arrest state -1.0"
    );

    // Blocked PreToolUse must link OP-004 (Col 0) -> Deny Gate (Col 2) with EDGE_KIND_CONTRADICTS_BLOCK
    // and must NOT spawn a Column 3 target node for `blocked_target_id`.
    let current_rule_idx = bridge
        .find_node_by_uid(op004_lo, op004_hi)
        .expect("OP-004 directive still present");
    let has_rule_block_edge = bridge.edges().iter().any(|e| {
        e.src_idx == current_rule_idx as u32
            && e.dst_idx == deny_gate_idx as u32
            && e.edge_kind == EDGE_KIND_CONTRADICTS_BLOCK
    });
    assert!(
        has_rule_block_edge,
        "OP-004 directive must connect to blocked gate monolith with EDGE_KIND_CONTRADICTS_BLOCK"
    );
    assert!(
        bridge
            .find_node_by_uid(
                (blocked_target_id & 0xFFFF_FFFF) as u32,
                (blocked_target_id >> 32) as u32
            )
            .is_none(),
        "Pre-execution STOP must never materialize a Column 3 target execution outcome slab"
    );
}

#[test]
fn gate10_passport_lifecycle_binary_itc_clock_never_corrupts_utf8() {
    let rx = UdpSocket::bind("127.0.0.1:0").expect("bind UDP collector");
    rx.set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set UDP read timeout");
    let tx = UdpSocket::bind("127.0.0.1:0").expect("bind UDP emitter");
    tx.connect(rx.local_addr().expect("local_addr"))
        .expect("connect UDP emitter");

    // Non-UTF-8 binary Interval Tree Clock stamp bytes containing invalid UTF-8 sequences
    // (0xFF, 0x80 continuation orphan, 0xFE, 0xC0 overlong, UTF-16 surrogate halves 0xED 0xA0 0x80).
    let binary_itc: [u8; 32] = [
        0xFF, 0x80, 0xFE, 0xC0, 0xED, 0xA0, 0x80, 0x9F, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD,
        0xEF, 0xF0, 0x90, 0x28, 0xBC, 0xE2, 0x28, 0xA1, 0xFF, 0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE,
        0xBA, 0xBE,
    ];
    let expected_itc_hex = encode_hex_32(&binary_itc);
    assert_eq!(expected_itc_hex.len(), 64);
    assert!(!expected_itc_hex.contains('\u{FFFD}'));
    assert!(
        expected_itc_hex
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );

    let parent_branch: u64 = 0x1122_3344_5566_7788;
    let child_branch: u64 = 0x99AA_BBCC_DDEE_FF01;
    let fork_payload = PassportLifecyclePayload {
        lifecycle_kind: PassportEventKind::Fork as u8,
        _pad: [0; 3],
        status_code: 201,
        branch_id: child_branch,
        parent_branch_id: parent_branch,
        itc_pair_bytes: binary_itc,
    };
    let fork_frame = TelemetryFrame::from_passport_lifecycle(10, 2_000_000, &fork_payload);

    // Verify wire ABI offsets explicitly:
    // [24] lifecycle_kind, [28..32] status_code, [32..40] branch_id, [40..48] parent_branch_id, [48..80] itc_pair_bytes
    let raw = fork_frame.as_bytes();
    assert_eq!(raw[24], PassportEventKind::Fork as u8);
    assert_eq!(u32::from_le_bytes(raw[28..32].try_into().unwrap()), 201);
    assert_eq!(
        u64::from_le_bytes(raw[32..40].try_into().unwrap()),
        child_branch
    );
    assert_eq!(
        u64::from_le_bytes(raw[40..48].try_into().unwrap()),
        parent_branch
    );
    assert_eq!(&raw[48..80], &binary_itc);

    let wire = udp_roundtrip_frame(&tx, &rx, &fork_frame);
    let mut bridge = LiveBridge::new();
    let fork_summary = bridge
        .ingest_and_summarize(&wire)
        .expect("valid 256B PassportLifecycle FORK");

    assert_eq!(fork_summary.focus_kind, "allow");
    assert!(fork_summary.process_spawned);
    assert_eq!(fork_summary.decision, "FORKED");
    assert_eq!(fork_summary.passport_status_code, Some(201));
    assert_eq!(fork_summary.branch_id, Some(child_branch));
    assert_eq!(fork_summary.parent_branch_id, Some(parent_branch));
    assert_eq!(
        fork_summary.itc_hex.as_deref(),
        Some(expected_itc_hex.as_str())
    );
    assert!(!fork_summary.tool_label.contains('\u{FFFD}'));
    assert!(!fork_summary.target_preview.contains('\u{FFFD}'));
    assert_eq!(fork_summary.rule_id, "");

    // Both parent and child Passport nodes must sit in Column 1 (`x = -1.2`) connected by EDGE_KIND_PASSPORT_FORK
    assert_eq!(bridge.passport_count(), 1);
    let parent_idx = bridge
        .find_node_by_uid(
            (parent_branch & 0xFFFF_FFFF) as u32,
            (parent_branch >> 32) as u32,
        )
        .expect("parent passport slab");
    let child_idx = bridge
        .find_node_by_uid(
            (child_branch & 0xFFFF_FFFF) as u32,
            (child_branch >> 32) as u32,
        )
        .expect("child passport slab");
    assert!((bridge.nodes()[parent_idx].pos_stability[0] - (-1.2)).abs() < 1e-3);
    assert!((bridge.nodes()[child_idx].pos_stability[0] - (-1.2)).abs() < 1e-3);
    assert!(
        bridge.edges().iter().any(|e| {
            e.src_idx == parent_idx as u32
                && e.dst_idx == child_idx as u32
                && e.edge_kind == EDGE_KIND_PASSPORT_FORK
        }),
        "expected EDGE_KIND_PASSPORT_FORK between parent and child passport branches"
    );

    // Follow up with Quarantine and Join frames containing non-UTF-8 ITC stamps
    let quarantine_payload = PassportLifecyclePayload {
        lifecycle_kind: PassportEventKind::Quarantine as u8,
        _pad: [0; 3],
        status_code: 403,
        branch_id: child_branch,
        parent_branch_id: parent_branch,
        itc_pair_bytes: [0xFE; 32],
    };
    let q_wire = udp_roundtrip_frame(
        &tx,
        &rx,
        &TelemetryFrame::from_passport_lifecycle(11, 2_000_500, &quarantine_payload),
    );
    let q_summary = bridge
        .ingest_and_summarize(&q_wire)
        .expect("valid 256B PassportLifecycle QUARANTINE");
    assert_eq!(q_summary.focus_kind, "stop");
    assert!(!q_summary.process_spawned);
    assert_eq!(q_summary.passport_status_code, Some(403));
    assert_eq!(q_summary.itc_hex.as_deref(), Some("fe".repeat(32).as_str()));
    assert!(!q_summary.target_preview.contains('\u{FFFD}'));
}

#[test]
fn gate10_all_observatory_wgsl_shaders_parse_and_validate_via_naga_and_headless_wgpu() {
    type ExpectedEntries = &'static [(&'static str, naga::ShaderStage)];
    let shader_suite: [(&str, &str, ExpectedEntries); 4] = [
        (
            "environment_sky.wgsl",
            shaders::ENVIRONMENT_SKY_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "strata_chladni.wgsl",
            shaders::STRATA_CHLADNI_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "causal_edges.wgsl",
            shaders::CAUSAL_EDGES_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "tonemap.wgsl",
            shaders::TONEMAP_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
    ];

    // 1. Unconditional deterministic WGSL AST parse + full Naga IR validation (never skipped!)
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    for (name, wgsl_src, expected_entries) in shader_suite {
        assert!(
            !wgsl_src.trim().is_empty(),
            "shader `{name}` must not be empty"
        );
        let module = wgsl::parse_str(wgsl_src).unwrap_or_else(|err| {
            panic!(
                "WGSL parse failed for `{name}`:\n{}",
                err.emit_to_string(wgsl_src)
            )
        });
        validator.reset();
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "Naga WGSL validation failed for `{name}`:\n{}",
                err.emit_to_string(wgsl_src)
            )
        });
        for &(ep_name, stage) in expected_entries {
            assert!(
                module
                    .entry_points
                    .iter()
                    .any(|ep| ep.name == ep_name && ep.stage == stage),
                "shader `{name}` missing required {stage:?} entry point `{ep_name}`"
            );
        }
    }

    // 2. Also exercise full wgpu pipeline compilation & offscreen render pass when a Vulkan/GL adapter is present
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let Some(adapter) = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok() else {
        return;
    };

    let limits = wgpu::Limits::default()
        .using_resolution(adapter.limits())
        .using_alignment(adapter.limits());
    let (device, queue) = block_on_future(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gate10-headless-wgpu"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .expect("request headless wgpu device");

    let w = 320_u32;
    let h = 192_u32;
    let device = Arc::new(device);
    let queue = Arc::new(queue);
    let mut core = ObservatoryGpuCore::new(
        Arc::clone(&device),
        Arc::clone(&queue),
        wgpu::TextureFormat::Rgba8Unorm,
        w,
        h,
    );
    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gate10_out"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut bridge = LiveBridge::new();
    let mut pre = OperatorPreToolUsePayload::zeroed();
    pre.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre.verdict = GateVerdict::Pass as u8;
    pre.target_resource_id = 0x1234_5678_9ABC_DEF0;
    pre.tool_label_len = copy_truncated_utf8(b"Read", &mut pre.tool_label) as u8;
    pre.session_hash = 0x42;
    assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &pre).as_bytes()));
    bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &bridge, w, h);

    let bytes_per_row = aligned_bytes_per_row(w);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gate10_rb"),
        size: u64::from(bytes_per_row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &out_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(enc.finish()));
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait);
    let mapped = slice.get_mapped_range();
    assert!(
        mapped.iter().any(|&b| b > 0),
        "headless offscreen render pass must emit non-zero RGBA pixels"
    );
    drop(mapped);
    readback.unmap();
}

fn block_on_future<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let waker = Waker::noop();
    let mut ctx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut ctx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}
