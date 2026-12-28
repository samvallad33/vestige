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
    reason = "observatory kernel and headless GPU integration tests"
)]

use std::sync::Arc;

use bytemuck::Zeroable;
use vestige_observatory::cubecl_kernels::{
    LIVE_BIRTH_SENTINEL, deterministic_node_seed, solve_strata_causal_layout, step_kinetic_nodes,
};
use vestige_observatory::gpu_types::{
    EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK, FOCUS_MASK_ACTIVE,
    GpuCausalEdge, GpuStrataNode, NODE_KIND_DIRECTIVE, NODE_KIND_INTERCEPT, NODE_KIND_MEMORY,
    NODE_KIND_PASSPORT,
};
use vestige_observatory::live_bridge::{
    DEFAULT_ORBIT_PITCH, LiveBridge, TOP_DOWN_PLAN_PITCH, invert_mat4, mul4,
};
use vestige_observatory::renderer::{ObservatoryGpuCore, aligned_bytes_per_row};
use vestige_observatory::shaders;
use vestige_telemetry::{
    BlockReason, GateVerdict, OperatorPreToolUsePayload, PassportEventKind,
    PassportLifecyclePayload, RsbHydrationPayload, RuntimeKind, StrataCommitPayload,
    TelemetryFrame, copy_truncated_utf8, fnv1a_64,
};

#[path = "observatory_kernels_and_renderer/gpu_workplane.rs"]
mod gpu_workplane;
#[path = "observatory_kernels_and_renderer/layout_and_picking.rs"]
mod layout_and_picking;

fn make_test_node(
    uid: u64,
    stability: f32,
    retention: f32,
    kind: u32,
    live_birth: bool,
) -> GpuStrataNode {
    let uid_lo = (uid & 0xFFFF_FFFF) as u32;
    let uid_hi = (uid >> 32) as u32;
    let (seed_pos, _cx, phase) =
        deterministic_node_seed(uid_lo, uid_hi, stability, retention, kind);
    let init_pos = if live_birth {
        LIVE_BIRTH_SENTINEL
    } else {
        seed_pos
    };
    GpuStrataNode {
        pos_stability: [init_pos[0], init_pos[1], init_pos[2], stability],
        target_retention: [seed_pos[0], seed_pos[1], seed_pos[2], retention],
        ids_flags: [
            uid_lo,
            uid_hi,
            GpuStrataNode::pack_kind_flags(kind, false, live_birth),
            0,
        ],
        visual_state: [if live_birth { 1.0 } else { 0.0 }, 0.0, 0.0, phase],
    }
}

#[test]
fn operator_pre_tool_use_prevents_false_directive_attribution_and_replays_deterministically() {
    let mut bridge = LiveBridge::new();

    // Bootstrap two Col 0 nodes: an unrelated high-stability directive OP-999 and a memory M1
    let unrelated_dir = fnv1a_64(b"OP-999");
    let mem_uid = 0xCAFE_0001_0000_0042_u64;
    bridge.upsert_strata_node(
        (unrelated_dir & 0xFFFF_FFFF) as u32,
        (unrelated_dir >> 32) as u32,
        99.0,
        0.99,
        NODE_KIND_DIRECTIVE,
        1,
        false,
    );
    bridge.upsert_strata_node(
        (mem_uid & 0xFFFF_FFFF) as u32,
        (mem_uid >> 32) as u32,
        8.0,
        0.92,
        NODE_KIND_MEMORY,
        1,
        false,
    );
    bridge.solve_strata_layout(24);

    // 1. Tool call with NO prior hydration and NO matching rule_id -> MUST NOT link to OP-999!
    let mut allow_a: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
    allow_a.runtime_id = RuntimeKind::ClaudeCode as u8;
    allow_a.verdict = GateVerdict::Pass as u8;
    allow_a.session_hash = fnv1a_64(b"session-alpha");
    allow_a.tool_name_hash = fnv1a_64(b"Bash");
    allow_a.target_resource_id = fnv1a_64(b"cargo check");
    allow_a.tool_label_len = copy_truncated_utf8(b"Bash", &mut allow_a.tool_label) as u8;
    assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes()));

    // Verify OP-999 (idx 0) has ZERO incident edges!
    assert!(
        !bridge
            .edges()
            .iter()
            .any(|e| e.src_idx == 0 || e.dst_idx == 0),
        "unrelated highest-stability directive OP-999 must NEVER receive false causal edges!"
    );
    // Verify Col 1 Agent Intent (-1.2), Col 2 Gate Monolith (+1.2, verdict +1.0), and Col 3 Outcome (+3.6) exist
    assert!(
        bridge
            .nodes()
            .iter()
            .any(|n| n.node_kind() == NODE_KIND_PASSPORT
                && (n.pos_stability[0] - (-1.2)).abs() < 0.05)
    );
    assert!(
        bridge
            .nodes()
            .iter()
            .any(|n| n.node_kind() == NODE_KIND_INTERCEPT
                && (n.pos_stability[0] - 1.2).abs() < 0.05
                && n.visual_state[2] > 0.5)
    );
    assert!(
        bridge
            .nodes()
            .iter()
            .any(|n| n.resolved_column() == 3 && (n.pos_stability[0] - 3.6).abs() < 0.05)
    );

    // 2. Second distinct Bash command in same session -> spawns a DISTINCT Gate Monolith in Col 2 (does NOT overwrite!)
    let mut block_b: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
    block_b.runtime_id = RuntimeKind::ClaudeCode as u8;
    block_b.verdict = GateVerdict::Block as u8;
    block_b.block_reason = BlockReason::VestigeRules as u8;
    block_b.session_hash = fnv1a_64(b"session-alpha");
    block_b.tool_name_hash = fnv1a_64(b"Bash");
    block_b.target_resource_id = fnv1a_64(b"git push --force origin main");
    block_b.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_b.tool_label) as u8;
    block_b.set_rule_id("OP-999");

    // Hydrate M1 first so session-beta links Memory (Col 0) -> Agent Intent (Col 1)
    let rsb = RsbHydrationPayload {
        query_anchor: [65_536, 0, 0, 0],
        candidate_count: 16,
        winning_count: 1,
        winning_node_ids: [mem_uid, 0, 0, 0],
        fsrs_stability_deltas: [65_536, 0, 0, 0],
        retroactive_salience_boost: 65_536,
        _pad: 0,
        query_hash: 0x1234,
    };
    block_b.session_hash = fnv1a_64(b"session-beta");
    assert!(bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes()));
    assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes()));

    let gate_nodes: Vec<&GpuStrataNode> = bridge
        .nodes()
        .iter()
        .filter(|n| n.node_kind() == NODE_KIND_INTERCEPT)
        .collect();
    assert_eq!(
        gate_nodes.len(),
        2,
        "two distinct Bash commands must create two distinct Col 2 Gate Monoliths"
    );
    assert!(gate_nodes.iter().any(|g| g.visual_state[2] < -0.5)); // STOP = -1.0
    assert!(gate_nodes.iter().any(|g| g.visual_state[2] > 0.5)); // ALLOW = +1.0

    // OP-999 matched exact fnv1a_64("OP-999") on block_b -> linked with EDGE_KIND_CONTRADICTS_BLOCK
    assert!(
        bridge
            .edges()
            .iter()
            .any(|e| e.src_idx == 0 && e.edge_kind == EDGE_KIND_CONTRADICTS_BLOCK)
    );
    // M1 (idx 1) was hydrated -> linked to session-beta Agent Intent with EDGE_KIND_CAUSAL
    assert!(
        bridge
            .edges()
            .iter()
            .any(|e| e.src_idx == 1 && e.edge_kind == EDGE_KIND_CAUSAL)
    );

    // Verify AudioTrigger consistency: 3.0 = gatePass, 2.0 = rsbHydration, 1.0 = gateBlock
    let mut triggers = [0.0_f32; 16];
    let trig_n = bridge.drain_audio_triggers(&mut triggers);
    assert_eq!(trig_n, 3);
    assert_eq!(triggers[0], 3.0); // gatePass
    assert_eq!(triggers[4], 2.0); // rsbHydration
    assert_eq!(triggers[8], 1.0); // gateBlock

    // Verify StrataCommit & PassportLifecycle still wire cleanly
    let mut commit_p: StrataCommitPayload = bytemuck::Zeroable::zeroed();
    commit_p.parent_count = 1;
    commit_p.parent_edge_ids[0] = mem_uid;
    assert!(bridge.ingest_bytes(TelemetryFrame::from_strata_commit(4, 400, &commit_p).as_bytes()));

    let mut pass_p: PassportLifecyclePayload = bytemuck::Zeroable::zeroed();
    pass_p.lifecycle_kind = PassportEventKind::Fork as u8;
    pass_p.parent_branch_id = mem_uid;
    pass_p.branch_id = 0x7777_8888_9999_AAAA;
    assert!(
        bridge.ingest_bytes(TelemetryFrame::from_passport_lifecycle(5, 500, &pass_p).as_bytes())
    );
    assert!(
        bridge
            .edges()
            .iter()
            .any(|e| e.edge_kind == EDGE_KIND_PASSPORT_FORK)
    );

    // 3. Test reset_replay_state() -> strips transient live col 1/2/live-spawned nodes, keeps bootstrapped col 0 nodes,
    // and replaying frames 1..=3 produces bit-identical state!
    bridge.reset_replay_state();
    assert_eq!(
        bridge.node_count(),
        2,
        "only the 2 bootstrapped Strata nodes must remain after reset_replay_state"
    );
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.uniforms().sector_and_flags[1], 0); // pass_count reset
    assert_eq!(bridge.uniforms().sector_and_flags[2], 0); // block_count reset

    // Replay frames 1, 2, 3 twice and verify 100% deterministic node & edge tables!
    bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes());
    bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes());
    bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes());
    let snap_nodes_1 = bridge.nodes().to_vec();
    let snap_edges_1 = bridge.edges().to_vec();

    bridge.reset_replay_state();
    bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes());
    bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes());
    bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes());
    assert_eq!(bridge.nodes(), snap_nodes_1.as_slice());
    assert_eq!(bridge.edges(), snap_edges_1.as_slice());
}
