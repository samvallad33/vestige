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
fn four_column_bus_assigns_canonical_x_anchors_and_suppressed_terrace_y() {
    let n_mem = make_test_node(0x1001, 12.0, 0.85, NODE_KIND_MEMORY, false);
    let mut n_sup = make_test_node(0x1002, 4.0, 0.50, NODE_KIND_MEMORY, false);
    n_sup.set_suppressed(true);
    let n_intent = make_test_node(0x2001, 2.0, 0.90, NODE_KIND_PASSPORT, false);
    let n_gate = make_test_node(0x3001, 1.0, 1.00, NODE_KIND_INTERCEPT, false);
    let mut n_out = make_test_node(0x4001, 6.0, 0.95, NODE_KIND_MEMORY, false);
    n_out.set_column(3);

    let mut nodes = [n_mem, n_sup, n_intent, n_gate, n_out];
    let edges = [
        GpuCausalEdge::new(0, 2, EDGE_KIND_CAUSAL, 1.0, 0.0),
        GpuCausalEdge::new(2, 3, EDGE_KIND_CAUSAL, 1.0, 0.0),
        GpuCausalEdge::new(3, 4, EDGE_KIND_CAUSAL, 1.0, 0.0),
    ];
    solve_strata_causal_layout(&mut nodes, &edges, 32);

    assert!((nodes[0].pos_stability[0] - (-3.6)).abs() < 1e-4);
    assert!((nodes[1].pos_stability[0] - (-3.6)).abs() < 1e-4);
    assert!((nodes[2].pos_stability[0] - (-1.2)).abs() < 1e-4);
    assert!((nodes[3].pos_stability[0] - 1.2).abs() < 1e-4);
    assert!((nodes[4].pos_stability[0] - 3.6).abs() < 1e-4);

    // Active elevation y = 0.06 + 0.14 * retention vs suppressed recessed terrace y = -0.22
    assert!((nodes[0].pos_stability[1] - (0.06 + 0.14 * 0.85)).abs() < 1e-4);
    assert!((nodes[1].pos_stability[1] - (-0.22)).abs() < 1e-4);

    // Connected swimlane chain 0 -> 2 -> 3 -> 4 aligns horizontally in Z
    let z2 = nodes[2].pos_stability[2];
    let z3 = nodes[3].pos_stability[2];
    let z4 = nodes[4].pos_stability[2];
    assert!((z2 - z3).abs() < 0.08, "z2={z2}, z3={z3}");
    assert!((z3 - z4).abs() < 0.08, "z3={z3}, z4={z4}");
    let _ = n_mem.pos_stability;
}

#[test]
fn group_hash_clusters_file_anchors_and_staggers_dense_columns_without_overlap() {
    let mut nodes = [GpuStrataNode::zeroed(); 14];
    for (idx, slot) in nodes.iter_mut().enumerate() {
        let uid = 0x9000_0000_0000_0001_u64.wrapping_add((idx as u64) * 0x1_0007);
        let kind = if idx == 0 {
            NODE_KIND_DIRECTIVE
        } else {
            NODE_KIND_MEMORY
        };
        let mut n = make_test_node(uid, 6.0, 0.85, kind, false);
        // Alternate 3 fileAnchor groups so same-file memories must cluster together
        n.set_group_hash(match idx % 3 {
            0 => 0xAAAA_0001,
            1 => 0xBBBB_0002,
            _ => 0xCCCC_0003,
        });
        *slot = n;
    }

    let edges = [
        GpuCausalEdge::new(1, 4, EDGE_KIND_CAUSAL, 1.4, 0.0),
        GpuCausalEdge::new(2, 5, EDGE_KIND_CAUSAL, 1.4, 0.0),
    ];

    let mut nodes_clone = nodes;
    solve_strata_causal_layout(&mut nodes, &edges, 48);
    solve_strata_causal_layout(&mut nodes_clone, &edges, 48);

    for i in 0..nodes.len() {
        assert_eq!(nodes[i].pos_stability, nodes_clone[i].pos_stability);
        // > 8 slabs in Column 0 -> mild ±0.28 X stagger around -3.6
        let dx_col = (nodes[i].pos_stability[0] - (-3.6)).abs();
        assert!(
            (dx_col - 0.28).abs() < 1e-4,
            "expected ±0.28 stagger, got dx={dx_col}"
        );
    }

    // Verify zero 2D slab footprint overlap (slab is 0.72 x 0.34)
    for i in 0..nodes.len() {
        for j in (i + 1)..nodes.len() {
            let a = nodes[i].pos_stability;
            let b = nodes[j].pos_stability;
            let same_sublane = (a[0] - b[0]).abs() < 0.05;
            if same_sublane {
                assert!(
                    (a[2] - b[2]).abs() >= 0.519,
                    "same-sublane slabs {i} and {j} violated min_dz=0.52: dz={}",
                    (a[2] - b[2]).abs()
                );
            } else {
                assert!(
                    (a[2] - b[2]).abs() >= 0.375,
                    "staggered slabs {i} and {j} overlapped in Z: dz={}",
                    (a[2] - b[2]).abs()
                );
            }
        }
    }
}

#[test]
fn kinetic_live_birth_glides_to_equilibrium_and_surges_incident_edges() {
    let parent = make_test_node(0x1111_2222, 18.0, 0.95, NODE_KIND_MEMORY, false);
    let mut child = make_test_node(0x3333_4444, 1.2, 0.88, NODE_KIND_PASSPORT, true);
    child.set_column(1);
    let mut nodes = [parent, child];
    let mut edges = [GpuCausalEdge::new(0, 1, EDGE_KIND_CAUSAL, 1.0, 0.0)];

    solve_strata_causal_layout(&mut nodes, &edges, 48);

    let start_dist = ((nodes[1].pos_stability[0] - nodes[1].target_retention[0]).powi(2)
        + (nodes[1].pos_stability[2] - nodes[1].target_retention[2]).powi(2))
    .sqrt();
    assert!(
        start_dist > 0.35,
        "live-birth slab must start docked at parent away from final target, got {start_dist}"
    );

    nodes[0].visual_state[1] = 1.0;
    step_kinetic_nodes(&mut nodes, &mut edges, 0.032);
    assert!(
        edges[0].pulse() > 0.5,
        "incident causal PCB trace must surge when endpoint fires, got {}",
        edges[0].pulse()
    );

    for _ in 0..90 {
        step_kinetic_nodes(&mut nodes, &mut edges, 0.032);
    }

    let end_dist = ((nodes[1].pos_stability[0] - nodes[1].target_retention[0]).powi(2)
        + (nodes[1].pos_stability[1] - nodes[1].target_retention[1]).powi(2)
        + (nodes[1].pos_stability[2] - nodes[1].target_retention[2]).powi(2))
    .sqrt();
    assert!(
        end_dist < 0.02,
        "live-born slab must settle smoothly into solved equilibrium, got {end_dist}"
    );
    assert!(nodes[1].visual_state[0] < 0.05);
    assert!(!nodes[1].is_live_birth());
}

#[test]
fn naga_validates_all_bespoke_slang_wgsl_under_strict_webgpu() {
    let modules = [
        ("environment_sky", shaders::ENVIRONMENT_SKY_WGSL),
        ("strata_chladni", shaders::STRATA_CHLADNI_WGSL),
        ("causal_edges", shaders::CAUSAL_EDGES_WGSL),
        ("tonemap", shaders::TONEMAP_WGSL),
    ];
    for (name, wgsl) in modules {
        let parsed = wgpu::naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("naga failed to parse {name}.wgsl: {e:?}"));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        );
        validator.validate(&parsed).unwrap_or_else(|e| {
            panic!("strict WebGPU naga validation failed for {name}.wgsl: {e:?}")
        });
    }
}

#[test]
fn oblique_cad_camera_and_top_down_plan_glide_without_auto_rotation() {
    let mut bridge = LiveBridge::new();
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);
    assert!((bridge.orbit_pitch() - DEFAULT_ORBIT_PITCH).abs() < 1e-5);

    bridge.update_viewport(1440, 900, 0.016);
    let initial_cam = [
        bridge.uniforms().camera_pos[0],
        bridge.uniforms().camera_pos[1],
        bridge.uniforms().camera_pos[2],
    ];

    for _ in 0..60 {
        bridge.step(0.05);
    }
    let after_cam = [
        bridge.uniforms().camera_pos[0],
        bridge.uniforms().camera_pos[1],
        bridge.uniforms().camera_pos[2],
    ];
    for k in 0..3 {
        assert!(
            (initial_cam[k] - after_cam[k]).abs() < 1e-5,
            "camera auto-rotated along axis {k}: {initial_cam:?} -> {after_cam:?}"
        );
    }

    // Toggle top-down 2D CAD schematic plan (1.48 rad) and verify smooth glide
    bridge.set_top_down_plan(true);
    for _ in 0..80 {
        bridge.step(0.016);
    }
    assert!(
        (bridge.orbit_pitch() - TOP_DOWN_PLAN_PITCH).abs() < 0.01,
        "expected pitch ~1.48, got {}",
        bridge.orbit_pitch()
    );

    // Toggle back to 0.62 rad 2.5D oblique bus
    bridge.set_top_down_plan(false);
    for _ in 0..80 {
        bridge.step(0.016);
    }
    assert!(
        (bridge.orbit_pitch() - DEFAULT_ORBIT_PITCH).abs() < 0.01,
        "expected pitch ~0.62, got {}",
        bridge.orbit_pitch()
    );

    let vp = bridge.uniforms().view_proj;
    let inv = invert_mat4(vp);
    let prod = mul4(vp, inv);
    for (col_idx, col) in prod.iter().enumerate() {
        for (row_idx, &val) in col.iter().enumerate() {
            let expected = if col_idx == row_idx { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-3);
        }
    }
}

#[test]
fn slab_aabb_picking_projection_suppression_focus_and_replay_reset() {
    let mut bridge = LiveBridge::new();
    bridge.update_viewport(1440, 900, 0.016);
    assert_eq!(bridge.pick_node_at_ndc(0.0, 0.0), -1);

    let i0 = bridge.upsert_strata_node(
        0x1010_2020,
        0xAAAA_BBBB,
        42.0,
        0.96,
        NODE_KIND_DIRECTIVE,
        1,
        false,
    );
    let i1 = bridge.upsert_strata_node(
        0x3030_4040,
        0xCCCC_DDDD,
        8.5,
        0.88,
        NODE_KIND_MEMORY,
        0,
        false,
    );
    let i2 = bridge.upsert_strata_node(
        0x5050_6060,
        0xEEEE_FFFF,
        1.1,
        0.62,
        NODE_KIND_MEMORY,
        1,
        false,
    );
    assert_eq!((i0, i1, i2), (0, 1, 2));

    bridge.set_node_column_and_group(0, 0, 0xF11E_0001, false);
    bridge.set_node_column_and_group(1, 0, 0xF11E_0001, false);
    bridge.set_node_column_and_group(2, 3, 0xF11E_0002, false);

    bridge.set_strata_edges(&[0, 1, 0, 1000, 1, 2, 0, 850]);
    assert_eq!(bridge.edge_count(), 2);
    bridge.solve_strata_layout(48);
    bridge.update_viewport(1440, 900, 0.016);

    let t0 = std::time::Instant::now();
    for idx in 0..3_u32 {
        let proj = bridge.project_node_to_ndc(idx);
        assert_eq!(
            proj[3], 1.0,
            "slab {idx} must be visible in 2.5D viewport: {proj:?}"
        );
        let picked = bridge.pick_node_at_ndc(proj[0], proj[1]);
        assert_eq!(
            picked, idx as i32,
            "projected NDC center must pick slab {idx}"
        );
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / 3.0;
    assert!(
        elapsed_us < 50.0,
        "ray-AABB slab pick took {elapsed_us:.2} us"
    );

    // Test mark_node_suppressed -> recessed terrace y = -0.22
    bridge.mark_node_suppressed(0x3030_4040, 0xCCCC_DDDD, true);
    bridge.solve_strata_layout(16);
    assert!(bridge.nodes()[1].is_suppressed());
    assert!((bridge.nodes()[1].pos_stability[1] - (-0.22)).abs() < 1e-4);

    // Test set_causal_focus_uids -> sets FOCUS_MASK_ACTIVE and NODE_FLAG_CAUSAL_FOCUS
    bridge.set_causal_focus_uids(&[0x1010_2020, 0xAAAA_BBBB, 0x5050_6060, 0xEEEE_FFFF]);
    assert_ne!(bridge.uniforms().sector_and_flags[0] & FOCUS_MASK_ACTIVE, 0);
    assert!(bridge.nodes()[0].is_causal_focus());
    assert!(!bridge.nodes()[1].is_causal_focus());
    assert!(bridge.nodes()[2].is_causal_focus());

    bridge.set_causal_focus_uids(&[]);
    assert_eq!(bridge.uniforms().sector_and_flags[0] & FOCUS_MASK_ACTIVE, 0);
    assert!(!bridge.nodes()[0].is_causal_focus());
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

#[test]
fn vulkan_lavapipe_verifies_4_column_cad_workplane_focus_dimming_octilinear_pcb_and_cubecl() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let Some(adapter) =
        futures_poll_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()
    else {
        return;
    };

    let limits = wgpu::Limits::default()
        .using_resolution(adapter.limits())
        .using_alignment(adapter.limits());
    let (device, queue) = futures_poll_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("headless-vulkan-wave2b-test"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();

    let w = 640_u32;
    let h = 384_u32;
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
        label: Some("offscreen_out"),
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

    // Phase A: Empty idle CAD Lithography Workplane -> 0.0 motion across time steps,
    // deep carbon #090B0E upper background, and crisp #1A222D / divider grid on workplane.
    let mut bridge = LiveBridge::new();
    bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &bridge, w, h);
    let idle_rgba_t0 = readback_rgba(&device, &queue, &out_tex, w, h);

    bridge.step(0.75);
    bridge.update_viewport(w, h, 0.75);
    core.render_to_view(&out_view, &bridge, w, h);
    let idle_rgba_t1 = readback_rgba(&device, &queue, &out_tex, w, h);

    assert_eq!(
        idle_rgba_t0, idle_rgba_t1,
        "idle CAD lithography workplane must have 0.0 motion across frames"
    );

    // Top-left sky background pixel must match flat deep carbon #090B0E (~9, 11, 14) with zero glowing fog
    let bg_px = &idle_rgba_t0[0..4];
    assert!(
        bg_px[0].abs_diff(9) <= 3 && bg_px[1].abs_diff(11) <= 3 && bg_px[2].abs_diff(14) <= 3,
        "expected deep carbon #090B0E background, got rgba={bg_px:?}"
    );

    // Workplane must contain crisp rectilinear grid & lane divider pixels above #0D1117 base
    let grid_pixels = idle_rgba_t0
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] >= 24 && px[2] <= 95)
        .count();
    assert!(
        grid_pixels > 400,
        "CAD workplane must render rectilinear grid hairlines and 4-column lane dividers (got {grid_pixels})"
    );

    // Phase B: Populate >= 16 nodes across all 4 columns + octilinear PCB edges (exercises active CubeCL GPU relaxation in render_to_view!)
    for k in 0..16_u32 {
        let col = k % 4;
        let kind = match col {
            0 => {
                if k == 0 {
                    NODE_KIND_DIRECTIVE
                } else {
                    NODE_KIND_MEMORY
                }
            }
            1 => NODE_KIND_PASSPORT,
            2 => NODE_KIND_INTERCEPT,
            _ => NODE_KIND_MEMORY,
        };
        let idx = bridge.upsert_strata_node(
            0xA000 + k * 97,
            0xB000 + k,
            16.0 / (k as f32 + 1.0),
            0.92 - (k as f32) * 0.03,
            kind,
            u32::from(col == 3 || k == 0),
            false,
        );
        bridge.set_node_column_and_group(idx as u32, col, (k / 4) + 1, false);
    }
    bridge.set_strata_edges(&[
        0,
        1,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        2,
        3,
        EDGE_KIND_CAUSAL,
        1000,
        4,
        5,
        EDGE_KIND_CAUSAL,
        1000,
        5,
        6,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
    ]);
    bridge.solve_strata_layout(48);

    // Settle all transient pulses to 0.0 and verify 100% motionless PCB traces & slabs when idle!
    bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &bridge, w, h);
    let populated_t0 = readback_rgba(&device, &queue, &out_tex, w, h);

    bridge.step(0.60);
    bridge.update_viewport(w, h, 0.60);
    core.render_to_view(&out_view, &bridge, w, h);
    let populated_t1 = readback_rgba(&device, &queue, &out_tex, w, h);

    assert_eq!(
        populated_t0, populated_t1,
        "populated 4-column slabs and octilinear PCB traces must have 0.0 perpetual motion when idle!"
    );

    let slab_edge_diff = populated_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(idle_rgba_t0.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 12 || a[1].abs_diff(b[1]) > 12 || a[2].abs_diff(b[2]) > 12
        })
        .count();
    assert!(
        slab_edge_diff > 1_200,
        "16 extruded slabs and 3-segment PCB traces must render clearly across the 4 columns (diff={slab_edge_diff})"
    );

    // Phase C: Verify Focus-Cone Dimming (`FOCUS_MASK_ACTIVE`) dims unfocused slabs while illuminating focused lineage
    let unfocused_proj = bridge.project_node_to_ndc(12); // node 12 is NOT in focus chain 0->1->2->3
    assert_eq!(unfocused_proj[3], 1.0);
    let uf_px_x =
        (((unfocused_proj[0] * 0.5) + 0.5) * (w as f32)).clamp(0.0, (w - 1) as f32) as usize;
    let uf_px_y =
        (((-unfocused_proj[1] * 0.5) + 0.5) * (h as f32)).clamp(0.0, (h - 1) as f32) as usize;
    let uf_offset = (uf_px_y * (w as usize) + uf_px_x) * 4;
    let luma_before = u32::from(populated_t0[uf_offset])
        + u32::from(populated_t0[uf_offset + 1])
        + u32::from(populated_t0[uf_offset + 2]);

    bridge.set_causal_focus_uids(&[
        bridge.node_uid_lo(0),
        bridge.node_uid_hi(0),
        bridge.node_uid_lo(1),
        bridge.node_uid_hi(1),
        bridge.node_uid_lo(2),
        bridge.node_uid_hi(2),
        bridge.node_uid_lo(3),
        bridge.node_uid_hi(3),
    ]);
    core.render_to_view(&out_view, &bridge, w, h);
    let focused_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

    let luma_after = u32::from(focused_rgba[uf_offset])
        + u32::from(focused_rgba[uf_offset + 1])
        + u32::from(focused_rgba[uf_offset + 2]);
    assert!(
        luma_after < luma_before,
        "unfocused slab at ({uf_px_x},{uf_px_y}) must dim under FOCUS_MASK_ACTIVE (before={luma_before}, after={luma_after})"
    );

    // Focused cyan PCB trace / bevel rim pixels (#36BFFA -> high B & G) must increase under WHY causal focus!
    let cyan_before = populated_t0
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > 170 && px[1] > 120 && px[0] < 110)
        .count();
    let cyan_after = focused_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[2] > 170 && px[1] > 120 && px[0] < 110)
        .count();
    assert!(
        cyan_after > cyan_before,
        "active WHY causal focus must illuminate #36BFFA cyan bevel rims and octilinear PCB conductors (before={cyan_before}, after={cyan_after})"
    );

    // Phase D: Verify 3-segment 45-degree octilinear PCB trace routing on GPU pixels!
    // Place two focused nodes across Col 0 (-3.6, z=-1.0) -> Col 1 (-1.2, z=+0.6):
    // Port P0 = (-3.255, y, -1.0), Port P3 = (-1.545, y, +0.6) => dx = 1.71, dz = 1.60 (adz <= adx).
    // Horizontal segment 0 runs at z = -1.0, 45-degree diagonal segment 1 bends across center, horizontal segment 2 docks at z = +0.6.
    let mut pcb_bridge = LiveBridge::new();
    pcb_bridge.set_camera_orbit(0.0, TOP_DOWN_PLAN_PITCH, 7.6);
    let a0_idx =
        pcb_bridge.upsert_strata_node(0x1111, 0x0001, 10.0, 0.90, NODE_KIND_MEMORY, 1, false);
    let a1_idx =
        pcb_bridge.upsert_strata_node(0x1112, 0x0001, 8.0, 0.55, NODE_KIND_DIRECTIVE, 1, false);
    let b_idx =
        pcb_bridge.upsert_strata_node(0x2222, 0x0002, 5.0, 0.90, NODE_KIND_PASSPORT, 0, false);
    let c_idx =
        pcb_bridge.upsert_strata_node(0x3333, 0x0003, 2.0, 1.00, NODE_KIND_INTERCEPT, 0, false);
    pcb_bridge.set_node_column_and_group(a0_idx as u32, 0, 10, false);
    pcb_bridge.set_node_column_and_group(a1_idx as u32, 0, 10, false);
    pcb_bridge.set_node_column_and_group(b_idx as u32, 1, 20, false);
    pcb_bridge.set_node_column_and_group(c_idx as u32, 2, 20, false);
    pcb_bridge.set_strata_edges(&[
        0,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
        2,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
    ]);
    pcb_bridge.solve_strata_layout(32);

    // First render with 0 edges at identical 2-row fan-in coordinates
    pcb_bridge.set_strata_edges(&[]);
    pcb_bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &pcb_bridge, w, h);
    let no_edge_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

    // Re-enable fan-in 3-segment 45-degree octilinear PCB edges (`dz != 0` forces horizontal -> 45° diagonal -> horizontal bends!)
    pcb_bridge.set_strata_edges(&[
        0,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
        2,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
    ]);
    pcb_bridge.set_causal_focus_uids(&[
        0x1111, 0x0001, 0x1112, 0x0001, 0x2222, 0x0002, 0x3333, 0x0003,
    ]);
    core.render_to_view(&out_view, &pcb_bridge, w, h);
    let with_pcb_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

    let pcb_trace_pixels = with_pcb_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(no_edge_rgba.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            // Cyan (#36BFFA) or Crimson (#F04438) illuminated 3-segment PCB trace pixels
            (a[2] > b[2].saturating_add(70)) || (a[0] > b[0].saturating_add(90))
        })
        .count();
    assert!(
        pcb_trace_pixels > 120,
        "3-segment 45-degree octilinear PCB traces must illuminate cyan & crimson spans between columns (got {pcb_trace_pixels})"
    );

    if let Ok(dump_dir) = std::env::var("OBSERVATORY_DUMP_DIR") {
        use std::io::Write;
        for (fname, buf) in [
            ("populated.ppm", &populated_t0),
            ("focused.ppm", &focused_rgba),
            ("pcb_topdown.ppm", &with_pcb_rgba),
        ] {
            let mut f = std::fs::File::create(format!("{dump_dir}/{fname}")).unwrap();
            writeln!(f, "P6\n{w} {h}\n255").unwrap();
            for px in buf.as_chunks::<4>().0 {
                f.write_all(&px[..3]).unwrap();
            }
        }
    }

    // Phase E: Explicitly verify ObservatoryGpuCore::relax_nodes_with_cubecl on 16 nodes
    let mut nodes_copy = bridge.nodes().to_vec();
    assert!(core.relax_nodes_with_cubecl(&mut nodes_copy, 0.04));
    assert!(
        nodes_copy
            .iter()
            .all(|n| n.pos_stability[0].is_finite() && n.pos_stability[2].is_finite())
    );
}

fn readback_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let bytes_per_row = aligned_bytes_per_row(w);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_readback"),
        size: u64::from(bytes_per_row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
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
    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for row in 0..(h as usize) {
        let start = row * (bytes_per_row as usize);
        out.extend_from_slice(&data[start..start + (w as usize) * 4]);
    }
    drop(data);
    readback.unmap();
    out
}

fn futures_poll_block_on<F: std::future::Future>(fut: F) -> F::Output {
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
