use super::*;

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
