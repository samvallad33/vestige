use vestige_observatory::gpu_types::{EDGE_KIND_CAUSAL, NODE_KIND_INTERCEPT, NODE_KIND_MEMORY};
use vestige_observatory::hyperbolic_h3::{
    audit_gpu_struct_layouts, embed_tree_node_poincare, mobius_add, poincare_distance,
    poincare_to_klein,
};
use vestige_observatory::live_bridge::LiveBridge;

#[test]
fn hyperbolic_h3_mobius_klein_and_gpu_layout_parity_hold() {
    let layout = audit_gpu_struct_layouts();
    assert!(layout.offsets_aligned);
    assert_eq!(layout.uniforms_bytes, 256);
    assert_eq!(layout.node_bytes, 64);
    assert_eq!(layout.edge_bytes, 16);
    assert_eq!(layout.audio_trigger_bytes, 16);

    let root = embed_tree_node_poincare(0, 0, 1, 0.0);
    assert_eq!(root, [0.0, 0.0, 0.0]);

    let child_a = embed_tree_node_poincare(2, 0, 4, 0.0);
    let child_b = embed_tree_node_poincare(2, 2, 4, 0.0);
    let d_ab = poincare_distance(child_a, child_b);
    let d_a0 = poincare_distance(root, child_a);
    assert!(d_a0 > 0.4);
    assert!(d_ab > d_a0);

    let shifted = mobius_add(child_a, [0.25, 0.1, -0.1]);
    let norm2 = shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2];
    assert!(norm2 < 1.0);

    let klein = poincare_to_klein(child_a);
    let klein_r2 = klein[0] * klein[0] + klein[1] * klein[1] + klein[2] * klein[2];
    assert!(klein_r2 < 1.0);
}

#[test]
fn live_bridge_node_counts_and_kinds_match_wasm_bridge_contract() {
    let mut bridge = LiveBridge::new();
    let idx_mem = bridge.upsert_strata_node(1, 0, 4.0, 0.85, NODE_KIND_MEMORY, 1, false);
    let idx_gate = bridge.upsert_strata_node(2, 0, 1.0, 1.0, NODE_KIND_INTERCEPT, 1, false);
    assert!(idx_mem >= 0);
    assert!(idx_gate >= 0);

    bridge.set_strata_edges(&[0, 1, EDGE_KIND_CAUSAL, 100]);
    bridge.solve_strata_layout(16);

    assert_eq!(bridge.node_count(), 2);
    assert_eq!(bridge.edge_count(), 1);
    assert_eq!(bridge.node_kind_at(0), NODE_KIND_MEMORY);
    assert_eq!(bridge.node_kind_at(1), NODE_KIND_INTERCEPT);
}
