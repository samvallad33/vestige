//! End-to-end tests for Master v2 Phase 4 (#940): AST def-use slicing + Hashlines,
//! 3-stage topological causal graph compression, and closed-loop Q16.16 VoI knapsack packing.

use vestige_mcp::tools::ast_topo_voi::{
    TokenBudgetController, VoiItem, WeightedCausalEdge, compress_causal_topology,
    detect_marginal_knee_q16, pack_voi_knapsack_q16, prune_hub_anchors, slice_def_use_hashline,
    unchanged_ack,
};

#[test]
fn def_use_ast_slicer_cuts_boilerplate_and_emits_hashline_ack() {
    let source = r#"
pub fn unrelated_one() -> u64 {
    let x = 1;
    let y = 2;
    let z = 3;
    x + y + z
}

pub fn unrelated_two() -> u64 {
    let a = 10;
    let b = 20;
    let c = 30;
    a + b + c
}

pub fn unrelated_three() -> u64 {
    let m = 100;
    let n = 200;
    m * n
}

fn helper_multiplier(v: u64) -> u64 {
    v * 3
}

pub fn target_score(base: u64) -> u64 {
    helper_multiplier(base) + 7
}
"#;

    let sliced = slice_def_use_hashline(source, "target_score");
    assert!(sliced.kept_lines < sliced.original_lines);
    assert!(
        sliced.kept_lines * 2 <= sliced.original_lines,
        "def-use slicing must cut >= 50% lines: kept={} orig={}",
        sliced.kept_lines,
        sliced.original_lines
    );
    let rendered: String = sliced
        .lines
        .iter()
        .map(|(_, l)| l.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("fn target_score"));
    assert!(rendered.contains("fn helper_multiplier"));
    assert!(!rendered.contains("unrelated_one"));
    assert!(!rendered.contains("unrelated_two"));
    assert!(sliced.hashline_handle.contains('#'));
    assert!(unchanged_ack(&sliced.hashline_handle, 42).starts_with("UNCHANGED:"));

    let pruned = prune_hub_anchors(
        &[
            ("hub_file.rs".into(), 120),
            ("leaf_mod.rs".into(), 4),
            ("core_gate.rs".into(), 8),
        ],
        12,
    );
    assert_eq!(pruned, vec!["core_gate.rs", "leaf_mod.rs"]);
}

#[test]
fn three_stage_topological_compression_preserves_steiner_backbone_and_chain_wire() {
    // Chain 0 -> 1 -> 2 -> 4 (linear intermediate nodes 1 and 2) + redundant weak shortcut 0 -> 4
    // + off-backbone dead leaf 1 -> 99.
    let edges = vec![
        WeightedCausalEdge {
            from: 0,
            to: 1,
            relation: "causes".into(),
            weight_q16: 52_000,
        },
        WeightedCausalEdge {
            from: 1,
            to: 2,
            relation: "causes".into(),
            weight_q16: 48_496, // ~74%
        },
        WeightedCausalEdge {
            from: 2,
            to: 4,
            relation: "causes".into(),
            weight_q16: 55_000,
        },
        // Redundant direct edge weaker than bottleneck path 0 -> 1 -> 2 -> 4 (48_496) -> TR drops it!
        WeightedCausalEdge {
            from: 0,
            to: 4,
            relation: "causes".into(),
            weight_q16: 30_000,
        },
        // Off-backbone distractor branch -> Steiner pruning removes it!
        WeightedCausalEdge {
            from: 1,
            to: 99,
            relation: "causes".into(),
            weight_q16: 40_000,
        },
    ];

    let compressed = compress_causal_topology(&edges, &[0, 4]);
    assert_eq!(compressed.edges.len(), 1);
    assert_eq!(compressed.edges[0].wire, "@0<@4|causes|3|74");
    assert_eq!(compressed.kept_nodes, vec![0, 4]);
}

#[test]
fn pid_aimd_controller_and_cached_prefix_voi_knapsack_optimize_budget() {
    let mut ctrl = TokenBudgetController::new(1_000, 200, 4_000, 49_152);
    let raised = ctrl.update_budget_q16(16_384, false);
    assert!(raised > 1_000);
    let backed_off = ctrl.update_budget_q16(65_536, true);
    assert_eq!(backed_off, raised / 2);

    assert_eq!(
        detect_marginal_knee_q16(&[60_000, 40_000, 8_000, 2_000], 10_000),
        2
    );

    // Item 1 has cached prefix discount 75%, lowering effective cost from 400 -> 100 tokens!
    let items = vec![
        VoiItem {
            id: 1,
            gain_q16: 40_000,
            raw_tokens: 400,
            cache_discount_q16: 49_152, // 75% discounted -> 100 effective tokens
        },
        VoiItem {
            id: 2,
            gain_q16: 45_000,
            raw_tokens: 300,
            cache_discount_q16: 0, // 300 effective tokens
        },
    ];
    let packed = pack_voi_knapsack_q16(&items, 200);
    assert_eq!(packed, vec![1]);

    // Audit regressions: inverted bounds do not panic, 100%-free items pack on zero budget,
    // high-gain singletons beat dense tiny items, and dead terminal self-cycles prune cleanly.
    let inv_ctrl = TokenBudgetController::new(500, 1_000, 200, 49_152);
    assert_eq!(inv_ctrl.budget_tokens, 1_000);
    let free_packed = pack_voi_knapsack_q16(
        &[VoiItem {
            id: 7,
            gain_q16: 10_000,
            raw_tokens: 500,
            cache_discount_q16: 65_536,
        }],
        0,
    );
    assert_eq!(free_packed, vec![7]);
    let best_single = pack_voi_knapsack_q16(
        &[
            VoiItem {
                id: 1,
                gain_q16: 2,
                raw_tokens: 1,
                cache_discount_q16: 0,
            },
            VoiItem {
                id: 2,
                gain_q16: 100,
                raw_tokens: 100,
                cache_discount_q16: 0,
            },
        ],
        100,
    );
    assert_eq!(best_single, vec![2]);

    let self_cycle = compress_causal_topology(
        &[
            WeightedCausalEdge {
                from: 0,
                to: 4,
                relation: "causes".into(),
                weight_q16: 50_000,
            },
            WeightedCausalEdge {
                from: 0,
                to: 50,
                relation: "causes".into(),
                weight_q16: 50_000,
            },
            WeightedCausalEdge {
                from: 50,
                to: 0,
                relation: "causes".into(),
                weight_q16: 50_000,
            },
        ],
        &[0, 4],
    );
    assert_eq!(self_cycle.edges.len(), 1);
    assert_eq!(self_cycle.edges[0].wire, "@0<@4|causes|1|76");
}
