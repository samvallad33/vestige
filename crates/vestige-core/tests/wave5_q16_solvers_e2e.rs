//! End-to-end tests for Wave 5 Q16.16 deterministic math kernels.

use std::collections::BTreeSet;
use vestige_core::retrieval::{
    DO_INHERIT_Q16, MatroidItem, OwenPlayer, StemSam, UNMATCHED, chain_maximal_leaf,
    compute_foster_leverage_q16, compute_haar_onset_multipliers_q16, compute_owen_values_q16,
    has_retrospective_recap_frame, hopcroft_karp_poset, hypergraph_s2_centrality_q16,
    is_vocative_address_to, matrix_profile_chains_q16, method_of_equal_shares_q16,
    page_cusum_onset_mle_q16, run_hits_q16, run_normalized_minsum_bp_q16, ruzzo_tompa_mss_q16,
    solve_tarski_lfp_q16, solve_weighted_matroid_intersection_q16, theil_concentration_q16,
};

const Q16_ONE: u64 = 65_536;
const Q16_ONE_I64: i64 = 65_536;

#[test]
fn mes_protects_rare_second_hop_facet() {
    // Facets 0,1 covered by redundant cands 0,1,2; rare facet 2 covered ONLY by cand 3.
    let masks = vec![0b011, 0b011, 0b011, 0b100];
    let base = vec![100_000, 95_000, 90_000, 60_000];
    let chosen = method_of_equal_shares_q16(3, &masks, &base, 3);
    assert!(chosen.contains(&0));
    assert!(chosen.contains(&3));
}

#[test]
fn hypergraph_s2_rewards_multi_facet_assertion() {
    let edges = vec![0b111u64, 0b111u64, 0b001u64];
    let own = vec![Q16_ONE_I64, Q16_ONE_I64, Q16_ONE_I64];
    let cent = hypergraph_s2_centrality_q16(&edges, &own);
    assert!(cent[0] > cent[2]);
}

#[test]
fn ziv_merhav_sam_separates_contiguous_from_scattered() {
    let contig = StemSam::build(&[10, 20, 30, 40, 50]);
    let scatt = StemSam::build(&[10, 99, 20, 98, 30, 97, 40]);
    let q = [10, 20, 30, 40];
    let (p_c, m_c, span_c) = contig.cross_parse(&q);
    let (p_s, m_s, span_s) = scatt.cross_parse(&q);
    assert_eq!(p_c, 1);
    assert_eq!(m_c, 4);
    assert_eq!(span_c, 4);
    assert_eq!(p_s, 4);
    assert_eq!(m_s, 4);
    assert_eq!(span_s, 1);
}

#[test]
fn foster_leverage_favors_unique_witness_over_redundant_hub() {
    // Sessions 0, 1, 2 all share common facet 0 (redundant).
    // Session 3 uniquely bridges rare facet 1 + facet 2.
    let edges = vec![
        (0, 0, Q16_ONE),
        (1, 0, Q16_ONE),
        (2, 0, Q16_ONE),
        (3, 1, Q16_ONE),
        (3, 2, Q16_ONE),
    ];
    let lev = compute_foster_leverage_q16(4, 3, &edges);
    assert!(
        lev[3] > lev[0] && lev[3] > lev[1],
        "unique multi-witness session must have strictly higher Foster leverage: {:?}",
        lev
    );
}

#[test]
fn haar_onset_lifts_true_origin_above_late_recap() {
    // Sessions 0..2 silent, Session 3 true onset (1.0), Sessions 4..7 continuing/recap (0.9..1.0).
    let x = vec![0, 0, 0, Q16_ONE, Q16_ONE, Q16_ONE, Q16_ONE, Q16_ONE];
    let mults = compute_haar_onset_multipliers_q16(&x);
    assert!(
        mults[3] > mults[7],
        "true onset session must get strictly higher Haar multiplier than late recap: {:?}",
        mults
    );
}

#[test]
fn haar_onset_zero_safe_on_short_or_empty() {
    assert_eq!(compute_haar_onset_multipliers_q16(&[]), Vec::<u64>::new());
    assert_eq!(
        compute_haar_onset_multipliers_q16(&[Q16_ONE, Q16_ONE]),
        vec![Q16_ONE, Q16_ONE]
    );
}

#[test]
fn hits_separates_premise_hub_from_conclusion_authority() {
    // Nodes 0 and 1 are premise hubs pointing to conclusion authority node 2.
    let mut adj = vec![vec![0u64; 3]; 3];
    adj[0][2] = 2 * Q16_ONE;
    adj[1][2] = 2 * Q16_ONE;
    let (auth, hub) = run_hits_q16(&adj);
    assert!(
        auth[2] > auth[0] && auth[2] > auth[1],
        "conclusion node must hold all authority mass: {:?}",
        auth
    );
    assert!(
        hub[0] > hub[2] && hub[1] > hub[2],
        "premise nodes must hold hub mass: {:?}",
        hub
    );
}

#[test]
fn tarski_do_mutilation_routes_superseded_mass_to_new_state() {
    // Node 0 superseded (mutilated >> 2 = Q16/4), Node 1 updated state (base Q16/2)
    // Edge 0 -> 1 with DO_INHERIT_Q16 (0.75).
    let base = vec![Q16_ONE / 4, Q16_ONE / 2];
    let edges = vec![(0, 1, DO_INHERIT_Q16)];
    let lfp = solve_tarski_lfp_q16(&base, &edges);
    assert!(lfp[1] > lfp[0]);
    // Exact fixed point: lfp[0] = 16384, lfp[1] = 32768 + (16384 * 49152 >> 16) = 45056
    assert_eq!(lfp[0], 16_384);
    assert_eq!(lfp[1], 45_056);
}

#[test]
fn tarski_lfp_converges_monotonically_on_2hop_chain() {
    let base = vec![Q16_ONE, Q16_ONE / 2, Q16_ONE / 4];
    let edges = vec![(0, 1, Q16_ONE / 2), (1, 2, Q16_ONE / 2)];
    let lfp = solve_tarski_lfp_q16(&base, &edges);
    // x0 = 1.0, x1 = 0.5 + 0.5*1.0 = 1.0, x2 = 0.25 + 0.5*1.0 = 0.75
    assert_eq!(lfp[0], Q16_ONE);
    assert_eq!(lfp[1], Q16_ONE);
    assert_eq!(lfp[2], (Q16_ONE * 3) / 4);
}

#[test]
fn ldpc_minsum_prefers_multi_check_exclusive_variable() {
    // Variable 0 hits check 0 and check 1 (exclusive check 1).
    // Variable 1 hits only check 0 (shared with var 0 and var 2).
    // Variable 2 hits only check 0.
    let priors = vec![Q16_ONE / 4, Q16_ONE / 4, Q16_ONE / 4];
    let edges = vec![
        (0, 0, Q16_ONE),
        (1, 0, Q16_ONE),
        (0, 1, Q16_ONE),
        (0, 2, Q16_ONE),
    ];
    let post = run_normalized_minsum_bp_q16(2, &priors, &edges);
    assert!(
        post[0] > post[1] && post[1] == post[2],
        "multi-check variable must strictly dominate single-check competitors: {:?}",
        post
    );
}

#[test]
fn ldpc_minsum_is_deterministic_and_zero_safe() {
    let empty = run_normalized_minsum_bp_q16(0, &[], &[]);
    assert!(empty.is_empty());
    let priors = vec![0, Q16_ONE / 2];
    let edges = vec![(0, 0, Q16_ONE), (0, 1, Q16_ONE / 2)];
    let a = run_normalized_minsum_bp_q16(1, &priors, &edges);
    let b = run_normalized_minsum_bp_q16(1, &priors, &edges);
    assert_eq!(a, b);
}

#[test]
fn matrix_profile_chains_rejects_static_recap_hub() {
    // 3 evolving user events: 0 -> 1 -> 2 (close consecutive distances), plus static recap hub 3
    // equidistant to 0,1,2 (hub can only match one predecessor, breaking chain reciprocity).
    let dist = vec![
        vec![0, 10_000, 50_000, 40_000],
        vec![10_000, 0, 12_000, 40_000],
        vec![50_000, 12_000, 0, 40_000],
        vec![40_000, 40_000, 40_000, 0],
    ];
    let (clen, heads) = matrix_profile_chains_q16(4, &dist, 55_000);
    assert!(clen[0] >= 3);
    assert!(heads[0]);
    assert_eq!(clen[3], 1);
}

#[test]
fn hopcroft_karp_dilworth_width_matches_antichain() {
    let adj = vec![vec![2], vec![3], vec![], vec![]];
    let (ml, mr, m_size) = hopcroft_karp_poset(4, &adj);
    assert_eq!(m_size, 2);
    assert_eq!(4 - m_size, 2);
    assert_eq!(ml[0], 2);
    assert_eq!(ml[1], 3);
    assert_eq!(ml[2], UNMATCHED);
    assert_eq!(ml[3], UNMATCHED);
    assert_eq!(mr[2], 0);
    assert_eq!(mr[3], 1);
    assert_eq!(chain_maximal_leaf(0, &ml), 2);
    assert_eq!(chain_maximal_leaf(1, &ml), 3);
}

#[test]
fn hopcroft_karp_transitive_three_step_chain() {
    let adj = vec![vec![1, 2], vec![2], vec![]];
    let (ml, _mr, m_size) = hopcroft_karp_poset(3, &adj);
    assert_eq!(m_size, 2);
    assert_eq!(chain_maximal_leaf(0, &ml), 2);
    assert_eq!(chain_maximal_leaf(1, &ml), 2);
    assert_eq!(chain_maximal_leaf(2, &ml), 2);
}

#[test]
fn matroid_intersection_selects_disjoint_partition_and_facet_transversal() {
    // Items 0 and 1 share partition 0; item 2 is partition 1 covering facet 1.
    let items = vec![
        MatroidItem {
            partition_id: 0,
            facet_mask: 0b01,
            weight_q16: 2 * Q16_ONE as i64,
        },
        MatroidItem {
            partition_id: 0,
            facet_mask: 0b10,
            weight_q16: Q16_ONE as i64,
        },
        MatroidItem {
            partition_id: 1,
            facet_mask: 0b10,
            weight_q16: 2 * Q16_ONE as i64,
        },
    ];
    let sel = solve_weighted_matroid_intersection_q16(&items, 2);
    assert_eq!(sel, vec![0, 2]);
}

#[test]
fn owen_shapley_beats_vocative_echo_with_agent_subject() {
    // Player 0: wrong-speaker vocative echo, de-vocatived mask covers facet 1.
    // Player 1: queried speaker declarative agent-subject covering facet 1.
    let players = vec![
        OwenPlayer {
            union_id: 0,
            facet_mask: 0b10,
            is_agent_subject: false,
            is_vocative_echo: true,
        },
        OwenPlayer {
            union_id: 1,
            facet_mask: 0b10,
            is_agent_subject: true,
            is_vocative_echo: false,
        },
    ];
    let ic = vec![Q16_ONE, Q16_ONE];
    let vals = compute_owen_values_q16(&players, &ic);
    assert!(
        vals[1] > vals[0],
        "queried agent-subject must strictly outrank vocative echo: {:?}",
        vals
    );
}

#[test]
fn vocative_detector_matches_greeting_and_direct_address() {
    let mut qsp = BTreeSet::new();
    qsp.insert("melanie".to_string());
    assert!(is_vocative_address_to(
        "Hey Melanie, how was your trip?",
        &qsp
    ));
    assert!(is_vocative_address_to("Melanie, did you paint that?", &qsp));
    assert!(!is_vocative_address_to(
        "I went hiking with Melanie yesterday.",
        &qsp
    ));
}

#[test]
fn ruzzo_tompa_isolates_buried_evidence_island() {
    // Long irrelevant prefix/suffix (-16384), buried 2-token high-IC island (+131072, +131072).
    let w = [
        -16_384, -16_384, -16_384, 131_072, -16_384, 131_072, -16_384, -16_384,
    ];
    let (best, s, e) = ruzzo_tompa_mss_q16(&w);
    assert_eq!(s, 3);
    assert_eq!(e, 6);
    assert_eq!(best, 131_072 * 2 - 16_384);
}

#[test]
fn theil_concentration_separates_spike_from_uniform() {
    let uniform = [1000u64; 8];
    let spike = [10000u64, 0, 0, 0, 0, 0, 0, 0];
    let k_uni = theil_concentration_q16(&uniform);
    let k_spk = theil_concentration_q16(&spike);
    assert_eq!(k_uni, 0);
    assert!(k_spk >= (Q16_ONE_I64 * 90) / 100);
}

#[test]
fn page_cusum_pinpoints_exact_onset_after_background() {
    // Background negative LLR at 0, 1; onset eruption at index 2; continuation at 3.
    let llr = vec![
        -(Q16_ONE as i64),
        -(Q16_ONE as i64),
        Q16_ONE as i64,
        Q16_ONE as i64 / 2,
    ];
    assert_eq!(page_cusum_onset_mle_q16(&llr), Some(2));
}

#[test]
fn retro_frame_detector_matches_closed_class_recaps() {
    assert!(has_retrospective_recap_frame(
        "Ever since I started painting last year, I love it."
    ));
    assert!(has_retrospective_recap_frame(
        "Remember when we went hiking at the lake?"
    ));
    assert!(!has_retrospective_recap_frame(
        "I went hiking at the lake on June 4."
    ));
}
