use vestige_core::hypervector_tropical::{
    CtwSurpriseScorer, Hypervector10k, SequiturGrammar, TropicalQ16, karp_max_cycle_mean_q16,
    tropical_min_plus_closure_q16,
};

#[test]
fn hypervector_10k_binds_unbinds_permutes_and_bundles_deterministically() {
    let role_actor = Hypervector10k::from_seed(b"role", b"actor");
    let role_action = Hypervector10k::from_seed(b"role", b"action");
    let role_target = Hypervector10k::from_seed(b"role", b"target");

    let alice = Hypervector10k::from_seed(b"val", b"agent_alice");
    let write_op = Hypervector10k::from_seed(b"val", b"write_file");
    let target_file = Hypervector10k::from_seed(b"val", b"crates/strata/src/log.rs");
    let distractor = Hypervector10k::from_seed(b"val", b"README.md");

    // Non-commutative permutation binding preserves order sensitivity.
    let seq_ab = role_actor.permute(1).bind(&role_action);
    let seq_ba = role_action.permute(1).bind(&role_actor);
    assert_ne!(seq_ab, seq_ba);

    // Superposition bundle of role-filler bindings recovers exact filler under unbind.
    let r1 = role_actor.bind(&alice);
    let r2 = role_action.bind(&write_op);
    let r3 = role_target.bind(&target_file);
    let frame = Hypervector10k::bundle(&[&r1, &r2, &r3], 42);

    let probed = frame.bind(&role_target);
    let sim_match = probed.similarity_q16(&target_file);
    let sim_distractor = probed.similarity_q16(&distractor);
    assert!(
        sim_match > 20_000,
        "expected high similarity, got {sim_match}"
    );
    assert!(
        sim_distractor.abs() < 6_000,
        "unexpected distractor match: {sim_distractor}"
    );
}

#[test]
fn sequitur_compresses_repetitive_traces_and_ctw_flags_obfuscated_entropy() {
    let pattern = [10_u32, 20, 30, 40];
    let mut trace = Vec::new();
    for _ in 0..8 {
        trace.extend_from_slice(&pattern);
    }
    let grammar = SequiturGrammar::induce(&trace);
    assert_ne!(grammar.rules.len(), 0);
    assert!(grammar.root.len() < trace.len());
    assert_eq!(grammar.expand(), trace);

    let scorer = CtwSurpriseScorer::new(3);
    let repetitive = b"cargo test cargo test cargo test cargo test cargo test cargo test";
    let obfuscated: Vec<u8> = (0_u16..96)
        .map(|i| {
            let dig = blake3::hash(&i.to_le_bytes());
            dig.as_bytes().first().copied().unwrap_or(0)
        })
        .collect();
    let base_bpb = scorer.bits_per_byte_q16(repetitive);
    let delta_k = scorer.delta_k_q16(base_bpb, &obfuscated);
    assert!(
        delta_k > 100_000,
        "expected large entropy surge, got {delta_k}"
    );
}

#[test]
fn tropical_q16_kleene_closure_and_karp_cycle_mean_solve_deterministically() {
    let inf = TropicalQ16::INF;
    let adj = vec![
        vec![TropicalQ16::ZERO, TropicalQ16(65_536), inf],
        vec![inf, TropicalQ16::ZERO, TropicalQ16(131_072)],
        vec![inf, inf, TropicalQ16::ZERO],
    ];
    let closure = tropical_min_plus_closure_q16(3, &adj);
    assert_eq!(closure[0][2], TropicalQ16(196_608));
    assert_eq!(closure[2][0], TropicalQ16::INF);

    let dag_weights = vec![
        vec![None, Some(65_536), None],
        vec![None, None, Some(65_536)],
        vec![None, None, None],
    ];
    assert_eq!(karp_max_cycle_mean_q16(3, &dag_weights), None);

    let cycle_weights = vec![vec![None, Some(65_536)], vec![Some(65_536), None]];
    assert_eq!(karp_max_cycle_mean_q16(2, &cycle_weights), Some(65_536));

    // Audit regression: negative non-integer cycle mean floors (-1 instead of truncating toward 0).
    let neg_cycle = vec![vec![None, Some(-1)], vec![Some(0), None]];
    assert_eq!(karp_max_cycle_mean_q16(2, &neg_cycle), Some(-1));

    // Audit regression: Sequitur handles terminals >= 0x8000_0000 cleanly without rule collision.
    let high_trace = vec![0x8000_0000_u32, 0x8000_0001, 0x8000_0000, 0x8000_0001];
    let high_gram = SequiturGrammar::induce(&high_trace);
    assert_eq!(high_gram.expand(), high_trace);

    // Audit regression: finite TropicalQ16 saturation never aliases INF.
    let almost_inf = TropicalQ16(i32::MAX - 10).tropical_mul(TropicalQ16(50));
    assert_ne!(almost_inf, TropicalQ16::INF);
}
