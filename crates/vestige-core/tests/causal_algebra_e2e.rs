//! End-to-end tests for Provenance m-Semirings and Chockler-Halpern Q16.16 max-flow blame.

use vestige_core::causal_algebra::{
    ProvenancePoly, Q16_ONE, build_algebraic_blame_report,
    compute_chockler_halpern_responsibility_q16, why_no_minimal_missing,
};

#[test]
fn chockler_halpern_exact_q16_scores_for_1_2_3_way_causes() {
    // 1-way sole counterfactual cause: floor(65_536 / 1) = 65_536.
    let single = ProvenancePoly::atom(10);
    assert_eq!(
        compute_chockler_halpern_responsibility_q16(&single, &[10]),
        vec![(10, Q16_ONE)]
    );

    // 2-way overdetermined cause: floor(65_536 / 2) = 32_768.
    let two_way = ProvenancePoly::atom(1).add(&ProvenancePoly::atom(2));
    assert_eq!(
        compute_chockler_halpern_responsibility_q16(&two_way, &[1, 2]),
        vec![(1, 32_768), (2, 32_768)]
    );

    // 3-way overdetermined cause: floor(65_536 / 3) = 21_845.
    let three_way = two_way.add(&ProvenancePoly::atom(3));
    assert_eq!(
        compute_chockler_halpern_responsibility_q16(&three_way, &[1, 2, 3]),
        vec![(1, 21_845), (2, 21_845), (3, 21_845)]
    );
}

#[test]
fn semiring_monus_and_counterfactual_deletion_preserve_exact_witnesses() {
    // Path 1 needs (100 * 101), Path 2 needs (102), non-causal bystander is 999.
    let p1 = ProvenancePoly::atom(100).mul(&ProvenancePoly::atom(101));
    let p2 = ProvenancePoly::atom(102);
    let combined = p1.add(&p2);

    assert!(combined.eval_without(&[]));
    assert!(combined.eval_without(&[100]));
    assert!(!combined.eval_without(&[100, 102]));

    // Tombstone retracting 102 cancels only p2 via m-semiring monus.
    let after_monus = combined.monus(&ProvenancePoly::atom(102));
    assert_eq!(after_monus.minimal_witness_sets(), vec![vec![100, 101]]);

    let scores = compute_chockler_halpern_responsibility_q16(&combined, &[100, 102, 999]);
    assert_eq!(scores, vec![(100, 32_768), (102, 32_768), (999, 0)]);
}

#[test]
fn why_no_identifies_smallest_missing_prerequisite_set() {
    let required = vec![vec![1, 2, 3, 4], vec![5, 6]];
    let present = vec![1, 5];
    assert_eq!(why_no_minimal_missing(&required, &present), vec![6]);

    let report = build_algebraic_blame_report(
        77,
        &ProvenancePoly::atom(1).add(&ProvenancePoly::atom(5)),
        &[1, 5],
        &required,
        &present,
    );
    assert_eq!(report.why_no_missing, vec![6]);
    assert_eq!(report.responsibility_q16, vec![(1, 32_768), (5, 32_768)]);
    assert_eq!(report.minimal_contingency_size, vec![(1, 1), (5, 1)]);
}
