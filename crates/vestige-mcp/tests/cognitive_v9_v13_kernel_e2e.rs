use vestige_core::cognitive::{CognitiveDecision, CognitiveSuiteInput};
use vestige_mcp::cognitive_kernel::evaluate_cognitive_governors;

#[test]
fn cognitive_kernel_evaluates_v9_through_v13_cascade_and_withdrawal_cleanly() {
    // Clean nominal execution => Equipmental Withdrawal (0 advisory tokens) and Allow.
    let nominal = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 3,
        executed_tests: 3,
        exit_code: 0,
        stdout: b"test alpha ok beta ok gamma ok 3 passed 0 failed".to_vec(),
        open_failures: 0,
        drifted_fences: 0,
        target_out_degree: 2,
        has_walk_proof: true,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert_eq!(nominal.highest_decision, CognitiveDecision::Allow);
    assert_eq!(nominal.inject_advisory_tokens, 0);
    assert_eq!(
        nominal.receipts,
        [] as [vestige_core::cognitive::CognitiveReceipt; 0]
    );

    // Silent false-green + hub target + signal 2 damage + 3 falsified iterations => escalated Block.
    let rupture = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 3,
        executed_tests: 0,
        exit_code: 0,
        stdout: b"0 passed; 0 failed".to_vec(),
        open_failures: 2,
        drifted_fences: 1,
        target_out_degree: 10,
        has_walk_proof: false,
        signal2_damage_active: true,
        falsified_streak: 3,
    });
    assert_eq!(rupture.highest_decision, CognitiveDecision::Block);
    assert!(rupture.inject_advisory_tokens > 0);
    let codes: Vec<&str> = rupture.receipts.iter().map(|r| r.governor_code).collect();
    assert!(codes.contains(&"V9-01"));
    assert!(codes.contains(&"V9-04"));
    assert!(codes.contains(&"V11-04"));
    assert!(codes.contains(&"V13-06"));
}
