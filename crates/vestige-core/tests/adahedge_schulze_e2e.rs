//! End-to-end tests for zero-hyperparameter AdaHedge + clone-proof Schulze Beatpath ranking.

use std::time::Instant;
use vestige_core::retrieval::{
    AdaHedgeState, SlateCandidate, rank_slate_adahedge_schulze_q16, schulze_beatpath_rank_q16,
};

#[test]
fn adahedge_adapts_weights_from_mixability_gap_without_priors() {
    let mut state = AdaHedgeState::new();
    let initial_sum: u64 = state.weights_q16.iter().sum();
    assert_eq!(initial_sum, 65_536);

    // Expert 2 incurs consistently low loss (0.05); others incur higher losses (0.80).
    let losses = [52_428, 52_428, 3_276, 52_428, 52_428, 52_428];
    for _ in 0..8 {
        let w = state.observe_losses(&losses);
        let sum: u64 = w.iter().sum();
        assert_eq!(sum, 65_536);
    }

    assert!(state.mixability_gap_q16 > 0);
    assert!(
        state.weights_q16[2] > state.weights_q16[0] * 3,
        "AdaHedge must concentrate mass onto low-loss signal: {:?}",
        state.weights_q16
    );
}

#[test]
fn adversarial_clone_injection_preserves_condorcet_winner_under_1ms() {
    let mut state = AdaHedgeState::new();
    // Give realistic varied losses so all 6 signals remain meaningfully weighted, with causal & ic strongest.
    state.observe_losses(&[20_000, 30_000, 2_000, 4_000, 25_000, 28_000]);
    state.observe_losses(&[22_000, 29_000, 1_500, 3_500, 24_000, 27_000]);

    // True Condorcet winner beats every clone across the dominant experts while having lower total votes if cloned.
    let winner = SlateCandidate {
        id: 1,
        signals_q16: [50_000, 48_000, 62_000, 60_000, 45_000, 46_000],
    };

    let mut candidates = Vec::new();
    // Inject 6 near-duplicate episodic clones before the winner in input order.
    for clone_idx in 0..6_u64 {
        candidates.push(SlateCandidate {
            id: 100 + clone_idx,
            signals_q16: [
                49_000 + (clone_idx.cast_signed() * 10),
                47_000 + (clone_idx.cast_signed() * 10),
                20_000 + (clone_idx.cast_signed() * 10),
                21_000 + (clone_idx.cast_signed() * 10),
                40_000,
                40_000,
            ],
        });
    }
    candidates.push(winner);
    let winner_pos = candidates.len() - 1;

    let started = Instant::now();
    let ranked = rank_slate_adahedge_schulze_q16(&candidates, &state);
    let elapsed = started.elapsed();

    assert_eq!(
        ranked.first().copied(),
        Some(winner_pos),
        "Condorcet winner must survive 6-clone flooding at rank 0"
    );
    assert!(
        elapsed.as_micros() < 1_000,
        "Schulze Beatpath ranking exceeded 1ms budget: {elapsed:?}"
    );

    let ranked_repeat = schulze_beatpath_rank_q16(&candidates, &state.weights_q16);
    assert_eq!(ranked, ranked_repeat);
}

#[test]
fn schulze_beatpath_handles_empty_and_singleton_slates() {
    let state = AdaHedgeState::new();
    assert_eq!(rank_slate_adahedge_schulze_q16(&[], &state).len(), 0);
    let single = [SlateCandidate {
        id: 99,
        signals_q16: [10_000; 6],
    }];
    assert_eq!(rank_slate_adahedge_schulze_q16(&single, &state), vec![0]);
}
