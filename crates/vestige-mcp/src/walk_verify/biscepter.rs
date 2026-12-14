//! Strata-Weighted `BISCEPTER` Probability-Mass Bisection (`Q16.16`).

use vestige_core::composition::{CONDUCTANCE_Q16_ONE, outcome_conductance_multiplier_q16};

/// `1.0` in `Q16.16` fixed-point.
pub const Q16_ONE: u64 = CONDUCTANCE_Q16_ONE;

/// Deterministic Strata risk signals for a single commit in `good..bad`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommitRiskSignals {
    pub age_from_bad: usize,
    pub touches_failing_anchor: bool,
    pub unwitnessed: bool,
    pub oscillation_neighbor: bool,
    pub bad_outcomes: u32,
    pub good_outcomes: u32,
}

/// Deterministic `Q16.16` probability-mass weight for one commit (strictly positive).
pub fn score_commit_prior_q16(signals: &CommitRiskSignals) -> u64 {
    let denom = u64::try_from(signals.age_from_bad)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut weight = (Q16_ONE / denom).max(Q16_ONE >> 4);
    if signals.touches_failing_anchor {
        weight = weight.saturating_mul(4);
    }
    if signals.unwitnessed {
        weight = weight.saturating_mul(2);
    }
    if signals.oscillation_neighbor {
        weight = weight.saturating_mul(2);
    }
    let bad_n = usize::try_from(signals.bad_outcomes.min(16)).unwrap_or(0);
    let good_n = usize::try_from(signals.good_outcomes.min(16)).unwrap_or(0);
    let mut prior_outcomes = Vec::with_capacity(bad_n + good_n);
    prior_outcomes.extend(std::iter::repeat_n("causal_walk_proved", bad_n));
    prior_outcomes.extend(std::iter::repeat_n("dead_end", good_n));
    let mult_q16 = outcome_conductance_multiplier_q16(&prior_outcomes);
    u64::try_from((u128::from(weight) * u128::from(mult_q16)) >> 16)
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Choose the weighted-median pivot index over a slice of non-zero `Q16.16` weights.
pub fn weighted_median_pivot(weights: &[u64]) -> Option<usize> {
    match weights.len() {
        0 => return None,
        1 => return Some(0),
        _ => {}
    }
    let half = weights.iter().map(|&w| u128::from(w.max(1))).sum::<u128>() / 2;
    let (mut prefix, mut best_idx, mut best_gap) = (0u128, 0usize, u128::MAX);
    for (idx, &w) in weights.iter().enumerate() {
        prefix += u128::from(w.max(1));
        let gap = prefix.abs_diff(half);
        if gap <= best_gap {
            best_gap = gap;
            best_idx = idx;
        }
    }
    Some(best_idx)
}

fn simulate_probes_with(
    n: usize,
    first_bad_idx: usize,
    mut pick_mid: impl FnMut(usize, usize) -> Option<usize>,
) -> usize {
    if n <= 1 || first_bad_idx >= n {
        return 0;
    }
    let (mut lo, mut hi, mut probes) = (0usize, n - 1, 0usize);
    while lo < hi {
        let Some(mid) = pick_mid(lo, hi) else {
            break;
        };
        probes += 1;
        if mid >= first_bad_idx {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    probes
}

/// Simulate deterministic BISCEPTER weighted bisection over an oldest-to-newest commit slice.
pub fn simulate_weighted_probes(weights: &[u64], first_bad_idx: usize) -> usize {
    simulate_probes_with(weights.len(), first_bad_idx, |lo, hi| {
        let slice = weights.get(lo..=hi)?;
        let rel = weighted_median_pivot(slice)
            .unwrap_or(slice.len() / 2)
            .min(slice.len().saturating_sub(2));
        Some(lo + rel)
    })
}

/// Standard uniform 50/50 midpoint probe count for the same `[0..n)` range.
pub fn simulate_uniform_probes(n: usize, first_bad_idx: usize) -> usize {
    simulate_probes_with(n, first_bad_idx, |lo, hi| Some(lo + (hi - lo) / 2))
}
