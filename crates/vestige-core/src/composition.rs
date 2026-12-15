//! Backend-neutral GhostLink composition arithmetic and Q16.16 conductance multipliers.

/// Canonical composition outcome identifiers.
// hardcode-scan: protocol
pub const OUTCOME_TYPES: &[&str] = &[
    "helpful",
    "dead_end",
    "submitted",
    "accepted",
    "rejected",
    "duplicate_risk",
    "needs_poc",
    "bad_severity",
    "user_promoted",
    "user_demoted",
    "closed_by_scope",
    "closed_by_duplicate",
    "closed_by_false_assumption",
    "closed_by_user",
    "expired_lane",
];

/// Outcome identifiers that close an investigative lane.
// hardcode-scan: protocol
pub const CLOSED_OUTCOMES: &[&str] = &[
    "dead_end",
    "rejected",
    "bad_severity",
    "user_demoted",
    "closed_by_scope",
    "closed_by_false_assumption",
    "closed_by_user",
    "expired_lane",
];

/// Fixed-point unit `1.0` in `Q16.16`.
pub const CONDUCTANCE_Q16_ONE: u64 = 65_536;
/// Lower clamp (`0.20 * Q16`) for outcome conductance multipliers.
pub const OUTCOME_MULTIPLIER_MIN_Q16: u64 = 13_107;
/// Upper clamp (`2.00 * Q16`) for outcome conductance multipliers.
pub const OUTCOME_MULTIPLIER_MAX_Q16: u64 = 131_072;

/// Pure-integer `Q16.16` conductance delta for one recorded outcome identifier.
pub fn outcome_conductance_delta_q16(outcome: &str) -> i64 {
    match outcome {
        "causal_walk_proved" | "proved" | "bisect_proved" => 26_214,
        "accepted" => 22_938,
        "helpful" => 16_384,
        "user_promoted" => 13_107,
        "submitted" => 9_830,
        "needs_poc" => -3_277,
        "user_demoted" => -13_107,
        "duplicate_risk" => -22_938,
        "closed_by_duplicate" => -26_214,
        "dead_end"
        | "rejected"
        | "bad_severity"
        | "closed_by_scope"
        | "closed_by_false_assumption"
        | "closed_by_user"
        | "expired_lane" => -29_491,
        _ => 0,
    }
}

/// Deterministic `Q16.16` Hebbian conductance multiplier clamped to `[0.20, 2.00]`.
pub fn outcome_conductance_multiplier_q16<S: AsRef<str>>(prior_outcomes: &[S]) -> u64 {
    prior_outcomes
        .iter()
        .fold(CONDUCTANCE_Q16_ONE.cast_signed(), |acc, outcome| {
            acc.saturating_add(outcome_conductance_delta_q16(outcome.as_ref()))
        })
        .clamp(
            OUTCOME_MULTIPLIER_MIN_Q16.cast_signed(),
            OUTCOME_MULTIPLIER_MAX_Q16.cast_signed(),
        )
        .cast_unsigned()
}

/// Apply `M_outcome` in `Q16.16` to base conductance (`(base * mult) >> 16`, floored at 1 if nonzero).
pub fn apply_outcome_conductance_q16(base_conductance_q16: u64, multiplier_q16: u64) -> u64 {
    if base_conductance_q16 == 0 {
        return 0;
    }
    u64::try_from(
        (u128::from(base_conductance_q16).saturating_mul(u128::from(multiplier_q16))) >> 16,
    )
    .unwrap_or(u64::MAX)
    .max(1)
}

/// Exact integer series resistance `r(u, v) = Q16^2 / kappa_eff` in `Q16.16`.
pub fn series_resistance_from_conductance_q16(effective_conductance_q16: u64) -> u64 {
    u64::try_from((1u128 << 32) / u128::from(effective_conductance_q16.max(1))).unwrap_or(u64::MAX)
}

/// Score adjustment from prior composition outcomes, clamped to `[-0.8, 0.5]`.
pub fn outcome_score_adjustment(prior_outcomes: &[String]) -> f64 {
    prior_outcomes
        .iter()
        .map(|o| match o.as_str() {
            "accepted" => 0.35,
            "helpful" => 0.25,
            "submitted" => 0.15,
            "user_promoted" => 0.20,
            "needs_poc" => -0.05,
            "duplicate_risk" => -0.35,
            "closed_by_duplicate" => -0.40,
            "dead_end"
            | "rejected"
            | "bad_severity"
            | "closed_by_scope"
            | "closed_by_false_assumption"
            | "closed_by_user"
            | "expired_lane" => -0.45,
            "user_demoted" => -0.20,
            _ => 0.0,
        })
        .sum::<f64>()
        .clamp(-0.8, 0.5)
}

/// Aggregate label summarizing prior composition outcomes.
pub fn outcome_signal(prior_outcomes: &[String]) -> String {
    if prior_outcomes.is_empty() {
        return "clean".to_string();
    }
    let has_closed = prior_outcomes
        .iter()
        .any(|o| CLOSED_OUTCOMES.contains(&o.as_str()));
    let has_duplicate = prior_outcomes
        .iter()
        .any(|o| matches!(o.as_str(), "duplicate_risk" | "closed_by_duplicate"));
    let has_success = prior_outcomes.iter().any(|o| {
        matches!(
            o.as_str(),
            "accepted" | "helpful" | "submitted" | "user_promoted"
        )
    });
    let has_needs_poc = prior_outcomes.iter().any(|o| o == "needs_poc");

    let label = if (has_closed || has_duplicate) && has_success {
        "mixed_prior_outcomes"
    } else if has_closed {
        "prior_closed_door"
    } else if has_duplicate {
        "prior_duplicate_risk"
    } else if has_success {
        "prior_success"
    } else if has_needs_poc {
        "prior_needs_poc"
    } else {
        "prior_outcome"
    };
    label.to_string()
}

/// Novelty from composition degrees: `mean(1 / (1 + degree))`.
pub fn composition_novelty(first_degree: usize, second_degree: usize) -> f64 {
    let d1 = f64::from(u32::try_from(first_degree).unwrap_or(u32::MAX));
    let d2 = f64::from(u32::try_from(second_degree).unwrap_or(u32::MAX));
    f64::midpoint(1.0 / (1.0 + d1), 1.0 / (1.0 + d2))
}

/// Mean retention trust clamped to `0.0..=1.0`.
pub fn composition_trust(first_retention: f64, second_retention: f64) -> f64 {
    f64::midpoint(first_retention, second_retention).clamp(0.0, 1.0)
}

/// Decomposition of a bridge candidate score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BridgeScore {
    pub bridge: f64,
    pub anchor: f64,
    pub score: f64,
}

/// Compute bridge-lens score from hop distance, novelty, trust, and outcome adjustment.
pub fn bridge_score(hops: u32, novelty: f64, trust: f64, outcome_adjustment: f64) -> BridgeScore {
    let bridge = 1.0 / f64::from(hops.max(1));
    let anchor = 1.5 + bridge;
    BridgeScore {
        bridge,
        anchor,
        score: anchor + (bridge * 2.0) + (novelty * 1.5) + trust + outcome_adjustment,
    }
}
