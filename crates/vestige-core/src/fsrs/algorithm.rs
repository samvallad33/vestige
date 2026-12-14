//! Pure deterministic FSRS-6 core formulas and epigenetic stability dynamics.

use super::scheduler::Rating;

/// FSRS-6 default weights (`w0` to `w20`).
pub const FSRS6_WEIGHTS: [f64; 21] = [
    0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796, 1.4835,
    0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542,
];

/// Maximum difficulty value.
pub const MAX_DIFFICULTY: f64 = 10.0;
/// Minimum difficulty value.
pub const MIN_DIFFICULTY: f64 = 1.0;
/// Minimum stability value (days).
pub const MIN_STABILITY: f64 = 0.1;
/// Maximum stability value (days) — 100 years.
pub const MAX_STABILITY: f64 = 36500.0;
/// Default desired retention rate (90%).
pub const DEFAULT_RETENTION: f64 = 0.9;
/// Default forgetting curve decay (`w20`).
pub const DEFAULT_DECAY: f64 = 0.1542;

pub(crate) const MAX_STABILITY_DAYS: i32 = 36_500;

#[inline]
fn forgetting_factor(w20: f64) -> f64 {
    if w20.to_bits() == DEFAULT_DECAY.to_bits() {
        static DEFAULT_FACTOR: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        return *DEFAULT_FACTOR.get_or_init(|| 0.9_f64.powf(-1.0 / DEFAULT_DECAY) - 1.0);
    }
    0.9_f64.powf(-1.0 / w20) - 1.0
}

/// Calculate FSRS-6 retrievability `R = (1 + factor * t / S)^(-w20)` with default decay.
pub fn retrievability(stability: f64, elapsed_days: f64) -> f64 {
    retrievability_with_decay(stability, elapsed_days, DEFAULT_DECAY)
}

/// Calculate FSRS-6 retrievability with custom decay parameter `w20`.
pub fn retrievability_with_decay(stability: f64, elapsed_days: f64, w20: f64) -> f64 {
    if stability <= 0.0 {
        return 0.0;
    }
    if elapsed_days <= 0.0 {
        return 1.0;
    }
    (1.0 + forgetting_factor(w20) * elapsed_days / stability)
        .powf(-w20)
        .clamp(0.0, 1.0)
}

/// Initial difficulty `D0(G) = w4 - e^(w5*(G-1)) + 1`.
pub fn initial_difficulty(grade: Rating) -> f64 {
    initial_difficulty_with_weights(grade, &FSRS6_WEIGHTS)
}

/// Initial difficulty with custom weights.
pub fn initial_difficulty_with_weights(grade: Rating, weights: &[f64; 21]) -> f64 {
    let [_, _, _, _, w4, w5, ..] = *weights;
    let g = f64::from(grade.as_i32());
    (w4 - (w5 * (g - 1.0)).exp() + 1.0).clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
}

/// Initial stability `S0(G)` with default weights.
pub fn initial_stability(grade: Rating) -> f64 {
    initial_stability_with_weights(grade, &FSRS6_WEIGHTS)
}

/// Initial stability `S0(G)` with custom weights.
pub fn initial_stability_with_weights(grade: Rating, weights: &[f64; 21]) -> f64 {
    weights
        .get(grade.as_index())
        .copied()
        .unwrap_or(MIN_STABILITY)
        .max(MIN_STABILITY)
}

/// Next difficulty after review with mean reversion.
pub fn next_difficulty(current_d: f64, grade: Rating) -> f64 {
    next_difficulty_with_weights(current_d, grade, &FSRS6_WEIGHTS)
}

/// Next difficulty after review with custom weights.
pub fn next_difficulty_with_weights(current_d: f64, grade: Rating, weights: &[f64; 21]) -> f64 {
    let [_, _, _, _, _, _, w6, w7, ..] = *weights;
    let g = f64::from(grade.as_i32());
    let d0 = initial_difficulty_with_weights(Rating::Easy, weights);
    let delta = -w6 * (g - 3.0);
    let new_d = current_d + delta * ((10.0 - current_d) / 9.0);
    (w7 * d0 + (1.0 - w7) * new_d).clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
}

/// Stability after successful recall with default weights.
pub fn next_recall_stability(current_s: f64, difficulty: f64, r: f64, grade: Rating) -> f64 {
    next_recall_stability_with_weights(current_s, difficulty, r, grade, &FSRS6_WEIGHTS)
}

/// Stability after successful recall with custom weights.
pub fn next_recall_stability_with_weights(
    current_s: f64,
    difficulty: f64,
    r: f64,
    grade: Rating,
    weights: &[f64; 21],
) -> f64 {
    if grade == Rating::Again {
        return next_forget_stability_with_weights(difficulty, current_s, r, weights);
    }
    let [.., w8, w9, w10, _, _, _, _, w15, w16, _, _, _, _] = *weights;
    let hard_penalty = if grade == Rating::Hard { w15 } else { 1.0 };
    let easy_bonus = if grade == Rating::Easy { w16 } else { 1.0 };
    let factor = w8.exp()
        * (11.0 - difficulty)
        * current_s.powf(-w9)
        * ((w10 * (1.0 - r)).exp() - 1.0)
        * hard_penalty
        * easy_bonus
        + 1.0;
    (current_s * factor).clamp(MIN_STABILITY, MAX_STABILITY)
}

/// Stability after lapse with default weights.
pub fn next_forget_stability(difficulty: f64, current_s: f64, r: f64) -> f64 {
    next_forget_stability_with_weights(difficulty, current_s, r, &FSRS6_WEIGHTS)
}

/// Stability after lapse with custom weights.
pub fn next_forget_stability_with_weights(
    difficulty: f64,
    current_s: f64,
    r: f64,
    weights: &[f64; 21],
) -> f64 {
    let [.., w11, w12, w13, w14, _, _, _, _, _, _] = *weights;
    let new_s =
        w11 * difficulty.powf(-w12) * ((current_s + 1.0).powf(w13) - 1.0) * (w14 * (1.0 - r)).exp();
    new_s.min(current_s).clamp(MIN_STABILITY, MAX_STABILITY)
}

/// Stability for same-day reviews with default weights.
pub fn same_day_stability(current_s: f64, grade: Rating) -> f64 {
    same_day_stability_with_weights(current_s, grade, &FSRS6_WEIGHTS)
}

/// Stability for same-day reviews with custom weights.
pub fn same_day_stability_with_weights(current_s: f64, grade: Rating, weights: &[f64; 21]) -> f64 {
    let [.., w17, w18, w19, _] = *weights;
    let g = f64::from(grade.as_i32());
    (current_s * (w17 * (g - 3.0 + w18)).exp() * current_s.powf(-w19))
        .clamp(MIN_STABILITY, MAX_STABILITY)
}

/// Next interval in days with default decay.
pub fn next_interval(stability: f64, desired_retention: f64) -> i32 {
    next_interval_with_decay(stability, desired_retention, DEFAULT_DECAY)
}

/// Next interval in days with custom decay `w20`.
pub fn next_interval_with_decay(stability: f64, desired_retention: f64, w20: f64) -> i32 {
    if stability <= 0.0 || desired_retention >= 1.0 {
        return 0;
    }
    if desired_retention <= 0.0 {
        return MAX_STABILITY_DAYS;
    }
    let interval = stability / forgetting_factor(w20) * (desired_retention.powf(-1.0 / w20) - 1.0);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "clamped interval (0..=i32::MAX) fits safely in i32"
    )]
    {
        interval.clamp(0.0, f64::from(i32::MAX)).round() as i32
    }
}

/// Deterministic LCG interval fuzzing to prevent review clustering.
pub fn fuzz_interval(interval: i32, seed: u64) -> i32 {
    if interval <= 2 {
        return interval;
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "fuzz_range <= 0.05 * i32::MAX fits cleanly in i32"
    )]
    let fuzz_range = (f64::from(interval) * 0.05).clamp(1.0, f64::from(i32::MAX)) as i32;
    let random = i32::try_from((seed.wrapping_mul(1_103_515_245).wrapping_add(12_345)) % 32_768)
        .unwrap_or(0);
    (interval + (random % (2 * fuzz_range + 1)) - fuzz_range).max(1)
}

/// Apply sentiment boost to stability.
pub fn apply_sentiment_boost(stability: f64, sentiment_intensity: f64, max_boost: f64) -> f64 {
    let boost = 1.0 + (max_boost.clamp(1.0, 3.0) - 1.0) * sentiment_intensity.clamp(0.0, 1.0);
    stability * boost
}

/// Supersession-weighted retrievability decay floor.
pub fn apply_supersession_decay_floor(retrievability: f64, superseding_edges: u32) -> f64 {
    let r = retrievability.clamp(0.0, 1.0);
    if superseding_edges == 0 {
        return r;
    }
    (r / (1.0 + 0.35 * f64::from(superseding_edges))).max(0.05_f64.min(r))
}

/// Lock ingest-time arousal axis deterministically from explicit severity (`0..=3`).
pub fn lock_arousal_from_severity(explicit_severity: u8) -> f64 {
    match explicit_severity {
        0 => 0.0,
        1 => 0.35,
        2 => 0.70,
        _ => 1.0,
    }
}

/// Modulate FSRS stability gain by retrieval effort (rank + graph hops).
pub fn modulate_stability_by_effort(base_stability: f64, rank_position: usize, hops: u8) -> f64 {
    let s = base_stability.clamp(MIN_STABILITY, MAX_STABILITY);
    let rank_term = 0.08 * f64::from(u8::try_from(rank_position.min(10)).unwrap_or(10));
    let hop_term = 0.12 * f64::from(hops.min(3));
    (s * (1.0 + rank_term + hop_term)).clamp(MIN_STABILITY, MAX_STABILITY)
}

/// Apply exposure-ledger retrieval dividend or ignored-exposure decay.
pub fn apply_exposure_dividend(
    stability: f64,
    cited_after_exposure: bool,
    ignored_streak: u32,
) -> f64 {
    let s = stability.clamp(MIN_STABILITY, MAX_STABILITY);
    if cited_after_exposure {
        (s * 1.15).clamp(MIN_STABILITY, MAX_STABILITY)
    } else if ignored_streak > 0 {
        let exp = i32::try_from(ignored_streak.min(10)).unwrap_or(10);
        (s * 0.90_f64.powi(exp)).clamp(MIN_STABILITY, MAX_STABILITY)
    } else {
        s
    }
}
