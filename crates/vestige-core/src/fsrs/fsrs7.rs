//! FSRS-7 dual-stability `(S_long, S_short, D)` 34-parameter algorithm.

use super::algorithm::{MAX_DIFFICULTY, MAX_STABILITY, MIN_DIFFICULTY, MIN_STABILITY};
use super::scheduler::Rating;

/// Official FSRS-7 34-parameter default weights (`w[0..34]`).
pub const FSRS7_WEIGHTS: [f64; 34] = [
    0.1104, 2.2395, 3.9221, 11.7841, 6.1686, 0.6457, 3.6807, 1.9795, 0.0, 1.3826, 0.7024, 0.5999,
    0.8146, 0.6398, 1.0, 1.3207, 0.6707, 3.8668, 0.4416, 0.0934, 1.8631, 0.6162, 1.0869, 0.1567,
    0.0801, 0.2421, 0.9464, 0.1433, 0.7145, 0.0, 0.5667, 0.3734, 0.5333, 0.3048,
];

/// Dual-stability FSRS-7 memory state `(S_long, S_short, D)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fsrs7State {
    pub s_long: f64,
    pub s_short: f64,
    pub difficulty: f64,
}

/// FSRS-7 initial difficulty `D0(G) = clamp(w4 - exp(w5*(G-1)) + 1, 1, 10)`.
pub fn initial_difficulty_fsrs7(grade: Rating, w: &[f64; 34]) -> f64 {
    let [_, _, _, _, w4, w5, ..] = *w;
    (w4 - (w5 * (f64::from(grade.as_i32()) - 1.0)).exp() + 1.0)
        .clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
}

/// Compute initial FSRS-7 state `(S_long, S_short, D)` after the first rating.
pub fn initial_state_fsrs7(grade: Rating) -> Fsrs7State {
    initial_state_fsrs7_with_weights(grade, &FSRS7_WEIGHTS)
}

/// Compute initial FSRS-7 state with custom 34-parameter weights.
pub fn initial_state_fsrs7_with_weights(grade: Rating, w: &[f64; 34]) -> Fsrs7State {
    let s_long = w
        .get(grade.as_index())
        .copied()
        .unwrap_or(MIN_STABILITY)
        .clamp(MIN_STABILITY, MAX_STABILITY);
    Fsrs7State {
        s_long,
        s_short: (0.8 * s_long).clamp(MIN_STABILITY, MAX_STABILITY),
        difficulty: initial_difficulty_fsrs7(grade, w),
    }
}

/// Two-component mixture forgetting curve returning `(R_mix, R_short, R_long)`.
pub fn retrievability_fsrs7_components(
    state: Fsrs7State,
    elapsed_days: f64,
    w: &[f64; 34],
) -> (f64, f64, f64) {
    if elapsed_days <= 0.0 {
        return (1.0, 1.0, 1.0);
    }
    let [.., w23, w24, w25, w26, w27, w28, w29, w30, w31, w32, w33] = *w;
    let sl = state.s_long.max(MIN_STABILITY);
    let ss = state.s_short.max(MIN_STABILITY);
    let d = state.difficulty.clamp(MIN_DIFFICULTY, MAX_DIFFICULTY);

    let d_short = (w23 * ss.powf(w33 - 0.3)).clamp(0.01, 0.95);
    let r_short = (1.0 + (w25.powf(-1.0 / d_short) - 1.0) * elapsed_days / ss)
        .powf(-d_short)
        .clamp(0.0, 1.0);

    let d_long = w24.clamp(0.01, 0.95);
    let r_long = (1.0
        + (w26.powf(-1.0 / d_long) - 1.0) * elapsed_days / sl * ((w32 - 0.3) * (d - 5.0)).exp())
    .powf(-d_long)
    .clamp(0.0, 1.0);

    let w_short = w27 * ss.powf(-w29);
    let w_long = w28 * sl.powf(w30) * ((w31 - 0.5) * (d - 5.0)).exp();
    let r_mix =
        ((w_short * r_short + w_long * r_long) / (w_short + w_long).max(1e-12)).clamp(0.0, 1.0);
    (r_mix, r_short, r_long)
}

/// FSRS-7 mixture probability of recall `R(t)` using default weights.
pub fn retrievability_fsrs7(state: Fsrs7State, elapsed_days: f64) -> f64 {
    retrievability_fsrs7_components(state, elapsed_days, &FSRS7_WEIGHTS).0
}

fn update_component(s: f64, d: f64, r_comp: f64, grade: Rating, w: &[f64; 34], a: usize) -> f64 {
    let Some(Ok(&[w0, w1, w2, w3, w4, w5, w6, w7])) = w.get(a..a + 8).map(<&[f64; 8]>::try_from)
    else {
        return s.clamp(MIN_STABILITY, MAX_STABILITY);
    };
    if grade == Rating::Again {
        s.min(w3 * ((s + 1.0).powf(w4) - 1.0) * ((1.0 - r_comp) * w5).exp())
            .clamp(MIN_STABILITY, MAX_STABILITY)
    } else {
        let hard = if grade == Rating::Hard { w6 } else { 1.0 };
        let easy = if grade == Rating::Easy { w7 } else { 1.0 };
        let s_inc = 1.0
            + (w0 - 1.5).exp()
                * (11.0 - d)
                * s.powf(-w1)
                * (((1.0 - r_comp) * w2).exp() - 1.0)
                * hard
                * easy;
        (s * s_inc).clamp(MIN_STABILITY, MAX_STABILITY)
    }
}

/// Advance FSRS-7 state `(S_long, S_short, D)` after a review at `elapsed_days`.
pub fn next_state_fsrs7(state: Fsrs7State, elapsed_days: f64, grade: Rating) -> Fsrs7State {
    next_state_fsrs7_with_weights(state, elapsed_days, grade, &FSRS7_WEIGHTS)
}

/// Advance FSRS-7 state with custom 34-parameter weights.
pub fn next_state_fsrs7_with_weights(
    state: Fsrs7State,
    elapsed_days: f64,
    grade: Rating,
    w: &[f64; 34],
) -> Fsrs7State {
    let [_, _, _, _, _, _, w6, ..] = *w;
    let sl = state.s_long.clamp(MIN_STABILITY, MAX_STABILITY);
    let ss = state.s_short.clamp(MIN_STABILITY, MAX_STABILITY);
    let d = state.difficulty.clamp(MIN_DIFFICULTY, MAX_DIFFICULTY);

    let (r_mix, r_short, _) = retrievability_fsrs7_components(state, elapsed_days.max(0.0), w);
    let s_long = update_component(sl, d, r_mix, grade, w, 7);
    let s_short = update_component(ss, d, r_short, grade, w, 15)
        .min(0.8 * s_long)
        .clamp(MIN_STABILITY, MAX_STABILITY);

    let l_factor = if grade == Rating::Again {
        r_mix + 0.1
    } else {
        1.0
    };
    let delta_d = -w6 * (f64::from(grade.as_i32()) - 3.0) * ((10.0 - d) / 9.0) * l_factor;
    let d_init_4 = initial_difficulty_fsrs7(Rating::Easy, w);
    Fsrs7State {
        s_long,
        s_short,
        difficulty: (0.01 * d_init_4 + 0.99 * (d + delta_d)).clamp(MIN_DIFFICULTY, MAX_DIFFICULTY),
    }
}

/// Next review interval (days) via deterministic 64-step monotone bisection.
pub fn next_interval_fsrs7(state: Fsrs7State, desired_retention: f64) -> f64 {
    let target = desired_retention.clamp(0.01, 0.99);
    let (mut lo, mut hi) = (0.0_f64, MAX_STABILITY);
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if retrievability_fsrs7(state, mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi).clamp(0.0, MAX_STABILITY)
}
