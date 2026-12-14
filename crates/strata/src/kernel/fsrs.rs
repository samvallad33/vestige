//! Version-pinned, quantized FSRS-6 / FSRS-7 folds (`ALGO_V1`..=`ALGO_V4`).
//!
//! Stability and difficulty live in [`CardState`] strictly as Q32.32 `i64`
//! ([`crate::kernel::canonical::to_q32_32`]); folds evolve state via pinned
//! [`libm`] transcendental math and re-quantize at the boundary. Retrievability
//! is derived-only ([`FsrsFold::retrievability`]) and never stored. Changing
//! any weight or formula requires minting a new `ALGO_*` constant so existing
//! logs remain replayable bit-for-bit forever.

use crate::kernel::canonical::{from_q32_32, to_q32_32};
use crate::kernel::event::ReviewEvent;
use crate::kernel::kernel::{UnknownAlgoVersion, VersionedFold};
use crate::kernel::lint_state_type;
use crate::kernel::state::State;
use crate::kernel::strata_allowed_enum;
use borsh::{BorshDeserialize, BorshSerialize};

/// Algorithm version 1 (first pinned constant set).
pub const ALGO_V1: u32 = 1;
/// Algorithm version 2 (same shapes, different pinned constants).
pub const ALGO_V2: u32 = 2;
/// Algorithm version 3 (exact official 21-parameter FSRS-6 default weights).
pub const ALGO_V3: u32 = 3;
/// Algorithm version 4 (official 34-parameter FSRS-7 dual-stability `(S_long, S_short, D)`).
pub const ALGO_V4: u32 = 4;

/// Official FSRS-6 21-parameter default weights (`open-spaced-repetition/fsrs-rs`), pinned to [`ALGO_V3`].
pub const FSRS6_OFFICIAL_WEIGHTS: [f64; 21] = [
    0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796, 1.4835,
    0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542,
];

/// Official FSRS-7 34-parameter default weights (`open-spaced-repetition/fsrs-rs` v7.0.0), pinned to [`ALGO_V4`].
pub const FSRS7_WEIGHTS: [f64; 34] = [
    0.1104, 2.2395, 3.9221, 11.7841, // w0..w3: initial S_long(G=1..=4)
    6.1686, 0.6457, 3.6807, // w4..w6: D0 base/slope, difficulty delta
    1.9795, 0.0, 1.3826, 0.7024, 0.5999, 0.8146, 0.6398, 1.0, // w7..w14: S_long updates (a=7)
    1.3207, 0.6707, 3.8668, 0.4416, 0.0934, 1.8631, 0.6162,
    1.0869, // w15..w22: S_short updates (a=15)
    0.1567, 0.0801, 0.2421, 0.9464, // w23..w26: mixture decays & target anchors
    0.1433, 0.7145, 0.0, 0.5667, // w27..w30: mixture component weights
    0.3734, 0.5333, 0.3048, // w31..w33: difficulty & short-stability modulation
];

/// Returns `true` when `version` is a known pinned FSRS algorithm version (`ALGO_V1`..=`ALGO_V4`).
pub fn is_known_algo_version(version: u32) -> bool {
    matches!(version, ALGO_V1 | ALGO_V2 | ALGO_V3 | ALGO_V4)
}

/// v1 weights, milli-units.
pub const V1_WEIGHTS_MILLI: [u32; 21] = [
    400, 600, 2400, 5800, 7195, 535, 1460, 520, 200, 500, 140, 940, 620, 1450, 2180, 50, 340, 1260,
    460, 235, 0,
];

/// v2 weights, milli-units.
pub const V2_WEIGHTS_MILLI: [u32; 21] = [
    400, 600, 2400, 6200, 7195, 535, 1460, 545, 210, 540, 165, 965, 620, 1450, 2180, 50, 340, 1260,
    460, 242, 0,
];

/// Look up the pinned milli-weight table for `ALGO_V1` or `ALGO_V2`.
pub fn weights_for(version: u32) -> Result<&'static [u32; 21], UnknownAlgoVersion> {
    match version {
        ALGO_V1 => Ok(&V1_WEIGHTS_MILLI),
        ALGO_V2 => Ok(&V2_WEIGHTS_MILLI),
        other => Err(UnknownAlgoVersion(other)),
    }
}

/// Upper bound for stability (days).
pub const S_MAX: f64 = 36500.0;
/// Lower bound for stability (days).
pub const S_MIN: f64 = 0.01;
/// Lower difficulty bound (1 = easiest).
pub const D_MIN: f64 = 1.0;
/// Upper difficulty bound (10 = hardest).
pub const D_MAX: f64 = 10.0;

/// Learning phase of a card. Fieldless enum: borsh-encodes as a `u8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum CardPhase {
    /// Initial phase after first review at rating `<= 2`.
    Learning,
    /// Normal review cycle.
    Review,
    /// Recovering from a lapse.
    Relearning,
}

strata_allowed_enum!(CardPhase);

/// Quantized per-card FSRS state (all real quantities Q32.32 `i64`; zero floats).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct CardState {
    /// Stability in days, Q32.32.
    pub stability_q: i64,
    /// Difficulty in `[1, 10]`, Q32.32.
    pub difficulty_q: i64,
    /// Seq of the last review of this card.
    pub last_seq: u64,
    /// Total reviews applied to this card.
    pub review_count: u32,
    /// Reviews answered "again" (rating 1).
    pub lapse_count: u32,
    /// Learning phase.
    pub phase: CardPhase,
}

lint_state_type!(CardState {
    stability_q: i64,
    difficulty_q: i64,
    last_seq: u64,
    review_count: u32,
    lapse_count: u32,
    phase: CardPhase,
});

#[inline]
fn milli(w: &[u32; 21], i: usize) -> f64 {
    f64::from(w.get(i).copied().unwrap_or(0)) / 1000.0
}

#[inline]
fn w6(i: usize) -> f64 {
    FSRS6_OFFICIAL_WEIGHTS.get(i).copied().unwrap_or(0.0)
}

#[inline]
fn w7(i: usize) -> f64 {
    FSRS7_WEIGHTS.get(i).copied().unwrap_or(0.0)
}

#[inline]
fn d0_exp(w4: f64, w5: f64, offset: f64, g: f64) -> f64 {
    (w4 - libm::exp(w5 * (g - 1.0)) + offset).clamp(D_MIN, D_MAX)
}

#[inline]
fn default_s_short(s_long: f64) -> f64 {
    from_q32_32(to_q32_32((0.8 * s_long).clamp(S_MIN, S_MAX))).max(S_MIN)
}

fn new_card(stability_q: i64, d0: f64, seq: u64, grade: u8) -> CardState {
    CardState {
        stability_q,
        difficulty_q: to_q32_32(d0),
        last_seq: seq,
        review_count: 1,
        lapse_count: u32::from(grade <= 1),
        phase: if grade <= 2 {
            CardPhase::Learning
        } else {
            CardPhase::Review
        },
    }
}

fn finish_card_update(card: &mut CardState, s_next: f64, d_next: f64, seq: u64, grade: u8) {
    card.stability_q = to_q32_32(s_next.clamp(S_MIN, S_MAX));
    card.difficulty_q = to_q32_32(d_next.clamp(D_MIN, D_MAX));
    card.last_seq = seq;
    card.review_count = card.review_count.saturating_add(1);
    if grade <= 1 {
        card.lapse_count = card.lapse_count.saturating_add(1);
        card.phase = CardPhase::Relearning;
    } else if grade >= 3 {
        card.phase = CardPhase::Review;
    }
}

/// Pure, version-pinned, quantize-in / quantize-out FSRS fold.
pub struct FsrsFold;

impl FsrsFold {
    /// Apply one review to `state` under milli-weight table `w`.
    pub fn fold(state: &mut State, event: &ReviewEvent, w: &[u32; 21]) {
        let grade = event.rating.clamp(1, 4);
        let g = f64::from(grade);
        state.applied_seq = state.applied_seq.max(event.event_seq);

        if let Some(card) = state.cards.get_mut(&event.card_id) {
            Self::update(card, grade, g, event.event_seq, w);
        } else {
            let s0 = milli(w, usize::from(grade - 1)).max(S_MIN);
            let d0 = d0_exp(milli(w, 4), milli(w, 5), milli(w, 6), g);
            state.cards.insert(
                event.card_id,
                new_card(to_q32_32(s0), d0, event.event_seq, grade),
            );
        }
    }

    /// Derived-only retrievability at `current_seq` under `version`. Never stored.
    pub fn retrievability(
        card: &CardState,
        current_seq: u64,
        version: u32,
    ) -> Result<f64, UnknownAlgoVersion> {
        let elapsed = current_seq.saturating_sub(card.last_seq);
        match version {
            ALGO_V1 | ALGO_V2 => Ok(Self::r(
                Self::dequantized_stability(card),
                elapsed,
                weights_for(version)?,
            )),
            ALGO_V3 => Ok(Self::r_v3(Self::dequantized_stability(card), elapsed)),
            ALGO_V4 => Ok(Self::retrievability_v4(card, None, current_seq)),
            other => Err(UnknownAlgoVersion(other)),
        }
    }

    /// State-aware retrievability lookup supplying [`State::short_stability_q`] under `ALGO_V4`.
    pub fn state_retrievability(
        state: &State,
        card_id: u64,
        current_seq: u64,
        version: u32,
    ) -> Result<Option<f64>, UnknownAlgoVersion> {
        let Some(card) = state.cards.get(&card_id) else {
            return Ok(None);
        };
        if version == ALGO_V4 {
            let s_short_q = state.short_stability_q.get(&card_id).copied();
            return Ok(Some(Self::retrievability_v4(card, s_short_q, current_seq)));
        }
        Self::retrievability(card, current_seq, version).map(Some)
    }

    /// Derived-only FSRS-7 (`ALGO_V4`) two-component mixture retrievability.
    pub fn retrievability_v4(card: &CardState, s_short_q: Option<i64>, current_seq: u64) -> f64 {
        let elapsed = current_seq.saturating_sub(card.last_seq);
        let s_long = Self::dequantized_stability(card);
        let s_short =
            s_short_q.map_or_else(|| default_s_short(s_long), |q| from_q32_32(q).max(S_MIN));
        let d = from_q32_32(card.difficulty_q).clamp(D_MIN, D_MAX);
        Self::r_v4_mixture(s_long, s_short, d, elapsed).0
    }

    /// Whole days from `reviewed_at_ms` to `as_of_ms` (`0` if `as_of_ms` is earlier).
    pub fn elapsed_review_days(reviewed_at_ms: i64, as_of_ms: i64) -> u64 {
        let delta = as_of_ms.saturating_sub(reviewed_at_ms);
        if delta <= 0 {
            0
        } else {
            delta.cast_unsigned() / 86_400_000
        }
    }

    /// Derived retrievability at wall-clock `as_of_ms` (falls back to `fallback_seq` when `reviewed_at_ms` is `None`).
    pub fn retrievability_at_review(
        card: &CardState,
        reviewed_at_ms: Option<i64>,
        as_of_ms: i64,
        fallback_seq: u64,
        version: u32,
    ) -> Result<f64, UnknownAlgoVersion> {
        let current = reviewed_at_ms.map_or(fallback_seq, |at| {
            card.last_seq
                .saturating_add(Self::elapsed_review_days(at, as_of_ms))
        });
        Self::retrievability(card, current, version)
    }

    /// Inverse of [`Self::retrievability`] in `S`: stability (days) yielding `target` after `elapsed_days`.
    #[allow(
        clippy::cast_precision_loss,
        reason = "FSRS elapsed day counts stay well below 2^52"
    )]
    pub fn stability_for_retrievability(
        target: f64,
        elapsed_days: u64,
        version: u32,
    ) -> Result<f64, UnknownAlgoVersion> {
        if !is_known_algo_version(version) {
            return Err(UnknownAlgoVersion(version));
        }
        if target.is_nan() || target <= 0.0 {
            return Ok(S_MIN);
        }
        if target >= 1.0 || elapsed_days == 0 {
            return Ok(S_MAX);
        }
        match version {
            ALGO_V1 | ALGO_V2 => {
                let w = weights_for(version)?;
                let factor = milli(w, 19);
                let decay = -(0.5 + milli(w, 20));
                let base = libm::pow(target, 1.0 / decay) - 1.0;
                if base.is_nan() || base <= 0.0 {
                    return Ok(S_MAX);
                }
                Ok((factor * (elapsed_days as f64) / base).clamp(S_MIN, S_MAX))
            }
            ALGO_V3 => {
                let w20 = w6(20);
                let factor = libm::pow(0.9, -1.0 / w20) - 1.0;
                let base = libm::pow(target, -1.0 / w20) - 1.0;
                if base.is_nan() || base <= 0.0 {
                    return Ok(S_MAX);
                }
                Ok((factor * (elapsed_days as f64) / base).clamp(S_MIN, S_MAX))
            }
            ALGO_V4 => {
                let mut lo = S_MIN;
                let mut hi = S_MAX;
                for _ in 0..64 {
                    let mid = f64::midpoint(lo, hi);
                    if Self::r_v4_mixture(mid, (0.8 * mid).max(S_MIN), 5.0, elapsed_days).0 < target
                    {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Ok(f64::midpoint(lo, hi).clamp(S_MIN, S_MAX))
            }
            other => Err(UnknownAlgoVersion(other)),
        }
    }

    fn dequantized_stability(card: &CardState) -> f64 {
        from_q32_32(card.stability_q).max(S_MIN)
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "FSRS elapsed sequence counts stay well below 2^52"
    )]
    fn r_v3(s: f64, elapsed: u64) -> f64 {
        if elapsed == 0 {
            return 1.0;
        }
        let w20 = w6(20);
        let factor = libm::pow(0.9, -1.0 / w20) - 1.0;
        libm::pow(1.0 + factor * (elapsed as f64) / s.max(S_MIN), -w20).clamp(0.0, 1.0)
    }

    /// Official FSRS-6 (`ALGO_V3`) fold step using [`FSRS6_OFFICIAL_WEIGHTS`] and `libm`.
    pub fn fold_v3(state: &mut State, event: &ReviewEvent) {
        let grade = event.rating.clamp(1, 4);
        let grade_f = f64::from(grade);
        state.applied_seq = state.applied_seq.max(event.event_seq);
        match state.cards.get_mut(&event.card_id) {
            None => {
                let s0 = w6(usize::from(grade - 1)).clamp(S_MIN, S_MAX);
                let d0 = d0_exp(w6(4), w6(5), 1.0, grade_f);
                state.cards.insert(
                    event.card_id,
                    new_card(to_q32_32(s0), d0, event.event_seq, grade),
                );
            }
            Some(card) => {
                let stability = Self::dequantized_stability(card);
                let difficulty = from_q32_32(card.difficulty_q).clamp(D_MIN, D_MAX);
                let elapsed = event.event_seq.saturating_sub(card.last_seq);
                let s_next = if elapsed == 0 {
                    let s_inc = libm::exp(w6(17) * (grade_f - 3.0 + w6(18)))
                        * libm::pow(stability, -w6(19));
                    let raw = stability * s_inc;
                    if grade >= 3 { raw.max(stability) } else { raw }
                } else {
                    let ret = Self::r_v3(stability, elapsed);
                    if grade <= 1 {
                        (w6(11)
                            * libm::pow(difficulty, -w6(12))
                            * (libm::pow(stability + 1.0, w6(13)) - 1.0)
                            * libm::exp(w6(14) * (1.0 - ret)))
                        .clamp(S_MIN, stability)
                    } else {
                        let hard = if grade == 2 { w6(15) } else { 1.0 };
                        let easy = if grade == 4 { w6(16) } else { 1.0 };
                        let inc = libm::exp(w6(8))
                            * (11.0 - difficulty)
                            * libm::pow(stability, -w6(9))
                            * (libm::exp(w6(10) * (1.0 - ret)) - 1.0)
                            * hard
                            * easy;
                        stability * (1.0 + inc)
                    }
                };
                let delta_d = -w6(6) * (grade_f - 3.0) * ((10.0 - difficulty) / 9.0);
                let d_next =
                    w6(7) * d0_exp(w6(4), w6(5), 1.0, 4.0) + (1.0 - w6(7)) * (difficulty + delta_d);
                finish_card_update(card, s_next, d_next, event.event_seq, grade);
            }
        }
    }

    /// Official FSRS-7 (`ALGO_V4`) 11-parameter two-component mixture forgetting curve.
    /// Returns `(R_mix, R_short, R_long)` using `libm` transcendental math only.
    #[allow(
        clippy::cast_precision_loss,
        reason = "FSRS elapsed sequence counts stay well below 2^52"
    )]
    pub fn r_v4_mixture(s_long: f64, s_short: f64, d: f64, elapsed: u64) -> (f64, f64, f64) {
        if elapsed == 0 {
            return (1.0, 1.0, 1.0);
        }
        let t = elapsed as f64;
        let sl = s_long.max(S_MIN);
        let ss = s_short.max(S_MIN);
        let d_short = (w7(23) * libm::pow(ss, w7(33) - 0.3)).clamp(0.01, 0.95);
        let f_short = libm::pow(w7(25), -1.0 / d_short) - 1.0;
        let r_short = libm::pow(1.0 + f_short * t / ss, -d_short).clamp(0.0, 1.0);

        let d_long = w7(24).clamp(0.01, 0.95);
        let f_long = libm::pow(w7(26), -1.0 / d_long) - 1.0;
        let r_long = libm::pow(
            1.0 + f_long * t / sl * libm::exp((w7(32) - 0.3) * (d - 5.0)),
            -d_long,
        )
        .clamp(0.0, 1.0);

        let w_short = w7(27) * libm::pow(ss, -w7(29));
        let w_long = w7(28) * libm::pow(sl, w7(30)) * libm::exp((w7(31) - 0.5) * (d - 5.0));
        let denom = (w_short + w_long).max(1e-12);
        let r_mix = ((w_short * r_short + w_long * r_long) / denom).clamp(0.0, 1.0);
        (r_mix, r_short, r_long)
    }

    fn update_v4_component(
        stability: f64,
        difficulty: f64,
        r_comp: f64,
        grade: u8,
        offset: usize,
    ) -> f64 {
        let wt = |k: usize| w7(offset + k);
        if grade <= 1 {
            let s_fail = wt(3)
                * (libm::pow(stability + 1.0, wt(4)) - 1.0)
                * libm::exp((1.0 - r_comp) * wt(5));
            stability.min(s_fail).clamp(S_MIN, S_MAX)
        } else {
            let hard = if grade == 2 { wt(6) } else { 1.0 };
            let easy = if grade == 4 { wt(7) } else { 1.0 };
            let s_inc = 1.0
                + libm::exp(wt(0) - 1.5)
                    * (11.0 - difficulty)
                    * libm::pow(stability, -wt(1))
                    * (libm::exp((1.0 - r_comp) * wt(2)) - 1.0)
                    * hard
                    * easy;
            (stability * s_inc).clamp(S_MIN, S_MAX)
        }
    }

    /// Official FSRS-7 (`ALGO_V4`) dual-stability fold step using [`FSRS7_WEIGHTS`] and `libm`.
    pub fn fold_v4(state: &mut State, event: &ReviewEvent) {
        let grade = event.rating.clamp(1, 4);
        let grade_f = f64::from(grade);
        state.applied_seq = state.applied_seq.max(event.event_seq);
        match state.cards.get_mut(&event.card_id) {
            None => {
                let s_long_0 = w7(usize::from(grade - 1)).clamp(S_MIN, S_MAX);
                let s_long_q = to_q32_32(s_long_0);
                let s_short_0 = (0.8 * from_q32_32(s_long_q)).clamp(S_MIN, S_MAX);
                let d0 = d0_exp(w7(4), w7(5), 1.0, grade_f);
                state.cards.insert(
                    event.card_id,
                    new_card(s_long_q, d0, event.event_seq, grade),
                );
                state
                    .short_stability_q
                    .insert(event.card_id, to_q32_32(s_short_0));
            }
            Some(card) => {
                let s_long = Self::dequantized_stability(card);
                let s_short = state
                    .short_stability_q
                    .get(&event.card_id)
                    .map_or_else(|| (0.8 * s_long).max(S_MIN), |&q| from_q32_32(q).max(S_MIN));
                let difficulty = from_q32_32(card.difficulty_q).clamp(D_MIN, D_MAX);
                let elapsed = event.event_seq.saturating_sub(card.last_seq);

                let (r_mix, r_short, _) = Self::r_v4_mixture(s_long, s_short, difficulty, elapsed);
                let s_long_next = Self::update_v4_component(s_long, difficulty, r_mix, grade, 7);
                let s_short_next =
                    Self::update_v4_component(s_short, difficulty, r_short, grade, 15)
                        .min(0.8 * s_long_next)
                        .clamp(S_MIN, S_MAX);

                let l_factor = if grade <= 1 { r_mix + 0.1 } else { 1.0 };
                let delta_d = -w7(6) * (grade_f - 3.0) * ((10.0 - difficulty) / 9.0) * l_factor;
                let d_next = 0.01 * d0_exp(w7(4), w7(5), 1.0, 4.0) + 0.99 * (difficulty + delta_d);

                finish_card_update(card, s_long_next, d_next, event.event_seq, grade);
                state
                    .short_stability_q
                    .insert(event.card_id, to_q32_32(s_short_next));
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "FSRS elapsed sequence counts stay well below 2^52"
    )]
    fn r(s: f64, elapsed: u64, w: &[u32; 21]) -> f64 {
        let factor = milli(w, 19);
        let decay = -(0.5 + milli(w, 20));
        libm::pow(1.0 + factor * (elapsed as f64) / s, decay).clamp(0.0, 1.0)
    }

    fn update(card: &mut CardState, grade: u8, g: f64, seq: u64, weights: &[u32; 21]) {
        let stability = Self::dequantized_stability(card);
        let difficulty = from_q32_32(card.difficulty_q).clamp(D_MIN, D_MAX);
        let elapsed = seq.saturating_sub(card.last_seq);

        let s_next = if elapsed == 0 {
            stability * libm::exp(milli(weights, 18) * (g - 3.0))
        } else {
            let ret = Self::r(stability, elapsed, weights);
            if grade <= 1 {
                (milli(weights, 14)
                    * libm::pow(difficulty, -milli(weights, 15))
                    * (libm::pow(stability + 1.0, milli(weights, 16)) - 1.0)
                    * libm::exp(milli(weights, 17) * (1.0 - ret)))
                .clamp(S_MIN, stability)
            } else {
                let hard = if grade == 2 { milli(weights, 12) } else { 1.0 };
                let easy = if grade == 4 { milli(weights, 13) } else { 1.0 };
                let inc = libm::exp(milli(weights, 9))
                    * (11.0 - difficulty)
                    * libm::pow(stability, -milli(weights, 10))
                    * (libm::exp(milli(weights, 11) * (1.0 - ret)) - 1.0)
                    * hard
                    * easy;
                stability * (1.0 + inc)
            }
        };

        let d_lin = difficulty + milli(weights, 7) * (3.0 - g);
        let revert = milli(weights, 8).clamp(0.0, 1.0);
        let target = d0_exp(milli(weights, 4), milli(weights, 5), milli(weights, 6), 4.0);
        let d_next = revert * target + (1.0 - revert) * d_lin;

        finish_card_update(card, s_next, d_next, seq, grade);
    }
}

/// v1 kernel entry (function pointer target for dispatch).
pub fn fold_v1(state: &mut State, event: &ReviewEvent) {
    FsrsFold::fold(state, event, &V1_WEIGHTS_MILLI);
}

/// v2 kernel entry (function pointer target for dispatch).
pub fn fold_v2(state: &mut State, event: &ReviewEvent) {
    FsrsFold::fold(state, event, &V2_WEIGHTS_MILLI);
}

/// v3 kernel entry (official 21-param FSRS-6).
pub fn fold_v3(state: &mut State, event: &ReviewEvent) {
    FsrsFold::fold_v3(state, event);
}

/// v4 kernel entry (official 34-param FSRS-7 dual-stability `(S_long, S_short, D)`).
pub fn fold_v4(state: &mut State, event: &ReviewEvent) {
    FsrsFold::fold_v4(state, event);
}

impl VersionedFold for ReviewEvent {
    fn kernel_table() -> &'static [(u32, fn(&mut State, &Self))] {
        &[
            (ALGO_V1, fold_v1 as fn(&mut State, &ReviewEvent)),
            (ALGO_V2, fold_v2 as fn(&mut State, &ReviewEvent)),
            (ALGO_V3, fold_v3 as fn(&mut State, &ReviewEvent)),
            (ALGO_V4, fold_v4 as fn(&mut State, &ReviewEvent)),
        ]
    }
}
