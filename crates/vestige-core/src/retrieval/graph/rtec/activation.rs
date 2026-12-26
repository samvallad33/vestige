use super::*;

// PURE INTEGER Q16.16 ARITHMETIC & LUT PRIMITIVES

#[inline]
pub(super) fn mul_q16(a: i64, b: i64) -> i64 {
    let prod = (i128::from(a) * i128::from(b)) >> 16;
    prod.clamp(i128::from(i64::MIN / 2), i128::from(i64::MAX / 2)) as i64
}

#[inline]
pub(super) fn div_q16(a: i64, b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    let quot = (i128::from(a) << 16) / i128::from(b);
    quot.clamp(i128::from(i64::MIN / 2), i128::from(i64::MAX / 2)) as i64
}

#[inline]
pub(super) fn isqrt_u128(n: u128) -> u128 {
    if n <= 1 {
        return n;
    }
    let shift = (128 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

#[inline]
pub(super) fn sqrt_q16(x_q16: i64) -> i64 {
    if x_q16 <= 0 {
        return 0;
    }
    isqrt_u128((x_q16 as u128) << 16).min(i64::MAX as u128) as i64
}

/// Piecewise-linear LUT `log2(x)` where `x` is unsigned `Q16.16`.
#[inline]
pub(super) fn log2_lut_q16(x_q16: u64) -> i64 {
    if x_q16 == 0 {
        return -20 * ONE;
    }
    let msb = 63 - x_q16.leading_zeros() as i64;
    let int_part = (msb - 16) * ONE;
    let norm = if msb >= 16 {
        x_q16 >> (msb - 16)
    } else {
        x_q16 << (16 - msb)
    };
    let frac = (norm & 0xFFFF) as i64;
    let idx = (frac >> 12) as usize;
    let rem = frac & 0x0FFF;
    let y0 = i64::from(LOG2_LUT_16[idx]);
    let y1 = i64::from(LOG2_LUT_16[idx + 1]);
    int_part + y0 + (((y1 - y0) * rem) >> 12)
}

/// Piecewise-linear LUT `2^x` where `x` is signed `Q16.16`.
#[inline]
pub(super) fn exp2_lut_q16(x_q16: i64) -> i64 {
    if x_q16 <= -20 * ONE {
        return 0;
    }
    let clamped = x_q16.min(20 * ONE);
    let int_part = clamped.div_euclid(ONE);
    let frac = clamped.rem_euclid(ONE);
    let idx = (frac >> 12) as usize;
    let rem = frac & 0x0FFF;
    let y0 = i64::from(EXP2_LUT_16[idx]);
    let y1 = i64::from(EXP2_LUT_16[idx + 1]);
    let mant = y0 + (((y1 - y0) * rem) >> 12);
    if int_part >= 0 {
        mant << (int_part as u32)
    } else {
        mant >> ((-int_part) as u32)
    }
}

#[inline]
pub(super) fn ln_lut_q16(x_q16: u64) -> i64 {
    mul_q16(log2_lut_q16(x_q16), LN2_Q16)
}

/// Deterministic FNV-1a 64-bit hash over UTF-8 bytes.
#[inline]
pub(super) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Deterministic SplitMix64 mixing function for 64-bit bloom slot masks.
#[inline]
pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Normalize text to lowercase ASCII apostrophes and collapsed whitespace (UTF-8 safe).
pub(super) fn normalize_lower(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{2013}' | '\u{2014}' => ' ',
            c if c.is_whitespace() => ' ',
            c => c,
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in mapped.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Deterministic `Q16.16` Discourse-Stack grounding boost for a candidate turn.
pub(in crate::retrieval) fn grounding_stack_boost_q16(
    act: QueryGroundingAct,
    turn_id: u32,
    stack: &[DspFrame],
    just_closed: Option<&DspFrame>,
) -> i64 {
    let target = match act {
        QueryGroundingAct::ConfirmProceed => stack
            .iter()
            .rev()
            .find(|f| f.state == GroundingState::OpenProposal)
            .or_else(|| stack.last()),
        QueryGroundingAct::CloseDone => stack.last().or(just_closed),
        QueryGroundingAct::VerifyLastValue => stack
            .iter()
            .rev()
            .find(|f| f.state != GroundingState::GroundedClosed)
            .or(just_closed),
        QueryGroundingAct::Standard => None,
    };
    let Some(frame) = target else {
        return 0;
    };
    if frame.frame_id == 0 {
        return 0;
    }
    if turn_id == frame.presentation_turn {
        4 * ONE
    } else if turn_id == frame.last_active_turn {
        3 * ONE
    } else if turn_id > frame.presentation_turn && turn_id < frame.last_active_turn {
        ONE
    } else {
        0
    }
}

// 2. PASSIVE FSRS-7 DUAL-STABILITY WORKING-MEMORY GATE + ACT-R BLL

/// Power-law forgetting curve `(1 + factor * (t / S))^(-decay)` in pure `Q16.16` (zero 30-day clamp).
pub(super) fn power_decay_q16(
    t_elapsed_sec: u64,
    stability_sec: u64,
    factor_q16: i64,
    decay_q16: i64,
) -> i64 {
    if t_elapsed_sec == 0 {
        return ONE;
    }
    let s = stability_sec.max(1);
    let ratio_q16 =
        (((u128::from(t_elapsed_sec) << 16) / u128::from(s)).min((i64::MAX / 4) as u128)) as i64;
    let base_q16 = ONE.saturating_add(mul_q16(factor_q16, ratio_q16));
    let lg = log2_lut_q16(base_q16.max(ONE) as u64);
    let exp_arg = -mul_q16(lg, decay_q16);
    exp2_lut_q16(exp_arg).clamp(0, ONE)
}

/// Convert stability seconds to normalized `Q16.16` days (`>= 1/1440` day).
#[inline]
pub(super) fn stability_sec_to_days_q16(stability_sec: u64) -> i64 {
    let scaled = ((u128::from(stability_sec) << 16) / (SECS_PER_DAY as u128))
        .min((i64::MAX / 4) as u128) as i64;
    scaled.max(MIN_STABILITY_DAYS_Q16)
}

/// Compute FSRS-7 dual-trace components `(r_fast_q16, r_slow_q16, wm_gate_q16)` in `Q16.16`.
pub(in crate::retrieval) fn dual_trace_components_q16(
    t_elapsed_sec: u64,
    s_fast_sec: u64,
    s_slow_sec: u64,
) -> (i64, i64, i64) {
    // Fast working-memory decay: decay1 = 0.65 (42_598), factor1 = 3.0 (196_608).
    let r_fast = power_decay_q16(t_elapsed_sec, s_fast_sec, 3 * ONE, 42_598);
    // Slow biographical decay: decay2 = 0.20 (13_107), factor2 = 0.25 (16_384).
    let r_slow = power_decay_q16(t_elapsed_sec, s_slow_sec, ONE >> 2, 13_107);

    let sf_days_q16 = stability_sec_to_days_q16(s_fast_sec);
    let ss_days_q16 = stability_sec_to_days_q16(s_slow_sec);

    let w1 = div_q16(ONE, sqrt_q16(sf_days_q16).max(1));
    let w2 = mul_q16(sqrt_q16(ss_days_q16), ONE >> 2);

    let num1 = mul_q16(w1, r_fast);
    let num2 = mul_q16(w2, r_slow);
    let denom = num1.saturating_add(num2).max(1);
    let wm_gate = div_q16(num1, denom).clamp(0, ONE);
    (r_fast, r_slow, wm_gate)
}

/// Passive FSRS-7 dual-stability working-memory gate combined with ACT-R Base-Level Learning.
pub(in crate::retrieval) fn dual_trace_activation_q16(
    t_elapsed_sec: u64,
    s_fast_sec: u64,
    s_slow_sec: u64,
    bll_sum_q16: i64,
    is_wm_query: bool,
) -> i64 {
    let (_r_fast, r_slow, wm_gate) =
        dual_trace_components_q16(t_elapsed_sec, s_fast_sec, s_slow_sec);
    if is_wm_query {
        mul_q16(wm_gate, bll_sum_q16.max(0))
    } else {
        mul_q16(ONE - wm_gate, r_slow).saturating_add(bll_sum_q16 >> 2)
    }
}

/// Compute ACT-R Base-Level Learning activation `ln(sum_j dt_j^(-0.5))` shifted to positive `Q16.16`.
pub(super) fn actr_bll_q16(now_sec: i64, access_ts: &[i64]) -> i64 {
    let mut sum_q16: u64 = 0;
    for &tj in access_ts {
        if tj > now_sec {
            continue;
        }
        let dt_sec = (now_sec - tj).max(1) as u64;
        // Scale time in hours (Q16.16), floored at ~1 minute.
        let dt_hr_q16 =
            (((u128::from(dt_sec) << 16) / 3_600).clamp(1_024, (i64::MAX / 4) as u128)) as i64;
        let inv_sqrt = div_q16(ONE, sqrt_q16(dt_hr_q16).max(1)).max(1) as u64;
        sum_q16 = sum_q16.saturating_add(inv_sqrt);
    }
    if sum_q16 == 0 {
        return ONE;
    }
    // Shift by +4.0 so activation stays strictly non-negative across multi-year spans.
    ln_lut_q16(sum_q16).saturating_add(4 * ONE).max(ONE >> 2)
}
