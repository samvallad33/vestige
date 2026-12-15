//! Ruzzo-Tompa Linear-Time Maximal-Scoring Subsequences (`MSS`) + Karlin-Altschul
//! Excursion Normalization + Theil Decomposable Entropy Inequality (`T`-Index).
//!
//! Pure integer `Q16.16` intra-session turn pinpointer combining:
//! 1. **Ruzzo-Tompa Linear-Time MSS** (Ruzzo & Tompa, *ISMB* 1999): exact `O(L)`
//!    stack algorithm over signed token weights `w_i = focal_ic(tok) - mu_bg` to
//!    extract the highest-density contiguous evidence island `M*(t)` buried inside
//!    verbose turns without fixed window sizes.
//! 2. **Karlin-Altschul Excursion Normalization** (Karlin & Altschul 1990):
//!    `KA(t) = M*(t) - (log2_q16(L_t + 1) >> 1)` removes length inflation cleanly.
//! 3. **Theil `T`-Index Within-Session Concentration** (Theil 1967): computes
//!    exact normalized entropy inequality `kappa_s = T_within(s) / log2_q16(n_s)`
//!    in `[0, Q16_ONE]`. High `kappa_s` confirms a sharp single-turn evidence spike
//!    inside the winning session and concentrates Rank 1 onto that spike turn.
//!
//! ## Zero-Regression Invariant
//! - **Never mutates `final_session_indices`** (`0.00%` session-recall drift).
//! - **Never shift-evicts a distinct-session witness from `final_turn_indices[0..5]`**.

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{DetHashMap, DetHashSet, is_content, raw_tokens, stem, stem_term};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;

/// Negative background drift `mu_bg = 0.25` in `Q16.16` for Ruzzo-Tompa MSS.
const MU_BG_Q16: i64 = Q16_ONE / 4;

/// 16-entry `log2(1 + k/16)` lookup table in `Q16.16` for exact integer `log2_q16`.
const LOG2_MANTISSA_Q16: [i64; 16] = [
    0, 5_732, 11_136, 16_248, 21_097, 25_711, 30_109, 34_312, 38_336, 42_196, 45_904, 49_472,
    52_910, 56_229, 59_436, 62_540,
];

/// Pure integer `log2(x)` in `Q16.16` for `x >= 1`.
#[inline]
pub(in crate::retrieval) fn int_log2_q16(x: u64) -> i64 {
    if x <= 1 {
        return 0;
    }
    let msb = 63 - x.leading_zeros();
    let frac_idx = if msb >= 4 {
        ((x >> (msb - 4)) & 0xF) as usize
    } else {
        ((x << (4 - msb)) & 0xF) as usize
    };
    ((msb as i64) << 16) + LOG2_MANTISSA_Q16[frac_idx]
}

/// Pure integer `log2(num / den)` in `Q16.16` for `num >= 1, den >= 1`.
#[inline]
fn ratio_log2_q16(num: u64, den: u64) -> i64 {
    int_log2_q16(num.max(1)).saturating_sub(int_log2_q16(den.max(1)))
}

/// Ruzzo-Tompa linear-time `O(L)` Maximal-Scoring Subsequence (ISMB 1999).
/// Returns `(max_score_q16, start_idx, end_idx_exclusive)` of the maximal-scoring
/// contiguous subsequence over signed `Q16.16` weights.
pub(in crate::retrieval) fn ruzzo_tompa_mss_q16(weights: &[i64]) -> (i64, usize, usize) {
    if weights.is_empty() {
        return (0, 0, 0);
    }
    // Stack of disjoint candidate intervals `(start, end_excl, left_prefix, right_prefix)`.
    let mut stack: Vec<(usize, usize, i64, i64)> = Vec::with_capacity(16);
    let mut prefix = 0i64;
    for (i, &w) in weights.iter().enumerate() {
        let prev_pref = prefix;
        prefix = prefix.saturating_add(w);
        if w <= 0 {
            continue;
        }
        let mut cur_s = i;
        let cur_e = i + 1;
        let mut cur_l = prev_pref;
        let cur_r = prefix;

        // Ruzzo-Tompa merge loop: find rightmost interval `j` with `L_j < cur_l`.
        while let Some(&(ps, _pe, pl, pr)) = stack.last() {
            if pl >= cur_l {
                // Previous interval cannot extend leftward beneficially; keep scanning if smaller R.
                if pr <= cur_r {
                    stack.pop();
                } else {
                    break;
                }
            } else if pr < cur_r {
                // Strictly larger right endpoint with strictly smaller left endpoint -> merge!
                cur_s = ps;
                cur_l = pl;
                stack.pop();
            } else {
                break;
            }
        }
        stack.push((cur_s, cur_e, cur_l, cur_r));
    }

    let mut best = (0i64, 0usize, 0usize);
    for (s, e, l, r) in stack {
        let sc = r.saturating_sub(l);
        if sc > best.0 {
            best = (sc, s, e);
        }
    }
    best
}

/// Compute normalized Theil `T`-Index concentration `kappa_s` in `[0, Q16_ONE]`
/// over non-negative turn utilities `utils`.
pub(in crate::retrieval) fn theil_concentration_q16(utils: &[u64]) -> i64 {
    let n = utils.len() as u64;
    if n <= 1 {
        return 0;
    }
    let total: u64 = utils.iter().copied().sum();
    if total == 0 {
        return 0;
    }
    let mut t_num: i128 = 0;
    for &u in utils {
        if u == 0 {
            continue;
        }
        // u * log2(n * u / total) in Q16.16
        let log_ratio = ratio_log2_q16(u.saturating_mul(n), total) as i128;
        t_num = t_num.saturating_add((u as i128).saturating_mul(log_ratio));
    }
    let t_within = (t_num / (total as i128)).max(0) as i64;
    let max_t = int_log2_q16(n).max(1);
    ((t_within as i128 * Q16_ONE as i128) / max_t as i128).clamp(0, Q16_ONE as i128) as i64
}

#[inline]
fn score_to_q16(v: f32) -> i64 {
    if v <= 0.0 || !v.is_finite() {
        0
    } else {
        ieee754_bits_to_q16(v.to_bits()).min(i64::MAX as u64) as i64
    }
}

/// Apply Ruzzo-Tompa MSS + Karlin-Altschul + Theil `T`-Index within-session turn pinpointing.
pub(in crate::retrieval) fn apply_ruzzo_theil_pinpoint_q16(ctx: &mut RankCtx<'_>) {
    if ctx.final_session_indices.is_empty()
        || ctx.final_turn_indices.len() < 2
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.eff_it.temporal
        || ctx.eff_it.current_state
    {
        return;
    }

    let ns_u32 = (ctx.ix.session_turns.len() as u32).max(1);
    let mut exact_ic: DetHashMap<u32, i64> = DetHashMap::default();
    let mut stem_ic: DetHashMap<u32, i64> = DetHashMap::default();
    let mut seen_st = DetHashSet::default();

    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_st.insert(st.clone()) {
            continue;
        }
        let ex_id = ctx.ix.vocab.get(&wl);
        let st_id = ctx.ix.vocab.get(&stem_term(&st));
        let df = ex_id
            .and_then(|id| ctx.ix.s_stats.df.get(&id).copied())
            .or_else(|| st_id.and_then(|id| ctx.ix.s_stats.df.get(&id).copied()))
            .unwrap_or(1);
        let ic = (aspect_ic_q16(df.max(1), ns_u32) as i64).max(Q16_ONE / 2);
        if let Some(id) = ex_id {
            exact_ic.insert(id, ic);
        }
        if let Some(id) = st_id {
            stem_ic.insert(id, (ic * 3) / 4);
        }
    }
    if exact_ic.is_empty() && stem_ic.is_empty() {
        return;
    }

    // Evaluate the Rank-1 winning session `s0` for a sharp Ruzzo-Tompa + Theil spike.
    let s0 = ctx.final_session_indices[0];
    let members = match ctx.ix.session_turns.get(s0) {
        Some(m) if m.len() >= 3 => m,
        _ => return,
    };

    let mut weights_buf: Vec<i64> = Vec::with_capacity(64);
    let mut turn_ka: Vec<(usize, i64, u64)> = Vec::with_capacity(members.len());
    let mut utils: Vec<u64> = Vec::with_capacity(members.len());

    for &ti in members {
        let tr = &ctx.ix.turns[ti];
        if tr.is_backchannel || tr.seq.is_empty() {
            utils.push(0);
            continue;
        }
        weights_buf.clear();
        for &(ex_id, st_id) in &tr.seq {
            let w = if let Some(&ic) = exact_ic.get(&ex_id) {
                ic.saturating_sub(MU_BG_Q16)
            } else if let Some(&ic) = stem_ic.get(&st_id) {
                ic.saturating_sub(MU_BG_Q16)
            } else {
                -MU_BG_Q16
            };
            weights_buf.push(w);
        }
        let (mss_q16, _s, _e) = ruzzo_tompa_mss_q16(&weights_buf);
        // Karlin-Altschul excursion length normalization: M*(t) - 0.5 * log2(L_t + 1)
        let len_pen = int_log2_q16((tr.seq.len() as u64) + 1) >> 1;
        let ka_q16 = mss_q16.saturating_sub(len_pen).max(0);

        // Role & interrogative calibration: questions cannot beat substantive declarative spikes.
        let mut eff_ka = if tr.is_question {
            ka_q16 / 2
        } else {
            ka_q16
        };
        if ctx.user_role && tr.field != 0 {
            eff_ka = (eff_ka * 3) / 4;
        }

        let own_q16 = score_to_q16(ctx.t_own.get(ti).copied().unwrap_or(0.0));
        let util = (eff_ka.max(0) as u64).saturating_add((own_q16.max(0) as u64) >> 1);
        utils.push(util);
        turn_ka.push((ti, eff_ka, util));
    }

    let kappa = theil_concentration_q16(&utils);
    // Require genuine Theil inequality spike (`kappa >= 0.35`) so flat chatter sessions are untouched.
    if kappa < (Q16_ONE * 35) / 100 {
        return;
    }

    let Some(&(peak_ti, peak_ka, peak_util)) =
        turn_ka.iter().max_by_key(|&&(_, ka, u)| (u, ka))
    else {
        return;
    };
    if peak_ka <= Q16_ONE {
        return;
    }

    let head_ti = ctx.final_turn_indices[0];
    if head_ti == peak_ti {
        return;
    }

    // Only swap when `head_ti` is inside the same winning session `s0` (intra-session turn pinpointing!),
    // guaranteeing 0% session drift and 0% cross-session Top-5 eviction.
    if ctx.ix.turns[head_ti].session != s0 {
        return;
    }

    let head_util = turn_ka
        .iter()
        .find(|&&(ti, _, _)| ti == head_ti)
        .map(|&(_, _, u)| u)
        .unwrap_or(0);
    let head_ka = turn_ka
        .iter()
        .find(|&&(ti, _, _)| ti == head_ti)
        .map(|&(_, ka, _)| ka)
        .unwrap_or(0);

    let head_scene = score_to_q16(ctx.t_scene.get(head_ti).copied().unwrap_or(0.0));
    let peak_scene = score_to_q16(ctx.t_scene.get(peak_ti).copied().unwrap_or(0.0));
    // Never displace a temporal-anchored head on a temporal query with a non-temporal turn.
    if ctx.eff_it.temporal && ctx.ix.turns[head_ti].has_temporal && !ctx.ix.turns[peak_ti].has_temporal {
        return;
    }
    // Require true score tie (>= 96% of head scene) plus decisive KA + Theil margin (>= 1.50x).
    let scene_ok = head_scene <= 0 || peak_scene.saturating_mul(100) >= head_scene.saturating_mul(96);
    let strong_margin = scene_ok
        && peak_util.saturating_mul(100) >= head_util.saturating_mul(150)
        && peak_ka.saturating_mul(100) >= head_ka.saturating_mul(150);
    let head_is_defective = scene_ok
        && ctx.ix.turns[head_ti].is_question
        && !ctx.ix.turns[peak_ti].is_question;

    if !strong_margin && !head_is_defective {
        return;
    }

    if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == peak_ti) {
        if pos > 0 && pos < 5 {
            ctx.final_turn_indices.swap(0, pos);
        } else if pos >= 5 {
            ctx.final_turn_indices.swap(0, pos);
        }
    } else {
        // Same-session in-place upgrade: zero distinct-session witnesses evicted!
        ctx.final_turn_indices[0] = peak_ti;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ruzzo_tompa_isolates_buried_evidence_island() {
        // Long irrelevant prefix/suffix (-16384), buried 2-token high-IC island (+131072, +131072).
        let w = [
            -16_384, -16_384, -16_384, 131_072, -16_384, 131_072, -16_384, -16_384,
        ];
        let (best, s, e) = ruzzo_tompa_mss_q16(&w);
        assert_eq!(s, 3);
        assert_eq!(e, 6);
        assert_eq!(best, 131_072 * 2 - 16_384);
    }

    #[test]
    fn theil_concentration_separates_spike_from_uniform() {
        let uniform = [1000u64; 8];
        let spike = [10000u64, 0, 0, 0, 0, 0, 0, 0];
        let k_uni = theil_concentration_q16(&uniform);
        let k_spk = theil_concentration_q16(&spike);
        assert_eq!(k_uni, 0);
        assert!(k_spk >= (Q16_ONE * 90) / 100);
    }
}
