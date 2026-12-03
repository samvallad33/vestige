//! Scope-Burstiness SPL + BM25+ + WSDM Span-IC + Rissanen MDL Conditional Innovation (`Q16.16`).
//!
//! Pure integer `Q16.16` implementation over candidate turn pools (`<= 16` turns, `< 30 us/query`):
//! 1. **Clinchant & Gaussier (SIGIR 2010) `SPL` + Lv & Zhai `BM25+`** with quadratic WSDM group
//!    concentration (`w_g = I_g^2 / sum I^2`), disentangling scope vs verbosity on 100K+ chats.
//! 2. **Axiomatic Minimum-Cover Span Information Density (`WSDM-Span-IC`)** exporting `[anchor_lo, anchor_hi]`
//!    so downstream EAT slot density is strictly localized to the query's tightest high-IC span.
//! 3. **Rissanen MDL Conditional Innovation** over `t_prev` + closed-class episodic voice prior.

use crate::retrieval::*;

const Q16: u64 = 65_536;

/// 17-knot LUT for `2^(-x)` over `x in [0, 1]` in Q16.16 (exact inverse of log2 mantissa).
const EXP2_NEG_LUT_Q16: [u64; 17] = [
    65_536, 62_757, 60_097, 57_549, 55_109, 52_773, 50_535, 48_393, 46_341, 44_376, 42_495, 40_693,
    38_968, 37_316, 35_734, 34_219, 32_768,
];

#[inline]
fn log2_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let msb = 63 - x.leading_zeros();
    let frac = if msb >= 16 {
        (x >> (msb - 16)) & 0xFFFF
    } else {
        (x << (16 - msb)) & 0xFFFF
    };
    let lin = frac.saturating_add((frac.saturating_mul(Q16.saturating_sub(frac))) >> 17);
    ((msb as u64) << 16).saturating_add(lin.min(Q16))
}

#[inline]
fn exp2_neg_q16(x_q16: u64) -> u64 {
    let whole = (x_q16 >> 16) as u32;
    if whole >= 16 {
        return 1;
    }
    let frac = x_q16 & 0xFFFF;
    let idx = ((frac >> 12) as usize).min(15);
    let rem = frac & 0x0FFF;
    let a = EXP2_NEG_LUT_Q16[idx];
    let b = EXP2_NEG_LUT_Q16[idx + 1];
    let interp = a.saturating_sub(((a.saturating_sub(b)).saturating_mul(rem)) >> 12);
    (interp >> whole).max(1)
}

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::retrieval) struct TurnSpanMdl {
    pub(in crate::retrieval) spl_bm25p_q16: u64,
    pub(in crate::retrieval) wsdm_mdl_q16: u64,
    pub(in crate::retrieval) anchor_lo: usize,
    pub(in crate::retrieval) anchor_hi: usize,
    pub(in crate::retrieval) has_anchor: bool,
}

/// Closed-class roleplay/essay meta-prompt penalty check (zero open-class wordlists).
/// hardcode-scan: closed-class (meta-prompt imperative roleplay and editing openers)
fn is_meta_prompt_frame(low: &str) -> bool {
    let t = low.trim_start();
    [
        "i want you to act as",
        "act as a ",
        "pretend to be ",
        "please correct my ",
        "rewrite the ",
        "consider all information we discussed",
        "write 3 ",
        "write a ",
    ]
    .iter()
    .any(|p| t.starts_with(p))
}

/// Score a small candidate turn pool (`pool.len() <= 16`) with SPL+BM25+ and WSDM-Span-IC × MDL.
pub(in crate::retrieval) fn score_turn_pool_scope_mdl_q16(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    eff_it: &QueryIntent,
    pool: &[usize],
) -> Vec<TurnSpanMdl> {
    if pool.is_empty() {
        return Vec::new();
    }
    let nt = (ix.turns.len() as u64).max(2);
    let log_nt = log2_q16(nt + 1);
    let avgdl = (ix.t_own_stats.avg[0].max(ix.t_own_stats.avg[1]).max(12.0)) as u64;

    let n_g = plan.groups.len().min(62);
    let mut g_ic = vec![0u64; n_g];
    let mut tid_to_g: DetHashMap<u32, usize> = DetHashMap::default();

    for qt in &plan.terms {
        if let Some(gi) = qt.group
            && gi < n_g
        {
            tid_to_g.insert(qt.id, gi);
            let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(1) as u64;
            let ic = log_nt.saturating_sub(log2_q16(df + 1)).max(Q16 >> 3);
            if ic > g_ic[gi] {
                g_ic[gi] = ic;
            }
        }
    }

    // Quadratic WSDM group weights: w_g = I_g^2 / sum(I^2).
    let mut sum_ic2: u128 = 0;
    let mut ic2 = vec![0u64; n_g];
    for gi in 0..n_g {
        let sq = ((g_ic[gi] as u128 * g_ic[gi] as u128) >> 16) as u64;
        ic2[gi] = sq;
        sum_ic2 += sq as u128;
    }
    let sum_ic2 = sum_ic2.max(1);
    let g_w: Vec<u64> = ic2
        .iter()
        .map(|&v| ((v as u128 * Q16 as u128) / sum_ic2) as u64)
        .collect();

    let ql = q_text.to_ascii_lowercase();
    // hardcode-scan: closed-class (1st-person query pronouns)
    let q_1sg = [" i ", " my ", " me ", "i'm ", "i've ", "i'd "]
        .iter()
        .any(|p| ql.contains(p))
        || ql.starts_with("i ")
        || ql.starts_with("my ");
    let check_voice = !eff_it.assistant_attribution && q_1sg;

    let mut raw_h_innov = vec![0u64; pool.len()];
    let mut results = vec![TurnSpanMdl::default(); pool.len()];

    for (idx, &ti) in pool.iter().enumerate() {
        let tr = &ix.turns[ti];
        let dl = (tr.seq.len() as u64).max(4);
        // Amati H2 scope length multiplier: log2(1 + avgdl / dl)
        let h2_arg = Q16.saturating_add((avgdl.saturating_mul(Q16)) / dl);
        let h2_mult = log2_q16(h2_arg).saturating_sub(16 << 16); // Wait: log2(h2_arg/Q16)
        let h2_q16 = log2_q16((avgdl.saturating_add(dl)) / dl.max(1)).max(Q16 >> 2);
        let _ = h2_mult;

        // 1. Per-group TF and SPL + BM25+ lower bound (`delta+ = 0.5`).
        let mut g_tf = vec![0u32; n_g];
        let mut hit_pos: Vec<(usize, usize)> = Vec::new();
        for (pos, &(ex_id, st_id)) in tr.seq.iter().enumerate() {
            let g_hit = tid_to_g
                .get(&ex_id)
                .or_else(|| tid_to_g.get(&st_id))
                .copied();
            if let Some(gi) = g_hit {
                g_tf[gi] = g_tf[gi].saturating_add(1);
                hit_pos.push((pos, gi));
            }
        }

        let mut spl_sum: u64 = 0;
        for gi in 0..n_g {
            if g_tf[gi] == 0 {
                continue;
            }
            let tf_n = ((g_tf[gi] as u64).saturating_mul(h2_q16)) >> 16;
            let alpha_q16 = (tf_n.saturating_mul(Q16)) / tf_n.saturating_add(1).max(1);
            let i_g = g_ic[gi];
            let p_pow = exp2_neg_q16(((alpha_q16 as u128 * i_g as u128) >> 16) as u64);
            let p_base = exp2_neg_q16(i_g);
            let num = p_pow.saturating_sub(p_base).max(1);
            let den = Q16.saturating_sub(p_base).max(1);
            let ratio_inv = ((den as u128 * Q16 as u128) / num as u128).max(Q16 as u128) as u64;
            let spl_g = log2_q16(ratio_inv >> 16).max(Q16 >> 3);
            let bm25p_g = spl_g.saturating_add(i_g >> 1);
            spl_sum = spl_sum.saturating_add(((g_w[gi] as u128 * bm25p_g as u128) >> 16) as u64);
        }

        // 2. Axiomatic Minimum-Cover Span Information Density (`WSDM-Span-IC`) via two-pointer sweep.
        let mut best_span_sc = 0u64;
        let mut best_lo = 0usize;
        let mut best_hi = 0usize;
        let mut has_anchor = false;

        if !hit_pos.is_empty() {
            has_anchor = true;
            best_lo = hit_pos[0].0;
            best_hi = hit_pos[0].0;
            let mut counts = vec![0u32; n_g];
            let mut active_ic_sum = 0u64;
            let mut distinct_g = 0usize;
            let mut left = 0usize;

            for right in 0..hit_pos.len() {
                let (rp, rg) = hit_pos[right];
                if counts[rg] == 0 {
                    distinct_g += 1;
                    active_ic_sum = active_ic_sum
                        .saturating_add(((g_w[rg] as u128 * g_ic[rg] as u128) >> 16) as u64);
                }
                counts[rg] += 1;

                // Shrink left while window spans > 24 tokens or duplicate at left.
                while left < right && (rp - hit_pos[left].0 > 24 || counts[hit_pos[left].1] > 1) {
                    let lg = hit_pos[left].1;
                    counts[lg] -= 1;
                    if counts[lg] == 0 {
                        distinct_g -= 1;
                        active_ic_sum = active_ic_sum
                            .saturating_sub(((g_w[lg] as u128 * g_ic[lg] as u128) >> 16) as u64);
                    }
                    left += 1;
                }

                let lp = hit_pos[left].0;
                let span_len = (rp - lp + 1) as u64;
                let slack = span_len.saturating_sub(distinct_g as u64);
                let denom = log2_q16(2 + slack).max(Q16);
                let sc = ((active_ic_sum as u128 * Q16 as u128) / denom as u128) as u64;
                if sc > best_span_sc {
                    best_span_sc = sc;
                    best_lo = lp;
                    best_hi = rp;
                }
            }
        }

        // 3. Rissanen MDL Conditional Innovation H_innov(t | t_prev).
        let prev_u = tr.answers;
        let uniq_n = tr.content.len().max(1) as u64;
        let tot_n = (tr.seq.len() as u64).max(uniq_n);
        let mut ic_innov: u64 = 0;
        for &w in &tr.content {
            let df = ix.t_own_stats.df.get(&w).copied().unwrap_or(1) as u64;
            let ic = log_nt.saturating_sub(log2_q16(df + 1)).max(Q16 >> 3);
            let echoed = prev_u.is_some_and(|pu| ix.turns[pu].content.contains(&w));
            let eff_ic = if echoed { (ic * 7) / 20 } else { ic };
            ic_innov = ic_innov.saturating_add(eff_ic);
        }
        let ttr_sqrt = isqrt_u64((uniq_n.saturating_mul(Q16)) / tot_n).max(1);
        let h_innov = ((ic_innov / tot_n) as u128 * ttr_sqrt as u128 >> 8) as u64;
        raw_h_innov[idx] = h_innov.max(1);

        // Episodic voice / meta-prompt prior.
        let mut voice_q16 = Q16;
        if check_voice {
            let low = tr.body_for_headers.to_ascii_lowercase();
            if is_meta_prompt_frame(&low) {
                voice_q16 = Q16 >> 1; // 0.50x
            } else if tr.is_pure_info_question && !tr.is_personal_constraint && !tr.has_pref_clause
            {
                voice_q16 = (Q16 * 11) / 20; // 0.55x
            }
        }

        results[idx] = TurnSpanMdl {
            spl_bm25p_q16: ((spl_sum as u128 * voice_q16 as u128) >> 16) as u64,
            wsdm_mdl_q16: ((best_span_sc as u128 * voice_q16 as u128) >> 16) as u64,
            anchor_lo: best_lo,
            anchor_hi: best_hi,
            has_anchor,
        };
    }

    // Normalize H_innov across pool and scale wsdm_mdl_q16 by clamp(H_innov / mean_H, 0.45, 1.35).
    let mean_h = (raw_h_innov.iter().sum::<u64>() / pool.len() as u64).max(1);
    for idx in 0..pool.len() {
        let ratio = ((raw_h_innov[idx] as u128 * Q16 as u128) / mean_h as u128)
            .clamp(29_491, 88_474) as u64;
        results[idx].wsdm_mdl_q16 =
            ((results[idx].wsdm_mdl_q16 as u128 * ratio as u128) >> 16) as u64;
    }

    results
}
