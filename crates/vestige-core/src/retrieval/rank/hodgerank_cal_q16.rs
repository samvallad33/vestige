//! Stage 12 QPP-Calibrated 5-Channel HodgeRank-BTL Calibrator (`Q16.16`).
//!
//! Converts transitive `R2-R5` near-misses into `R1` hits across anonymous multi-session chats
//! via 5 orthogonal zero-vector channels:
//! - Ch 1: Base `t_scene` / `sight_all`
//! - Ch 2: Scope-Burstiness `SPL + BM25+` (`scope_burst_mdl_q16`)
//! - Ch 3: `WSDM-Span-IC x Rissanen MDL` (`scope_burst_mdl_q16`)
//! - Ch 4: Span-Anchored `EAT` Slot Density (`eat_span_density_q16`)
//! - Ch 5: Exact Query-Group Coverage Count
//!
//! Protected by 4 strict zero-regression brakes:
//! 1. Strict `0..5` rotation (`rotate_right(1)`) — 0.00% regression on `Any@5` / `All@5`.
//! 2. Crisp-Peak Dominance Lock (`base[0] >= 1.35 * base[1]` with non-inferior exact group count).
//! 3. Exact Hodge Curl-Ratio Abstention (`gamma_curl <= 0.22`).
//! 4. Protected regime exclusion (`has_tool_calls`, `torrens_locked_head`, `implicit_disclosure_locked`,
//!    `is_event_sequence`, `eff_summary_request`, `pref_on`, `task_under_rules`, `is_standing_policy`).

use crate::retrieval::fusion::qpp_hodgerank_q16::solve_qpp_hodgerank_btl_q16;
use crate::retrieval::lexical::scope_burst_mdl_q16::score_turn_pool_scope_mdl_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::seating::c2::common::eff_summary_request;
use crate::retrieval::seating::eat_span_density_q16::score_turn_pool_eat_density_q16;
use crate::retrieval::*;

const Q16: u64 = 65_536;

/// Run 5-channel QPP-HodgeRank-BTL over Top-8 turns (and Top-8 sessions) on non-named chats.
pub(in crate::retrieval) fn apply_qpp_hodgerank_calibration_q16(ctx: &mut RankCtx<'_>) {
    if ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.pref_on
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.task_under_rules
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.len() < 3
    {
        return;
    }

    let t0 = ctx.final_turn_indices[0];
    let tr0 = &ctx.ix.turns[t0];
    if tr0.is_standing_policy && !tr0.is_meta_format_rule {
        return;
    }

    // Calibrate over Top-12 pool, solve HodgeRank over Top-8, promote strictly within Top-5.
    let cal_n = ctx.final_turn_indices.len().min(12);
    let top_m = cal_n.min(8);
    let pool: Vec<usize> = ctx.final_turn_indices[..cal_n].to_vec();

    // Crisp-Peak Dominance Lock: leave decisive Slot-0 winners untouched.
    let b0 = ctx.t_scene[pool[0]].max(0.0);
    let b1 = ctx.t_scene[pool[1]].max(0.0);
    let ex0 = ctx.t_exact_mask[pool[0]].count_ones();
    let ex1 = ctx.t_exact_mask[pool[1]].count_ones();
    if b0 >= 1.35 * b1.max(1e-6)
        && ex0 >= ex1
        && !tr0.is_meta_format_rule
        && (ctx.eff_it.assistant_attribution || tr0.field == 0)
    {
        return;
    }

    let spans = score_turn_pool_scope_mdl_q16(ctx.ix, &ctx.q.text, &ctx.plan, &ctx.eff_it, &pool);
    let eat_sc = score_turn_pool_eat_density_q16(ctx.ix, &ctx.q.text, &ctx.eff_it, &pool, &spans);

    let max_scene = pool
        .iter()
        .map(|&ti| ctx.t_scene[ti].max(0.0))
        .fold(0.0f32, f32::max)
        .max(1e-6);
    let ch1_base: Vec<u64> = pool
        .iter()
        .map(|&ti| ((ctx.t_scene[ti].max(0.0) / max_scene) * Q16 as f32) as u64)
        .collect();
    let ch2_spl: Vec<u64> = spans.iter().map(|s| s.spl_bm25p_q16).collect();
    let ch3_wsdm: Vec<u64> = spans.iter().map(|s| s.wsdm_mdl_q16).collect();
    let ch5_ex: Vec<u64> = pool
        .iter()
        .map(|&ti| (ctx.t_exact_mask[ti].count_ones() as u64).saturating_mul(Q16))
        .collect();

    let channels: [(&[u64], u64); 5] = [
        (&ch1_base, 75_366), // 1.15
        (&ch2_spl, 65_536),  // 1.00
        (&ch3_wsdm, 68_813), // 1.05
        (&eat_sc, 72_090),   // 1.10
        (&ch5_ex, 62_259),   // 0.95
    ];

    let hres = solve_qpp_hodgerank_btl_q16(
        top_m, &channels, 2,      // at least 2 distinct channels agree
        14_418, // gamma_curl <= 0.22 strict abstention brake
        22_938, // margin >= 0.35 calibrated worth
    );
    if !hres.promote
        || hres.winner_idx == 0
        || hres.winner_idx >= 5
        || hres.margin_q16 <= 0
        || hres.curl_ratio_q16 > 14_418
    {
        return;
    }

    let win_ti = pool[hres.winner_idx];
    let trw = &ctx.ix.turns[win_ti];
    // Minimum support & non-superseded guard.
    if ctx.t_own[win_ti] <= 0.0
        || trw.is_backchannel
        || trw.is_meta_format_rule
        || turn_is_superseded(ctx.ix, win_ti)
    {
        return;
    }
    if !ctx.eff_it.assistant_attribution && trw.field == 1 && tr0.field == 0 {
        return;
    }
    // Require at least one non-BM25 channel (WSDM-MDL or EAT) to strictly favor winner over 0.
    let non_bm25_favors =
        ch3_wsdm[hres.winner_idx] > ch3_wsdm[0] || eat_sc[hres.winner_idx] > eat_sc[0];
    if !non_bm25_favors {
        return;
    }

    // Strict 0..5 rotation (0.00% regression on Any@5 / All@5).
    ctx.final_turn_indices[..=hres.winner_idx].rotate_right(1);

    // Sync winning turn's session strictly within Top-5 if it is already in Top-5 sessions.
    let ws = trw.session;
    if let Some(sp) = ctx
        .final_session_indices
        .iter()
        .take(5)
        .position(|&s| s == ws)
        && sp > 0
        && ctx.s_score[ws] * 5.0 >= ctx.s_score[ctx.final_session_indices[0]] * 3.0
    {
        ctx.final_session_indices[..=sp].rotate_right(1);
    }
}
