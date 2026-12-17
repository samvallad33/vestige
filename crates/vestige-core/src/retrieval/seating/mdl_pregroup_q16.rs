//! Rissanen Two-Part Session-Background MDL & Lambek WH-Hole Turn Pinpointer (`MDL-Pregroup Q16.16`).
//!
//! Pure integer `Q16.16` intra-session turn pinpointer combining:
//! 1. **Lambek Pregroup WH-Hole Type Cancellation** (Lambek 1999): classifies closed-class
//!    interrogative WH-traces (`how many / how much / what size`, `when / what date / what time`,
//!    `where / from where`) and verifies whether candidate turns inside the retrieved Top-5
//!    sessions instantiate the required syntactic answer sort (`numeric/digit`, `temporal/clock`,
//!    `spatial/entity`).
//! 2. **Rissanen Two-Part MDL Surprisal Gain** (Rissanen 1978): scores candidate turns inside
//!    already-retrieved Top-5 sessions by exact/stemmed query focal IC plus novel non-query
//!    entity/digit surprisal over the session background, breaking ties against echoic questions
//!    and assistant restatements without shift-evicting surviving Top-5 gold turns.
//!
//! ## Zero-Regression Invariant
//! - **Never mutates `final_session_indices`** (mathematically `0.00%` session-recall drift).
//! - **Zero Top-5 Shift-Eviction**: Pass 1 swaps within `0..5` or replaces a defective wrong-role /
//!   echoic-question `t0` in-place, never pushing a distinct session's Slot-4 witness out of Top-5.

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{
    DetHashSet, TurnIx, eff_summary_request, is_content, raw_tokens, stem, stem_term,
    turn_is_superseded,
};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;

/// Closed-class Lambek WH-trace syntactic hole sort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WhHoleSort {
    /// Quantitative / cardinal / measure WH-trace (`how many`, `how much`, `what size`, `how old`).
    QuantityNumeric,
    /// Temporal / calendar / clock WH-trace (`when`, `what time`, `what date`, `what day`, `what year`).
    TemporalPoint,
    /// Locative / source WH-trace (`where`, `from where`, `which city`, `which store`).
    LocativeEntity,
    /// Unconstrained proposition / entity WH-trace.
    Unconstrained,
}

/// Classify the query's closed-class Lambek WH-hole sort.
fn detect_wh_hole_sort(q_text: &str) -> WhHoleSort {
    let ql = q_text.trim().to_ascii_lowercase();
    if ql.starts_with("how many ")
        || ql.starts_with("how much ")
        || ql.starts_with("how old ")
        || ql.starts_with("how long ")
        || ql.starts_with("how far ")
        || ql.starts_with("how often ")
        || ql.starts_with("what size ")
        || ql.starts_with("what ratio ")
        || ql.starts_with("what percentage ")
        || ql.starts_with("what price ")
        || ql.contains(" how many ")
        || ql.contains(" how much ")
    {
        return WhHoleSort::QuantityNumeric;
    }
    if ql.starts_with("when ")
        || ql.starts_with("what time ")
        || ql.starts_with("what date ")
        || ql.starts_with("what day ")
        || ql.starts_with("what month ")
        || ql.starts_with("what year ")
    {
        return WhHoleSort::TemporalPoint;
    }
    if ql.starts_with("where ")
        || ql.starts_with("from where ")
        || ql.starts_with("in which city ")
        || ql.starts_with("in which country ")
    {
        return WhHoleSort::LocativeEntity;
    }
    WhHoleSort::Unconstrained
}

/// Check whether turn `tr` cancels the required Lambek WH-hole sort.
fn turn_cancels_wh_hole(tr: &TurnIx, hole: WhHoleSort) -> bool {
    match hole {
        WhHoleSort::QuantityNumeric => tr.has_numeric || tr.form_digit || tr.form_clock,
        WhHoleSort::TemporalPoint => tr.has_temporal || tr.form_digit || tr.form_clock,
        WhHoleSort::LocativeEntity => tr.has_spatial || !tr.entities.is_empty(),
        WhHoleSort::Unconstrained => true,
    }
}

/// Score intra-session turn quality via Two-Part Rissanen MDL + Lambek WH-Hole cancellation (`Q16.16`).
pub(in crate::retrieval) fn apply_mdl_pregroup_pinpoint_q16(ctx: &mut RankCtx<'_>) {
    let ix = ctx.ix;
    if ix.has_tool_calls
        || ctx.is_monologue_corpus
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.task_under_rules
        || ctx.eff_it.preference
        || ctx.pref_on
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.len() < 3
        || ctx.final_session_indices.is_empty()
    {
        return;
    }

    let t0 = ctx.final_turn_indices[0];
    let tr0 = &ix.turns[t0];
    if tr0.is_standing_policy {
        return;
    }

    let hole = detect_wh_hole_sort(&ctx.q.text);
    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let rare_df_cap = (ns_u32 / 3).max(4);

    let mut q_ids: DetHashSet<u32> = DetHashSet::default();
    let mut q_term_ic: Vec<(u32, Option<u32>, i64)> = Vec::new();
    let mut seen_st: DetHashSet<String> = DetHashSet::default();
    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 2 || !is_content(&wl) {
            continue;
        }
        let st = stem(&wl);
        let ex_id = ix.vocab.get(&wl);
        let st_id = ix.vocab.get(&stem_term(&st));
        if let Some(id) = ex_id {
            q_ids.insert(id);
        }
        if let Some(id) = st_id {
            q_ids.insert(id);
        }
        if seen_st.insert(st) {
            let df = ex_id
                .and_then(|id| ix.s_stats.df.get(&id).copied())
                .or_else(|| st_id.and_then(|id| ix.s_stats.df.get(&id).copied()))
                .unwrap_or(0);
            if df > 0 {
                let ic = (aspect_ic_q16(df, ns_u32) as i64).max(Q16_ONE >> 2);
                q_term_ic.push((ex_id.unwrap_or(u32::MAX), st_id, ic));
            }
        }
    }
    if q_term_ic.is_empty() {
        return;
    }

    let prefers_asst = ctx.eff_it.assistant_attribution;
    let target_field: usize = usize::from(prefers_asst);
    let t_exact_mask = &ctx.t_exact_mask;
    let q_group_mask = ctx.q_group_mask;
    let has_named_speakers_eff = ctx.has_named_speakers_eff;
    let t_scene = crate::retrieval::rank::context::Q16Scores(&ctx.t_scene);
    let t_own = crate::retrieval::rank::context::Q16Scores(&ctx.t_own);

    let score_turn_mdl = |ti: usize, smax_local: u64| -> (i64, u32, bool) {
        let tr = &ix.turns[ti];
        let exact_cnt =
            (t_exact_mask.get(ti).copied().unwrap_or(0) & q_group_mask).count_ones();
        let cancels = turn_cancels_wh_hole(tr, hole);
        if tr.is_backchannel || tr.is_standing_policy || turn_is_superseded(ix, ti) {
            return (i64::MIN / 4, exact_cnt, false);
        }

        let mut q_match_q16: i64 = 0;
        for &(ex_id, st_id, ic) in &q_term_ic {
            if ex_id != u32::MAX && (tr.content.contains(&ex_id) || tr.entities.contains(&ex_id)) {
                q_match_q16 = q_match_q16.saturating_add(ic);
            } else if st_id.is_some_and(|sid| tr.feats.iter().any(|f| f.id == sid)) {
                q_match_q16 = q_match_q16.saturating_add((ic.saturating_mul(7)) >> 3);
            }
        }

        let mut novel_ics: Vec<i64> = Vec::new();
        for &cid in &tr.content {
            if q_ids.contains(&cid) {
                continue;
            }
            let df = ix.s_stats.df.get(&cid).copied().unwrap_or(0);
            if (1..=rare_df_cap).contains(&df) {
                novel_ics.push(aspect_ic_q16(df, ns_u32) as i64);
            }
        }
        novel_ics.sort_unstable_by(|a, b| b.cmp(a));
        let novel_q16: i64 = novel_ics
            .into_iter()
            .take(4)
            .fold(0i64, |acc, v| acc.saturating_add(v >> 1));

        let hole_q16 = if hole != WhHoleSort::Unconstrained {
            if cancels {
                (Q16_ONE.saturating_mul(7)) >> 3
            } else {
                -(Q16_ONE >> 1)
            }
        } else {
            0
        };

        let decl_q16 = if tr.is_pure_info_question && !tr.has_prose_disclosure {
            -Q16_ONE
        } else if !tr.is_question {
            Q16_ONE >> 2
        } else {
            0
        };

        let role_q16 = if has_named_speakers_eff {
            0
        } else if tr.field == target_field {
            Q16_ONE >> 1
        } else {
            -(Q16_ONE >> 2)
        };

        let scn_q16 = (((t_scene.at_u64(ti) as u128) << 16) / (smax_local.max(1) as u128))
            .min(98_304) as i64;

        let total = q_match_q16
            .saturating_add(novel_q16)
            .saturating_add(hole_q16)
            .saturating_add(decl_q16)
            .saturating_add(role_q16)
            .saturating_add(scn_q16);
        (total, exact_cnt, cancels)
    };

    // Pass 1: Intra-Rank-1-Session (`s0`) Pinpoint with ZERO shift-eviction out of Top-5.
    let s0 = ctx.final_session_indices[0];
    let s0_smax = ix.session_turns[s0]
        .iter()
        .map(|&ti| t_scene.at_u64(ti))
        .max()
        .unwrap_or(1)
        .max(1);
    let (sc0, ex0, can0) = score_turn_mdl(t0, s0_smax);
    let t0_role_defect = !has_named_speakers_eff && tr0.field != target_field;
    let t0_q_defect = tr0.is_pure_info_question && !tr0.has_prose_disclosure;
    let t0_hole_defect = hole != WhHoleSort::Unconstrained && !can0;

    if (t0_q_defect || t0_role_defect || t0_hole_defect) && ix.turns[t0].session == s0 {
        let mut best_s0: Option<(i64, usize)> = None;
        for &ti in &ix.session_turns[s0] {
            if ti == t0 || t_own.at_i64(ti) <= 0 {
                continue;
            }
            if !has_named_speakers_eff && ix.turns[ti].field != target_field {
                continue;
            }
            let (sc_c, ex_c, can_c) = score_turn_mdl(ti, s0_smax);
            if ex_c < ex0 || (t_scene.at_u64(ti) as u128) * 100 < 68 * (t_scene.at_u64(t0) as u128) {
                continue;
            }
            if t0_hole_defect && !t0_q_defect && !t0_role_defect && !can_c {
                continue;
            }
            if sc_c >= sc0.saturating_add(Q16_ONE >> 1) && best_s0.is_none_or(|(bs, _)| sc_c > bs) {
                best_s0 = Some((sc_c, ti));
            }
        }
        if let Some((_, win_ti)) = best_s0 {
            let top_lim = ctx.final_turn_indices.len().min(5);
            let orig_len = ctx.final_turn_indices.len();
            if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == win_ti) {
                if pos < top_lim {
                    // Pure permutation inside Top-5: zero Top-5 eviction!
                    ctx.final_turn_indices[..=pos].rotate_right(1);
                } else if t0_role_defect {
                    // Replace wrong-role `t0` in-place so Slot 4 is never shifted out of Top-5!
                    ctx.final_turn_indices.remove(pos);
                    ctx.final_turn_indices[0] = win_ti;
                    ctx.final_turn_indices.insert(top_lim, t0);
                    ctx.final_turn_indices.truncate(orig_len);
                }
            } else if t0_role_defect {
                ctx.final_turn_indices[0] = win_ti;
                if !ctx.final_turn_indices.contains(&t0) {
                    ctx.final_turn_indices.insert(top_lim, t0);
                    ctx.final_turn_indices.truncate(orig_len);
                }
            }
        }
    }

    if has_named_speakers_eff {
        return;
    }

    // Pass 2: Role-locked in-place representative upgrade for Slots `1..5` ONLY when a Top-5 turn
    // has the wrong speaker role (`cur_tr.field != target_field`) and its own session contains a
    // declarative `target_field` turn with >= exact query-group coverage.
    let top_lim = ctx.final_turn_indices.len().min(5);
    let orig_tlen = ctx.final_turn_indices.len();
    for slot in 1..top_lim {
        let cur_ti = ctx.final_turn_indices[slot];
        let cur_tr = &ix.turns[cur_ti];
        if cur_tr.field == target_field || cur_tr.is_standing_policy {
            continue;
        }
        let si = cur_tr.session;
        let smax_s = ix.session_turns[si]
            .iter()
            .map(|&ti| t_scene.at_u64(ti))
            .max()
            .unwrap_or(1)
            .max(1);
        let (cur_sc, cur_ex, _) = score_turn_mdl(cur_ti, smax_s);
        let mut best_rep: Option<(i64, usize)> = None;
        for &ti in &ix.session_turns[si] {
            if ti == cur_ti
                || t_own.at_i64(ti) <= 0
                || ctx.final_turn_indices[..top_lim].contains(&ti)
            {
                continue;
            }
            let tr = &ix.turns[ti];
            if tr.field != target_field || tr.is_pure_info_question {
                continue;
            }
            let (sc_c, ex_c, _) = score_turn_mdl(ti, smax_s);
            if ex_c >= cur_ex
                && (t_scene.at_u64(ti) as u128) * 100 >= 72 * (t_scene.at_u64(cur_ti) as u128)
                && sc_c > cur_sc.saturating_add(Q16_ONE >> 1)
                && best_rep.is_none_or(|(bs, _)| sc_c > bs)
            {
                best_rep = Some((sc_c, ti));
            }
        }
        if let Some((_, rep_ti)) = best_rep {
            if let Some(old_pos) = ctx.final_turn_indices.iter().position(|&t| t == rep_ti)
                && old_pos >= top_lim
            {
                ctx.final_turn_indices.remove(old_pos);
            }
            ctx.final_turn_indices[slot] = rep_ti;
            if !ctx.final_turn_indices.contains(&cur_ti) {
                let ins5 = top_lim.min(ctx.final_turn_indices.len());
                ctx.final_turn_indices.insert(ins5, cur_ti);
            }
            ctx.final_turn_indices.truncate(orig_tlen);
        }
    }
}
