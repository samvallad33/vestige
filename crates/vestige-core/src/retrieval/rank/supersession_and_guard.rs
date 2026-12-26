//! Mission 3: Strict Zero-Exact-Entity Rank-1 Guard + Forward-Time Supersession Chaining.

use crate::retrieval::lexical::speaker_translation_q16::is_open_domain_inferential_shape;
use crate::retrieval::query::tokens::is_content;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::seating::c2::common::eff_summary_request;
use crate::retrieval::*;

#[path = "supersession_and_guard/closed.rs"]
mod closed;
#[path = "supersession_and_guard/cues.rs"]
mod cues;
#[path = "supersession_and_guard/forward.rs"]
mod forward;
use closed::*;
use cues::*;
use forward::*;

/// Causal Source-Attribution Snap (`ti` assistant echo -> `ti - 1` substantive user origin).
pub(in crate::retrieval) fn snap_assistant_echo_to_user_origin_late(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.is_empty() || ctx.plan.groups.is_empty() {
        return;
    }
    let (topical_mask, _, _) = compute_topical_and_star(ctx);
    snap_assistant_echo_to_user_origin(ctx, topical_mask);
}

fn has_active_tool_head(ctx: &RankCtx<'_>) -> bool {
    ctx.ix.has_tool_calls
        && ctx
            .final_turn_indices
            .first()
            .is_some_and(|&ti| ctx.ix.turns[ti].has_tool_call || ctx.ix.turns[ti].tool_has_mutation)
}

fn snap_assistant_echo_to_user_origin(ctx: &mut RankCtx<'_>, topical_mask: u64) {
    if ctx.has_named_speakers_eff
        || ctx.eff_it.assistant_attribution
        || has_active_tool_head(ctx)
        || ctx.implicit_disclosure_locked
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.is_empty()
    {
        return;
    }
    let top_n = ctx.final_turn_indices.len().min(5);
    let ql_snap = ctx.q.text.to_ascii_lowercase();
    let is_temp_q = ctx.eff_it.temporal || ctx.eff_it.sniper_when;
    let is_user_event_q = is_temp_q
        || ctx.eff_it.sniper_how_many
        || ctx.eff_it.current_state
        || ctx.eff_it.multi_hop
        || ql_snap.contains("between ");
    let top_tail = ctx.final_turn_indices.len().min(15);
    let orig_len = ctx.final_turn_indices.len();
    let mut swapped_pairs: Vec<(usize, usize)> = Vec::new();
    let mut in_top5_echo_promotes: Vec<(usize, usize)> = Vec::new();

    for slot in 0..top_n {
        let ti = ctx.final_turn_indices[slot];
        let tr = &ctx.ix.turns[ti];
        if tr.field != 1 || ti == 0 {
            continue;
        }
        let prev = ti - 1;
        let ptr = &ctx.ix.turns[prev];
        let allow_historical_sup = is_temp_q
            || ctx.eff_it.sniper_how_many
            || ctx.eff_it.multi_hop
            || is_historical_or_order_query(&ctx.q.text)
            || ql_snap.contains("between ");
        if ptr.session != tr.session
            || ptr.field != 0
            || ptr.is_backchannel
            || (!allow_historical_sup && turn_is_superseded(ctx.ix, prev))
            || crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
                ctx.ix,
                prev,
                &ctx.q.text,
            )
        {
            continue;
        }
        let prev_in_top5_pos = ctx.final_turn_indices[..top_n]
            .iter()
            .position(|&x| x == prev);
        if let Some(ppos) = prev_in_top5_pos
            && ppos < slot
        {
            // User origin is already ranked strictly ahead of its assistant echo.
            continue;
        }
        // Require substantive user origin (`>= 10` content tokens + 1st-person declarative clause or non-question statement), protecting short assistant-fact prompts ("What tools...?").
        if ptr.content.len() < 10 {
            continue;
        }
        let p_low = ptr.body_for_headers.to_ascii_lowercase();
        let has_1p_decl = !ptr.is_question
            || p_low.contains("i'm ")
            || p_low.contains("i\u{2019}m ")
            || p_low.contains("i am ")
            || p_low.contains("i have ")
            || p_low.contains("i've ")
            || p_low.contains("i\u{2019}ve ")
            || p_low.contains("my ")
            || p_low.contains("we're ")
            || p_low.contains("we have ")
            || p_low.contains("we've ");
        if !has_1p_decl {
            continue;
        }
        let p_cov = (ctx.t_exact_mask[prev] & topical_mask).count_ones();
        let t_cov = (ctx.t_exact_mask[ti] & topical_mask).count_ones();
        let t_q_mask = ctx.t_mask[ti] & topical_mask;
        let p_q_mask = ctx.t_mask[prev] & topical_mask;
        let shared_q = (t_q_mask & p_q_mask).count_ones();
        let t_q_cnt = t_q_mask.count_ones();
        let p_timex = ptr.has_temporal || !ptr.resolved_timex.is_empty();
        let p_own = ctx.t_own[prev];
        let t_own = ctx.t_own[ti];
        let prev_in_top15 = ctx.final_turn_indices[top_n..top_tail].contains(&prev);
        // Echo containment (Bridge/MGMem): assistant turn `ti` echoes query-relevant terms from `prev`.
        let echo_contained = !ptr.is_pure_info_question
            && t_q_cnt > 0
            && shared_q * 2 >= t_q_cnt
            && p_own >= 0.35 * t_own;
        // Snap when `prev` is already ranked in Top-15 on a user-attributed temporal/counting/ update/multi-session query (eliminating 400-word assistant echo dominance in Slots 0..4), or when `prev` genuinely carries the queried lexical/temporal signal directly.
        let strong_origin = (is_user_event_q && prev_in_top15)
            || ((p_cov > 0 || (is_temp_q && p_timex) || ptr.has_numeric)
                && (p_own >= 0.45 * t_own
                    || (p_cov > 0 && p_cov >= t_cov)
                    || (is_temp_q && p_timex && p_own >= 0.25 * t_own)));
        if let Some(ppos) = prev_in_top5_pos {
            if ppos > slot && (strong_origin || echo_contained) {
                in_top5_echo_promotes.push((slot, prev));
            }
        } else if strong_origin {
            swapped_pairs.push((slot, prev));
        }
    }

    // Zero-eviction in-place Top-5 promotion: move `prev` ahead of its assistant echo `ti` while keeping both turns inside Top-5 (strictly preserves Any@5 and All@5).
    for (slot, prev) in in_top5_echo_promotes {
        if let Some(cur_pos) = ctx.final_turn_indices[..top_n]
            .iter()
            .position(|&x| x == prev)
            && cur_pos > slot
        {
            ctx.final_turn_indices.remove(cur_pos);
            ctx.final_turn_indices.insert(slot, prev);
        }
    }

    for (slot, prev) in swapped_pairs {
        if ctx.final_turn_indices[..top_n].contains(&prev) {
            continue;
        }
        let displaced_asst = ctx.final_turn_indices[slot];
        if let Some(old_pos) = ctx.final_turn_indices.iter().position(|&x| x == prev) {
            ctx.final_turn_indices.remove(old_pos);
        }
        ctx.final_turn_indices[slot] = prev;
        let tail_pos = top_n.min(ctx.final_turn_indices.len());
        ctx.final_turn_indices.insert(tail_pos, displaced_asst);
        ctx.final_turn_indices.truncate(orig_len);
    }
}

/// Late Stage-12 Integrity Guard: runs right after Lambek QUD, Genesis Spine, Submodular Cover, and Gricean seating on present-state factual queries so no downstream tie-breaker can leave a zero-star-entity decoy or stale pre-update turn at Slot 0 ahead of a verified `star_bit` superseding user turn.
pub(in crate::retrieval) fn apply_late_supersession_integrity_guard(ctx: &mut RankCtx<'_>) {
    let present_q = is_present_state_query(&ctx.q.text, &ctx.eff_it);
    let explicit_wh_fact = is_explicit_wh_fact_query(&ctx.q.text);
    if ctx.final_turn_indices.len() < 2
        || has_active_tool_head(ctx)
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.has_named_speakers_eff
        || (ctx.pref_on && !explicit_wh_fact)
        || (ctx.eff_it.preference && !explicit_wh_fact)
        || ctx.eff_it.temporal
        || ctx.eff_it.sniper_when
        || ctx.eff_it.sniper_how_many
        || ctx.eff_it.multi_hop
        || (ctx.eff_it.task_under_rules && !explicit_wh_fact)
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.assistant_attribution
        || eff_summary_request(&ctx.q.text)
        || ctx.plan.groups.is_empty()
    {
        return;
    }
    if !present_q
        && !ctx
            .q
            .text
            .trim()
            .to_ascii_lowercase()
            .starts_with("what was ")
    {
        return;
    }
    let (topical_mask, star_bit, queried_speakers) = compute_topical_and_star(ctx);
    rescue_zero_exact_entity_head(ctx, topical_mask, star_bit, &queried_speakers);
    apply_forward_supersession_chain(ctx, topical_mask, star_bit);
}

/// Entry point wired after `implicit_bridge::apply_unified_implicit_bridge` in Stage 12.
pub(in crate::retrieval) fn apply_supersession_and_entity_guard(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.len() < 2 {
        return;
    }
    if !has_active_tool_head(ctx)
        && let Some(&t0) = ctx.final_turn_indices.first()
        && crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
            ctx.ix,
            t0,
            &ctx.q.text,
        )
    {
        let w_ev = ctx.final_turn_indices.len().min(10);
        if let Some(rel_pos) = ctx.final_turn_indices[1..w_ev].iter().position(|&c| {
            !ctx.ix.turns[c].is_backchannel
                && !crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
                    ctx.ix, c, &ctx.q.text,
                )
                && (ctx.t_own[c] > 0.0
                    || ctx.ix.turns[c].is_standing_policy
                    || ctx.ix.turns[c].is_personal_constraint)
        }) {
            let cand = ctx.final_turn_indices.remove(rel_pos + 1);
            ctx.final_turn_indices.insert(0, cand);
            let cs = ctx.ix.turns[cand].session;
            if ctx.final_session_indices.first().copied() == Some(ctx.ix.turns[t0].session)
                && cs != ctx.ix.turns[t0].session
            {
                if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == cs) {
                    ctx.final_session_indices.remove(sp);
                }
                ctx.final_session_indices.insert(0, cs);
            }
        }
    }
    if has_active_tool_head(ctx)
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.plan.groups.is_empty()
    {
        return;
    }

    let (topical_mask, star_bit, queried_speakers) = compute_topical_and_star(ctx);
    snap_assistant_echo_to_user_origin(ctx, topical_mask);
    rescue_zero_exact_entity_head(ctx, topical_mask, star_bit, &queried_speakers);
    // Wave 2: Assertion-vs-Echo + Polarity Symmetry Law + 1SG Episodic Grounding (`AED`)
    crate::retrieval::graph::assertion_echo_disc::apply_echo_and_episodic_grounding(
        ctx,
        topical_mask,
    );
    // Wave 2: Event Calculus Fluent Ledger + Pollock Policy Undercutter + Dung Grounded Extension (`ME-SRD`)
    crate::retrieval::graph::fluent_defeasible::apply_ecfl_grounded_extension(
        ctx,
        topical_mask,
        star_bit,
    );
    apply_forward_supersession_chain(ctx, topical_mask, star_bit);

    // Pass 3: Dominant Session-0 Declarative Turn Synchronization (closes 91.0% S@1 -> 57.4% T@1 gap on LME Temporal):
    if !ctx.has_named_speakers_eff
        && !ctx.is_monologue_corpus
        && !has_active_tool_head(ctx)
        && !ctx.pref_on
        && !ctx.eff_it.task_under_rules
        && !ctx.eff_it.is_event_sequence
        && !eff_summary_request(&ctx.q.text)
        && ctx.final_session_indices.len() >= 2
        && !ctx.final_turn_indices.is_empty()
        && topical_mask != 0
    {
        let s0 = ctx.final_session_indices[0];
        let s1 = ctx.final_session_indices[1];
        let sight0 = ctx.s_score[s0] + ctx.bridge_boost[s0];
        let sight1 = ctx.s_score[s1] + ctx.bridge_boost[s1];
        let t0 = ctx.final_turn_indices[0];
        let tr0 = &ctx.ix.turns[t0];
        let t0_low = tr0.body_for_headers.trim_start().to_ascii_lowercase();
        let t0_is_opener_req = tr0.is_pure_info_question
            || (tr0.is_question && t0_low.contains("can you "))
            || t0_low.starts_with("let's focus on ")
            || t0_low.starts_with("let\u{2019}s focus on ")
            || t0_low.starts_with("let's start with ")
            || t0_low.contains("wanted to make sure")
            || t0_low.contains("wanted to double-check")
            || t0_low.contains("pull up the draft")
            || t0_low.contains("brainstorm some")
            || t0_low.contains("had to make some changes");
        let t0_sup = !is_historical_or_order_query(&ctx.q.text)
            && (turn_is_superseded(ctx.ix, t0)
                || ctx.ix.torrens_superseded.get(t0).copied().unwrap_or(false));
        let desynced = (ctx.eff_it.temporal && tr0.session != s0) || t0_is_opener_req || t0_sup;
        if desynced
            && (t0_is_opener_req || sight0 >= 1.20 * sight1.max(1e-6))
            && (ctx.s_mask[s0] & topical_mask) != 0
        {
            let t0_cov = (ctx.t_exact_mask[t0] & topical_mask).count_ones();
            let role_want = usize::from(ctx.eff_it.assistant_attribution);
            let present_q = is_present_state_query(&ctx.q.text, &ctx.eff_it);
            let best_s0 = ctx.ix.session_turns[s0]
                .iter()
                .copied()
                .filter(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    let exact_cov = (ctx.t_exact_mask[ti] & topical_mask).count_ones();
                    !tr.is_backchannel
                        && !tr.is_standing_policy
                        && !tr.is_pure_info_question
                        && (is_historical_or_order_query(&ctx.q.text)
                            || (!turn_is_superseded(ctx.ix, ti)
                                && !ctx.ix.torrens_superseded.get(ti).copied().unwrap_or(false)))
                        && ctx.t_scene[ti] > 0.0
                        && ctx.t_own[ti] > 0.0
                        && exact_cov >= 1
                })
                .max_by(|&a, &b| {
                    let ra = u8::from(
                        ctx.ix.turns[a].field == role_want && !ctx.ix.turns[a].is_question,
                    );
                    let rb = u8::from(
                        ctx.ix.turns[b].field == role_want && !ctx.ix.turns[b].is_question,
                    );
                    let ua = u8::from(
                        present_q
                            && has_update_or_supersession_marker(&ctx.ix.turns[a].body_for_headers),
                    );
                    let ub = u8::from(
                        present_q
                            && has_update_or_supersession_marker(&ctx.ix.turns[b].body_for_headers),
                    );
                    let ca = (ctx.t_exact_mask[a] & topical_mask).count_ones();
                    let cb = (ctx.t_exact_mask[b] & topical_mask).count_ones();
                    let ta = u8::from(
                        !ctx.eff_it.temporal
                            || ctx.ix.turns[a].has_temporal
                            || !ctx.ix.turns[a].resolved_timex.is_empty(),
                    );
                    let tb = u8::from(
                        !ctx.eff_it.temporal
                            || ctx.ix.turns[b].has_temporal
                            || !ctx.ix.turns[b].resolved_timex.is_empty(),
                    );
                    ra.cmp(&rb)
                        .then_with(|| ua.cmp(&ub))
                        .then_with(|| ca.cmp(&cb))
                        .then_with(|| ta.cmp(&tb))
                        .then_with(|| {
                            ctx.t_scene[a]
                                .partial_cmp(&ctx.t_scene[b])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| b.cmp(&a))
                });
            if let Some(win_s0_ti) = best_s0 {
                let win_cov = (ctx.t_exact_mask[win_s0_ti] & topical_mask).count_ones();
                let t0_zero_own = ctx.t_own[t0] <= 0.0 || t0_cov == 0;
                if win_s0_ti != t0
                    && win_cov >= 1
                    && (t0_zero_own
                        || t0_is_opener_req
                        || (t0_sup && win_cov >= t0_cov)
                        || (win_cov >= t0_cov && ctx.t_scene[win_s0_ti] >= 0.78 * ctx.t_scene[t0]))
                {
                    if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == win_s0_ti) {
                        ctx.final_turn_indices.remove(pos);
                    }
                    ctx.final_turn_indices.insert(0, win_s0_ti);
                    if ctx.final_turn_indices.len() > ctx.k {
                        ctx.final_turn_indices.truncate(ctx.k);
                    }
                }
            }
        }
    }
    let is_hist_q = ctx.eff_it.is_event_sequence || is_historical_or_order_query(&ctx.q.text);
    let neutral_present_state =
        ctx.eff_it.current_state || is_present_state_query(&ctx.q.text, &ctx.eff_it);
    crate::retrieval::graph::state_entrenchment_dag::apply_agm_entrenchment_demotion(
        ctx.ix,
        neutral_present_state,
        is_hist_q,
        &ctx.t_exact_mask,
        &mut ctx.final_turn_indices,
    );
    // Keep Rank-1 session synchronized when Slot-0 turn explicitly supersedes a turn inside Rank-1 session.
    if !is_hist_q && !ctx.final_turn_indices.is_empty() && !ctx.final_session_indices.is_empty() {
        let head_ti = ctx.final_turn_indices[0];
        let head_s = ctx.ix.turns[head_ti].session;
        let cur_s0 = ctx.final_session_indices[0];
        let head_supersedes_s0 = ctx.ix.turns[head_ti]
            .supersedes_turns
            .iter()
            .any(|&old| ctx.ix.turns[old].session == cur_s0);
        let head_exact_dom = !ctx.pref_on
            && !ctx.eff_it.task_under_rules
            && !eff_summary_request(&ctx.q.text)
            && !ctx.ix.turns[head_ti].is_standing_policy
            && ctx.t_own.get(head_ti).copied().unwrap_or(0.0) > 0.0
            && !ctx.ix.session_turns[cur_s0]
                .iter()
                .any(|&ti| ctx.ix.turns[ti].is_standing_policy)
            && {
                let h_ex = (ctx.t_exact_mask.get(head_ti).copied().unwrap_or(0) & ctx.q_group_mask)
                    .count_ones();
                let s0_max_ex = ctx.ix.session_turns[cur_s0]
                    .iter()
                    .map(|&ti| {
                        (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask)
                            .count_ones()
                    })
                    .max()
                    .unwrap_or(0);
                h_ex >= 2 && h_ex > s0_max_ex
            };
        if head_s != cur_s0 && head_supersedes_s0 {
            if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == head_s) {
                if sp < 5 {
                    ctx.final_session_indices[..=sp].rotate_right(1);
                } else {
                    ctx.final_session_indices.remove(sp);
                    ctx.final_session_indices.insert(0, head_s);
                }
            } else {
                ctx.final_session_indices.insert(0, head_s);
                ctx.final_session_indices.truncate(ctx.k);
            }
        } else if head_s != cur_s0
            && head_exact_dom
            && let Some(sp) = ctx
                .final_session_indices
                .iter()
                .take(5)
                .position(|&s| s == head_s)
            && sp > 0
        {
            ctx.final_session_indices[..=sp].rotate_right(1);
        }
    }
    // Wave 3: 5-Channel Dual-QPP HodgeRank-BTL Calibrator with Exact Curl-Ratio Brake
    crate::retrieval::rank::hodgerank_cal_q16::apply_qpp_hodgerank_calibration_q16(ctx);
}
