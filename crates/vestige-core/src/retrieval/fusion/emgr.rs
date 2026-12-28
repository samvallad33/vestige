//! EMGR speaker-coupling, QUEST DPBF Group Steiner with FlowReader bridge kernel, PM-2 Sainte-Laguë seat apportionment, xQuAD aspect diversification, and fast Cholesky greedy MAP Determinantal Point Process (DPP) fusion.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::aspect_coverage_q16::{aspect_ic_q16, isqrt_q16};
use crate::retrieval::fusion::kemeny_mrf::{ieee754_bits_to_q16, log2_u64_q16};
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::seating::revealed_preference_cone_q16::is_recommendation_request_query;
use crate::retrieval::{
    DetHashMap, DetHashSet, Index, QueryIntent, QueryPlan, c2_query_mentions_speaker,
    c2_speaker_conjoined, eff_summary_request, raw_tokens, stopwords, turn_is_superseded,
};

#[path = "emgr/dpp.rs"]
mod dpp;
#[path = "emgr/scores.rs"]
mod scores;
#[path = "emgr/select.rs"]
mod select;
#[path = "emgr/steiner.rs"]
mod steiner;
pub(in crate::retrieval) use dpp::*;
pub(in crate::retrieval) use scores::*;
pub(in crate::retrieval) use select::*;
use steiner::*;

/// Unit `1.0` in signed `Q16.16` fixed-point arithmetic (`2^16`).
pub(in crate::retrieval) const ONE: i64 = 65_536;

/// EMGR entity-score blend weight (`alpha = 0.30` in `Q16.16`).
const ALPHA_ENTITY_Q16: i64 = 19_661;
/// Complementary BM25 blend weight (`1 - alpha = 0.70` in `Q16.16`).
const ONE_MINUS_ALPHA_Q16: i64 = ONE - ALPHA_ENTITY_Q16;
/// Minimum normalized entity relevance threshold (`tau = 0.50` in `Q16.16`).
const TAU_ENTITY_Q16: i64 = ONE >> 1;
/// xQuAD diversification trade-off (`lambda = 0.50` in `Q16.16`).
const XQUAD_LAMBDA_Q16: i64 = ONE >> 1;
/// Maximum candidate turns considered by the Cholesky MAP DPP kernel.
const DPP_MAX_CANDS: usize = 40;
/// Minimum Cholesky pivot `d_j` in `Q16.16` (`~0.001`) before early stop.
const DPP_EPS_Q16: i64 = 64;
/// Maximum candidate sessions expanded into the local turn-entity graph.
const MAX_CAND_SESSIONS: usize = 10;
/// Maximum turn nodes in the local QUEST DPBF graph.
const STEINER_MAX_TURNS: usize = 160;
/// Maximum shared entity nodes in the local QUEST DPBF graph.
const STEINER_MAX_ENTS: usize = 128;
/// Maximum terminal aspect groups (`2^5 = 32` bitmask states).
const STEINER_MAX_GROUPS: usize = 5;
/// Exact bitmask state table width (`1 << STEINER_MAX_GROUPS`).
const STEINER_MASK_SLOTS: usize = 1 << STEINER_MAX_GROUPS;
/// Hard bound on DPBF priority-queue pops for sub-millisecond latency.
const STEINER_MAX_POPS: usize = 2_048;
/// Chronological `t <-> t+1` edge cost (`0.25` in `Q16.16`).
const STEINER_CHRONO_COST_Q16: i64 = 0x04000;
/// Question-to-answer adjacency-pair edge cost (`0.125` in `Q16.16`).
const STEINER_ADJ_PAIR_COST_Q16: i64 = 0x02000;
/// Cross-session entity bridge base cost (`0.50` in `Q16.16`).
const STEINER_BRIDGE_BASE_Q16: i64 = 0x08000;
/// Fallback session-hub edge cost (`1.50` in `Q16.16`).
const STEINER_SESSION_HUB_COST_Q16: i64 = ONE + 0x08000;
/// Declarative Steiner bridge turn boost (`+0.25` in `Q16.16`).
const STEINER_BOOST_Q16: i64 = ONE >> 2;
/// `log2(e)` in `Q16.16` (`round(1.44269504 * 65536)`).
const LOG2_E_Q16: i64 = 94_548;

const COUNTING_MARKERS: &[&str] = &[
    "how many",
    "different",
    "across",
    "total",
    "all",
    "both",
    "list",
    "altogether",
    "every time",
];

/// Stage 12 pipeline entry point applying EMGR speaker-coupled attribution, QUEST DPBF Group Steiner / xQuAD multi-hop bridging, PM-2 Sainte-Laguë seat apportionment, and Cholesky MAP DPP diversification over `RankCtx`.
pub(in crate::retrieval) fn apply_emgr_steiner_dpp_fusion(ctx: &mut RankCtx<'_>) {
    if ctx.ix.has_tool_calls
        || ctx.is_monologue_corpus
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.temporal
        || ctx.eff_it.sniper_when
        || eff_summary_request(&ctx.q.text)
        || ctx.implicit_disclosure_locked
        || ctx.torrens_locked_head
        || ctx.eff_it.task_under_rules
        || ctx.eff_it.preference
        || is_recommendation_request_query(&ctx.q.text, ctx.pref_on)
        || ctx.ns < 3
        || ctx.nt < 12
        || (!ctx.has_named_speakers_eff && ctx.ns <= 12)
        || ctx.final_turn_indices.len() < 5
        || ctx.final_session_indices.is_empty()
        || ctx.k < 5
    {
        return;
    }
    let q_raw_od = raw_tokens(&ctx.q.text);
    let q_refs_od: Vec<&str> = q_raw_od.iter().map(String::as_str).collect();
    if ctx.has_named_speakers_eff
        && crate::retrieval::lexical::speaker_translation_q16::is_open_domain_inferential_shape(
            &q_refs_od,
        )
    {
        return;
    }

    let top_n = ctx.k.min(5).min(ctx.final_turn_indices.len());
    let h0 = ctx.final_turn_indices[0];
    let h0_declarative = is_declarative_evidence(ctx.ix, h0, &ctx.q.text);
    let h0_full_cov = ctx.q_group_cnt > 0
        && (ctx.t_exact_mask.get(h0).copied().unwrap_or(0) & ctx.q_group_mask).count_ones()
            as usize
            >= ctx.q_group_cnt;
    let counting = is_counting_query(&ctx.q.text, &ctx.eff_it);
    let multi_hop = ctx.eff_it.multi_hop
        || (ctx.q_group_cnt >= 2
            && (ctx.ghostcurrent.open_circuit
                || !ctx.ghostcurrent.missing_query_groups.is_empty()));

    // Strictly gate EMGR / QUEST DPBF / PM-2 / Cholesky DPP to genuine multi-hop or counting queries (never disrupt calibrated single-hop / adversarial Top-5 slates).
    if !multi_hop && !counting {
        return;
    }

    // Check whether calibrated Top-3 already covers every query group; only fill Slots 3..=4 when there is an uncovered query aspect or a counting distinct-session deficit.
    let mut top3_cov_mask = 0u64;
    let mut top3_sessions: DetHashSet<usize> = DetHashSet::default();
    for &ti in ctx.final_turn_indices.iter().take(3) {
        top3_cov_mask |= ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask;
        top3_sessions.insert(ctx.ix.turns[ti].session);
    }
    let missing_mask = ctx.q_group_mask & !top3_cov_mask;
    if !counting && missing_mask == 0 && top3_sessions.len() >= 3 {
        return;
    }

    // Collect Top-10 candidate sessions from session head and Top-10 turn seats.
    let mut cand_sessions: Vec<usize> = Vec::with_capacity(MAX_CAND_SESSIONS);
    let mut seen_s: DetHashSet<usize> = DetHashSet::default();
    for &si in ctx.final_session_indices.iter().take(MAX_CAND_SESSIONS) {
        if seen_s.insert(si) {
            cand_sessions.push(si);
        }
    }
    for &ti in ctx.final_turn_indices.iter().take(MAX_CAND_SESSIONS) {
        if cand_sessions.len() >= MAX_CAND_SESSIONS {
            break;
        }
        let si = ctx.ix.turns[ti].session;
        if seen_s.insert(si) {
            cand_sessions.push(si);
        }
    }
    if cand_sessions.is_empty() {
        return;
    }

    let star_id = lowest_df_star_term(ctx.ix, &ctx.plan);
    let mut emgr_scored =
        compute_emgr_turn_scores(ctx.ix, &ctx.q.text, &ctx.plan, &ctx.t_scene, &cand_sessions);
    emgr_scored.retain(|&(ti, sc)| {
        sc > 0
            && is_declarative_evidence(ctx.ix, ti, &ctx.q.text)
            && !turn_is_superseded(ctx.ix, ti)
            && !is_discourse_closure_or_meta_echo(ctx.ix, ti, &ctx.q.text)
    });
    if emgr_scored.len() < 2 {
        return;
    }

    if multi_hop && !counting {
        let steiner_turns =
            extract_quest_steiner_turns(ctx.ix, &ctx.plan, &emgr_scored, &cand_sessions);
        if !steiner_turns.is_empty() {
            let steiner_set: DetHashSet<usize> = steiner_turns.into_iter().collect();
            for (ti, sc) in &mut emgr_scored {
                if steiner_set.contains(ti) {
                    *sc = sc.saturating_add(STEINER_BOOST_Q16);
                }
            }
            emgr_scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
    }

    let lock_slot0 = if h0_declarative { Some(h0) } else { None };
    let ranked_pool = if counting {
        let dpp_filtered = select_cholesky_dpp(ctx.ix, &emgr_scored, top_n.saturating_mul(3));
        let score_lookup: DetHashMap<usize, i64> = emgr_scored.iter().copied().collect();
        let mut by_sess: BTreeMap<usize, Vec<(usize, i64)>> = BTreeMap::new();
        for ti in dpp_filtered {
            let si = ctx.ix.turns[ti].session;
            by_sess
                .entry(si)
                .or_default()
                .push((ti, score_lookup.get(&ti).copied().unwrap_or(0)));
        }
        let sess_vec: Vec<(usize, Vec<(usize, i64)>)> = by_sess.into_iter().collect();
        select_pm2_sainte_lague(&sess_vec, top_n.saturating_mul(2))
    } else if !h0_full_cov {
        let xquad_pool = select_xquad_turns_q16(
            ctx.ix,
            &ctx.plan,
            &emgr_scored,
            top_n.saturating_mul(2),
            lock_slot0,
        );
        let score_lookup: DetHashMap<usize, i64> = emgr_scored.iter().copied().collect();
        let dpp_in: Vec<(usize, i64)> = xquad_pool
            .into_iter()
            .map(|ti| (ti, score_lookup.get(&ti).copied().unwrap_or(0)))
            .collect();
        select_cholesky_dpp(ctx.ix, &dpp_in, top_n.saturating_mul(2))
    } else {
        select_cholesky_dpp(ctx.ix, &emgr_scored, top_n.saturating_mul(2))
    };

    // Protect calibrated Slots 0..=3 everywhere (preserving multi-session & named-speaker Top-4), plus any Slot 4 declarative turn carrying `star_id`.
    let protect_slots = 4usize.min(top_n);
    let mut selected: Vec<usize> = ctx
        .final_turn_indices
        .iter()
        .take(protect_slots)
        .copied()
        .collect();
    if let Some(sid) = star_id {
        for &old_ti in ctx
            .final_turn_indices
            .iter()
            .skip(protect_slots)
            .take(top_n.saturating_sub(protect_slots))
        {
            if is_declarative_evidence(ctx.ix, old_ti, &ctx.q.text)
                && turn_has_term(ctx.ix, old_ti, sid)
                && !selected.contains(&old_ti)
            {
                selected.push(old_ti);
            }
        }
    }
    let mut used_sessions: BTreeSet<usize> = selected
        .iter()
        .map(|&ti| ctx.ix.turns[ti].session)
        .collect();
    let mut cur_cov = 0u64;
    for &ti in &selected {
        cur_cov |= ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask;
    }

    let max_add = top_n.saturating_sub(selected.len()).min(1);
    let mut added = 0usize;
    for ti in ranked_pool {
        if selected.len() >= top_n || added >= max_add {
            break;
        }
        if selected.contains(&ti) {
            continue;
        }
        let si = ctx.ix.turns[ti].session;
        let t_mask = ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask;
        let adds_missing = (t_mask & (ctx.q_group_mask & !cur_cov)) != 0;
        let adds_new_sess = !used_sessions.contains(&si);
        let qualifies = if ctx.has_named_speakers_eff {
            adds_missing && adds_new_sess
        } else {
            (counting && adds_new_sess && t_mask != 0)
                || (multi_hop && (adds_missing || adds_new_sess))
        };
        if qualifies {
            selected.push(ti);
            used_sessions.insert(si);
            cur_cov |= t_mask;
            added += 1;
        }
    }

    if added == 0 {
        return;
    }
    for &old_ti in ctx.final_turn_indices.iter().skip(protect_slots) {
        if selected.len() >= top_n {
            break;
        }
        if !selected.contains(&old_ti) {
            selected.push(old_ti);
        }
    }

    splice_top_turns(&mut ctx.final_turn_indices, &selected, top_n);
    // Sync newly added session strictly into Slot 4 ONLY if it is not already in Top-5 and Slot 4 does not already cover a unique exact query group (protects calibrated Sessions 0..=3).
    let mut top5_s: Vec<usize> = ctx.final_session_indices.iter().take(4).copied().collect();
    let mut top4_s_cov = 0u64;
    for &si in &top5_s {
        top4_s_cov |= ctx.s_exact_mask.get(si).copied().unwrap_or(0) & ctx.q_group_mask;
    }
    let s4_unique_cov = ctx.final_session_indices.get(4).is_some_and(|&s4| {
        let m = ctx.s_exact_mask.get(s4).copied().unwrap_or(0) & ctx.q_group_mask;
        (m & !top4_s_cov) != 0
    });
    if !s4_unique_cov {
        for &ti in selected.iter().skip(4) {
            if top5_s.len() >= top_n {
                break;
            }
            let si = ctx.ix.turns[ti].session;
            if !top5_s.contains(&si) {
                top5_s.push(si);
            }
        }
    }
    for &old_si in ctx.final_session_indices.iter().skip(4) {
        if top5_s.len() >= top_n {
            break;
        }
        if !top5_s.contains(&old_si) {
            top5_s.push(old_si);
        }
    }
    let orig_s_len = ctx.final_session_indices.len();
    let mut final_s: Vec<usize> = Vec::with_capacity(orig_s_len);
    for si in top5_s {
        if !final_s.contains(&si) {
            final_s.push(si);
        }
    }
    for &si in &ctx.final_session_indices {
        if final_s.len() >= orig_s_len {
            break;
        }
        if !final_s.contains(&si) {
            final_s.push(si);
        }
    }
    ctx.final_session_indices = final_s;
}
