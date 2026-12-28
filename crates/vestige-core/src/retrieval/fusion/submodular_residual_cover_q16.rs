//! Breakthrough #6: Submodular Facility-Location, `#855` Open-Circuit Residual Peeling, Multi-Session Instance Cover & Maximum-Entropy Chronological Spine Stratifier (`Q16.16`).

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::graph::ghostcurrent_mdl_q16::GhostCurrentResult;
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::{
    DetHashSet, Index, QueryIntent, eff_summary_request, stopwords, turn_is_superseded,
};

#[path = "submodular_residual_cover_q16/strategies_q16.rs"]
mod strategies_q16;
use strategies_q16::*;

/// Fixed-point unit `1.0` in `Q16.16`.
pub(in crate::retrieval) const Q16_ONE: i64 = 65_536;

/// Submodular residual cover regime selected purely from closed-class query cues & `#855` state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum ResidualCoverRegime {
    /// Timeline, ordering, or full-span summarization -> evenly spaced chronological quantile spine.
    ChronologicalStratifiedSpine,
    /// Counting / total / exhaustive aggregation -> strict distinct-session instance cover.
    MultiSessionInstanceCover,
    /// Partial query coverage or `#855` open-circuit deficit -> residual facet + bridge-entity peeling.
    OpenCircuitBridgePeeling,
    /// Solved single-hop head -> strict no-op pass-through (0.00% regression guarantee).
    PassThrough,
}

/// Read-only inputs for [`apply_submodular_residual_cover_slices`].
pub(in crate::retrieval) struct SubmodularCoverInput<'a> {
    pub(in crate::retrieval) ix: &'a Index,
    pub(in crate::retrieval) query: &'a str,
    pub(in crate::retrieval) eff_it: &'a QueryIntent,
    pub(in crate::retrieval) ghostcurrent: &'a GhostCurrentResult,
    pub(in crate::retrieval) s_score: crate::retrieval::rank::context::Q16Scores<'a>,
    pub(in crate::retrieval) t_scene: crate::retrieval::rank::context::Q16Scores<'a>,
    pub(in crate::retrieval) t_exact_mask: &'a [u64],
    pub(in crate::retrieval) q_group_mask: u64,
    pub(in crate::retrieval) q_group_cnt: usize,
    pub(in crate::retrieval) k: usize,
}

/// Classify the submodular residual cover regime using strictly closed-class query structure and `#855` Open-Circuit Back-EMF telemetry.
pub(in crate::retrieval) fn detect_cover_regime(
    query: &str,
    eff_it: &QueryIntent,
    ghostcurrent: &GhostCurrentResult,
    q_group_cnt: usize,
    top0_exact_mask: u64,
    q_group_mask: u64,
) -> ResidualCoverRegime {
    let ql = query.trim().to_ascii_lowercase();

    // 1. Chronological ordering or multi-era summarization spine.
    if eff_it.is_event_sequence
        || eff_summary_request(query)
        || ql.contains("chronological")
        || ql.contains("what order")
        || ql.contains("which order")
        || ql.contains("order in which")
        || ql.contains("sequence of")
        || ql.contains("timeline of")
    {
        return ResidualCoverRegime::ChronologicalStratifiedSpine;
    }

    // 2. Multi-session counting / aggregation / exhaustive enumeration.
    if eff_it.sniper_how_many
        || ql.starts_with("how many ")
        || ql.contains(" how many ")
        || ql.contains("in total")
        || ql.contains("altogether")
        || ql.contains("every time ")
        || ql.starts_with("list all ")
        || ql.contains("total number of")
    {
        return ResidualCoverRegime::MultiSessionInstanceCover;
    }

    // 3. Open-Circuit Back-EMF (#855) with genuine uncovered query-group deficit at Slot 0. Never fire on generic `partial_cov` alone (single-hop queries routinely omit 1 non-focal term).
    let head0_cov = (top0_exact_mask & q_group_mask).count_ones() as usize;
    let partial_cov = q_group_cnt >= 2 && head0_cov < q_group_cnt;
    if partial_cov && (ghostcurrent.open_circuit || !ghostcurrent.missing_query_groups.is_empty()) {
        return ResidualCoverRegime::OpenCircuitBridgePeeling;
    }

    ResidualCoverRegime::PassThrough
}

/// Extract up to `max_bridges` rarest non-query entity/content token IDs from turn `h0` to serve as deterministic 2-hop multi-hop bridge keys.
fn extract_slot0_bridge_ids(
    ix: &Index,
    h0: usize,
    q_token_ids: &DetHashSet<u32>,
    max_bridges: usize,
) -> Vec<(u32, i64)> {
    let Some(tr) = ix.turns.get(h0) else {
        return Vec::new();
    };
    let ns_total = ix.session_turns.len().max(1);
    let sw = stopwords();

    let mut ranked: Vec<(bool, u32, u32, i64)> = Vec::new();
    for &cid in &tr.content {
        if q_token_ids.contains(&cid) {
            continue;
        }
        let Some(name) = ix.vocab.names.get(cid as usize) else {
            continue;
        };
        if name.len() < 3 || sw.contains(name.as_str()) {
            continue;
        }
        let df = ix.s_stats.df.get(&cid).copied().unwrap_or(1);
        // Reject ultra-common hubs (> 40% of sessions) when corpus has >= 4 sessions.
        if ns_total >= 4 && (df as usize).saturating_mul(5) > ns_total.saturating_mul(2) {
            continue;
        }
        let is_ent = tr.entities.contains(&cid);
        let ic = aspect_ic_q16(df, ns_total as u32).max(16_384) as i64;
        ranked.push((is_ent, df, cid, ic));
    }

    // Prefer named proper entities first, then lowest session DF (rarest bridge), deterministic ID tiebreak.
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked
        .into_iter()
        .take(max_bridges)
        .map(|(_, _, cid, ic)| (cid, ic))
        .collect()
}

/// Stateless slice entrypoint for [`apply_submodular_residual_cover`].
pub(in crate::retrieval) fn apply_submodular_residual_cover_slices(
    inp: &SubmodularCoverInput<'_>,
    final_turn_indices: &mut Vec<usize>,
    final_session_indices: &mut Vec<usize>,
) -> ResidualCoverRegime {
    let Some(&h0) = final_turn_indices.first() else {
        return ResidualCoverRegime::PassThrough;
    };
    let top0_exact = inp.t_exact_mask.get(h0).copied().unwrap_or(0);
    let regime = detect_cover_regime(
        inp.query,
        inp.eff_it,
        inp.ghostcurrent,
        inp.q_group_cnt,
        top0_exact,
        inp.q_group_mask,
    );
    match regime {
        ResidualCoverRegime::ChronologicalStratifiedSpine => {
            run_chronological_stratified_spine(inp, final_turn_indices, final_session_indices);
        }
        ResidualCoverRegime::MultiSessionInstanceCover => {
            run_multi_session_instance_cover(inp, final_turn_indices, final_session_indices);
        }
        ResidualCoverRegime::OpenCircuitBridgePeeling => {
            run_open_circuit_bridge_peeling(inp, final_turn_indices, final_session_indices);
        }
        ResidualCoverRegime::PassThrough => {}
    }
    regime
}

/// Single-line pipeline entrypoint for `RankCtx` (Stage 12).
pub(in crate::retrieval) fn apply_submodular_residual_cover(
    ctx: &mut RankCtx<'_>,
) -> ResidualCoverRegime {
    // Protect dedicated downstream/upstream domain engines: - STATE-Bench mutable tool-receipt pipelines (`has_tool_calls`) - Preference / recommendation queries (`preference`, `is_recommendation_request_query`) - Standing-rule tasks (`task_under_rules`) - Dedicated event-ordering & summarization stacks (`is_event_sequence`, `eff_summary_request`)
    if ctx.ix.has_tool_calls
        || ctx.eff_it.preference
        || ctx.eff_it.task_under_rules
        || ctx.eff_it.is_event_sequence
        || eff_summary_request(&ctx.q.text)
        || crate::retrieval::seating::revealed_preference_cone_q16::is_recommendation_request_query(
            &ctx.q.text,
            ctx.pref_on,
        )
    {
        return ResidualCoverRegime::PassThrough;
    }
    let inp = SubmodularCoverInput {
        ix: ctx.ix,
        query: &ctx.q.text,
        eff_it: &ctx.eff_it,
        ghostcurrent: &ctx.ghostcurrent,
        s_score: crate::retrieval::rank::context::Q16Scores(&ctx.s_score),
        t_scene: crate::retrieval::rank::context::Q16Scores(&ctx.t_scene),
        t_exact_mask: &ctx.t_exact_mask,
        q_group_mask: ctx.q_group_mask,
        q_group_cnt: ctx.q_group_cnt,
        k: ctx.k,
    };
    let regime = apply_submodular_residual_cover_slices(
        &inp,
        &mut ctx.final_turn_indices,
        &mut ctx.final_session_indices,
    );
    // Session-0 Turn Synchronization on large multi-session histories (`ns >= 40`): if the #1 ranked session `s0` has ZERO turns anywhere in Official Top-5 (e.g.
    if ctx.ns >= 40
        && !ctx.has_named_speakers_eff
        && !ctx.ix.has_tool_calls
        && !ctx.pref_on
        && ctx.final_turn_indices.len() >= 5
        && !ctx.final_session_indices.is_empty()
    {
        let s0 = ctx.final_session_indices[0];
        let s0_represented = ctx
            .final_turn_indices
            .iter()
            .take(5)
            .any(|&ti| ctx.ix.turns[ti].session == s0);
        if !s0_represented && let Some(best_s0_ti) = best_substantive_turn_in_session(&inp, s0) {
            let orig_len = ctx.final_turn_indices.len();
            if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == best_s0_ti) {
                ctx.final_turn_indices.remove(pos);
            }
            ctx.final_turn_indices.insert(4, best_s0_ti);
            ctx.final_turn_indices.truncate(orig_len);
        }
    }
    regime
}
