//! Breakthrough #2: Revealed-Preference Interrogative Immunity + Identity-Role Hypernym Cone (`Q16.16`).

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::seating::preference_lattice::{
    is_explicit_stance_directive, is_pref_framing_word,
};
use crate::retrieval::{
    DetHashMap, DetHashSet, Index, QueryIntent, QueryPlan, c2_named_session, eff_summary_request,
    raw_tokens, stem, stopwords, turn_is_superseded,
};

#[path = "revealed_preference_cone_q16/cone_q16.rs"]
mod cone_q16;
#[path = "revealed_preference_cone_q16/score_q16.rs"]
mod score_q16;
pub(in crate::retrieval) use cone_q16::*;
pub(in crate::retrieval) use score_q16::*;

/// Fixed-point unit `1.0` in `Q16.16`.
pub(in crate::retrieval) const Q16_ONE: u64 = 65_536;

/// Scored revealed-preference candidate turn in pure `Q16.16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct RevealedPrefCandidate {
    pub(in crate::retrieval) turn_idx: usize,
    pub(in crate::retrieval) session_idx: usize,
    pub(in crate::retrieval) total_q16: u64,
    pub(in crate::retrieval) cone_ic_q16: u64,
    pub(in crate::retrieval) disclosure_q16: u64,
    pub(in crate::retrieval) is_question_immune: bool,
}

/// Closed-class detector for factual past-tense / retrospective lookup queries where recommendation-style revealed-preference lifting must NEVER fire.
pub(in crate::retrieval) fn is_factual_past_lookup_query(query: &str) -> bool {
    let ql = query.trim().to_ascii_lowercase();
    ql.contains("did i ")
        || ql.contains("did we ")
        || ql.contains("did you ")
        || ql.contains("have i ")
        || ql.contains("was my ")
        || ql.contains("were my ")
        || ql.contains("had i ")
        || ql.starts_with("what was ")
        || ql.starts_with("when ")
        || ql.starts_with("how many ")
        || ql.starts_with("how much ")
        || ql.starts_with("where did ")
        || ql.starts_with("who ")
}

/// Closed-class detector for recommendation / personalization request queries.
pub(in crate::retrieval) fn is_recommendation_request_query(query: &str, pref_on: bool) -> bool {
    if is_factual_past_lookup_query(query) {
        return false;
    }
    if pref_on {
        return true;
    }
    let ql = query.trim().to_ascii_lowercase();
    ql.contains("recommend")
        || ql.contains("suggest")
        || ql.contains("can you give me some")
        || ql.contains("any tips for")
        || ql.contains("any tips on")
        || ql.contains("any advice for")
        || ql.contains("any advice on")
        || ql.contains("any ideas for")
        || ql.contains("not sure which")
        || ql.contains("good idea to")
        || ql.contains("thinking about making")
        || ql.contains("planning my ")
        || ql.contains("what should i ")
        || ql.contains("might find interesting")
        || ql.contains("complement my ")
        || ql.contains("for me to ")
        || ql.starts_with("how can i ")
        || ql.starts_with("how should i ")
        || ql.starts_with("how would you suggest")
        || ql.starts_with("can you show me how")
        || ql.starts_with("can you walk me through")
        || ql.starts_with("can you explain step by step")
        || ql.contains("what steps would you")
}

// Read-only slice input for [`apply_revealed_preference_cone_slices`].

// Stateless slice seating entrypoint for unit testing [`score_revealed_preference_turns_q16`].

/// Slot-0..3-protected Stage 12 Stranded-Preference Co-Seater: preserves `preference_lattice`'s calibrated Top-4 turns & sessions unconditionally, and rescues the strongest revealed-preference turn stranded in Slots `4..N` (or unseated with strong cone alignment) directly into Slot 4 (index 4 = official Top-5).
pub(in crate::retrieval) fn apply_revealed_preference_cone_seating(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.len() < 5
        || ctx.final_session_indices.len() < 5
        || ctx.k < 5
        || ctx.ix.has_tool_calls
        || c2_named_session(ctx.ix, ctx.final_turn_indices[0])
    {
        return;
    }

    let cands = score_revealed_preference_turns_q16(
        ctx.ix,
        &ctx.plan,
        &ctx.eff_it,
        &ctx.q.text,
        ctx.pref_on,
    );
    if cands.is_empty() {
        return;
    }

    // Check whether calibrated Top-4 sessions already contain any corpus-selective (low-DF) substantive query head token (rejecting ambient high-DF words like "getting"/"better").
    let max_rare_df = ((ctx.ix.session_turns.len() / 5) as u32).max(3);
    let head_ids: Vec<u32> = extract_pref_head_words(&ctx.q.text)
        .into_iter()
        .take(8)
        .flat_map(|h| {
            let s = stem(&h);
            [ctx.ix.vocab.get(&h), ctx.ix.vocab.get(&s)]
                .into_iter()
                .flatten()
        })
        .filter(|&id| {
            let df = ctx.ix.s_stats.df.get(&id).copied().unwrap_or(0);
            (1..=max_rare_df).contains(&df)
        })
        .collect();
    let sess_hits_head = |si: usize| -> bool {
        !head_ids.is_empty()
            && ctx
                .ix
                .session_content
                .get(si)
                .is_some_and(|sc| head_ids.iter().any(|id| sc.contains(id)))
    };
    let top4_has_head = ctx
        .final_session_indices
        .iter()
        .take(4)
        .any(|&si| sess_hits_head(si));

    // When Top-4 holds zero head-matching sessions (e.g., generic preferences displaced exact-topic revealed-preference questions to Slots 5..12), rescue up to 2 stranded candidates into Slots 3..4; otherwise preserve Slots 0..4 unconditionally and rescue at most 1 stranded candidate into Slot 4.
    let protect_n = if !top4_has_head && !head_ids.is_empty() {
        3usize
    } else {
        4usize
    };
    let max_rescue = 5usize.saturating_sub(protect_n);

    let mut picks: Vec<RevealedPrefCandidate> = Vec::with_capacity(max_rescue);
    // Pass 1: stranded candidates already ranked in `final_session_indices[protect_n..12]`.
    for &c in &cands {
        if picks.len() >= max_rescue {
            break;
        }
        let in_protected = ctx
            .final_session_indices
            .iter()
            .take(protect_n)
            .any(|&s| s == c.session_idx);
        let in_stranded_band = ctx
            .final_session_indices
            .iter()
            .skip(protect_n)
            .take(12usize.saturating_sub(protect_n))
            .any(|&s| s == c.session_idx);
        if !in_protected
            && in_stranded_band
            && !picks.iter().any(|p| p.session_idx == c.session_idx)
        {
            picks.push(c);
        }
    }
    // Pass 2: high-confidence (`cone_ic_q16 >= Q16_ONE`) unseated self-disclosure candidate.
    for &c in &cands {
        if picks.len() >= max_rescue {
            break;
        }
        let in_protected = ctx
            .final_session_indices
            .iter()
            .take(protect_n)
            .any(|&s| s == c.session_idx);
        if !in_protected
            && c.cone_ic_q16 >= Q16_ONE
            && !picks.iter().any(|p| p.session_idx == c.session_idx)
        {
            picks.push(c);
        }
    }

    // Pass 3: explicit 1st-person preference turn stranded in Top-5 sessions OR in `final_turn_indices[5..10]` (`AutoViewMem` orthogonal preference rescue on long chats).
    if picks.is_empty() && ctx.ns >= 25 {
        for &c in &cands {
            let turn_in_top5 = ctx
                .final_turn_indices
                .iter()
                .take(5)
                .any(|&t| t == c.turn_idx);
            let turn_in_6_10 = ctx
                .final_turn_indices
                .iter()
                .skip(5)
                .take(5)
                .any(|&t| t == c.turn_idx);
            let in_top5_sess = ctx
                .final_session_indices
                .iter()
                .take(5)
                .any(|&s| s == c.session_idx);
            if !turn_in_top5
                && (in_top5_sess || turn_in_6_10)
                && !ctx.ix.turns[c.turn_idx].is_standing_policy
                && c.disclosure_q16 >= Q16_ONE
                && c.cone_ic_q16 >= (Q16_ONE >> 1)
            {
                let low_c = ctx.ix.turns[c.turn_idx]
                    .body_for_headers
                    .to_ascii_lowercase();
                if low_c.contains("i prefer ")
                    || low_c.contains("i'd prefer ")
                    || low_c.contains("i\u{2019}d prefer ")
                    || low_c.contains("i'd like ")
                    || low_c.contains("i\u{2019}d like ")
                    || low_c.contains("without compromising")
                    || low_c.contains("rather than ")
                    || low_c.contains("instead of ")
                    || low_c.contains("more efficient")
                {
                    picks.push(c);
                    break;
                }
            }
        }
    }

    if picks.is_empty() {
        return;
    }

    let orig_tlen = ctx.final_turn_indices.len();
    let orig_slen = ctx.final_session_indices.len();
    for (offset, cand) in picks.into_iter().enumerate() {
        let target_slot = (protect_n + offset).min(4);
        if !ctx
            .final_turn_indices
            .iter()
            .take(target_slot)
            .any(|&t| t == cand.turn_idx)
        {
            if let Some(pos) = ctx
                .final_turn_indices
                .iter()
                .position(|&t| t == cand.turn_idx)
            {
                ctx.final_turn_indices.remove(pos);
            }
            ctx.final_turn_indices.insert(target_slot, cand.turn_idx);
            ctx.final_turn_indices.truncate(orig_tlen);
        }
        if !ctx
            .final_session_indices
            .iter()
            .take(target_slot)
            .any(|&s| s == cand.session_idx)
        {
            if let Some(spos) = ctx
                .final_session_indices
                .iter()
                .position(|&s| s == cand.session_idx)
            {
                ctx.final_session_indices.remove(spos);
            }
            ctx.final_session_indices
                .insert(target_slot, cand.session_idx);
            ctx.final_session_indices.truncate(orig_slen);
        }
    }
}
