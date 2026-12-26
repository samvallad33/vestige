//! Breakthrough #3: Gricean Novel-Predicate Intra-Session Constraint Turn Selector (`Q16.16`).

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::rank::hawkes::isqrt_u64;
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::seating::revealed_preference_cone_q16::is_factual_past_lookup_query;
use crate::retrieval::{
    DetHashSet, Index, QueryIntent, QueryPlan, c2_named_session, eff_summary_request, raw_tokens,
    stem, stopwords, turn_is_superseded,
};

#[path = "gricean_constraint_turn_q16/frame_q16.rs"]
mod frame_q16;
#[path = "gricean_constraint_turn_q16/score_q16.rs"]
mod score_q16;
pub(in crate::retrieval) use frame_q16::*;
pub(in crate::retrieval) use score_q16::*;

/// Fixed-point unit `1.0` in `Q16.16`.
pub(in crate::retrieval) const Q16_ONE: u64 = 65_536;

/// Scored intra-session Gricean novel-constraint candidate in `Q16.16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct GriceanTurnScore {
    pub(in crate::retrieval) turn_idx: usize,
    pub(in crate::retrieval) session_idx: usize,
    pub(in crate::retrieval) entity_bind_q16: u64,
    pub(in crate::retrieval) novel_ic_q16: u64,
    pub(in crate::retrieval) constraint_frame_q16: u64,
    pub(in crate::retrieval) total_q16: u64,
}

impl GriceanTurnScore {
    #[inline]
    fn cmp_desc(&self, other: &Self) -> std::cmp::Ordering {
        other
            .total_q16
            .cmp(&self.total_q16)
            .then_with(|| other.constraint_frame_q16.cmp(&self.constraint_frame_q16))
            .then_with(|| self.turn_idx.cmp(&other.turn_idx))
    }
}

// Read-only slice input for unit testing [`apply_gricean_constraint_slices`].

// Stateless slice entrypoint for unit testing [`score_gricean_constraint_turns_q16`].

/// Intra-session Gricean Novel-Constraint turn seating pass (Stage 12).
pub(in crate::retrieval) fn apply_gricean_constraint_turn_seating(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.len() < 5
        || ctx.final_session_indices.is_empty()
        || ctx.k < 5
        || ctx.ix.has_tool_calls
        || c2_named_session(ctx.ix, ctx.final_turn_indices[0])
    {
        return;
    }

    let top_sessions: Vec<usize> = ctx.final_session_indices.iter().copied().take(5).collect();
    let cands = score_gricean_constraint_turns_q16(
        ctx.ix,
        &ctx.plan,
        &ctx.eff_it,
        &ctx.q.text,
        ctx.pref_on,
        &top_sessions,
    );
    if cands.is_empty() {
        return;
    }

    let orig_tlen = ctx.final_turn_indices.len();
    let h0 = ctx.final_turn_indices[0];
    let h0_tr = &ctx.ix.turns[h0];
    let h0_cf = constraint_frame_strength_q16(ctx.ix, h0);
    let h0_low = h0_tr.body_for_headers.trim_start().to_ascii_lowercase();
    let h0_is_wrapper = h0_tr.field != 0
        || h0_tr.is_pure_info_question
        || h0_low.starts_with("do that")
        || h0_low.starts_with("perfect.")
        || h0_low.starts_with("no, just")
        || h0_low.starts_with("interesting.")
        || h0_low.starts_with("they do.")
        || h0_low.starts_with("it really does.")
        || h0_low.starts_with("i see what you did")
        || h0_low.starts_with("good point")
        || (h0_cf == 0 && h0_tr.content.len() < 12);

    // 1. Slot-0 rescue over a weak/wrapper/zero-constraint head (allows promoting from `s0_top` when `h0` misses focal entities while `s0_cand` has strong direct-focal + constraint proof; strictly skipped when `implicit_disclosure_locked` protects a Galois/disclosure Slot 0).
    let s0_top = ctx.final_session_indices[0];
    if !ctx.implicit_disclosure_locked
        && let Some(s0_cand) = cands.iter().copied().find(|c| {
            c.turn_idx != h0
                && c.constraint_frame_q16 >= Q16_ONE
                && ((c.session_idx == h0_tr.session
                    && (h0_is_wrapper || (h0_cf == 0 && c.entity_bind_q16 >= Q16_ONE)))
                    || (c.session_idx == s0_top
                        && c.entity_bind_q16 >= (Q16_ONE << 1)
                        && h0_cf == 0))
        })
    {
        if let Some(pos) = ctx
            .final_turn_indices
            .iter()
            .position(|&t| t == s0_cand.turn_idx)
        {
            ctx.final_turn_indices.remove(pos);
        }
        ctx.final_turn_indices.insert(0, s0_cand.turn_idx);
        ctx.final_turn_indices.truncate(orig_tlen);
    }

    // 2. Per-Session Stratified Validated-Aside Seating across Top-5 sessions (`s_0..s_4`): On concise conversational multi-session advice/planning/filtering queries (where `>= 2` distinct Top-5 sessions carry a concise `<= 700`-byte anaphorically-validated Grosz-Sidner Discourse Push disclosure and `!preference && !temporal && !current_state`), seat the single #1 validated winner from EACH of `s_0..s_4` cleanly into Official Top-5 so distractor sessions #6..#N and continuation replies never crowd out any Top-5 session!
    let ql_seat = ctx.q.text.to_ascii_lowercase();
    let explicit_filter_plan = match_closed_chain_3(&ql_seat);
    let has_concise_anaph_next = |ti: usize| -> bool {
        let si = ctx.ix.turns[ti].session;
        ti + 1 < ctx.ix.turns.len()
            && ctx.ix.turns[ti + 1].session == si
            && ctx.ix.turns[ti + 1].field == 1
            && ctx.ix.turns[ti + 1].body_for_headers.len() <= 700
            && is_anaphoric_asst_validation_grice(&ctx.ix.turns[ti + 1].body_for_headers)
    };
    let mut per_sess_best: Vec<GriceanTurnScore> = Vec::with_capacity(5);
    for &si in &top_sessions {
        if let Some(best_s) = cands
            .iter()
            .copied()
            .filter(|c| c.session_idx == si && has_concise_anaph_next(c.turn_idx))
            .max_by(|a, b| b.cmp_desc(a))
        {
            per_sess_best.push(best_s);
        }
    }
    // Note: Stage 03 sets `eff_it.current_state = true` on almost every present-tense query and sets `eff_it.task_under_rules = true` on `"what are..."` / `"what should..."` / `"should i..."` advice frames.
    let stratified_conv_mode = !ctx.implicit_disclosure_locked
        && !ctx.ix.turns[h0].is_standing_policy
        && !ql_seat.starts_with("when did ")
        && !ql_seat.starts_with("how many ")
        && (explicit_filter_plan
            || (!ctx.eff_it.sniper_when
                && !ctx.eff_it.multi_hop
                && !ctx.eff_it.preference
                && !ctx.eff_it.temporal
                && !ctx.eff_it.sniper_how_many))
        && ctx.ns <= 20
        && per_sess_best.len() >= 2;

    if stratified_conv_mode {
        per_sess_best.sort_by(GriceanTurnScore::cmp_desc);
        let cur_h0 = ctx.final_turn_indices[0];
        let cur_h0_tr = &ctx.ix.turns[cur_h0];
        let cur_h0_in_top5 = top_sessions.contains(&cur_h0_tr.session);
        let cur_h0_anaph = has_concise_anaph_next(cur_h0);
        let cur_h0_cont = is_dialogue_continuation_opener(&cur_h0_tr.body_for_headers);
        let keep_h0 = cur_h0_in_top5
            && cur_h0_tr.field == 0
            && !cur_h0_tr.is_pure_info_question
            && !cur_h0_cont
            && cur_h0_anaph;

        let mut next_slot = if keep_h0 { 1usize } else { 0usize };
        let mut seated_sess: DetHashSet<usize> = DetHashSet::default();
        let mut seated_turns: DetHashSet<usize> = DetHashSet::default();
        if keep_h0 {
            seated_sess.insert(cur_h0_tr.session);
            seated_turns.insert(cur_h0);
        }
        // Build ordered seating list: top validated winner per Top-5 session PLUS a 2nd direct-focal (`entity_bind_q16 >= 2.0x`) validated constraint turn from `s0_top` when present, so strong intra-session focal constraints are never evicted by zero-overlap (`entity_bind_q16 < 1.0x`) distractor sessions.
        let mut stratified_picks: Vec<GriceanTurnScore> = per_sess_best;
        if let Some(s0_second) = cands
            .iter()
            .copied()
            .filter(|c| {
                c.session_idx == s0_top
                    && c.entity_bind_q16 >= (Q16_ONE << 1)
                    && has_concise_anaph_next(c.turn_idx)
                    && !seated_turns.contains(&c.turn_idx)
                    && !stratified_picks.iter().any(|p| p.turn_idx == c.turn_idx)
            })
            .max_by(|a, b| b.cmp_desc(a))
        {
            stratified_picks.push(s0_second);
            stratified_picks.sort_by(GriceanTurnScore::cmp_desc);
        }
        let mut s0_count: usize = usize::from(keep_h0 && cur_h0_tr.session == s0_top);
        for cand in stratified_picks {
            if next_slot >= 5.min(ctx.k) {
                break;
            }
            if !seated_turns.insert(cand.turn_idx) {
                continue;
            }
            let allow_second_s0 = cand.session_idx == s0_top
                && s0_count < 2
                && cand.entity_bind_q16 >= (Q16_ONE << 1);
            if !seated_sess.insert(cand.session_idx) && !allow_second_s0 {
                continue;
            }
            if cand.session_idx == s0_top {
                s0_count += 1;
            }
            if let Some(pos) = ctx
                .final_turn_indices
                .iter()
                .position(|&t| t == cand.turn_idx)
            {
                if pos == next_slot {
                    next_slot += 1;
                    continue;
                }
                ctx.final_turn_indices.remove(pos);
            }
            let ins = next_slot.min(ctx.final_turn_indices.len());
            ctx.final_turn_indices.insert(ins, cand.turn_idx);
            ctx.final_turn_indices.truncate(orig_tlen);
            next_slot += 1;
        }
        return;
    }

    // Standard fallback: protect Slots 0..2 unconditionally on preference/temporal/current-state queries (or strong exact-coverage heads) and pack stranded distinct-session constraints.
    let h0_exact_cov = ctx.t_exact_mask.get(h0).copied().unwrap_or(0).count_ones();
    let protect_slot2 = !explicit_filter_plan
        && (ctx.eff_it.preference
            || ctx.eff_it.temporal
            || ctx.eff_it.current_state
            || (h0_exact_cov >= 2 && !h0_is_wrapper));
    let mut seated = 0usize;
    let max_seats = if protect_slot2 { 2usize } else { 3usize };
    let mut next_slot = if protect_slot2 { 3usize } else { 2usize };
    let mut seated_sessions: DetHashSet<usize> = DetHashSet::default();
    for cand in cands {
        if seated >= max_seats || next_slot >= 5.min(ctx.k) {
            break;
        }
        if !seated_sessions.insert(cand.session_idx) {
            continue;
        }
        if ctx
            .final_turn_indices
            .iter()
            .take(5)
            .any(|&t| t == cand.turn_idx)
        {
            continue;
        }
        if let Some(pos) = ctx
            .final_turn_indices
            .iter()
            .position(|&t| t == cand.turn_idx)
        {
            ctx.final_turn_indices.remove(pos);
        }
        let ins = next_slot.min(ctx.final_turn_indices.len());
        ctx.final_turn_indices.insert(ins, cand.turn_idx);
        ctx.final_turn_indices.truncate(orig_tlen);
        next_slot += 1;
        seated += 1;
    }
}

#[inline]
fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "about", "actually", "advice", "after", "another", "any", "asked", "been", "before",
        "best", "better", "coming", "could", "feel", "feeling", "finally", "first", "from",
        "getting", "give", "going", "good", "great", "have", "help", "ideas", "into", "just",
        "know", "last", "lately", "like", "little", "long", "looking", "love", "make", "many",
        "might", "mood", "more", "most", "much", "need", "next", "nice", "onto", "options",
        "other", "really", "recently", "short", "should", "some", "soon", "start", "suggest",
        "sure", "take", "tell", "thing", "things", "think", "thinking", "time", "tips", "very",
        "want", "ways", "with", "would",
    ];
    const L: &[&str] = &["currently", "recommend", "recommendations", "suggestions"];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}

#[inline]
fn has_closed_cue_1(s: &str) -> bool {
    const S: &[&str] = &[
        "yes", "yeah", "yep", "totally", "exactly", "right.", "right,", "agreed", "for sure",
        "oh,", "oh ", "haha", "sure,", "sure.", "okay", "ok,", "ok.", "no,", "no.", "well,", "so,",
        "so ", "it is", "it did", "it does", "it's ", "that's ", "that is ", "a bit,", "a much ",
        "a little", "mostly", "probably", "true,", "true.", "thanks", "will do", "got it",
        "i see ", "i agree", "i do.", "i guess.", "me too.", "hey,", "hey ", "hi,", "hi ",
    ];
    const L: &[&str] = &[
        "good point",
        "definitely",
        "it feels ",
        "it helps ",
        "it makes ",
        "it really ",
        "it\u{2019}s ",
        "that\u{2019}s ",
        "that would ",
        "that could ",
        "interesting",
        "i know you're right",
        "i know you\u{2019}re right",
        "you're right",
        "you\u{2019}re right",
        "the usual.",
        "in some ways",
        "fair enough",
        "makes sense",
        "good idea",
        "great idea",
        "sounds good",
        "sounds great",
        "thank you",
        "i have to.",
        "i like that",
        "see, that's",
        "see, that\u{2019}s",
        "you can say that",
        "you have to.",
        "all of it,",
        "not really",
        "honestly,",
        "honestly?",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}

#[inline]
fn match_closed_chain_2(s: &str) -> bool {
    const S: &[&str] = &["best way"];
    const L: &[&str] = &[
        "optimal time",
        "best time",
        "pros and cons",
        "what's a good",
        "what is a good",
        "what approach ",
        "what should",
        "what roles ",
        "what are some ways",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
fn match_closed_chain_3(s: &str) -> bool {
    const S: &[&str] = &["ways to "];
    const L: &[&str] = &[
        "filter for ",
        "any suggestions",
        "any ideas",
        "pros and cons",
        "what's a good",
        "what is a good",
        "what approach ",
        "best way to ",
        "optimal time",
        "what should i ",
        "recommendations for",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
