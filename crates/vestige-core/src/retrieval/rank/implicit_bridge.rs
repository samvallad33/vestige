//! Mission 1: Unified Implicit-Bridge Engine (`InMind` + `LoCoMo Open-Domain` + `ConvoMem Implicit`).

use std::collections::BTreeSet;

use crate::retrieval::graph::signed_galois_fca_q16::{
    apply_signed_galois_hazard_seat_q16, score_signed_galois_candidates_q16,
};
use crate::retrieval::index::normalize::{
    ascii_edit_dist_le_1, derivational_base_stems, split_wordnet_compound, stem_term,
};
use crate::retrieval::lexical::speaker_translation_q16::{
    is_open_domain_inferential_shape, is_strict_epistemic_inferential,
};
use crate::retrieval::query::tokens::is_content;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::seating::c2::common::eff_summary_request;
use crate::retrieval::*;

#[path = "implicit_bridge/advice.rs"]
mod advice;
#[path = "implicit_bridge/closed.rs"]
mod closed;
#[path = "implicit_bridge/concept_map.rs"]
mod concept_map;
#[path = "implicit_bridge/disclosure.rs"]
mod disclosure;
#[path = "implicit_bridge/gates.rs"]
mod gates;
#[path = "implicit_bridge/named_fst.rs"]
mod named_fst;
use advice::*;
use closed::*;
use concept_map::*;
use disclosure::*;
use gates::*;
use named_fst::*;

/// Weighted FST concept maps (`vocab_id -> (weight, canonical_group_id)`) covering exact tokens and their `\u{1}stem:...` variants without double-counting.
struct FstConceptMaps {
    direct_weights: DetHashMap<u32, (f32, u32)>,
    fst_weights: DetHashMap<u32, (f32, u32)>,
    /// 1-hop WordNet `strict_co_hyponym_siblings` + `lcs_sibling_resonance` (B4), locked strictly to `queried_speakers[0]`'s `is_habitual` / preference / declarative turns.
    sibling_weights: DetHashMap<u32, (f32, u32)>,
}

/// Entry point wired after `tool_receipt::apply_tool_receipt_priority` at the end of Stage 12.
pub(in crate::retrieval) fn apply_unified_implicit_bridge(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.is_empty() || ctx.nt < 2 {
        return;
    }
    if apply_sparse_personal_disclosure_regime(ctx) {
        ctx.implicit_disclosure_locked = true;
        return;
    }
    apply_named_open_domain_fst_bridge(ctx);
    let galois_advice_eligible = !ctx.has_named_speakers_eff
        && !ctx.ix.has_tool_calls
        && !ctx.implicit_disclosure_locked
        && !ctx.eff_it.is_event_sequence
        && !ctx.eff_it.assistant_attribution
        && !ctx.eff_it.multi_hop
        && !ctx.eff_it.sniper_when
        && !eff_summary_request(&ctx.q.text)
        && !ctx.torrens_locked_head
        && is_implicit_advice_frame(&ctx.q.text);
    let pre_galois_h0 = ctx.final_turn_indices.first().copied();
    let _galois_seated = apply_signed_galois_hazard_seat_q16(
        ctx.ix,
        &ctx.q.text,
        galois_advice_eligible,
        &mut ctx.final_turn_indices,
        &mut ctx.final_session_indices,
    );
    // Only lock out dense advice rescue on sparse haystacks; on dense multi-session chats allow Regime C to pack Slots 2..4 (while Slot 0 stays protected if Galois won).
    let galois_changed_head =
        galois_advice_eligible && ctx.final_turn_indices.first().copied() != pre_galois_h0;
    apply_dense_advice_user_rescue(ctx);
    // Only lock Slot 0 on large multi-session haystacks (`ns >= 25`, e.g. long-form LME/InMind); on compact multi-session chats allow Gricean stratified seating & Supersession guards to run.
    if galois_changed_head && ctx.ns >= 25 {
        ctx.implicit_disclosure_locked = true;
    }
}
