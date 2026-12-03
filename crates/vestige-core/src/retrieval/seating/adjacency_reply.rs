//! Adjacency-Pair Elaboration Handoff (Conversation Analysis: Topic-Intro -> Partner Question -> Reply).
//!
//! In two-party named-speaker dialogues, a speaker frequently introduces a topic at turn `t0`
//! (matching the query's main topic nouns), the partner asks a follow-up question at `t1 = t0 + 1`
//! asking for the exact attribute the query seeks (e.g. `"Where is the internship?"`,
//! `"What did you take away from it?"`, `"How did they handle the accident?"`, `"What's the band?"`),
//! and the original speaker gives the actual answer at `t2 = t0 + 2` (often using anaphora `"It..."`
//! or entities absent from `t0`).
//!
//! When `t0` sits at Rank 1 and `t1` explicitly echoes a missed non-speaker query concept or a
//! specific WH-slot (`WH_PLACE | WH_PERSON | WH_CAUSE | WH_QTY`) while `t2` is the same speaker's
//! non-backchannel reply, promote `t2` to Rank 1 ahead of `t0`.

use crate::retrieval::*;

pub(in crate::retrieval) fn apply_adjacency_pair_elaboration_handoff(
    ix: &Index,
    plan: &QueryPlan,
    eff_it: &QueryIntent,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
    t_mask: &[u64],
) {
    if list.len() < 2
        || plan.intent.temporal
        || eff_it.temporal
        || eff_it.is_event_sequence
        || eff_it.task_under_rules
        || eff_it.preference
    {
        return;
    }

    let t0 = list[0];
    if t0 + 2 >= ix.turns.len() || !c2_named_session(ix, t0) {
        return;
    }

    let t1 = t0 + 1;
    let t2 = t0 + 2;
    let tr0 = &ix.turns[t0];
    let tr1 = &ix.turns[t1];
    let tr2 = &ix.turns[t2];

    if tr1.session != tr0.session || tr2.session != tr0.session {
        return;
    }
    if tr0.speaker.is_empty()
        || !tr2.speaker.eq_ignore_ascii_case(&tr0.speaker)
        || tr1.speaker.eq_ignore_ascii_case(&tr0.speaker)
    {
        return;
    }
    if !tr1.is_question && !tr1.body_for_headers.contains('?') {
        return;
    }
    if tr2.is_backchannel || tr2.is_pure_info_question || turn_is_superseded(ix, t2) {
        return;
    }

    // Build bitmask of non-speaker query groups (excluding speaker names and nicknames).
    let q_nick_bind = ix.nicks.bindings_in(query);
    let mut non_sp_mask = 0u64;
    for (g_idx, g_name) in plan.groups.iter().take(64).enumerate() {
        if !ix
            .turns
            .iter()
            .any(|t| t.speaker.eq_ignore_ascii_case(g_name))
            && !q_nick_bind.contains_key(g_name.as_str())
        {
            non_sp_mask |= 1u64 << g_idx;
        }
    }

    let m0 = t_mask.get(t0).copied().unwrap_or(0) & non_sp_mask;
    let m1 = t_mask.get(t1).copied().unwrap_or(0) & non_sp_mask;
    let m2 = t_mask.get(t2).copied().unwrap_or(0) & non_sp_mask;
    let t1_new_bits = m1 & !m0;
    let t2_new_bits = m2 & !m0;

    let sc0 = t_scene.get(t0).copied().unwrap_or(0.0);
    let sc2 = t_scene.get(t2).copied().unwrap_or(0.0);
    let t2_in_top10 = list.iter().take(10).any(|&x| x == t2);
    let t2_in_top6 = list.iter().take(6).any(|&x| x == t2);

    // Witness A: Partner's follow-up question `t1` introduces at least one non-speaker query
    // concept that `t0` missed, and `t2` is a live reply candidate.
    let witness_new_q_concept =
        t1_new_bits != 0 && (t2_in_top10 || t2_new_bits != 0 || (sc0 > 0.0 && sc2 >= 0.30 * sc0));

    // Witness B: Partner's follow-up question `t1` echoes a specific WH-slot from the query
    // (`WHERE` / `WHO` / `WHY` / `HOW MANY`) and `t2` is already a strong Top-6 candidate.
    let specific_wh = WH_PLACE | WH_PERSON | WH_CAUSE | WH_QTY;
    let q_wh = wh_slots(query) & specific_wh;
    let t1_wh = wh_slots(&tr1.body_for_headers) & specific_wh;
    let witness_wh_echo =
        q_wh != 0 && (q_wh & t1_wh) != 0 && t2_in_top6 && sc0 > 0.0 && sc2 >= 0.45 * sc0;

    if witness_new_q_concept || witness_wh_echo {
        // Pure intra-top-10 promotion (zero eviction of any Top-10 candidate).
        if let Some(pos) = list.iter().take(10).position(|&x| x == t2)
            && pos > 0
        {
            list.remove(pos);
            list.insert(0, t2);
        }
    }
}
