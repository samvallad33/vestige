use super::*;

pub(in crate::retrieval) fn select_submodular_turns(
    ctx: &RankCtx<'_>,
    turn_ts: &[i64],
    has_named_speakers_top: bool,
    max_per_session_top5: usize,
    allow_short_reply_bypass: bool,
) -> Vec<usize> {
    let ix = ctx.ix;
    let p = ctx.p;
    let nt = ctx.nt;
    let k = ctx.k;
    let plan = &ctx.plan;
    let it = &ctx.plan.intent;
    let eff_it = &ctx.eff_it;
    let lexical_tmax = ctx.lexical_tmax;
    let t_scene = &ctx.t_scene;
    let t_mask = &ctx.t_mask;
    let t_exact_mask = &ctx.t_exact_mask;
    let t_policy_floored = &ctx.t_policy_floored;
    let t_pref_floored = &ctx.t_pref_floored;
    let final_session_indices = &ctx.final_session_indices;
    let is_monologue_corpus = ctx.is_monologue_corpus;

    if p.enable_submodular {
        let mut selected_turns: Vec<usize> = Vec::with_capacity(k);
        let mut selected_flag: Vec<bool> = vec![false; nt];
        let mut covered_query_terms: u64 = 0;
        let mut session_counts: DetHashMap<usize, usize> = DetHashMap::default();
        let mut sess_decl_counts: DetHashMap<usize, usize> = DetHashMap::default();
        let mut policy_slots: usize = 0;
        let mut pref_slots: usize = 0;
        let mut zero_slots: usize = 0;
        // Ingest order. Equal gains keep the earlier turn, then the higher recorded stability.
        let remaining: Vec<usize> = (0..nt).filter(|&ti| t_scene[ti] > 0.0).collect();
        let mut rem_taken: Vec<bool> = vec![false; remaining.len()];

        let total_query_groups = plan.groups.len().min(64);
        let turn_mask_limit = if total_query_groups == 64 {
            u64::MAX
        } else {
            (1u64 << total_query_groups) - 1
        };

        while selected_turns.len() < k {
            let mut best_turn: Option<usize> = None;
            let mut best_pos = 0usize;
            let mut best_gain = -1.0f32;

            for (pos, &ti) in remaining.iter().enumerate() {
                if rem_taken[pos] {
                    continue;
                }
                let sc = t_scene[ti];
                let t_sess = ix.turns[ti].session;
                let count = session_counts.get(&t_sess).copied().unwrap_or(0);
                let topic_repeat = eff_it.is_event_sequence
                    && ix.turns[ti].is_initiative
                    && selected_turns.iter().any(|&prev| {
                        ix.turns[prev].is_initiative
                            && jaccard(&ix.turns[prev].content, &ix.turns[ti].content) >= 0.45
                    });
                let t_m = t_mask[ti];
                let uncovered_mask = t_exact_mask[ti] & !covered_query_terms;
                let uncovered_count = (uncovered_mask & turn_mask_limit).count_ones() as f32;
                let short_reply = (ix.turns[ti].is_short_reply
                    || (ix.turns[ti].answers_question && ix.turns[ti].content.len() <= 6))
                    && selected_turns.iter().any(|&prev| {
                        ix.turns[prev].session == t_sess && (prev as isize - ti as isize).abs() == 1
                    });
                let policy_prior = t_policy_floored[ti];
                let pref_prior = t_pref_floored[ti] && !policy_prior;
                let zero_prior = (policy_prior || pref_prior) && (t_m & turn_mask_limit) == 0;
                if (policy_prior && policy_slots >= 1)
                    || (pref_prior && pref_slots >= 1)
                    || (zero_prior && zero_slots >= 1)
                {
                    continue;
                }
                // One chat may not fill the top 5. A short reply beside a hit is the same evidence, not a new slot.
                let adj_exchange = has_named_speakers_top
                    && !eff_it.is_event_sequence
                    && !ix.turns[ti].is_question
                    && !ix.turns[ti].is_backchannel
                    && count < 2
                    && selected_turns.iter().any(|&prev| {
                        ix.turns[prev].session == t_sess && (prev as isize - ti as isize).abs() <= 2
                    });
                let bypass_cap = (short_reply
                    && !eff_it.is_event_sequence
                    && !eff_it.multi_hop
                    && allow_short_reply_bypass)
                    || adj_exchange;
                let count_for_cap = if has_named_speakers_top
                    && !ix.turns[ti].is_question
                    && !ix.turns[ti].is_backchannel
                {
                    sess_decl_counts.get(&t_sess).copied().unwrap_or(0)
                } else {
                    count
                };
                let session_capped = selected_turns.len() < 5
                    && count_for_cap >= max_per_session_top5
                    && !bypass_cap;
                if session_capped {
                    continue;
                }
                let diversity_factor =
                    if short_reply && !eff_it.is_event_sequence && !eff_it.multi_hop {
                        1.0
                    } else if count == 0
                        && (!topic_repeat
                            || (!eff_it.is_event_sequence && sc >= 0.45 * lexical_tmax))
                    {
                        1.0
                    } else if eff_it.is_event_sequence || topic_repeat {
                        0.15
                    } else if eff_it.multi_hop && count >= 1 && uncovered_count == 0.0 {
                        0.15
                    } else if count == 1 {
                        0.70
                    } else {
                        0.40
                    } * adj_partner_diversity_factor(
                        ix,
                        ti,
                        t_sess,
                        &selected_turns,
                        it.assistant_attribution,
                        short_reply,
                        max_per_session_top5,
                    );
                let uncovered_ratio = if total_query_groups > 0 {
                    uncovered_count / (total_query_groups as f32)
                } else {
                    0.0
                };

                let s_rank = final_session_indices
                    .iter()
                    .take(5)
                    .position(|&s| s == t_sess);
                let couple = s_rank.map(|r| 1.0 + 0.50 / (1.0 + r as f32)).unwrap_or(1.0);
                let uncov_w = if is_monologue_corpus && !selected_turns.is_empty() {
                    1.35
                } else {
                    0.60
                };
                let gain = sc * (1.0 + uncov_w * uncovered_ratio) * diversity_factor * couple;
                let stab = ix.turns[ti].stability;
                let take = match best_turn {
                    None => true,
                    Some(cur) => {
                        gain > best_gain || (gain == best_gain && stab > ix.turns[cur].stability)
                    }
                };
                if take {
                    best_gain = gain;
                    best_turn = Some(ti);
                    best_pos = pos;
                }
            }

            if let Some(chosen) = best_turn {
                rem_taken[best_pos] = true;
                selected_turns.push(chosen);
                selected_flag[chosen] = true;
                covered_query_terms |= t_exact_mask[chosen];
                let csess = ix.turns[chosen].session;
                *session_counts.entry(csess).or_insert(0) += 1;
                if !ix.turns[chosen].is_question && !ix.turns[chosen].is_backchannel {
                    *sess_decl_counts.entry(csess).or_insert(0) += 1;
                }
                if t_policy_floored[chosen] {
                    policy_slots += 1;
                } else if t_pref_floored[chosen] {
                    pref_slots += 1;
                }
                if (t_policy_floored[chosen] || t_pref_floored[chosen])
                    && (t_mask[chosen] & turn_mask_limit) == 0
                {
                    zero_slots += 1;
                }
            } else {
                break;
            }
        }

        if selected_turns.len() < k {
            let ord = order(&t_scene, &turn_ts);
            for ti in ord {
                if selected_turns.len() >= k {
                    break;
                }
                if selected_flag[ti] {
                    continue;
                }
                if t_scene[ti] <= 0.0 {
                    continue;
                }
                let policy_prior = t_policy_floored[ti];
                let pref_prior = t_pref_floored[ti] && !policy_prior;
                let zero_prior =
                    (policy_prior || pref_prior) && (t_mask[ti] & turn_mask_limit) == 0;
                if (policy_prior && policy_slots >= 1)
                    || (pref_prior && pref_slots >= 1)
                    || (zero_prior && zero_slots >= 1)
                {
                    continue;
                }
                let t_sess = ix.turns[ti].session;
                let count = session_counts.get(&t_sess).copied().unwrap_or(0);
                let short_reply = (ix.turns[ti].is_short_reply
                    || (ix.turns[ti].answers_question && ix.turns[ti].content.len() <= 6))
                    && selected_turns.iter().any(|&prev| {
                        ix.turns[prev].session == t_sess && (prev as isize - ti as isize).abs() == 1
                    });
                let bypass_cap = short_reply
                    && !eff_it.is_event_sequence
                    && !eff_it.multi_hop
                    && allow_short_reply_bypass;
                if selected_turns.len() < 5 && count >= max_per_session_top5 && !bypass_cap {
                    continue;
                }
                selected_turns.push(ti);
                selected_flag[ti] = true;
                *session_counts.entry(t_sess).or_insert(0) += 1;
                if policy_prior {
                    policy_slots += 1;
                } else if pref_prior {
                    pref_slots += 1;
                }
                if zero_prior {
                    zero_slots += 1;
                }
            }
        }
        selected_turns
    } else {
        order(&t_scene, &turn_ts)
            .into_iter()
            .filter(|&ti| t_scene[ti] > 0.0)
            .take(k)
            .collect()
    }
}
