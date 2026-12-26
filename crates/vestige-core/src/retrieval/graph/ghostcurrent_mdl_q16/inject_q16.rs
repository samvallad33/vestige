use super::*;

/// Stage-11 direct Top-5 seating + bounded scene/session-bridge lift (named AND anonymous corpora).
pub(in crate::retrieval) fn apply_ghostcurrent_stage11_injection(
    ctx: &mut GhostCurrentStage11Ctx<'_>,
) {
    if !ctx.res.deficit_fired || ctx.res.ranked_targets.is_empty() {
        return;
    }
    let max_g = ctx.res.ranked_targets[0].1.max(1);
    let t_scene_max = ctx.t_scene.max_u64();
    let head_t_opt = ctx.final_turn_indices.first().copied();
    let head_s_opt = head_t_opt.map(|h0| ctx.ix.turns[h0].session);
    let head_mask = head_t_opt.map_or(0u64, |h0| {
        ctx.t_exact_mask.get(h0).copied().unwrap_or(0) & ctx.q_group_mask
    });
    let head_sup = head_t_opt.is_some_and(|h0| turn_is_superseded(ctx.ix, h0));
    let pref_guard = ctx.eff_it.preference || ctx.pref_on;

    let mut sess_best: BTreeMap<usize, (u64, bool, bool)> = BTreeMap::new();
    for &(ti, g) in ctx.res.ranked_targets.iter().take(6) {
        if ti >= ctx.t_scene.len() {
            continue;
        }
        let ti_mask = ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask;
        let has_exact = ti_mask != 0;
        let adds_new = (ti_mask & !head_mask) != 0;
        if pref_guard && !ctx.deficit_a && !has_exact {
            continue;
        }
        if t_scene_max > 0 && (ctx.deficit_a || adds_new) {
            let delta_q16 = ((t_scene_max as u128)
                .saturating_mul(14)
                .saturating_mul(g as u128)
                / (100u128 * (max_g as u128))) as u64;
            ctx.t_scene.add_q16(ti, delta_q16);
        }
        let si = ctx.ix.turns[ti].session;
        sess_best
            .entry(si)
            .and_modify(|(b, ex, an)| {
                if g > *b {
                    *b = g;
                }
                *ex |= has_exact;
                *an |= adds_new;
            })
            .or_insert((g, has_exact, adds_new));
    }
    if ctx.smax_q16 > 0 {
        let bb_cap_pct: u128 = if ctx.deficit_a { 20 } else { 10 };
        for (si, (g, has_exact, adds_new)) in sess_best {
            if Some(si) == head_s_opt || si >= ctx.bridge_boost.len() {
                continue;
            }
            if pref_guard && !ctx.deficit_a && !has_exact {
                continue;
            }
            if !ctx.deficit_a && head_mask != 0 && !adds_new {
                continue;
            }
            let delta_q16 = ((ctx.smax_q16 as u128)
                .saturating_mul(bb_cap_pct)
                .saturating_mul(g as u128)
                / (100u128 * (max_g as u128))) as u64;
            ctx.bridge_boost.add_q16(si, delta_q16);
        }
    }

    // Directly seat top 2 unseated GhostCurrent targets into Slots 1..5 (respecting per-session cap)
    let mut seated = 0usize;
    let mut head_union = 0u64;
    for &p in ctx.final_turn_indices.iter().take(3) {
        head_union |= ctx.t_exact_mask.get(p).copied().unwrap_or(0) & ctx.q_group_mask;
    }
    for &(cand_ti, _) in ctx.res.ranked_targets.iter().take(4) {
        if seated >= 2 || ctx.final_turn_indices.contains(&cand_ti) {
            continue;
        }
        if turn_is_superseded(ctx.ix, cand_ti)
            || ctx.ix.turns[cand_ti].is_pure_info_question
            || ctx.ix.turns[cand_ti].is_backchannel
        {
            continue;
        }
        let cand_mask = ctx.t_exact_mask.get(cand_ti).copied().unwrap_or(0) & ctx.q_group_mask;
        let adds_new_group = (cand_mask & !head_union) != 0;
        if !ctx.deficit_a && !head_sup && !ctx.eff_it.multi_hop && !adds_new_group {
            continue;
        }
        if pref_guard && !ctx.deficit_a && cand_mask == 0 {
            continue;
        }
        let top5_len = ctx.final_turn_indices.len().min(5);
        let cand_sess = ctx.ix.turns[cand_ti].session;
        let same_sess_top5 = ctx.final_turn_indices[..top5_len]
            .iter()
            .filter(|&&p| ctx.ix.turns[p].session == cand_sess)
            .count();
        if same_sess_top5 >= 2 {
            continue;
        }
        if top5_len < 2 {
            if ctx.deficit_a || adds_new_group {
                ctx.final_turn_indices.push(cand_ti);
                seated += 1;
            }
            continue;
        }
        let victim = (2..top5_len).rev().find(|&s| {
            let inc_ti = ctx.final_turn_indices[s];
            let inc_sess = ctx.ix.turns[inc_ti].session;
            let dup_sess = ctx.final_turn_indices[..s]
                .iter()
                .any(|&p| ctx.ix.turns[p].session == inc_sess);
            let mut prev_m = 0u64;
            for &p in &ctx.final_turn_indices[..s] {
                prev_m |= ctx.t_exact_mask.get(p).copied().unwrap_or(0) & ctx.q_group_mask;
            }
            let zero_marginal =
                ((ctx.t_exact_mask.get(inc_ti).copied().unwrap_or(0) & ctx.q_group_mask) & !prev_m)
                    == 0;
            (turn_is_superseded(ctx.ix, inc_ti) && !ctx.eff_it.temporal)
                || (dup_sess && zero_marginal)
        });
        if let Some(v_slot) = victim {
            ctx.final_turn_indices.insert(v_slot, cand_ti);
            if ctx.final_turn_indices.len() > ctx.k {
                ctx.final_turn_indices.truncate(ctx.k);
            }
            seated += 1;
        }
    }
}

/// Stage-12 post-AT1 Slot-0 & witness-spine co-seating (strict zero-regression Epistemic Deficit law).
pub(in crate::retrieval) fn apply_ghostcurrent_slot0_promotion(ctx: &mut GhostCurrentSlot0Ctx<'_>) {
    if !ctx.res.can_override_slot0 {
        return;
    }
    let Some(&h0) = ctx.final_turn_indices.first() else {
        return;
    };

    // Case 0 (#853 AC GhostCurrent): Belnap `Both` contradiction/audit dual-witness co-seating.
    if is_contradiction_or_audit_query(&ctx.q.text)
        && let Some((v_thesis, v_antithesis)) = ctx.res.belnap_dual_pair
        && v_thesis < ctx.ix.turns.len()
        && v_antithesis < ctx.ix.turns.len()
        && v_thesis != v_antithesis
    {
        for &target_ti in &[v_antithesis, v_thesis] {
            if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == target_ti) {
                ctx.final_turn_indices.remove(pos);
            }
            ctx.final_turn_indices.insert(0, target_ti);
        }
        if ctx.final_turn_indices.len() > ctx.k {
            ctx.final_turn_indices.truncate(ctx.k);
        }
        let s_thesis = ctx.ix.turns[v_thesis].session;
        let s_anti = ctx.ix.turns[v_antithesis].session;
        let sess_pair: Vec<usize> = if s_thesis == s_anti {
            vec![s_thesis]
        } else {
            vec![s_anti, s_thesis]
        };
        for s_idx in sess_pair {
            if let Some(spos) = ctx.final_session_indices.iter().position(|&s| s == s_idx) {
                ctx.final_session_indices.remove(spos);
            }
            ctx.final_session_indices.insert(0, s_idx);
        }
        if ctx.final_session_indices.len() > ctx.k {
            ctx.final_session_indices.truncate(ctx.k);
        }
        return;
    }

    let h0_sup = turn_is_superseded(ctx.ix, h0);
    let h0_cov = (ctx.t_exact_mask.get(h0).copied().unwrap_or(0) & ctx.q_group_mask).count_ones();
    let h0_any_mask = (ctx.t_mask.get(h0).copied().unwrap_or(0) & ctx.q_group_mask).count_ones();
    let h0_own_zero = ctx.t_own.at_u64(h0) == 0;
    let sp_single = crate::retrieval::lexical::tier_bridge_q16::detect_single_subject_speaker(
        ctx.ix,
        ctx.plan,
        &ctx.q.text,
    );
    let mut non_sp_group_mask = 0u64;
    for (gi, gw) in ctx.plan.groups.iter().enumerate().take(64) {
        if sp_single
            .as_deref()
            .is_some_and(|sp| gw.eq_ignore_ascii_case(sp))
        {
            continue;
        }
        non_sp_group_mask |= 1u64 << gi;
    }
    let h0_non_sp_cov =
        (ctx.t_exact_mask.get(h0).copied().unwrap_or(0) & ctx.q_group_mask & non_sp_group_mask)
            .count_ones();
    let h0_is_meta_echo =
        crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
            ctx.ix,
            h0,
            &ctx.q.text,
        );
    let h0_only_excluded = !ctx.plan.excluded_ids.is_empty()
        && ctx.ix.turns[h0]
            .content
            .iter()
            .any(|id| ctx.plan.excluded_ids.contains(id))
        && h0_non_sp_cov == 0;
    let h0_true_zero_signal = ctx.deficit_a && h0_cov == 0 && h0_any_mask == 0 && h0_own_zero;
    let h0_deficit = h0_true_zero_signal
        || h0_is_meta_echo
        || h0_only_excluded
        || (ctx.deficit_a && !ctx.res.witness_receipt_ids.is_empty());
    let h0_protected = ctx.ix.turns[h0].is_standing_policy
        || ctx.ix.turns[h0].is_personal_constraint
        || ctx.ix.turns[h0].has_tool_call
        || ctx.eff_it.is_event_sequence;
    let pref_guard = ctx.eff_it.preference || ctx.pref_on;
    let ql_gc = ctx.q.text.trim().to_ascii_lowercase();
    let is_factual_past_gc = ql_gc.contains("did i ")
        || ql_gc.contains("did we ")
        || ql_gc.contains("have i ")
        || ql_gc.contains("what is my ")
        || ql_gc.contains("when did ")
        || ql_gc.starts_with("how many ")
        || ql_gc.starts_with("how long ");
    let allow_standing_policy_gc = !is_factual_past_gc
        && !pref_guard
        && (ctx.eff_it.task_under_rules
            || ql_gc.starts_with("how do i ")
            || ql_gc.starts_with("how should i ")
            || ql_gc.starts_with("what are the different ways")
            || (ql_gc.contains("which ") && ql_gc.contains(" should i")));

    // Case 1: Proven live-leaf terminating h0's own forward supersession chain (strictly on current-state queries where the live leaf shares query topic coverage so unrelated revision links never hijack IF/IE/MSR/KU heads)
    let proven_sup_leaf =
        if h0_sup && ctx.eff_it.current_state && !ctx.eff_it.temporal && !h0_protected {
            ctx.res.sup_live_leaf_of_h0.filter(|&leaf| {
                let leaf_cov = (ctx.t_exact_mask.get(leaf).copied().unwrap_or(0)
                    & ctx.q_group_mask)
                    .count_ones();
                leaf != h0
                    && leaf_cov >= 1
                    && !turn_is_superseded(ctx.ix, leaf)
                    && !ctx.ix.turns[leaf].is_pure_info_question
                    && !ctx.ix.turns[leaf].is_backchannel
                    && (allow_standing_policy_gc || !ctx.ix.turns[leaf].is_standing_policy)
            })
        } else {
            None
        };

    // Case 2: Un-handcuffed epistemic deficit rescue (`h0_non_sp_cov == 0`, meta-echo, or excluded-only head) gated by speaker alignment and strict `>= 1.25x` integer Kirchhoff current margin over `h0`.
    let zero_cov_rescue = if proven_sup_leaf.is_none() && h0_deficit && !h0_protected && !pref_guard
    {
        let h0_g = ctx.res.target_scores.get(&h0).copied().unwrap_or(0);
        let spec = build_query_at1_spec(ctx.ix, ctx.plan, ctx.q);
        ctx.res
            .ranked_targets
            .iter()
            .copied()
            .find_map(|(best_ti, best_g)| {
                if best_ti == h0
                || turn_is_superseded(ctx.ix, best_ti)
                || ctx.ix.turns[best_ti].is_pure_info_question
                || ctx.ix.turns[best_ti].is_backchannel
                || (!allow_standing_policy_gc && ctx.ix.turns[best_ti].is_standing_policy)
                || crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
                    ctx.ix,
                    best_ti,
                    &ctx.q.text,
                )
            {
                return None;
            }
                if let Some(&(gt, gf)) = ctx.res.target_admittance.get(&best_ti)
                    && gf >= gt
                {
                    return None;
                }
                if !ctx.plan.excluded_ids.is_empty()
                    && ctx.ix.turns[best_ti]
                        .content
                        .iter()
                        .any(|id| ctx.plan.excluded_ids.contains(id))
                {
                    let b_ns = (ctx.t_exact_mask.get(best_ti).copied().unwrap_or(0)
                        & ctx.q_group_mask
                        & non_sp_group_mask)
                        .count_ones();
                    if b_ns == 0 {
                        return None;
                    }
                }
                if let Some(sp) = sp_single.as_deref() {
                    let sp_ok = ctx.ix.turns[best_ti].speaker.eq_ignore_ascii_case(sp)
                        || ctx.ix.turns[best_ti]
                            .body_for_headers
                            .to_ascii_lowercase()
                            .contains(sp);
                    if !sp_ok {
                        return None;
                    }
                }
                if best_g.saturating_mul(4) < h0_g.saturating_mul(5) {
                    return None;
                }
                let best_cov = (ctx.t_exact_mask.get(best_ti).copied().unwrap_or(0)
                    & ctx.q_group_mask
                    & non_sp_group_mask)
                    .count_ones();
                let (lr_b, dur_b) = eval_li_roth_turn(ctx.ix, &spec, best_ti);
                let best_type_hit = spec.has_wh_answer_class() && (lr_b > 0 || dur_b > 0);
                let has_proven_receipt = !ctx.res.witness_receipt_ids.is_empty()
                    && ctx
                        .res
                        .ranked_targets
                        .first()
                        .is_some_and(|&(t0, _)| t0 == best_ti);
                let strong_enough = best_cov >= 1
                    || (best_type_hit && best_g >= (Q16 * 3) / 4)
                    || (has_proven_receipt && best_g >= (Q16 >> 1))
                    || ((h0_is_meta_echo || h0_only_excluded) && best_g >= (Q16 >> 1));
                if strong_enough { Some(best_ti) } else { None }
            })
    } else {
        None
    };

    let Some(best_ti) = proven_sup_leaf.or(zero_cov_rescue) else {
        return;
    };

    if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == best_ti) {
        ctx.final_turn_indices.remove(pos);
    }
    ctx.final_turn_indices.insert(0, best_ti);

    // Co-seat at most 1 multi-hop witness turn into Slot 1 only on zero-coverage rescue
    if zero_cov_rescue.is_some() {
        for &w_ti in ctx.res.witness_spine.iter().rev() {
            if w_ti == best_ti
                || w_ti == h0
                || ctx.ix.turns[w_ti].is_backchannel
                || ctx.final_turn_indices.iter().take(3).any(|&x| x == w_ti)
            {
                continue;
            }
            if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == w_ti) {
                ctx.final_turn_indices.remove(pos);
            }
            let at = 1usize.min(ctx.final_turn_indices.len());
            ctx.final_turn_indices.insert(at, w_ti);
            break;
        }
    }
    if ctx.final_turn_indices.len() > ctx.k {
        ctx.final_turn_indices.truncate(ctx.k);
    }

    // Sync owning session into Session Slot 0 only on proven supersession or true zero-coverage rescue
    let best_sess = ctx.ix.turns[best_ti].session;
    if !ctx.final_session_indices.is_empty() && ctx.final_session_indices[0] != best_sess {
        if let Some(spos) = ctx
            .final_session_indices
            .iter()
            .position(|&s| s == best_sess)
        {
            ctx.final_session_indices.remove(spos);
        }
        ctx.final_session_indices.insert(0, best_sess);
        if ctx.final_session_indices.len() > ctx.k {
            ctx.final_session_indices.truncate(ctx.k);
        }
    }
}
