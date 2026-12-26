use super::*;

/// Unified CORGI Deontic Policy & Frame-QCL Preference Seating pass for Stage 12: 1. Scrubs `K == 0` standing-rule hijacks out of Top-5 on `EpisodicFact` queries while strictly protecting a factual Slot-0 turn carrying the query's rare anchor (`star_bit`).
pub(in crate::retrieval) fn apply_corgi_deontic_seating(ctx: &mut RankCtx<'_>) {
    if ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.implicit_disclosure_locked
        || ctx.torrens_locked_head
        || ctx.eff_it.is_event_sequence
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.is_empty()
        || ctx.final_session_indices.is_empty()
    {
        return;
    }

    let ix = ctx.ix;
    let cap = ctx.k.max(5);
    let (modal, q_focus) = classify_query_modal_base(&ctx.q.text, &ctx.eff_it);
    let star_bit = rarest_query_group_bit(ix, &ctx.plan);
    let slot0_protected = modal == QueryModalBase::EpisodicFact
        && ctx.final_turn_indices.first().is_some_and(|&t0| {
            let tr = &ix.turns[t0];
            !tr.is_standing_policy
                && !tr.is_question
                && !tr.is_backchannel
                && (star_bit == 0
                    || (ctx.t_exact_mask.get(t0).copied().unwrap_or(0) & star_bit) != 0)
        });

    // PHASE 1 & 2: I/O-KRATZER HIJACK SCRUBBING + DDL/POOLE RULE SEATING
    if !ix.standing_rules.is_empty() {
        let extra_focus: &[&str] = match q_focus {
            AnswerFocus::DatePoint => &["date", "calendar"],
            AnswerFocus::TimeOfDay => &["clock", "hour"],
            AnswerFocus::MoneyAmount => &["money"],
            AnswerFocus::Quantity | AnswerFocus::General => &[],
        };
        let cache = QueryBridgeCache::build(&ctx.q.text, extra_focus);

        let mut scored_rules: Vec<(usize, CorgiRuleScore)> = Vec::new();
        let mut rule_score_by_turn: BTreeMap<usize, CorgiRuleScore> = BTreeMap::new();
        for (ri, rule) in ix.standing_rules.iter().enumerate() {
            if turn_is_superseded(ix, rule.turn) {
                continue;
            }
            let sc = score_standing_rule_with_cache(ix, rule, modal, q_focus, &cache);
            rule_score_by_turn.insert(rule.turn, sc);
            scored_rules.push((ri, sc));
        }

        // Phase 1: Scrub `K == 0` standing rules out of Top-5 on `EpisodicFact`, preserving condition-matched rules and `task_under_rules` queries.
        if modal == QueryModalBase::EpisodicFact && !ctx.eff_it.task_under_rules {
            let top5_rules_to_scrub: Vec<usize> = ctx
                .final_turn_indices
                .iter()
                .take(5)
                .copied()
                .filter(|&ti| {
                    ix.turns[ti].is_standing_policy
                        && !ctx.cond_rule_turns.contains(&ti)
                        && rule_score_by_turn
                            .get(&ti)
                            .is_some_and(|sc| sc.k_gate_q16 == 0)
                        && (star_bit == 0
                            || (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) == 0)
                })
                .collect();
            for ti in top5_rules_to_scrub {
                demote_below_top5(&mut ctx.final_turn_indices, ti);
            }
        }

        // Phase 2: Poole Specificity dominance + Deontic Slot Quarantine seating.
        let mut eligible: Vec<(usize, CorgiRuleScore, bool)> = scored_rules
            .into_iter()
            .filter(|(_, sc)| sc.k_gate_q16 >= 32_768 && sc.score_ddl_q16 >= 26_214)
            .map(|(ri, sc)| (ri, sc, false))
            .collect();

        let scores_snapshot: Vec<CorgiRuleScore> = eligible.iter().map(|e| e.1).collect();
        for (i, entry) in eligible.iter_mut().enumerate() {
            entry.2 = scores_snapshot
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && poole_strictly_defeats(other, &entry.1));
        }

        eligible.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| b.1.score_ddl_q16.cmp(&a.1.score_ddl_q16))
                .then_with(|| b.1.spec_norm_q16.cmp(&a.1.spec_norm_q16))
                .then_with(|| ix.standing_rules[b.0].ts.cmp(&ix.standing_rules[a.0].ts))
                .then_with(|| {
                    ix.standing_rules[b.0]
                        .turn
                        .cmp(&ix.standing_rules[a.0].turn)
                })
        });

        // If a Poole-defeated general rule sits in Top-5, promote its strictly more specific winner ahead of it.
        if let Some(&(win_ri, _, false)) = eligible.first() {
            let win_ti = ix.standing_rules[win_ri].turn;
            let win_si = ix.standing_rules[win_ri].session;
            for &(def_ri, _, is_defeated) in eligible.iter().skip(1) {
                if !is_defeated {
                    continue;
                }
                let def_ti = ix.standing_rules[def_ri].turn;
                if let Some(def_pos) = ctx
                    .final_turn_indices
                    .iter()
                    .take(5)
                    .position(|&t| t == def_ti)
                {
                    let target = if modal == QueryModalBase::EpisodicFact {
                        def_pos.max(3)
                    } else if slot0_protected && def_pos == 0 {
                        1
                    } else {
                        def_pos
                    };
                    seat_at(&mut ctx.final_turn_indices, win_ti, target, cap);
                    seat_at(&mut ctx.final_session_indices, win_si, target, cap);
                    break;
                }
            }
        }

        match modal {
            QueryModalBase::EpisodicFact => {
                // Only `FormatVerify` with exact `AnswerFocus` match (`K == ONE`) may enter Slot 4.
                if let Some(&(ri, sc, _)) = eligible.first()
                    && sc.k_gate_q16 == ONE
                    && sc.match_corgi_q16 >= 16_384
                    && sc.score_ddl_q16 >= 32_768
                    && !(slot0_protected && ctx.final_turn_indices.len() == 1)
                {
                    let r_ti = ix.standing_rules[ri].turn;
                    let r_si = ix.standing_rules[ri].session;
                    seat_at(&mut ctx.final_turn_indices, r_ti, 4, cap);
                    seat_at(&mut ctx.final_session_indices, r_si, 4, cap);
                }
            }
            QueryModalBase::ProceduralHowTo => {
                // Quarantine procedural rules to Slots 3..=4 (never touching Slot 0).
                let mut seated = 0usize;
                for (ri, sc, is_defeated) in &eligible {
                    if *is_defeated || sc.k_gate_q16 < 49_152 || sc.score_ddl_q16 < 26_214 {
                        continue;
                    }
                    let r_ti = ix.standing_rules[*ri].turn;
                    let r_si = ix.standing_rules[*ri].session;
                    let target_slot = if seated == 0 { 3 } else { 4 };
                    seat_at(&mut ctx.final_turn_indices, r_ti, target_slot, cap);
                    seat_at(&mut ctx.final_session_indices, r_si, target_slot, cap);
                    seated += 1;
                    if seated >= 2 {
                        break;
                    }
                }
            }
            QueryModalBase::ChoicePref => {
                // Quarantine choice-applicable rules to Slot 4 only on non-preference queries so calibrated `preference_following` Top-5 turns are never evicted.
                if !ctx.pref_on
                    && !ctx.eff_it.preference
                    && let Some(&(ri, sc, false)) = eligible.first()
                    && sc.k_gate_q16 == ONE
                    && sc.score_ddl_q16 >= 36_044
                {
                    let r_ti = ix.standing_rules[ri].turn;
                    let r_si = ix.standing_rules[ri].session;
                    seat_at(&mut ctx.final_turn_indices, r_ti, 4, cap);
                    seat_at(&mut ctx.final_session_indices, r_si, 4, cap);
                }
            }
        }
    }

    // PHASE 3: FRAME-QCL + CP-NET PREFERENCE RERANKING
    let run_pref_qcl =
        (modal == QueryModalBase::ChoicePref || ctx.pref_on || ctx.eff_it.preference)
            && modal != QueryModalBase::EpisodicFact
            && !ctx.eff_it.assistant_attribution
            && !ctx.eff_it.sniper_how_many
            && !ctx.eff_it.sniper_when
            && !ctx.eff_it.current_state
            && !ctx.eff_it.task_under_rules
            && ctx.cond_rule_turns.is_empty()
            && !ctx.implicit_disclosure_locked
            && ix.session_turns.len() >= 16;
    if !run_pref_qcl {
        return;
    }

    let q_frame = extract_semantic_frame(&ctx.q.text);
    if q_frame.targets.is_empty() {
        return;
    }

    // Collect active user preference candidates from both the directive register and top-10 pool.
    let mut cand_turns: Vec<usize> = Vec::new();
    for &pti in &ix.preference_directive_turns {
        if pti < ix.turns.len() && !cand_turns.contains(&pti) {
            cand_turns.push(pti);
        }
    }
    for &ti in ctx.final_turn_indices.iter().take(10) {
        if cand_turns.contains(&ti) {
            continue;
        }
        let tr = &ix.turns[ti];
        if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy {
            continue;
        }
        let low = tr.body_for_headers.to_lowercase();
        if tr.is_personal_constraint
            || has_compound_preference_frame(&tr.body_for_headers)
            || is_explicit_stance_directive(&low, tr.is_personal_constraint)
            || self_disclosure_strength_q16(ix, ti) >= ONE as u64
        {
            cand_turns.push(ti);
        }
    }

    if cand_turns.is_empty() {
        return;
    }

    let mut pref_scores: BTreeMap<usize, FramePrefScore> = BTreeMap::new();
    let mut passing_prefs: Vec<(usize, FramePrefScore)> = Vec::new();
    for ti in cand_turns {
        let tr = &ix.turns[ti];
        if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy || turn_is_superseded(ix, ti)
        {
            continue;
        }
        let p_frame = extract_semantic_frame(&tr.body_for_headers);
        let sc = score_preference_frame_qcl(&q_frame, &p_frame);
        pref_scores.insert(ti, sc);
        if sc.hard_target_guard_q16 == ONE && sc.score_pref_q16 >= TAU_TARGET {
            passing_prefs.push((ti, sc));
        }
    }

    if passing_prefs.is_empty() {
        return;
    }

    passing_prefs.sort_by(|a, b| {
        b.1.score_pref_q16
            .cmp(&a.1.score_pref_q16)
            .then_with(|| b.1.alpha_target_q16.cmp(&a.1.alpha_target_q16))
            .then_with(|| {
                let tsa = ix
                    .session_ts
                    .get(ix.turns[a.0].session)
                    .copied()
                    .unwrap_or(0);
                let tsb = ix
                    .session_ts
                    .get(ix.turns[b.0].session)
                    .copied()
                    .unwrap_or(0);
                tsb.cmp(&tsa)
            })
            .then_with(|| b.0.cmp(&a.0))
    });

    let (best_ti, _best_sc) = passing_prefs[0];
    let best_si = ix.turns[best_ti].session;
    // Protect calibrated declarative user turns at Slots 0..=3; only take Slot 0 when incumbent is an assistant turn, question, backchannel, or stray standing rule, else co-seat at Slot 4.
    let slot0_yields = ctx.final_turn_indices.first().is_none_or(|&t0| {
        if t0 == best_ti {
            return true;
        }
        let tr0 = &ix.turns[t0];
        (tr0.field == 1
            || (tr0.is_pure_info_question && !tr0.has_prose_disclosure)
            || tr0.is_backchannel)
            && !tr0.is_standing_policy
    });

    if slot0_yields {
        seat_at(&mut ctx.final_turn_indices, best_ti, 0, cap);
        seat_at(&mut ctx.final_session_indices, best_si, 0, cap);
    } else if !ctx.final_turn_indices.iter().take(5).any(|&t| t == best_ti) {
        let slot4_weak = ctx.final_turn_indices.get(4).is_none_or(|&t4| {
            let tr4 = &ix.turns[t4];
            tr4.field != 0
                || tr4.is_question
                || tr4.is_backchannel
                || tr4.is_standing_policy
                || (ctx.t_exact_mask.get(t4).copied().unwrap_or(0) & ctx.q_group_mask) == 0
        });
        if slot4_weak {
            let target_slot = 4usize.min(ctx.final_turn_indices.len());
            seat_at(&mut ctx.final_turn_indices, best_ti, target_slot, cap);
            if !ctx
                .final_session_indices
                .iter()
                .take(5)
                .any(|&s| s == best_si)
            {
                let s_slot = 4usize.min(ctx.final_session_indices.len());
                seat_at(&mut ctx.final_session_indices, best_si, s_slot, cap);
            }
        }
    }
    let _ = pref_scores;
}
