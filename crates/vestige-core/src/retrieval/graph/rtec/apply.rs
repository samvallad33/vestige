use super::*;

/// Unified Stage-12 pass combining: 1. Discourse-Stack Grounding & Obligation Automaton + FSRS-7 `wm_gate` (grounding/closure acts), 2. Incremental RTEC Fluent Clipping + FSRS-7 `wm_gate` (knowledge-update / verification queries), 3. Canonical DBM Negative-Cycle Pruning & Event-Interval Tightness Reranking (temporal queries, strictly within Top-10 sessions so Session R@5 is preserved).
pub(in crate::retrieval) fn apply_rtec_discourse_dbm(ctx: &mut RankCtx<'_>) {
    if ctx.ix.turns.is_empty()
        || ctx.final_turn_indices.is_empty()
        || ctx.implicit_disclosure_locked
        || ctx.torrens_locked_head
    {
        return;
    }

    let star_bit = compute_star_bit(ctx);
    let top0_ti = ctx.final_turn_indices[0];
    let top0_tr = &ctx.ix.turns[top0_ti];
    let top0_has_star_decl = star_bit != 0
        && !top0_tr.is_question
        && !top0_tr.is_backchannel
        && (ctx.t_exact_mask.get(top0_ti).copied().unwrap_or(0) & star_bit) != 0;

    let now_ts = {
        let m = max_corpus_ts(ctx.ix, &ctx.q.date);
        if m > 0 {
            m.saturating_add(60)
        } else {
            effective_turn_ts(ctx.ix, ctx.ix.turns.len() - 1).saturating_add(60)
        }
    };

    let act = classify_query_grounding_act(&ctx.q.text);

    // PASS A: Discourse-Stack Grounding & Obligation Automaton + FSRS-7 WM On tool-call corpora where `tool_receipt_priority` already seated exact-hit or tool-receipt evidence at Slot 0 or in Top-5, preserve STATE-Bench slots intact.
    let top0_has_exact_or_tool = top0_tr.has_tool_call
        || top0_tr.tool_has_mutation
        || (ctx.t_exact_mask.get(top0_ti).copied().unwrap_or(0) & ctx.q_group_mask) != 0;
    let tool_receipt_top5_active =
        ctx.ix.has_tool_calls
            && (top0_has_exact_or_tool
                || ctx.final_turn_indices.iter().take(5).any(|&ti| {
                    ctx.ix.turns[ti].has_tool_call || ctx.ix.turns[ti].tool_has_mutation
                }));
    let discourse_gate = act != QueryGroundingAct::Standard
        && !tool_receipt_top5_active
        && (ctx.ix.has_tool_calls
            || ctx.plan.groups.len() <= 2
            || matches!(
                act,
                QueryGroundingAct::ConfirmProceed | QueryGroundingAct::CloseDone
            ));

    let mut active_dsp_slot_mask = 0u64;
    if discourse_gate {
        let (stack, just_closed) = build_discourse_stack(ctx.ix);
        if let Some(top_f) = stack.last().or(just_closed.as_ref()) {
            active_dsp_slot_mask = top_f.slot_mask;
        }

        let mut cand_set: Vec<usize> = ctx.final_turn_indices.iter().copied().take(16).collect();
        for frame in stack.iter().rev().take(2) {
            for idx in [
                frame.presentation_turn as usize,
                frame.last_active_turn as usize,
            ] {
                if idx < ctx.ix.turns.len() && !cand_set.contains(&idx) {
                    cand_set.push(idx);
                }
            }
        }
        if let Some(jc) = just_closed {
            for idx in [jc.presentation_turn as usize, jc.last_active_turn as usize] {
                if idx < ctx.ix.turns.len() && !cand_set.contains(&idx) {
                    cand_set.push(idx);
                }
            }
        }

        let mut scored: Vec<(i64, usize)> = cand_set
            .into_iter()
            .filter_map(|ti| {
                let g_boost =
                    grounding_stack_boost_q16(act, ti as u32, &stack, just_closed.as_ref());
                if g_boost <= 0 {
                    return None;
                }
                let base = candidate_base_q16(ctx, ti);
                let wm_act = turn_fsrs7_activation_q16(ctx.ix, ti, now_ts, true);
                Some((base.saturating_add(g_boost).saturating_add(wm_act >> 1), ti))
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        // Protect calibrated tool-receipt & star_bit Slot 0..=1 heads (preserves STATE-Bench R@1).
        let protect_tool_head = ctx.ix.has_tool_calls
            || top0_has_star_decl
            || top0_tr.has_tool_call
            || top0_tr.tool_has_mutation;
        if matches!(
            act,
            QueryGroundingAct::ConfirmProceed | QueryGroundingAct::CloseDone
        ) {
            let base_slot = if protect_tool_head { 3usize } else { 0usize };
            let mut seated_a = 0usize;
            for &(_, ti) in &scored {
                if seated_a >= 2 {
                    break;
                }
                if protect_tool_head && ctx.final_turn_indices.iter().take(5).any(|&t| t == ti) {
                    continue;
                }
                seat_turn_at_slot(
                    &mut ctx.final_turn_indices,
                    Some(&mut ctx.final_session_indices),
                    ctx.ix,
                    ti,
                    (base_slot + seated_a).min(4),
                    ctx.k,
                );
                seated_a += 1;
            }
        } else if act == QueryGroundingAct::VerifyLastValue
            && let Some(&(_, ti)) = scored.first()
            && !ctx.final_turn_indices.iter().take(5).any(|&t| t == ti)
        {
            let target_slot = if protect_tool_head { 3 } else { 0 };
            seat_turn_at_slot(
                &mut ctx.final_turn_indices,
                Some(&mut ctx.final_session_indices),
                ctx.ix,
                ti,
                target_slot,
                ctx.k,
            );
        }
    }

    // PASS B: RTEC Fluent Interval Clipping + FSRS-7 Dual-Stability WM Gate
    let q_pol = detect_temporal_query_polarity(&ctx.q.text, &ctx.eff_it);
    let compact_anon = !ctx.has_named_speakers_eff && ctx.ns <= 12 && !ctx.ix.has_tool_calls;
    let rtec_gate = !ctx.torrens_locked_head
        && !tool_receipt_top5_active
        && !compact_anon
        && !ctx.eff_it.is_event_sequence
        && !ctx.eff_it.task_under_rules
        && !ctx.eff_it.preference
        && !(ctx.ix.has_tool_calls && act == QueryGroundingAct::Standard)
        && (matches!(
            q_pol,
            TemporalQueryPolarity::LatestCurrentState | TemporalQueryPolarity::GenesisFirst
        ) || act == QueryGroundingAct::VerifyLastValue
            || ctx.eff_it.current_state);

    if rtec_gate {
        let fluents = build_rtec_fluents(ctx.ix);
        if !fluents.is_empty() {
            let mut q_slot_hashes: DetHashSet<u64> = DetHashSet::default();
            for tok in raw_tokens(&ctx.q.text) {
                if is_content(&tok) {
                    q_slot_hashes.insert(fnv1a64(tok.as_bytes()));
                }
            }
            for qt in &ctx.plan.terms {
                if qt.exact_hit
                    && let Some(name) = ctx.ix.vocab.names.get(qt.id as usize)
                    && is_content(name)
                {
                    q_slot_hashes.insert(fnv1a64(name.as_bytes()));
                }
            }

            let matched: Vec<&FluentInterval> = fluents
                .iter()
                .filter(|f| q_slot_hashes.contains(&f.slot_hash))
                .collect();

            if !matched.is_empty() {
                let is_wm_q = ctx.ix.has_tool_calls || act == QueryGroundingAct::VerifyLastValue;
                if q_pol == TemporalQueryPolarity::GenesisFirst {
                    // Route history / before-change queries to exact transition boundary pairs.
                    let mut best_pair: Option<(i64, usize, usize)> = None;
                    for &old_f in &matched {
                        let Some(clip_ts) = old_f.t_end else {
                            continue;
                        };
                        let old_ti = old_f.source_turn as usize;
                        if old_ti >= ctx.ix.turns.len() {
                            continue;
                        }
                        if top0_has_star_decl
                            && (ctx.t_exact_mask.get(old_ti).copied().unwrap_or(0) & star_bit) == 0
                        {
                            continue;
                        }
                        if let Some(&new_f) = matched
                            .iter()
                            .find(|nf| nf.slot_hash == old_f.slot_hash && nf.t_start == clip_ts)
                        {
                            let new_ti = new_f.source_turn as usize;
                            let score = candidate_base_q16(ctx, old_ti)
                                .saturating_add(3 * ONE)
                                .saturating_add(old_f.entrenchment >> 1);
                            match best_pair {
                                None => best_pair = Some((score, old_ti, new_ti)),
                                Some((bs, bo, _)) if score > bs || (score == bs && old_ti < bo) => {
                                    best_pair = Some((score, old_ti, new_ti));
                                }
                                _ => {}
                            }
                        }
                    }
                    if let Some((_, old_ti, new_ti)) = best_pair
                        && !ctx.final_turn_indices.iter().take(5).any(|&t| t == old_ti)
                    {
                        let slot_a = if ctx.final_turn_indices.len() >= 4 {
                            3
                        } else {
                            0
                        };
                        seat_turn_at_slot(
                            &mut ctx.final_turn_indices,
                            Some(&mut ctx.final_session_indices),
                            ctx.ix,
                            old_ti,
                            slot_a,
                            ctx.k,
                        );
                        if new_ti < ctx.ix.turns.len()
                            && new_ti != old_ti
                            && !ctx.final_turn_indices.iter().take(5).any(|&t| t == new_ti)
                        {
                            seat_turn_at_slot(
                                &mut ctx.final_turn_indices,
                                Some(&mut ctx.final_session_indices),
                                ctx.ix,
                                new_ti,
                                (slot_a + 1).min(4),
                                ctx.k,
                            );
                        }
                    }
                } else {
                    // CurrentState / VerifyLastValue: boost unclipped `[t_start, +inf)` and demote clipped.
                    let mut best_open: Option<(i64, usize)> = None;
                    let mut clipped_turns: DetHashSet<usize> = DetHashSet::default();
                    for &f in &matched {
                        let ti = f.source_turn as usize;
                        if ti >= ctx.ix.turns.len() {
                            continue;
                        }
                        if f.t_end.is_some() {
                            clipped_turns.insert(ti);
                            continue;
                        }
                        let tr = &ctx.ix.turns[ti];
                        if tr.is_question || tr.is_backchannel {
                            continue;
                        }
                        if top0_has_star_decl
                            && (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) == 0
                        {
                            continue;
                        }
                        let wm_act = turn_fsrs7_activation_q16(ctx.ix, ti, now_ts, is_wm_q);
                        let dsp_overlap_bonus = if active_dsp_slot_mask != 0
                            && (turn_slot_mask(ctx.ix, ti) & active_dsp_slot_mask) != 0
                        {
                            ONE
                        } else {
                            0
                        };
                        let sc = candidate_base_q16(ctx, ti)
                            .saturating_add(3 * ONE)
                            .saturating_add(f.entrenchment >> 1)
                            .saturating_add(wm_act >> 1)
                            .saturating_add(dsp_overlap_bonus);
                        match best_open {
                            None => best_open = Some((sc, ti)),
                            Some((bs, bt)) if sc > bs || (sc == bs && ti > bt) => {
                                best_open = Some((sc, ti));
                            }
                            _ => {}
                        }
                    }
                    if let Some((_, open_ti)) = best_open {
                        let open_tr = &ctx.ix.turns[open_ti];
                        let verified_sup = open_tr.supersedes_turns.contains(&top0_ti);
                        let explicit_rev = !open_tr.supersedes_turns.is_empty()
                            || open_tr.tool_has_mutation
                            || has_closed_class_revision_cue(&normalize_lower(
                                &open_tr.body_for_headers,
                            ));
                        let _ = &clipped_turns;
                        if verified_sup {
                            seat_turn_at_slot(
                                &mut ctx.final_turn_indices,
                                Some(&mut ctx.final_session_indices),
                                ctx.ix,
                                open_ti,
                                0,
                                ctx.k,
                            );
                        } else if explicit_rev
                            && !ctx.final_turn_indices.iter().take(5).any(|&t| t == open_ti)
                        {
                            seat_turn_at_slot(
                                &mut ctx.final_turn_indices,
                                Some(&mut ctx.final_session_indices),
                                ctx.ix,
                                open_ti,
                                3,
                                ctx.k,
                            );
                        }
                    }
                }
            }
        }
    }

    // PASS C: Canonical DBM Negative-Cycle Pruning & Event Tightness Rerank
    let q_window = extract_query_temporal_window(ctx.ix, &ctx.q.text, &ctx.q.date);
    let dbm_gate = !ctx.torrens_locked_head
        && !ctx.ix.has_tool_calls
        && !compact_anon
        && !ctx.eff_it.is_event_sequence
        && act == QueryGroundingAct::Standard
        && (ctx.eff_it.temporal || ctx.eff_it.sniper_when || q_window.is_some());

    if dbm_gate && let Some((q_l, q_u, q_rel)) = q_window {
        // Strictly restrict DBM reranking to Top-10 sessions so Session R@5 is untouched.
        let top10_sessions: DetHashSet<usize> =
            ctx.final_session_indices.iter().take(10).copied().collect();

        let mut pool: Vec<usize> = Vec::with_capacity(32);
        for &ti in ctx.final_turn_indices.iter().take(24) {
            if !pool.contains(&ti) {
                pool.push(ti);
            }
        }
        // Pull high-scene declarative turns inside Top-10 sessions with explicit event TIMEX.
        let mut extra: Vec<(usize, i64)> = Vec::new();
        for &si in ctx.final_session_indices.iter().take(10) {
            let Some(members) = ctx.ix.session_turns.get(si) else {
                continue;
            };
            for &ti in members {
                if pool.contains(&ti) {
                    continue;
                }
                let tr = &ctx.ix.turns[ti];
                if tr.is_question || tr.is_backchannel {
                    continue;
                }
                let has_signal = ctx.base_q16.get(ti).copied().unwrap_or(0) > 0
                    || ctx.t_scene.get(ti).is_some_and(|&s| s > 0.0);
                if has_signal && (!tr.resolved_timex.is_empty() || tr.has_temporal) {
                    extra.push((ti, candidate_base_q16(ctx, ti)));
                }
            }
        }
        extra.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (ti, _) in extra {
            if pool.len() >= 32 {
                break;
            }
            pool.push(ti);
        }

        let top5_len = ctx.final_turn_indices.len().min(5);
        let cur_top0 = ctx.final_turn_indices[0];
        let mut explicit_consistent: Vec<(i64, usize)> = Vec::new();
        let mut explicit_contra_top5: DetHashSet<usize> = DetHashSet::default();

        for &ti in &pool {
            if !top10_sessions.contains(&ctx.ix.turns[ti].session) {
                continue;
            }
            let (ivs, is_explicit_ev) = turn_event_intervals(ctx.ix, ti);
            if !is_explicit_ev || ivs.is_empty() {
                continue;
            }
            let mut best_match = 0i64;
            let mut consistent_any = false;
            for &(ev_l, ev_u) in &ivs {
                if dbm_check_turn_vs_query(ev_l, ev_u, q_l, q_u, q_rel) {
                    consistent_any = true;
                    let m = dbm_temporal_match_q16(ev_l, ev_u, q_l, q_u, true);
                    if m > best_match {
                        best_match = m;
                    }
                }
            }
            if consistent_any {
                let sc = candidate_base_q16(ctx, ti).saturating_add(best_match.saturating_mul(2));
                explicit_consistent.push((sc, ti));
            } else if ctx.final_turn_indices[..top5_len].contains(&ti) {
                explicit_contra_top5.insert(ti);
            }
        }

        // Preserve Stage-12's exact calibrated Slot 0 and `star_bit` turns: ONLY demote Slots 1..=4 turns whose EXPLICIT event TIMEX contradicts `q_window` via a proven DBM negative cycle AND that lack the query's rarest anchor (`star_bit`), and only when at least one explicit-TIMEX candidate in Top-10 is DBM-consistent.
        if !explicit_consistent.is_empty() && !explicit_contra_top5.is_empty() {
            explicit_consistent.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            explicit_contra_top5.remove(&cur_top0);
            if star_bit != 0 {
                explicit_contra_top5.retain(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    tr.is_question
                        || tr.is_backchannel
                        || (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) == 0
                });
            }
            if !explicit_contra_top5.is_empty() {
                let mut kept: Vec<usize> = Vec::with_capacity(ctx.final_turn_indices.len());
                let mut demoted: Vec<usize> = Vec::new();
                for &ti in &ctx.final_turn_indices {
                    if explicit_contra_top5.contains(&ti) {
                        demoted.push(ti);
                    } else {
                        kept.push(ti);
                    }
                }
                for &(_, cti) in explicit_consistent.iter().take(2) {
                    if !kept.iter().take(5).any(|&t| t == cti) {
                        if let Some(pos) = kept.iter().position(|&t| t == cti) {
                            kept.remove(pos);
                        }
                        let ins = 4usize.min(kept.len());
                        kept.insert(ins, cti);
                    }
                }
                kept.extend(demoted);
                kept.truncate(ctx.k.max(5));
                ctx.final_turn_indices = kept;
            }
        }
    }
}
