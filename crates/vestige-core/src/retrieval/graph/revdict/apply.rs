use super::*;

/// Deficit-gated Reverse-Dictionary + Push-PPR + Harmonic Laplacian + Intrinsic-IC ESA + `SAG2` bridge pass over `RankCtx`.
pub(in crate::retrieval) fn apply_revdict_harmonic_bridge(ctx: &mut RankCtx<'_>) {
    if ctx.nt == 0
        || ctx.ns == 0
        || (!ctx.has_named_speakers_eff && ctx.ns <= 12)
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.pref_on
        || ctx.eff_it.preference
        || ctx.eff_it.task_under_rules
        || ctx.final_turn_indices.is_empty()
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.sniper_how_many
    {
        return;
    }

    let ix = ctx.ix;
    let q_raw = raw_tokens(&ctx.q.text);
    let q_refs: Vec<&str> = q_raw.iter().map(String::as_str).collect();

    // Discover named speakers in the conversation so queries targeting a speaker stay aligned.
    let mut speaker_lowers: Vec<String> = Vec::new();
    for tr in ix.turns.iter().take(64) {
        if !tr.speaker.is_empty() && tr.speaker != "user" && tr.speaker != "assistant" {
            let sl = tr.speaker.to_ascii_lowercase();
            if !speaker_lowers.contains(&sl) {
                speaker_lowers.push(sl);
            }
        }
    }
    let queried_speakers: BTreeSet<String> = q_raw
        .iter()
        .filter(|w| speaker_lowers.iter().any(|sp| sp.eq_ignore_ascii_case(w)))
        .map(|w| w.to_ascii_lowercase())
        .collect();

    let q_group_cnt = ctx.plan.groups.len().min(64);
    let q_mask = if q_group_cnt == 64 {
        u64::MAX
    } else if q_group_cnt > 0 {
        (1u64 << q_group_cnt) - 1
    } else {
        0
    };
    let star_bit = lowest_df_star_bit(ctx, &speaker_lowers);

    let top5_has_star_bit = star_bit != 0
        && ctx.final_turn_indices.iter().take(5).any(|&ti| {
            let tr = &ix.turns[ti];
            !tr.is_question
                && !tr.is_backchannel
                && (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) != 0
        });
    let top5_has_any_exact = q_mask != 0
        && ctx
            .final_turn_indices
            .iter()
            .take(5)
            .any(|&ti| (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & q_mask) != 0);
    let is_inferential = is_open_domain_inferential_shape(&q_refs);
    let is_bio_hypernym = is_biographical_hypernym_shape(&q_refs);
    // Restrict reverse-dictionary/harmonic expansion strictly to genuine zero-overlap deficits, explicit open-domain inferential queries, or ungrounded biographical hypernym queries so solved factual / temporal / multi-session queries keep 100% latency & Top-5 integrity.
    let has_deficit = if ctx.has_named_speakers_eff {
        !top5_has_any_exact || is_inferential
    } else if ctx.eff_it.temporal
        || ctx.eff_it.sniper_when
        || ctx.eff_it.current_state
        || ctx.eff_it.preference
        || ctx.pref_on
    {
        !top5_has_any_exact
    } else {
        ctx.deficit_a
            || ctx.has_ungrounded_rare_oov
            || !top5_has_any_exact
            || is_inferential
            || (is_bio_hypernym && !top5_has_star_bit)
    };
    if !has_deficit {
        return;
    }

    // Build filtered non-speaker query content words (`<= 10`).
    let q_words_owned: Vec<String> = collect_content_words(&q_refs, 12)
        .into_iter()
        .filter(|w| !queried_speakers.contains(w))
        .take(10)
        .collect();
    if q_words_owned.is_empty() {
        return;
    }
    let q_word_refs: Vec<&str> = q_words_owned.iter().map(String::as_str).collect();

    // 1. Reverse-Dictionary canonical headwords (`<= 8`).
    let rd_heads = reverse_dict_headwords(ix, &q_word_refs);
    let rd_map: DetHashMap<u32, i64> = rd_heads.iter().copied().collect();

    // 2. Local Push-PPR concepts mapped to corpus vocabulary IDs (`<= 20`).
    let ppr_terms = query_local_push_ppr(ix, &q_words_owned);
    let mut ppr_vid_map: DetHashMap<u32, i64> = DetHashMap::default();
    for (concept, mass_q16) in &ppr_terms {
        if let Some(vid) = ix.vocab.get(concept) {
            let e = ppr_vid_map.entry(vid).or_insert(0);
            *e = (*e).max(*mass_q16);
        }
    }

    // 3. Deterministic `SAG2` 4-signal sentence-anchored bridge terms from Top-10 seeds.
    let mut q_and_rd_ids: DetHashSet<u32> = DetHashSet::default();
    for qt in &ctx.plan.terms {
        if qt.exact_hit {
            q_and_rd_ids.insert(qt.id);
        }
    }
    for &(vid, _) in &rd_heads {
        q_and_rd_ids.insert(vid);
    }
    let mut sag2_seeds: Vec<(usize, i64)> = Vec::with_capacity(SAG2_MAX_SEEDS);
    for &ti in ctx.final_turn_indices.iter().take(SAG2_MAX_SEEDS) {
        let sc_q16 = ieee754_bits_to_q16(ctx.t_scene.get(ti).copied().unwrap_or(0.0).to_bits())
            .min(i64::MAX as u64) as i64;
        sag2_seeds.push((ti, sc_q16.max(ONE >> 4)));
    }
    let sag2_terms = sag2_extract_bridge_terms(ix, &sag2_seeds, &q_and_rd_ids, SAG2_TOP_L);

    // 4. Assemble bounded candidate pool: Top-24 sessions + SAG2/RD unseen declarative turns.
    let mut cand_sessions: Vec<usize> = Vec::with_capacity(MAX_CANDIDATE_SESSIONS);
    for &si in ctx
        .final_session_indices
        .iter()
        .take(MAX_CANDIDATE_SESSIONS)
    {
        if !cand_sessions.contains(&si) {
            cand_sessions.push(si);
        }
    }
    for &(vid, _) in rd_heads.iter().take(6) {
        if let Some(post) = ix.s_postings.get(vid as usize) {
            for &si_u32 in post.iter().take(4) {
                let si = si_u32 as usize;
                if si < ctx.ns
                    && !cand_sessions.contains(&si)
                    && cand_sessions.len() < MAX_CANDIDATE_SESSIONS
                {
                    cand_sessions.push(si);
                }
            }
        }
    }

    let mut cand_turns: Vec<usize> = Vec::with_capacity(MAX_SCORED_TURNS);
    let mut cand_seen: DetHashSet<usize> = DetHashSet::default();
    let mut sag2_turn_bonus: DetHashMap<usize, i64> = DetHashMap::default();

    let speaker_ok = |ti: usize| -> bool {
        if queried_speakers.is_empty() {
            return true;
        }
        let tr = &ix.turns[ti];
        let sp = tr.speaker.to_ascii_lowercase();
        if queried_speakers.contains(&sp) {
            return true;
        }
        queried_speakers.iter().any(|qs| {
            ix.vocab
                .get(qs)
                .is_some_and(|vid| tr.content.contains(&vid) || tr.entities.contains(&vid))
        })
    };

    let nt_cap = ctx.nt;
    let push_turn = |ti: usize, list: &mut Vec<usize>, seen: &mut DetHashSet<usize>| {
        if ti >= nt_cap || list.len() >= MAX_SCORED_TURNS || !seen.insert(ti) {
            return;
        }
        let tr = &ix.turns[ti];
        if tr.is_question || tr.is_backchannel || turn_is_superseded(ix, ti) || !speaker_ok(ti) {
            return;
        }
        list.push(ti);
    };

    // Priority A: Unseen turns hitting Reverse-Dictionary canonical headwords.
    for &(vid, _) in &rd_heads {
        if let Some(post) = ix.t_postings.get(vid as usize) {
            for &ti_u32 in post.iter().take(4) {
                push_turn(ti_u32 as usize, &mut cand_turns, &mut cand_seen);
            }
        }
    }
    // Priority B: Unseen turns pulled by `SAG2` bridge terms (with reciprocal rank `1 / (60 + r)`).
    for (rank_idx, &(vid, a_r)) in sag2_terms.iter().enumerate() {
        let rr_q16 = ONE / (60 + rank_idx as i64);
        let term_sc = (a_r >> 2).saturating_add(rr_q16).min(ONE);
        if let Some(post) = ix.t_postings.get(vid as usize) {
            for &ti_u32 in post.iter().take(4) {
                let ti = ti_u32 as usize;
                if ti < ctx.nt {
                    let e = sag2_turn_bonus.entry(ti).or_insert(0);
                    *e = e.saturating_add(term_sc).min(ONE * 2);
                    push_turn(ti, &mut cand_turns, &mut cand_seen);
                }
            }
        }
    }
    // Priority C: Top declarative turns from the Top-24 candidate sessions.
    for &si in &cand_sessions {
        let mut sess_decl: Vec<(usize, u64)> = ix.session_turns[si]
            .iter()
            .copied()
            .filter(|&ti| {
                let tr = &ix.turns[ti];
                !tr.is_question
                    && !tr.is_backchannel
                    && !turn_is_superseded(ix, ti)
                    && speaker_ok(ti)
            })
            .map(|ti| {
                let sc = ieee754_bits_to_q16(ctx.t_scene.get(ti).copied().unwrap_or(0.0).to_bits());
                (ti, sc)
            })
            .collect();
        sess_decl.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(ti, _) in sess_decl.iter().take(3) {
            push_turn(ti, &mut cand_turns, &mut cand_seen);
        }
    }

    if cand_turns.is_empty() {
        return;
    }

    // 5. Precompute query word profiles ONCE and cache candidate word profiles across turns.
    let q_profiles: Vec<WordSymbolicProfile> = q_words_owned
        .iter()
        .map(|w| build_word_profile(w))
        .collect();
    let q_prof_refs: Vec<&WordSymbolicProfile> = q_profiles.iter().collect();
    let mut word_cache: DetHashMap<String, WordSymbolicProfile> = DetHashMap::default();

    struct TurnBridgeEval {
        ti: usize,
        si: usize,
        pre_q16: i64,
        total_q16: i64,
        turn_words: Vec<String>,
        has_star: bool,
    }

    let mut evals: Vec<TurnBridgeEval> = Vec::with_capacity(cand_turns.len());
    for &ti in &cand_turns {
        let tr = &ix.turns[ti];
        let mut rd_sc: i64 = 0;
        let mut ppr_sc: i64 = 0;
        for &cid in &tr.content {
            if let Some(&v) = rd_map.get(&cid) {
                rd_sc = rd_sc.saturating_add(v);
            }
            if let Some(&v) = ppr_vid_map.get(&cid) {
                ppr_sc = ppr_sc.saturating_add(v);
            }
        }
        rd_sc = rd_sc.min(ONE * 2);
        ppr_sc = ppr_sc.min(ONE * 2);
        let sag2_sc = sag2_turn_bonus.get(&ti).copied().unwrap_or(0).min(ONE * 2);

        let turn_words = turn_rare_content_words(ix, ti, 12);
        for w in &turn_words {
            if !word_cache.contains_key(w) {
                word_cache.insert(w.clone(), build_word_profile(w));
            }
        }
        let d_refs: Vec<&WordSymbolicProfile> = turn_words
            .iter()
            .filter_map(|w| word_cache.get(w))
            .collect();
        let bma_q16 = score_profiles_bma_q16(&q_prof_refs, &d_refs);

        let pre_q16 = (rd_sc >> 1)
            .saturating_add(ppr_sc >> 2)
            .saturating_add(sag2_sc >> 2)
            .saturating_add(bma_q16);
        let has_star =
            star_bit != 0 && (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) != 0;

        if pre_q16 > 0 {
            evals.push(TurnBridgeEval {
                ti,
                si: tr.session,
                pre_q16,
                total_q16: pre_q16,
                turn_words,
                has_star,
            });
        }
    }

    if evals.is_empty() {
        return;
    }

    // Refine top-16 candidates with full 16-sweep Harmonic Laplacian Voltage Relaxation.
    evals.sort_unstable_by(|a, b| b.pre_q16.cmp(&a.pre_q16).then_with(|| a.ti.cmp(&b.ti)));
    for ev in evals.iter_mut().take(MAX_HARMONIC_TURNS) {
        let d_refs: Vec<&WordSymbolicProfile> = ev
            .turn_words
            .iter()
            .filter_map(|w| word_cache.get(w))
            .collect();
        let harm_q16 = local_harmonic_bridge_q16(&q_prof_refs, &d_refs);
        ev.total_q16 = ev.pre_q16.saturating_add(q16_mul(harm_q16, 26_214));
    }

    // Final deterministic ranking of proven symbolic bridge candidates.
    evals.sort_unstable_by(|a, b| b.total_q16.cmp(&a.total_q16).then_with(|| a.ti.cmp(&b.ti)));

    // 6. Owner-Directive Bounded Score Updates (`<= 0.35 * max_bm25` when `star_bit` is covered).
    let max_t_bm25_q16 =
        ieee754_bits_to_q16(ctx.lexical_tmax.max(1.0).to_bits()).min(i64::MAX as u64) as i64;
    let max_s_bm25_q16 =
        ieee754_bits_to_q16(ctx.smax.max(1.0).to_bits()).min(i64::MAX as u64) as i64;
    let cap_ratio_q16 = if top5_has_star_bit || top5_has_any_exact {
        STAR_COVERED_CAP_Q16
    } else {
        ZERO_OVERLAP_CAP_Q16
    };
    let turn_add_cap_q16 = q16_mul(max_t_bm25_q16, cap_ratio_q16);
    let sess_add_cap_q16 = q16_mul(max_s_bm25_q16, cap_ratio_q16);
    let best_total = evals[0].total_q16.max(1);

    let mut sess_best_q16: BTreeMap<usize, i64> = BTreeMap::new();
    for ev in &evals {
        if ev.total_q16 < BRIDGE_MIN_PROOF_Q16 {
            continue;
        }
        let norm_q16 = q16_div(ev.total_q16, best_total).clamp(0, ONE);
        let add_t_q16 = q16_mul(turn_add_cap_q16, norm_q16).min(turn_add_cap_q16);
        if ev.ti < ctx.t_bridge.len() && add_t_q16 > 0 {
            ctx.t_bridge[ev.ti] += (add_t_q16 as f32) / (ONE as f32);
        }
        let e = sess_best_q16.entry(ev.si).or_insert(0);
        *e = (*e).max(norm_q16);
    }
    for (si, norm_q16) in sess_best_q16 {
        let add_s_q16 = q16_mul(sess_add_cap_q16, norm_q16).min(sess_add_cap_q16);
        if si < ctx.bridge_boost.len() && add_s_q16 > 0 {
            ctx.bridge_boost[si] += (add_s_q16 as f32) / (ONE as f32);
        }
    }

    // 7. Safe Slot Seating respecting `star_bit` Owner Directive & Torrens/Implicit Locks.
    let slot0_protected = ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || top5_has_star_bit
        || top5_has_any_exact;

    // Case A: Top-5 has ZERO exact `star_bit` coverage AND zero exact lexical overlap -> allow the strongest proven symbolic bridge into Slot 0 (with session sync).
    if !slot0_protected
        && let Some(top_ev) = evals.first()
        && top_ev.total_q16 >= STRONG_SLOT0_PROOF_Q16
    {
        if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == top_ev.ti) {
            ctx.final_turn_indices.remove(pos);
        }
        ctx.final_turn_indices.insert(0, top_ev.ti);
        if ctx.final_turn_indices.len() > ctx.k {
            ctx.final_turn_indices.truncate(ctx.k);
        }
        if let Some(spos) = ctx
            .final_session_indices
            .iter()
            .position(|&s| s == top_ev.si)
        {
            ctx.final_session_indices.remove(spos);
        }
        ctx.final_session_indices.insert(0, top_ev.si);
    }

    // Case B: Promote proven symbolic bridges strictly without disturbing calibrated exact-hit multi-hop / temporal Top-5 slates.
    let skip_case_b = (ctx.eff_it.multi_hop || ctx.eff_it.temporal || ctx.eff_it.sniper_when)
        && top5_has_any_exact;
    let top_window = ctx.k.min(5);
    let protect_top4 = top5_has_star_bit || (ctx.has_named_speakers_eff && top5_has_any_exact);
    let max_bridges = if protect_top4 { 1usize } else { 2usize };
    let min_evict_slot = if protect_top4 {
        top_window.saturating_sub(1)
    } else {
        2usize
    };
    let mut seated = 0usize;
    if !skip_case_b && top_window >= 3 {
        for ev in &evals {
            if seated >= max_bridges || ev.total_q16 < BRIDGE_MIN_PROOF_Q16 {
                break;
            }
            let top5_t_end = ctx.final_turn_indices.len().min(top_window);
            if ctx.final_turn_indices[..top5_t_end].contains(&ev.ti) {
                continue;
            }
            if ctx.final_turn_indices.len() < top_window {
                ctx.final_turn_indices.push(ev.ti);
            } else {
                // Pick the lowest-priority evictable slot in `min_evict_slot..top_window`.
                let victim_slot = (min_evict_slot..top_window).rev().find(|&slot| {
                    let cur_ti = ctx.final_turn_indices[slot];
                    let cur_tr = &ix.turns[cur_ti];
                    let cur_ex_mask = ctx.t_exact_mask.get(cur_ti).copied().unwrap_or(0);
                    let cur_decl_star = star_bit != 0
                        && !cur_tr.is_question
                        && !cur_tr.is_backchannel
                        && (cur_ex_mask & star_bit) != 0;
                    if cur_decl_star && !ev.has_star {
                        return false;
                    }
                    if protect_top4
                        && !cur_tr.is_question
                        && !cur_tr.is_backchannel
                        && (cur_ex_mask & q_mask) != 0
                        && !ev.has_star
                    {
                        return false;
                    }
                    true
                });
                let Some(slot) = victim_slot else {
                    continue;
                };
                if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == ev.ti) {
                    ctx.final_turn_indices.remove(pos);
                }
                let safe_slot = slot.min(ctx.final_turn_indices.len());
                ctx.final_turn_indices.insert(safe_slot, ev.ti);
            }
            if ctx.final_turn_indices.len() > ctx.k {
                ctx.final_turn_indices.truncate(ctx.k);
            }

            // Synchronize session into `min_evict_slot..top_window` without evicting `star_bit` sessions.
            let top5_s_end = ctx.final_session_indices.len().min(top_window);
            if !ctx.final_session_indices[..top5_s_end].contains(&ev.si) {
                if ctx.final_session_indices.len() < top_window {
                    ctx.final_session_indices.push(ev.si);
                } else if let Some(s_slot) = (min_evict_slot..top_window).rev().find(|&slot| {
                    let cur_si = ctx.final_session_indices[slot];
                    let cur_has_star = star_bit != 0
                        && (ctx.s_exact_mask.get(cur_si).copied().unwrap_or(0) & star_bit) != 0;
                    !cur_has_star || ev.has_star
                }) {
                    if let Some(pos) = ctx.final_session_indices.iter().position(|&s| s == ev.si) {
                        ctx.final_session_indices.remove(pos);
                    }
                    let safe_slot = s_slot.min(ctx.final_session_indices.len());
                    ctx.final_session_indices.insert(safe_slot, ev.si);
                }
            }
            seated += 1;
        }
    }

    if ctx.final_session_indices.len() > ctx.k.max(5) {
        ctx.final_session_indices.truncate(ctx.k.max(5));
    }
}
