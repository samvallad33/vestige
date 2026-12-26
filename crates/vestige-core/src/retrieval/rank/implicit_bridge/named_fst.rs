use super::*;

/// Regime B: Named-speaker Open-Domain FST ConceptNet + WordNet + Wikidata + Roget + GeoNames + B4 WordNet co-hyponym/LCS sibling bridge + Engine #6 Signed Galois Lattice + zero-substance greeting/filler lockout + mandatory Regime B session sync.
pub(super) fn apply_named_open_domain_fst_bridge(ctx: &mut RankCtx<'_>) {
    if !ctx.has_named_speakers_eff
        || ctx.ix.has_tool_calls
        || ctx.eff_it.sniper_when
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.multi_hop
        || ctx.eff_it.task_under_rules
        || ctx.torrens_locked_head
    {
        return;
    }

    let q_toks_owned = raw_tokens(&ctx.q.text);
    let q_toks_ref: Vec<&str> = q_toks_owned.iter().map(String::as_str).collect();
    if !is_open_domain_inferential_shape(&q_toks_ref) {
        return;
    }
    let strict_epistemic = is_strict_epistemic_inferential(&q_toks_ref);

    let mut speaker_vocab: DetHashSet<String> = DetHashSet::default();
    for tr in &ctx.ix.turns {
        if !tr.speaker.is_empty() {
            speaker_vocab.insert(tr.speaker.to_ascii_lowercase());
        }
    }
    let bindings = ctx.ix.nicks.bindings_in(&ctx.q.text);
    let mut queried_speakers: Vec<String> = Vec::new();
    for tok in &q_toks_owned {
        let low = tok.to_ascii_lowercase();
        let canon = bindings.get(&low).cloned().unwrap_or(low);
        if speaker_vocab.contains(&canon) && !queried_speakers.contains(&canon) {
            queried_speakers.push(canon);
        }
    }
    let single_sp = (queried_speakers.len() == 1).then(|| queried_speakers[0].as_str());

    let maps = build_fst_concept_map(ctx, &speaker_vocab);
    if maps.direct_weights.is_empty()
        && maps.fst_weights.is_empty()
        && maps.sibling_weights.is_empty()
    {
        return;
    }

    let t0 = ctx.final_turn_indices[0];

    // Pass 1: score FST + B4 sibling channels across turns to select Engine #6 Galois pool.
    struct PrelimTurn {
        ti: usize,
        si: usize,
        sp_ok: bool,
        is_pref_hab: bool,
        d: f32,
        f: f32,
        sib_w: f32,
        dh: u32,
        fh: u32,
        sh: u32,
        prelim_raw: f32,
    }
    let mut prelim: Vec<PrelimTurn> = Vec::with_capacity(ctx.nt);
    let mut t0_prelim: Option<(f32, f32, f32, u32, u32, u32, bool, bool)> = None;
    for ti in 0..ctx.nt {
        let tr = &ctx.ix.turns[ti];
        let sp_ok = single_sp.is_none_or(|sp| tr.speaker.eq_ignore_ascii_case(sp));
        let is_pref_hab = is_speaker_preference_or_habit_turn(tr);
        let allow_sib = single_sp.is_some() && sp_ok && !tr.is_question && !tr.is_backchannel;
        let skip_other = single_sp.is_some() && sp_ok;
        let (d, f, sib, dh, fh, sh) = score_turn_concepts_full(tr, &maps, allow_sib, skip_other);
        let sib_w = if is_pref_hab { sib * 1.35 } else { sib * 0.78 };
        if ti == t0 {
            t0_prelim = Some((d, f, sib_w, dh, fh, sh, sp_ok, is_pref_hab));
        }
        if tr.is_standing_policy {
            continue;
        }
        let prelim_raw = d + f + sib_w;
        if prelim_raw > 0.0 || (sp_ok && is_pref_hab) {
            prelim.push(PrelimTurn {
                ti,
                si: tr.session,
                sp_ok,
                is_pref_hab,
                d,
                f,
                sib_w,
                dh,
                fh,
                sh,
                prelim_raw,
            });
        }
    }

    // Build bounded candidate pool for Engine #6 (Signed Galois Lattice & Exclusion-Cone Resonance).
    let mut galois_pool: Vec<usize> = Vec::with_capacity(96);
    let mut galois_seen: DetHashSet<usize> = DetHashSet::default();
    for &ti in ctx.final_turn_indices.iter().take(20) {
        if galois_seen.insert(ti) {
            galois_pool.push(ti);
        }
    }
    let mut top_prelim_idx: Vec<usize> = (0..prelim.len()).collect();
    top_prelim_idx.sort_by(|&a, &b| {
        prelim[b]
            .prelim_raw
            .partial_cmp(&prelim[a].prelim_raw)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| prelim[a].ti.cmp(&prelim[b].ti))
    });
    for &idx in top_prelim_idx.iter().take(48) {
        let ti = prelim[idx].ti;
        if galois_seen.insert(ti) {
            galois_pool.push(ti);
        }
    }
    let mut hab_added = 0usize;
    for pt in &prelim {
        if hab_added >= 32 {
            break;
        }
        if pt.sp_ok && pt.is_pref_hab && galois_seen.insert(pt.ti) {
            galois_pool.push(pt.ti);
            hab_added += 1;
        }
    }
    let exclude_sp_set: BTreeSet<String> = speaker_vocab.iter().cloned().collect();
    let galois_scores =
        score_signed_galois_candidates_q16(ctx.ix, &ctx.q.text, &galois_pool, &exclude_sp_set);
    let sheaf_scores = crate::retrieval::graph::sheaf_mobius_q16::evaluate_sheaf_mobius_pool_q16(
        ctx.ix,
        &ctx.q.text,
        &galois_pool,
        &exclude_sp_set,
    );

    let compute_turn_score = |ti: usize,
                              d: f32,
                              f: f32,
                              sib_w: f32,
                              dh: u32,
                              fh: u32,
                              sh: u32,
                              sp_ok: bool,
                              is_pref_hab: bool|
     -> (f32, f32, f32, f32, u32) {
        let tr = &ctx.ix.turns[ti];
        let g_sc = galois_scores.get(&ti).copied().unwrap_or_default();
        let sh_sc = sheaf_scores.get(&ti).copied().unwrap_or_default();
        let heyting_lift = if sp_ok && !tr.is_question && sh_sc.heyting_entail_q16 > 0 {
            ((sh_sc.heyting_entail_q16 as f32) / 65_536.0).min(3.0) * 1.25
        } else {
            0.0
        };
        let neg_compat_lift = if sp_ok && !tr.is_question && sh_sc.heyting_neg_compat_q16 > 0 {
            ((sh_sc.heyting_neg_compat_q16 as f32) / 65_536.0).min(2.5) * 1.15
        } else {
            0.0
        };
        let sheaf_pos = if sp_ok && !tr.is_question && sh_sc.sheaf_harmony_q16 > 0 {
            ((sh_sc.sheaf_harmony_q16 as f32) / 65_536.0).min(3.5) * 1.10
        } else {
            0.0
        };
        let galois_meet =
            ((g_sc.galois_meet_q16 as f32) / 65_536.0).min(6.0) * 0.95 + heyting_lift + sheaf_pos;
        let hazard = if sp_ok && !tr.is_question {
            ((g_sc.hazard_resonance_q16 as f32) / 65_536.0).min(4.0) * 1.35 + neg_compat_lift
        } else {
            0.0
        };
        let cohomology_veto =
            if sh_sc.heyting_neg_compat_q16 <= -16_384 || sh_sc.sheaf_harmony_q16 <= -16_384 {
                0.38
            } else {
                1.0
            };
        let raw_concept = (d + f + sib_w + galois_meet + hazard) * cohomology_veto;
        let sp_mul = if single_sp.is_some() {
            if sp_ok { 1.55 } else { 0.55 }
        } else {
            1.0
        };
        let hab_mul = if sp_ok && is_pref_hab { 1.28 } else { 1.0 };
        let decl_mul = if tr.is_pure_info_question {
            0.65
        } else if tr.is_question {
            0.88
        } else {
            1.12
        };
        let total_hits = dh
            + fh
            + sh
            + u32::from(g_sc.galois_meet_q16 > 0)
            + u32::from(hazard > 0.0)
            + u32::from(sh_sc.heyting_entail_q16 >= 16_384 || sh_sc.sheaf_harmony_q16 >= 16_384);
        let multi_hit_bonus = if total_hits >= 3 {
            1.35
        } else if total_hits >= 2 {
            1.20
        } else {
            1.0
        };
        let total = raw_concept * sp_mul * hab_mul * decl_mul * multi_hit_bonus
            + 0.10 * ctx.t_scene[ti].max(0.0);
        (total, raw_concept, galois_meet, hazard, total_hits)
    };

    let (d0, f0, sib0, dh0, fh0, sh0, t0_sp_ok, t0_pref_hab) =
        t0_prelim.unwrap_or((0.0, 0.0, 0.0, 0, 0, 0, true, false));
    let tr0 = &ctx.ix.turns[t0];
    let t0_greeting = is_zero_substance_greeting_with_hits(tr0, dh0, fh0 + sh0);
    let (mut t0_total, raw0, galois0, hazard0, _t0_hits) =
        compute_turn_score(t0, d0, f0, sib0, dh0, fh0, sh0, t0_sp_ok, t0_pref_hab);

    struct ScoredCand {
        ti: usize,
        si: usize,
        sp_ok: bool,
        total: f32,
        raw_concept: f32,
        dh: u32,
        fh: u32,
        sh: u32,
        galois_meet: f32,
        hazard: f32,
        total_hits: u32,
    }
    let mut cands: Vec<ScoredCand> = Vec::with_capacity(prelim.len());
    // Track top-2 declarative speaker turn base scores per session for multi-turn coherence.
    let mut sess_top2: DetHashMap<usize, (f32, f32)> = DetHashMap::default();
    for pt in &prelim {
        let tr = &ctx.ix.turns[pt.ti];
        let (total, raw_concept, galois_meet, hazard, total_hits) = compute_turn_score(
            pt.ti,
            pt.d,
            pt.f,
            pt.sib_w,
            pt.dh,
            pt.fh,
            pt.sh,
            pt.sp_ok,
            pt.is_pref_hab,
        );
        if total_hits == 0 || is_zero_substance_greeting_with_hits(tr, pt.dh, pt.fh + pt.sh) {
            continue;
        }
        if pt.sp_ok && !tr.is_question {
            let e = sess_top2.entry(pt.si).or_insert((0.0, 0.0));
            if total > e.0 {
                e.1 = e.0;
                e.0 = total;
            } else if total > e.1 {
                e.1 = total;
            }
        }
        cands.push(ScoredCand {
            ti: pt.ti,
            si: pt.si,
            sp_ok: pt.sp_ok,
            total,
            raw_concept,
            dh: pt.dh,
            fh: pt.fh,
            sh: pt.sh,
            galois_meet,
            hazard,
            total_hits,
        });
    }

    if cands.is_empty() {
        return;
    }

    // Apply bounded multi-turn session coherence bonus to both candidates and t0.
    for c in &mut cands {
        if c.sp_ok
            && let Some(&(s1, s2)) = sess_top2.get(&c.si)
        {
            let companion = if (c.total - s1).abs() < 1e-4 { s2 } else { s1 };
            if companion > 0.0 {
                c.total += 0.14 * companion.min(5.0);
            }
        }
    }
    if t0_sp_ok && let Some(&(s1, s2)) = sess_top2.get(&tr0.session) {
        let companion = if (t0_total - s1).abs() < 1e-4 { s2 } else { s1 };
        if companion > 0.0 {
            t0_total += 0.14 * companion.min(5.0);
        }
    }

    cands.sort_by(|a, b| {
        b.total
            .partial_cmp(&a.total)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.ti.cmp(&b.ti))
    });

    let best = &cands[0];
    let best_tr = &ctx.ix.turns[best.ti];
    let should_promote_head = best.ti != t0
        && (t0_greeting
            || (dh0 == 0
                && fh0 == 0
                && sh0 == 0
                && galois0 == 0.0
                && hazard0 == 0.0
                && best.sp_ok
                && (best.dh > 0
                    || best.fh + best.sh >= 2
                    || best.galois_meet > 0.0
                    || best.hazard > 0.0)
                && best.raw_concept >= 2.0)
            || (!t0_sp_ok
                && best.sp_ok
                && (dh0 == 0 || best.dh >= dh0)
                && best.total >= 1.15 * t0_total
                && best.raw_concept >= 1.6)
            || (strict_epistemic
                && best.sp_ok
                && !best_tr.is_pure_info_question
                && best.total >= 1.32 * t0_total
                && (best.raw_concept >= 2.2 || best.galois_meet > 0.0 || best.hazard > 0.0)
                && (best.total_hits >= 2 || best.raw_concept >= 1.45 * raw0))
            || (!strict_epistemic
                && best.sp_ok
                && !best_tr.is_pure_info_question
                && best.total >= 1.65 * t0_total
                && best.total_hits >= 2
                && (best.fh + best.sh >= 2 || best.galois_meet > 0.0 || best.hazard > 0.0)
                && best.raw_concept >= 3.0));

    let mut mutated_top5 = false;
    let mut head_synced_si: Option<usize> = None;
    if should_promote_head {
        if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == best.ti) {
            ctx.final_turn_indices.remove(pos);
        }
        ctx.final_turn_indices.insert(0, best.ti);
        mutated_top5 = true;
        // Regime B session sync: sync `best.si` to `final_session_indices[0]` unless the incumbent Stage-12 session head strictly dominates `best.si` on proven `s_score + bridge_boost`.
        let inc_s0 = ctx.final_session_indices.first().copied();
        let inc_dom = inc_s0.is_some_and(|s0| {
            s0 != best.si
                && (ctx.s_score[s0] + ctx.bridge_boost[s0])
                    > 1.25 * (ctx.s_score[best.si] + ctx.bridge_boost[best.si])
        });
        if !inc_dom {
            head_synced_si = Some(best.si);
        }
    } else if best.ti == t0
        && strict_epistemic
        && best.sp_ok
        && best.raw_concept >= 2.0
        && !ctx.final_session_indices.is_empty()
        && ctx.final_session_indices[0] != best.si
    {
        head_synced_si = Some(best.si);
    }

    // Seat up to 2 strong distinct-session FST/Galois bridged turns into greeting/courtesy, wrong-speaker, or zero-concept question tail slots inside Top-5.
    let mut seated = 0usize;
    let mut seen_s: DetHashSet<usize> = ctx
        .final_turn_indices
        .iter()
        .take(3)
        .map(|&ti| ctx.ix.turns[ti].session)
        .collect();
    for cand in cands.iter().take(10) {
        if seated >= 2 || cand.raw_concept < 2.0 || cand.total < 2.6 {
            break;
        }
        let top5 = ctx.final_turn_indices.len().min(5);
        if ctx.final_turn_indices[..top5].contains(&cand.ti) || !seen_s.insert(cand.si) {
            continue;
        }
        let mut repl: Option<usize> = None;
        for pos in (1..top5).rev() {
            let cur = ctx.final_turn_indices[pos];
            let cur_tr = &ctx.ix.turns[cur];
            let (_, _, cdh, cfh) = score_turn_concepts(cur_tr, &maps);
            let cur_wrong_sp = single_sp.is_some_and(|sp| !cur_tr.speaker.eq_ignore_ascii_case(sp));
            if is_zero_substance_greeting_with_hits(cur_tr, cdh, cfh)
                || (cdh == 0
                    && cfh == 0
                    && (cur_tr.is_question || (strict_epistemic && cur_wrong_sp)))
            {
                repl = Some(pos);
                break;
            }
        }
        if let Some(pos) = repl {
            if let Some(old) = ctx.final_turn_indices.iter().position(|&x| x == cand.ti) {
                ctx.final_turn_indices.remove(old);
            }
            let ins = pos.min(ctx.final_turn_indices.len());
            ctx.final_turn_indices.insert(ins, cand.ti);
            mutated_top5 = true;
            seated += 1;
        }
    }

    if (mutated_top5 || head_synced_si.is_some()) && !ctx.final_session_indices.is_empty() {
        let top5 = ctx.final_turn_indices.len().min(5);
        let mut synced_sess: Vec<usize> =
            Vec::with_capacity(ctx.final_session_indices.len() + top5);
        let mut seen_sync: DetHashSet<usize> = DetHashSet::default();
        if let Some(win_si) = head_synced_si
            && seen_sync.insert(win_si)
        {
            synced_sess.push(win_si);
        }
        for &ti in &ctx.final_turn_indices[..top5] {
            let si = ctx.ix.turns[ti].session;
            if seen_sync.insert(si) {
                synced_sess.push(si);
            }
        }
        for &si in &ctx.final_session_indices {
            if seen_sync.insert(si) {
                synced_sess.push(si);
            }
        }
        ctx.final_session_indices = synced_sess;
    }
}
