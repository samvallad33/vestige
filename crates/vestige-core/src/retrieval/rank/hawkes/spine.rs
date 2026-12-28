use super::*;

/// Score all eligible turns across the conversation using Hawkes Exogenous Root + Adjoint Cascade, Hearst Left-Directed QueryNovelty + Valley Depth, Kleinberg Burst Onset, and PM-Mean back-reference persistence, then run Martschat-Markert `isqrt` submodular greedy selection over distinct sessions and temporal epochs.
pub(in crate::retrieval) fn select_hawkes_genesis_spine(
    ix: &Index,
    query: &str,
    plan: &crate::retrieval::QueryPlan,
    s_score: &[f32],
    t_scene: &[f32],
    allow_assistant: bool,
    is_seq: bool,
    k: usize,
) -> Vec<HawkesTurnProfile> {
    let nt = ix.turns.len();
    let ns = ix.session_turns.len();
    if nt == 0 || ns == 0 || k == 0 {
        return Vec::new();
    }

    // Collect deduplicated selective topic terms (`df <= max(8, ns / 2)`), excluding meta-discourse request framing words (`summary`, `order`, `discussed`, `aspects`).
    let max_df = ((ns as u32) / 2).max(8);
    let mut q_terms: Vec<(u32, i64, bool)> = Vec::new(); // (tid, ic_q16, is_exact)
    let mut fallback_terms: Vec<(u32, i64, bool)> = Vec::new();
    let mut seen_tid: DetHashSet<u32> = DetHashSet::default();
    for qt in &plan.terms {
        if !seen_tid.insert(qt.id) {
            continue;
        }
        let df = ix.s_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 || df > max_df {
            continue;
        }
        let ic = aspect_ic_q16(df, ns as u32) as i64;
        let scaled = if qt.exact_hit { ic } else { (ic * 3) >> 2 };
        if scaled <= 0 {
            continue;
        }
        let nm = ix
            .vocab
            .names
            .get(qt.id as usize)
            .map(|s| s.strip_prefix("\u{1}stem:").unwrap_or(s.as_str()))
            .unwrap_or("");
        if is_meta_summary_scaffold(nm) {
            fallback_terms.push((qt.id, scaled, qt.exact_hit));
        } else {
            q_terms.push((qt.id, scaled, qt.exact_hit));
        }
    }
    if q_terms.is_empty() {
        q_terms = fallback_terms;
    }
    let total_q_ic: i64 = q_terms.iter().map(|t| t.1).sum();
    if q_terms.is_empty() || total_q_ic <= 0 {
        return Vec::new();
    }

    let max_s_sc = s_score.iter().copied().fold(0.0f32, f32::max);
    let min_topic_hits = if q_terms.iter().filter(|t| t.2).count() >= 2 {
        2usize
    } else {
        1usize
    };

    // Precompute latest appearance turn index for each corpus term (PM-Mean persistence AND-gate).
    let mut last_turn_of: DetHashMap<u32, usize> = DetHashMap::default();
    for (ti, tr) in ix.turns.iter().enumerate() {
        for &cid in &tr.content {
            last_turn_of.insert(cid, ti);
        }
    }

    // Single linear scan over `0..nt`: compute topic-grounded relevance `w_i`, Hearst left-directed `QueryNovelty`, and filter standing policies, backchannels, closures, and courtesy acks.
    let mut seen_left: DetHashSet<u32> = DetHashSet::default();
    let mut raw_cands: Vec<HawkesTurnProfile> = Vec::new();
    let mut max_rel: i64 = 0;

    for (ti, tr) in ix.turns.iter().enumerate() {
        if tr.is_backchannel
            || tr.is_standing_policy
            || (!allow_assistant && tr.field != 0)
            || is_discourse_closure_or_meta_echo(ix, ti, query)
        {
            continue;
        }
        let s_sc = s_score.get(tr.session).copied().unwrap_or(0.0);
        let mut rel_ic: i64 = 0;
        let mut novel_ic: i64 = 0;
        let mut exact_hits: usize = 0;
        for &(tid, w_ic, is_exact) in &q_terms {
            let hit = tr.content.contains(&tid) || tr.feats.iter().any(|f| f.id == tid);
            if hit {
                rel_ic = rel_ic.saturating_add(w_ic);
                if is_exact {
                    exact_hits += 1;
                }
            }
        }
        if rel_ic == 0 {
            continue;
        }
        // Require topic grounding before claiming left-directed novelty so stray single-word matches in off-topic early sessions cannot steal `QueryNovelty = 1.0`.
        let sess_grounded =
            max_s_sc <= 0.0 || s_sc >= 0.28 * max_s_sc || exact_hits >= min_topic_hits;
        if !sess_grounded {
            continue;
        }
        for &(tid, w_ic, _) in &q_terms {
            if (tr.content.contains(&tid) || tr.feats.iter().any(|f| f.id == tid))
                && seen_left.insert(tid)
            {
                novel_ic = novel_ic.saturating_add(w_ic);
            }
        }
        if is_short_courtesy_ack(ix, ti, novel_ic, is_seq) {
            continue;
        }
        // Blend topic IC with normalized BM25F session + turn relevance.
        let sess_rel_q16 = if max_s_sc > 0.0 {
            ((s_sc / max_s_sc).clamp(0.0, 1.0) * (ONE as f32)) as i64
        } else {
            ONE >> 1
        };
        let scene_bonus =
            ((t_scene.get(ti).copied().unwrap_or(0.0).clamp(0.0, 20.0)) * 3276.0) as i64;
        let opener_bonus = if ix.session_turns[tr.session].first() == Some(&ti) {
            ONE >> 2
        } else {
            0
        };
        let w_i = rel_ic
            .saturating_add(sess_rel_q16)
            .saturating_add(if exact_hits >= 2 { ONE >> 1 } else { 0 })
            .saturating_add(scene_bonus >> 1)
            .saturating_add(opener_bonus);
        if w_i > max_rel {
            max_rel = w_i;
        }
        let q_nov = qdiv(novel_ic, total_q_ic).clamp(0, ONE);
        let depth = local_valley_depth(ix, ti);

        // PM-Mean AND-gate persistence: fraction of turn's rare content terms (`df <= ns/3`) that recur in a strictly later session (`last_turn > end_of_session`).
        let sess_end = ix.session_turns[tr.session].last().copied().unwrap_or(ti);
        let rare_cap = ((ns as u32) / 3).max(4);
        let mut rare_tot = 0i64;
        let mut rare_persist = 0i64;
        for &cid in &tr.content {
            let df = ix.s_stats.df.get(&cid).copied().unwrap_or(0);
            if (1..=rare_cap).contains(&df) {
                rare_tot += 1;
                if last_turn_of.get(&cid).copied().unwrap_or(0) > sess_end {
                    rare_persist += 1;
                }
            }
        }
        let pm_persist = if rare_tot > 0 {
            ((rare_persist << 16) / rare_tot).clamp(0, ONE)
        } else {
            0
        };

        raw_cands.push(HawkesTurnProfile {
            turn_idx: ti,
            session_idx: tr.session,
            relevance: w_i,
            p_root: 0,
            cascade: 0,
            query_novelty: q_nov,
            valley_depth: depth,
            burst_onset: false,
            pm_persist,
            genesis_score: 0,
        });
    }

    if raw_cands.is_empty() || max_rel <= 0 {
        return Vec::new();
    }

    // Retain turns clearing a 25% relevance floor (prevents noisy 1-generic-word echoes from poisoning Hawkes excitation or Kleinberg gaps).
    let floor = (max_rel >> 2).max(1);
    let mut active: Vec<HawkesTurnProfile> = raw_cands
        .into_iter()
        .filter(|c| c.relevance >= floor || c.query_novelty >= (ONE >> 2))
        .collect();
    if active.is_empty() {
        return Vec::new();
    }

    // Normalize weights to ~[0, 2.0] for numerical stability in Hawkes forward/backward passes.
    let norm_div = max_rel.max(ONE);
    let events: Vec<(usize, i64)> = active
        .iter()
        .map(|c| {
            (
                c.turn_idx,
                qdiv(c.relevance, norm_div).clamp(16_384, ONE * 2),
            )
        })
        .collect();
    let hawkes_res = compute_hawkes_root_cascade(&events);

    let burst_positions: Vec<usize> = active.iter().map(|c| c.turn_idx).collect();
    let burst_onsets = detect_kleinberg_burst_onsets(&burst_positions);

    for (idx, cand) in active.iter_mut().enumerate() {
        let (pr, casc, h_sc) = hawkes_res[idx];
        cand.p_root = pr;
        cand.cascade = casc;
        cand.burst_onset = burst_onsets[idx];

        // Composite Genesis potential (Q16.16): Hawkes root-cascade + Hearst QueryNovelty * (1 + 0.5*Depth) + Kleinberg onset + PM-Mean persistence.
        let nov_term = qmul(cand.query_novelty, ONE + (cand.valley_depth >> 1));
        let onset_bonus = if cand.burst_onset { ONE >> 1 } else { 0 };
        let persist_bonus = qmul(cand.pm_persist, ONE >> 1);
        // Mild preference for earlier conversational inception when Hawkes/novelty tie.
        let early_ratio = (((nt.saturating_sub(cand.turn_idx)) as i64) << 16) / (nt.max(1) as i64);
        let early_bonus = qmul(early_ratio, ONE >> 2);
        cand.genesis_score = h_sc
            .saturating_add(nov_term.saturating_mul(2))
            .saturating_add(onset_bonus)
            .saturating_add(persist_bonus)
            .saturating_add(early_bonus);
    }

    // Keep at most the single best turn per session (top 24 sessions by genesis_score) for Martschat & Markert `isqrt` temporal + semantic submodular greedy selection.
    let mut best_by_sess: DetHashMap<usize, HawkesTurnProfile> = DetHashMap::default();
    for cand in active {
        best_by_sess
            .entry(cand.session_idx)
            .and_modify(|cur| {
                if cand.genesis_score > cur.genesis_score
                    || (cand.genesis_score == cur.genesis_score && cand.turn_idx < cur.turn_idx)
                {
                    *cur = cand;
                }
            })
            .or_insert(cand);
    }
    let mut pool: Vec<HawkesTurnProfile> = best_by_sess.into_values().collect();
    pool.sort_by(|a, b| {
        b.genesis_score
            .cmp(&a.genesis_score)
            .then_with(|| a.turn_idx.cmp(&b.turn_idx))
    });
    pool.truncate(24);
    if pool.len() <= k {
        return pool;
    }

    // Assign each candidate to one of 5 chronological epochs (`0..5`) and a temporal-lexical cluster.
    let epoch_of = |si: usize| -> usize { ((si * 5) / ns.max(1)).min(4) };
    let mut epoch_mass = [0u64; 5];
    let mut epoch_covered = [false; 5];
    let mut chosen: Vec<HawkesTurnProfile> = Vec::with_capacity(k);
    let mut used = vec![false; pool.len()];

    for _step in 0..k {
        let mut best_idx: Option<usize> = None;
        let mut best_gain: i64 = i64::MIN;
        for (pi, cand) in pool.iter().enumerate() {
            if used[pi] {
                continue;
            }
            let r_i = (cand.genesis_score.max(1) as u64).min(u64::MAX / 4);
            let ep = epoch_of(cand.session_idx);
            // Concave Martschat-Markert temporal-epoch marginal gain: isqrt(S + r_i) - isqrt(S).
            let delta_time =
                (isqrt_u64(epoch_mass[ep].saturating_add(r_i)) - isqrt_u64(epoch_mass[ep])) as i64;
            // Semantic redundancy penalty against already chosen turns (prevents near-duplicate slots).
            let max_sim = chosen
                .iter()
                .map(|c| turn_jaccard(ix, c.turn_idx, cand.turn_idx))
                .max()
                .unwrap_or(0);
            let sem_div = ONE.saturating_sub(max_sim.min(ONE));
            let ep_bonus = if !epoch_covered[ep] {
                cand.pm_persist >> 1
            } else {
                0
            };
            let gain = qmul(cand.genesis_score, (ONE >> 1) + (sem_div >> 1))
                .saturating_add(delta_time << 7)
                .saturating_add(ep_bonus);
            if gain > best_gain
                || (gain == best_gain
                    && best_idx.is_some_and(|bi| cand.turn_idx < pool[bi].turn_idx))
            {
                best_gain = gain;
                best_idx = Some(pi);
            }
        }
        let Some(bi) = best_idx else {
            break;
        };
        used[bi] = true;
        let picked = pool[bi];
        let ep = epoch_of(picked.session_idx);
        epoch_mass[ep] = epoch_mass[ep].saturating_add(picked.genesis_score.max(1) as u64);
        epoch_covered[ep] = true;
        chosen.push(picked);
    }

    chosen
}
