use super::*;

// 2. PM-2 SAINTE-LAGUË APPORTIONMENT & xQuAD ASPECT DIVERSIFICATION

/// PM-2 Sainte-Laguë proportional seat apportionment (`SIGIR 2012`) across session clusters.
pub(in crate::retrieval) fn select_pm2_sainte_lague(
    session_turns: &[(usize, Vec<(usize, i64)>)],
    k: usize,
) -> Vec<usize> {
    if session_turns.is_empty() || k == 0 {
        return Vec::new();
    }

    struct ClusterState {
        session_id: usize,
        vote_q16: i64,
        seats: u64,
        cursor: usize,
        turns: Vec<(usize, i64)>,
    }

    let mut clusters: Vec<ClusterState> = Vec::with_capacity(session_turns.len());
    for (sid, raw_turns) in session_turns {
        if raw_turns.is_empty() {
            continue;
        }
        let mut sorted = raw_turns.clone();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Deduplicate by turn_idx keeping highest score.
        let mut dedup: Vec<(usize, i64)> = Vec::with_capacity(sorted.len());
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        for (ti, sc) in sorted {
            if seen.insert(ti) {
                dedup.push((ti, sc));
            }
        }
        if let Some(&(_, max_sc)) = dedup.first() {
            clusters.push(ClusterState {
                session_id: *sid,
                vote_q16: max_sc.max(0),
                seats: 0,
                cursor: 0,
                turns: dedup,
            });
        }
    }
    if clusters.is_empty() {
        return Vec::new();
    }

    let mut selected: Vec<usize> = Vec::with_capacity(k);
    let mut used_turns: BTreeSet<usize> = BTreeSet::new();

    for _ in 0..k {
        let mut best_cluster: Option<(usize, i128, i64, u64, usize)> = None;
        for (idx, cl) in clusters.iter_mut().enumerate() {
            while cl.cursor < cl.turns.len() && used_turns.contains(&cl.turns[cl.cursor].0) {
                cl.cursor += 1;
            }
            if cl.cursor >= cl.turns.len() {
                continue;
            }
            let divisor = (2 * cl.seats + 1) as i128;
            let quotient = ((cl.vote_q16 as i128) << 16) / divisor;
            let next_turn_score = cl.turns[cl.cursor].1;
            let better = match best_cluster {
                None => true,
                Some((_, b_q, b_sc, b_seats, b_sid)) => {
                    quotient > b_q
                        || (quotient == b_q && next_turn_score > b_sc)
                        || (quotient == b_q && next_turn_score == b_sc && cl.seats < b_seats)
                        || (quotient == b_q
                            && next_turn_score == b_sc
                            && cl.seats == b_seats
                            && cl.session_id < b_sid)
                }
            };
            if better {
                best_cluster = Some((idx, quotient, next_turn_score, cl.seats, cl.session_id));
            }
        }
        let Some((best_idx, _, _, _, _)) = best_cluster else {
            break;
        };
        let cl = &mut clusters[best_idx];
        let picked_ti = cl.turns[cl.cursor].0;
        cl.cursor += 1;
        cl.seats += 1;
        used_turns.insert(picked_ti);
        selected.push(picked_ti);
    }

    selected
}

/// xQuAD (`WWW 2010`) greedy multi-aspect turn selector in `Q16.16`.
pub(super) fn select_xquad_turns_q16(
    ix: &Index,
    plan: &QueryPlan,
    cands: &[(usize, i64)],
    k: usize,
    lock_slot0: Option<usize>,
) -> Vec<usize> {
    if cands.is_empty() || k == 0 {
        return Vec::new();
    }
    let pool: Vec<(usize, i64)> = cands.iter().copied().take(DPP_MAX_CANDS).collect();
    let n_turns = (ix.turns.len() as u32).max(1);

    // Group non-excluded query terms by aspect group `g`.
    let mut group_exact: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut group_stem: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut group_ic: BTreeMap<usize, u64> = BTreeMap::new();
    for qt in &plan.terms {
        if plan.excluded_ids.contains(&qt.id) {
            continue;
        }
        let Some(g) = qt.group else {
            continue;
        };
        let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
        let ic = aspect_ic_q16(df, n_turns).max(ONE as u64 / 4);
        let entry = group_ic.entry(g).or_insert(0);
        if ic > *entry {
            *entry = ic;
        }
        if qt.exact_hit {
            group_exact.entry(g).or_default().push(qt.id);
        } else {
            group_stem.entry(g).or_default().push(qt.id);
        }
    }

    let aspects: Vec<usize> = group_ic.keys().copied().collect();
    if aspects.len() < 2 {
        return pool.iter().take(k).map(|&(ti, _)| ti).collect();
    }

    // Normalize P(a|q) proportional to aspect IC so sum_a P(a|q) == ONE.
    let ic_sum: i64 = aspects
        .iter()
        .map(|g| group_ic[g].min(i64::MAX as u64) as i64)
        .sum::<i64>()
        .max(1);
    let p_a_q: Vec<i64> = aspects
        .iter()
        .map(|g| div_q16(group_ic[g] as i64, ic_sum).clamp(1, ONE))
        .collect();

    let m = pool.len();
    let max_rel = pool.iter().map(|&(_, sc)| sc).max().unwrap_or(1).max(1);
    let rel_norm: Vec<i64> = pool
        .iter()
        .map(|&(_, sc)| div_q16(sc.max(0), max_rel).clamp(0, ONE))
        .collect();

    // Per-turn aspect coverage p(d|a) in {0, ONE/2, ONE}.
    let num_a = aspects.len();
    let mut p_d_a: Vec<Vec<i64>> = vec![vec![0; num_a]; m];
    for (idx, &(ti, _)) in pool.iter().enumerate() {
        let tr = &ix.turns[ti];
        for (ai, g) in aspects.iter().enumerate() {
            let exact_hit = group_exact.get(g).is_some_and(|ids| {
                ids.iter()
                    .any(|id| tr.content.contains(id) || tr.entities.contains(id))
            });
            if exact_hit {
                p_d_a[idx][ai] = ONE;
            } else {
                let stem_hit = group_stem.get(g).is_some_and(|ids| {
                    ids.iter().any(|id| {
                        tr.content.contains(id)
                            || tr.entities.contains(id)
                            || tr.coref_entities.contains(id)
                    })
                });
                if stem_hit {
                    p_d_a[idx][ai] = ONE >> 1;
                }
            }
        }
    }

    let mut prod_uncovered: Vec<i64> = vec![ONE; num_a];
    let mut used = vec![false; m];
    let mut selected: Vec<usize> = Vec::with_capacity(k.min(m));

    for step in 0..k.min(m) {
        let best_idx = if step == 0
            && let Some(lock_ti) = lock_slot0
            && let Some(pos) = pool.iter().position(|&(ti, _)| ti == lock_ti)
        {
            Some(pos)
        } else {
            let step_lambda = if step == 0 { 0 } else { XQUAD_LAMBDA_Q16 };
            let step_rel_w = ONE - step_lambda;
            let mut raw_divs = vec![0i64; m];
            let mut max_div: i64 = 0;
            for idx in 0..m {
                if used[idx] {
                    continue;
                }
                let mut dg: i64 = 0;
                for ai in 0..num_a {
                    let cov = p_d_a[idx][ai];
                    if cov == 0 || prod_uncovered[ai] == 0 {
                        continue;
                    }
                    let term = mul_q16(mul_q16(p_a_q[ai], cov), prod_uncovered[ai]);
                    dg = dg.saturating_add(term);
                }
                raw_divs[idx] = dg;
                if dg > max_div {
                    max_div = dg;
                }
            }
            let mut best: Option<(usize, i64, i64, usize)> = None;
            for idx in 0..m {
                if used[idx] {
                    continue;
                }
                let div_norm = if max_div > 0 {
                    div_q16(raw_divs[idx], max_div).clamp(0, ONE)
                } else {
                    0
                };
                let sc = mul_q16(step_rel_w, rel_norm[idx])
                    .saturating_add(mul_q16(step_lambda, div_norm));
                let ti = pool[idx].0;
                let better = match best {
                    None => true,
                    Some((_, b_sc, b_rel, b_ti)) => {
                        sc > b_sc
                            || (sc == b_sc && rel_norm[idx] > b_rel)
                            || (sc == b_sc && rel_norm[idx] == b_rel && ti < b_ti)
                    }
                };
                if better {
                    best = Some((idx, sc, rel_norm[idx], ti));
                }
            }
            best.map(|(idx, _, _, _)| idx)
        };

        let Some(chosen) = best_idx else {
            break;
        };
        used[chosen] = true;
        selected.push(pool[chosen].0);
        for ai in 0..num_a {
            let keep = ONE - p_d_a[chosen][ai];
            prod_uncovered[ai] = mul_q16(prod_uncovered[ai], keep);
        }
    }

    selected
}
