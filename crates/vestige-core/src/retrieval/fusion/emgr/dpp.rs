use super::*;

// 4. O(N^2 M) FAST CHOLESKY GREEDY MAP DETERMINANTAL POINT PROCESS (DPP)

/// Build L2-normalized sparse feature vector `phi_i` in `Q16.16` over `[IC-weighted content IDs, entity IDs, session_id tag]` (zero embeddings).
pub(super) fn build_turn_sparse_phi_q16(ix: &Index, ti: usize) -> Vec<(u64, i64)> {
    let tr = &ix.turns[ti];
    let n_turns = (ix.turns.len() as u32).max(1);
    let stop = stopwords();
    let mut raw: BTreeMap<u64, i64> = BTreeMap::new();

    for &cid in &tr.content {
        if let Some(name) = ix.vocab.names.get(cid as usize)
            && stop.contains(name.as_str())
        {
            continue;
        }
        let df = ix.t_own_stats.df.get(&cid).copied().unwrap_or(1);
        let ic = (aspect_ic_q16(df, n_turns) as i64).max(ONE >> 2);
        raw.insert(cid as u64, ic);
    }
    for &eid in tr.entities.iter().chain(tr.coref_entities.iter()) {
        let df = ix.t_own_stats.df.get(&eid).copied().unwrap_or(1);
        let ic = (aspect_ic_q16(df, n_turns) as i64).max(ONE >> 1);
        let ent_w = ic.saturating_add(ic >> 1); // 1.5x entity emphasis
        raw.insert((1u64 << 32) | (eid as u64), ent_w);
    }

    // Compute content+entity squared L2 norm in Q32.32, then set the session tag weight so same-session identity contributes an exact length-invariant 50% of ||phi||_2^2 (eliminating duplicate same-session reaction turns while keeping cross-session evidence orthogonal).
    let mut content_norm_sq: u128 = 0;
    for &w in raw.values() {
        let wu = w.max(0) as u128;
        content_norm_sq = content_norm_sq.saturating_add(wu.saturating_mul(wu));
    }
    let sess_w = if content_norm_sq > 0 {
        (isqrt_u128(content_norm_sq) as i64).max(ONE)
    } else {
        ONE
    };
    raw.insert((2u64 << 32) | (tr.session as u64), sess_w);

    let total_norm_sq =
        content_norm_sq.saturating_add((sess_w as u128).saturating_mul(sess_w as u128));
    let norm = (isqrt_u128(total_norm_sq) as i64).max(1);

    let mut phi: Vec<(u64, i64)> = Vec::with_capacity(raw.len());
    for (feat_key, w) in raw {
        let unit_w = div_q16(w, norm);
        if unit_w > 0 {
            phi.push((feat_key, unit_w));
        }
    }
    phi
}

/// Sparse dot product `<phi_a, phi_b>` in `Q16.16` over sorted `(key, weight_q16)` slices.
#[inline]
pub(super) fn sparse_dot_q16(a: &[(u64, i64)], b: &[(u64, i64)]) -> i64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut acc: i128 = 0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                acc = acc.saturating_add((a[i].1 as i128).saturating_mul(b[j].1 as i128));
                i += 1;
                j += 1;
            }
        }
    }
    ((acc >> 16).clamp(0, ONE as i128)) as i64
}

/// Fast `O(N^2 M)` Cholesky greedy MAP Determinantal Point Process selector (`NeurIPS 2018 arXiv:1709.05135`, Algorithm 1) over an exact PSD sparse lexical, entity, and session Gram kernel `L_{ij} = r_i * <phi_i, phi_j> * r_j`.
pub(in crate::retrieval) fn select_cholesky_dpp(
    ix: &Index,
    cands: &[(usize, i64)],
    k: usize,
) -> Vec<usize> {
    if cands.is_empty() || k == 0 {
        return Vec::new();
    }

    // Deduplicate candidate turns keeping maximum score, then take Top-M (M <= 40).
    let mut best_by_turn: BTreeMap<usize, i64> = BTreeMap::new();
    for &(ti, sc) in cands {
        if ti >= ix.turns.len() {
            continue;
        }
        let entry = best_by_turn.entry(ti).or_insert(i64::MIN);
        if sc > *entry {
            *entry = sc;
        }
    }
    let mut pool: Vec<(usize, i64)> = best_by_turn.into_iter().collect();
    pool.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pool.truncate(DPP_MAX_CANDS);

    let m = pool.len();
    let target_k = k.min(m);
    if target_k == 0 {
        return Vec::new();
    }

    // Build L2-normalized sparse feature vectors phi_i and quality scores r_i = exp(s_norm_i).
    let max_sc = pool.iter().map(|&(_, sc)| sc).max().unwrap_or(1).max(1);
    let phis: Vec<Vec<(u64, i64)>> = pool
        .iter()
        .map(|&(ti, _)| build_turn_sparse_phi_q16(ix, ti))
        .collect();
    let r_q16: Vec<i64> = pool
        .iter()
        .map(|&(_, sc)| {
            let s_norm = div_q16(sc.max(0), max_sc).clamp(0, ONE);
            exp_q16(s_norm)
        })
        .collect();

    // Construct symmetric PSD L-ensemble matrix L_{ij} in Q32.32 (`i128`).
    let mut l_q32: Vec<Vec<i128>> = vec![vec![0i128; m]; m];
    for i in 0..m {
        let ri = r_q16[i] as i128;
        let r_sq_q16 = (ri.saturating_mul(ri)) >> 16;
        l_q32[i][i] = r_sq_q16.saturating_mul(ONE as i128);
        for j in (i + 1)..m {
            let dot = sparse_dot_q16(&phis[i], &phis[j]) as i128;
            let rr_q16 = (ri.saturating_mul(r_q16[j] as i128)) >> 16;
            let val = rr_q16.saturating_mul(dot);
            l_q32[i][j] = val;
            l_q32[j][i] = val;
        }
    }

    // Chen et al. Algorithm 1: incremental Cholesky factor c[i] (Q16.16) and residual d2[i] (Q32.32).
    let mut d2: Vec<i128> = (0..m).map(|i| l_q32[i][i]).collect();
    let mut cholesky_c: Vec<Vec<i64>> = vec![Vec::with_capacity(target_k); m];
    let mut chosen = vec![false; m];
    let mut selected_indices: Vec<usize> = Vec::with_capacity(target_k);

    let argmax_remaining = |d2_slice: &[i128], chosen_slice: &[bool]| -> Option<usize> {
        let mut best: Option<(usize, i128, i64, usize)> = None;
        for i in 0..m {
            if chosen_slice[i] {
                continue;
            }
            let val = d2_slice[i];
            let (ti, sc) = pool[i];
            let better = match best {
                None => true,
                Some((_, b_val, b_sc, b_ti)) => {
                    val > b_val
                        || (val == b_val && sc > b_sc)
                        || (val == b_val && sc == b_sc && ti < b_ti)
                }
            };
            if better {
                best = Some((i, val, sc, ti));
            }
        }
        best.map(|(idx, _, _, _)| idx)
    };

    let Some(mut j) = argmax_remaining(&d2, &chosen) else {
        return Vec::new();
    };
    chosen[j] = true;
    selected_indices.push(j);

    for _step in 1..target_k {
        let d2_j = d2[j].max(0) as u128;
        let dj = isqrt_u128(d2_j) as i64;
        if dj < DPP_EPS_Q16 {
            break;
        }
        let dj_i128 = dj as i128;
        for i in 0..m {
            if chosen[i] {
                continue;
            }
            let mut dot_c: i128 = 0;
            for (&a, &b) in cholesky_c[j].iter().zip(cholesky_c[i].iter()) {
                dot_c = dot_c.saturating_add((a as i128).saturating_mul(b as i128));
            }
            let e_i = ((l_q32[j][i].saturating_sub(dot_c)) / dj_i128)
                .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            cholesky_c[i].push(e_i);
            let e_sq = (e_i as i128).saturating_mul(e_i as i128);
            d2[i] = d2[i].saturating_sub(e_sq).max(0);
        }
        let Some(next_j) = argmax_remaining(&d2, &chosen) else {
            break;
        };
        chosen[next_j] = true;
        selected_indices.push(next_j);
        j = next_j;
    }

    // If Cholesky terminated early due to numerical rank exhaustion, backfill remaining slots deterministically by base score.
    if selected_indices.len() < target_k {
        for (idx, &is_chosen) in chosen.iter().enumerate() {
            if !is_chosen {
                selected_indices.push(idx);
                if selected_indices.len() >= target_k {
                    break;
                }
            }
        }
    }

    selected_indices
        .into_iter()
        .map(|idx| pool[idx].0)
        .collect()
}

// 5. PIPELINE ENTRY POINT FOR RankCtx

/// Identify the query's lowest-DF exact non-stopword term ID (`star_id`) for Slot-0 safety.
pub(super) fn lowest_df_star_term(ix: &Index, plan: &QueryPlan) -> Option<u32> {
    let stop = stopwords();
    let mut best: Option<(u32, u32)> = None;
    for qt in &plan.terms {
        if !qt.exact_hit || plan.excluded_ids.contains(&qt.id) {
            continue;
        }
        if let Some(name) = ix.vocab.names.get(qt.id as usize) {
            let clean = name.strip_prefix("\u{1}ent:").unwrap_or(name.as_str());
            if clean.len() < 2 || stop.contains(clean) {
                continue;
            }
        }
        let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 {
            continue;
        }
        match best {
            None => best = Some((df, qt.id)),
            Some((b_df, b_id)) if df < b_df || (df == b_df && qt.id < b_id) => {
                best = Some((df, qt.id));
            }
            _ => {}
        }
    }
    best.map(|(_, id)| id)
}

#[inline]
pub(super) fn turn_has_term(ix: &Index, ti: usize, term_id: u32) -> bool {
    let tr = &ix.turns[ti];
    tr.content.contains(&term_id)
        || tr.entities.contains(&term_id)
        || tr.coref_entities.contains(&term_id)
}

#[inline]
pub(super) fn is_declarative_evidence(ix: &Index, ti: usize, query: &str) -> bool {
    let tr = &ix.turns[ti];
    !tr.is_question
        && !tr.is_backchannel
        && !turn_is_superseded(ix, ti)
        && !is_discourse_closure_or_meta_echo(ix, ti, query)
}

/// Splice a prioritized Top-`top_n` turn list into `final_turn_indices`, preserving original list length and tail candidates without duplicates.
pub(super) fn splice_top_turns(
    final_turn_indices: &mut Vec<usize>,
    prioritized: &[usize],
    top_n: usize,
) {
    if prioritized.is_empty() || final_turn_indices.is_empty() || top_n == 0 {
        return;
    }
    let orig_len = final_turn_indices.len();
    let mut next: Vec<usize> = Vec::with_capacity(orig_len);
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    for &ti in prioritized.iter().take(top_n) {
        if seen.insert(ti) {
            next.push(ti);
        }
    }
    for &ti in final_turn_indices.iter() {
        if next.len() >= orig_len {
            break;
        }
        if seen.insert(ti) {
            next.push(ti);
        }
    }
    *final_turn_indices = next;
}
