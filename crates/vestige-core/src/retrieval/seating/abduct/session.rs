use super::*;

pub(super) fn build_session_peyrard_model(
    ix: &Index,
    session_units: &[TurnLexUnits],
) -> SessionPeyrardModel {
    let mut sess_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut total_d: u32 = 0;

    for tu in session_units {
        for (unit, &cnt) in &tu.units {
            *sess_counts.entry(unit.clone()).or_insert(0) += cnt;
            total_d = total_d.saturating_add(cnt);
        }
    }
    total_d = total_d.max(1);
    let log2_total_d = log2_q16(total_d);
    let n_turns = (ix.turns.len() as u32).max(4);
    let log2_k_total = log2_q16(n_turns.saturating_mul(16).max(64));

    // Compute unnormalized log importance `z_w = alpha*log2(P_D(w)) - beta*log2(P_K(w))`.
    let mut raw_z: BTreeMap<String, i64> = BTreeMap::new();
    let mut z_max: i64 = i64::MIN;

    for (unit, &c_d) in &sess_counts {
        let log_pd = log2_q16(c_d.max(1)) - log2_total_d;
        let log_pk = if unit == STOP_BUCKET_KEY {
            // Stopwords/fillers occupy ~50% of background English probability mass.
            -ONE
        } else if let Some((m, h)) = unit.split_once('\u{2}') {
            // SALMA 2026 modifier-head bigram background rate: bounded by min(df(m), df(h)) / 2.
            let df_m = ix
                .vocab
                .get(m)
                .and_then(|id| ix.t_own_stats.df.get(&id).copied())
                .unwrap_or(1);
            let df_h = ix
                .vocab
                .get(h)
                .and_then(|id| ix.t_own_stats.df.get(&id).copied())
                .unwrap_or(1);
            let est_bg = (df_m.min(df_h) / 2).max(1);
            log2_q16(est_bg) - log2_k_total
        } else {
            let df = ix
                .vocab
                .get(unit.as_str())
                .and_then(|id| ix.t_own_stats.df.get(&id).copied())
                .unwrap_or(1);
            log2_q16(df.max(1)) - log2_k_total
        };

        let z = q16_mul(PEYRARD_ALPHA_Q16, log_pd) - q16_mul(PEYRARD_BETA_Q16, log_pk);
        if z > z_max {
            z_max = z;
        }
        raw_z.insert(unit.clone(), z);
    }

    if raw_z.is_empty() {
        return SessionPeyrardModel {
            log_p_dk_q16: BTreeMap::new(),
            fallback_log_p_dk_q16: -8 * ONE,
        };
    }

    // Exact integer log2(C_D) = z_max + log2(sum_u 2^(z_u - z_max)) where exp2_neg_q16 is 2^16-scaled.
    let mut sum_exp: u64 = 0;
    for &z in raw_z.values() {
        sum_exp = sum_exp.saturating_add(exp2_neg_q16(z - z_max));
    }
    let log2_c = z_max + log2_u64_q16_signed(sum_exp.max(1)) - (16 * ONE);

    let mut log_p_dk_q16: BTreeMap<String, i64> = BTreeMap::new();
    let mut min_log_p: i64 = 0;
    for (unit, z) in raw_z {
        let lp = (z - log2_c).min(0);
        if lp < min_log_p {
            min_log_p = lp;
        }
        log_p_dk_q16.insert(unit, lp);
    }

    SessionPeyrardModel {
        log_p_dk_q16,
        fallback_log_p_dk_q16: min_log_p.saturating_sub(ONE).max(-16 * ONE),
    }
}

/// Peyrard (ACL 2019 P19-1101) Eq. (5) negative KL divergence `-KL(P_T || P_{D/K})` in `Q16.16` augmented with `SALMA 2026` adjacent modifier-head bigrams.
pub(super) fn peyrard_kl_salience_q16(tu: &TurnLexUnits, model: &SessionPeyrardModel) -> i64 {
    if tu.total_units == 0 || tu.units.is_empty() {
        return -10 * ONE;
    }
    let total_t = tu.total_units;
    let log2_t = log2_q16(total_t);
    let mut theta: i64 = 0;

    for (unit, &c_t) in &tu.units {
        let p_t_q16 = q16_div(c_t as i64, total_t as i64);
        let log_pt = log2_q16(c_t.max(1)) - log2_t;
        let log_pdk = model
            .log_p_dk_q16
            .get(unit)
            .copied()
            .unwrap_or(model.fallback_log_p_dk_q16);
        let diff = log_pdk - log_pt;
        theta = theta.saturating_add(q16_mul(p_t_q16, diff));
    }

    theta.clamp(-16 * ONE, 4 * ONE)
}

// ALGORITHM 3: BIPARTITE ENTITY-TURN COHERENCE + RST ONO/MARCU FILTER

/// Build Centering role-weighted `(entity_id, role_weight_q16)` lists (`S=3, O=2, X=1`) for every turn in a session (`Guinaudeau & Strube, ACL 2013 P13-1010`).
pub(super) fn build_session_entity_roles(ix: &Index, s_turns: &[usize]) -> Vec<Vec<(u32, i64)>> {
    let mut out = Vec::with_capacity(s_turns.len());
    for &ti in s_turns {
        let tr = &ix.turns[ti];
        let mut role_map: BTreeMap<u32, i64> = BTreeMap::new();
        let seq_len = tr.seq.len();
        let subj_cut = (seq_len / 3).max(2);
        let obj_cut = ((seq_len * 2) / 3).max(subj_cut + 1);

        for (pos, &(exact_id, _stem_id)) in tr.seq.iter().enumerate() {
            if let Some(name) = ix.vocab.names.get(exact_id as usize)
                && is_closed_wrapper(name)
            {
                continue;
            }
            let is_proper = tr.entities.contains(&exact_id);
            let w = if is_proper || pos < subj_cut {
                ROLE_SUBJECT_Q16
            } else if pos < obj_cut {
                ROLE_OBJECT_Q16
            } else {
                ROLE_OTHER_Q16
            };
            let slot = role_map.entry(exact_id).or_insert(0);
            if w > *slot {
                *slot = w;
            }
        }
        // Ensure capitalized proper entities not in `seq` also carry Subject salience.
        for &eid in &tr.entities {
            let slot = role_map.entry(eid).or_insert(0);
            if ROLE_SUBJECT_Q16 > *slot {
                *slot = ROLE_SUBJECT_Q16;
            }
        }
        out.push(role_map.into_iter().collect());
    }
    out
}

/// Distance-decayed one-mode bipartite projection centrality multiplied by RST factor (`Q16.16`).
pub(super) fn coherence_rst_score_q16(
    local_idx: usize,
    turns_entities: &[Vec<(u32, i64)>],
    rst_mult_q16: i64,
) -> i64 {
    let ti = &turns_entities[local_idx];
    if ti.is_empty() {
        return 0;
    }
    let mut out_deg: i64 = 0;
    for (k_idx, tk) in turns_entities.iter().enumerate() {
        if k_idx == local_idx || tk.is_empty() {
            continue;
        }
        let dist = local_idx.abs_diff(k_idx) as i64;
        if dist > 16 {
            continue;
        }
        let mut shared_w: i64 = 0;
        let (mut i, mut j) = (0usize, 0usize);
        while i < ti.len() && j < tk.len() {
            match ti[i].0.cmp(&tk[j].0) {
                std::cmp::Ordering::Equal => {
                    shared_w = shared_w.saturating_add(q16_mul(ti[i].1, tk[j].1));
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        out_deg = out_deg.saturating_add(shared_w / dist.max(1));
    }

    // Normalize high raw sums (`S*S = 9 * ONE`) into a well-scaled `[0, 8 * ONE]` range.
    let norm_deg = (out_deg / 3).min(8 * ONE);
    let eff_deg = if norm_deg == 0 && rst_mult_q16 > RST_NEUTRAL_Q16 {
        // Standalone Marcu nucleus turn with concrete entities in a minimal 1-2 turn session.
        ONE / 2
    } else {
        norm_deg
    };
    q16_mul(eff_deg, rst_mult_q16)
}

// ALGORITHM 4B: COMPUTABLE SPERBER-WILSON RELEVANCE RATIO

pub(super) fn mean_content_surprisal_q16(ix: &Index, content_tokens: &[String]) -> i64 {
    if content_tokens.is_empty() {
        return 0;
    }
    let mut sum_ic: i64 = 0;
    let mut cnt: i64 = 0;
    for tok in content_tokens.iter().take(32) {
        sum_ic = sum_ic.saturating_add(word_ic_q16(ix, tok));
        cnt += 1;
    }
    if cnt == 0 { 0 } else { sum_ic / cnt }
}

pub(super) fn sperber_wilson_relevance_q16(
    abd_gain_q16: i64,
    mean_surprisal_q16: i64,
    ncs_q16: i64,
    len_tokens: u32,
    stop_ratio_q16: i64,
) -> i64 {
    let effect = abd_gain_q16
        .saturating_add(q16_mul(LAMBDA_H_Q16, mean_surprisal_q16))
        .saturating_add(q16_mul(LAMBDA_NCD_Q16, ncs_q16))
        .max(0);
    let effort = EFFORT_EPS_Q16
        .saturating_add(q16_mul(LAMBDA_LEN_Q16, log2_q16(1 + len_tokens)))
        .saturating_add(q16_mul(LAMBDA_STOP_Q16, stop_ratio_q16.clamp(0, ONE)))
        .max(ONE / 4);
    q16_div(effect, effort).clamp(0, 24 * ONE)
}

// ALGORITHM 5: SCOPED TOP-5 SESSION PRAGMATIC SEATING ENTRY POINT

/// Compute the bitmask (`1 << g`) of the query's lowest-DF exact non-stopword, non-wrapper content group (`star_bit`) so declarative factual winners are never demoted.
pub(super) fn compute_star_bit(ix: &Index, plan: &QueryPlan) -> u64 {
    let mut best: Option<(u32, usize)> = None;
    for qt in &plan.terms {
        if !qt.exact_hit {
            continue;
        }
        let Some(g) = qt.group else {
            continue;
        };
        if g >= 64 {
            continue;
        }
        if let Some(name) = ix.vocab.names.get(qt.id as usize)
            && is_closed_wrapper(name)
        {
            continue;
        }
        let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 {
            continue;
        }
        if best.is_none_or(|(b_df, b_g)| df < b_df || (df == b_df && g < b_g)) {
            best = Some((df, g));
        }
    }
    best.map_or(0, |(_, g)| 1u64 << g)
}
