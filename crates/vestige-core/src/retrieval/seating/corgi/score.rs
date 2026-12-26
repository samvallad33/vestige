use super::*;

/// Exact injective 1-to-1 backward iterator join maximizing `sum IC(s) * alpha(q, s)` over the compact per-rule grounded bipartite graph (plus dual-witness gloss binding).
pub(super) fn corgi_injective_backward_join(
    slots: &[String],
    is_restrictor: &[bool],
    slot_ics: &[i64],
    cache: &QueryBridgeCache,
) -> (Vec<i64>, u64) {
    let m = slots.len();
    let n = cache.q_words.len();
    if m == 0 || n == 0 {
        return (vec![0; m], 0);
    }

    // Build compact grounded edge weights `alpha_mat[s][q] = alpha(q, s)`.
    let mut alpha_mat: Vec<Vec<i64>> = vec![vec![0; n]; m];
    for (si, row) in alpha_mat.iter_mut().enumerate() {
        for (qi, cell) in row.iter_mut().enumerate() {
            *cell = cache.pair_alpha_q16(qi, &slots[si], false);
        }
    }

    // Order slots by (restrictor first, highest intrinsic IC first) for MRV backward iteration.
    let mut slot_order: Vec<usize> = (0..m).collect();
    slot_order.sort_by(|&a, &b| {
        is_restrictor[b]
            .cmp(&is_restrictor[a])
            .then_with(|| slot_ics[b].cmp(&slot_ics[a]))
            .then_with(|| a.cmp(&b))
    });

    // Greedy injective assignment with single-step augmenting swap to avoid local collisions.
    let mut assigned_q: Vec<Option<usize>> = vec![None; m];
    let mut owner_of_q: Vec<Option<usize>> = vec![None; n];

    for &si in &slot_order {
        let mut best_gain: i64 = 0;
        let mut best_move: Option<(usize, Option<(usize, usize)>)> = None;

        for (qi, &a) in alpha_mat[si].iter().enumerate() {
            if a <= 0 {
                continue;
            }
            let gain_si = qmul(slot_ics[si], a);
            match owner_of_q[qi] {
                None => {
                    if gain_si > best_gain {
                        best_gain = gain_si;
                        best_move = Some((qi, None));
                    }
                }
                Some(prev_s) => {
                    let prev_old = qmul(slot_ics[prev_s], alpha_mat[prev_s][qi]);
                    for (q2, &a2) in alpha_mat[prev_s].iter().enumerate() {
                        if owner_of_q[q2].is_some() || a2 <= 0 {
                            continue;
                        }
                        let prev_new = qmul(slot_ics[prev_s], a2);
                        let net = gain_si.saturating_add(prev_new).saturating_sub(prev_old);
                        if net > best_gain {
                            best_gain = net;
                            best_move = Some((qi, Some((prev_s, q2))));
                        }
                    }
                }
            }
        }

        if let Some((qi, displace)) = best_move {
            if let Some((prev_s, q2)) = displace {
                assigned_q[prev_s] = Some(q2);
                owner_of_q[q2] = Some(prev_s);
            }
            assigned_q[si] = Some(qi);
            owner_of_q[qi] = Some(si);
        }
    }

    let mut alpha_star = vec![0i64; m];
    let mut grounded_mask: u64 = 0;
    let mut used_q_mask: u64 = 0;
    for (si, a_slot) in alpha_star.iter_mut().enumerate() {
        if let Some(qi) = assigned_q[si] {
            let a = alpha_mat[si][qi];
            *a_slot = a;
            if a >= MATCH_THRESHOLD {
                let bit = 1u64 << qi;
                grounded_mask |= bit;
                used_q_mask |= bit;
            }
        }
    }

    // Channel 4: Dual-Witness Gloss upgrade for zero-overlap slots.
    for (si, a_slot) in alpha_star.iter_mut().enumerate() {
        let (g_alpha, g_mask) = cache.dual_witness_gloss_q16(&slots[si]);
        if g_alpha > *a_slot && (*a_slot == 0 || (g_mask & !used_q_mask) != 0) {
            *a_slot = g_alpha;
            if g_alpha >= MATCH_THRESHOLD {
                grounded_mask |= g_mask;
            }
        }
    }

    (alpha_star, grounded_mask)
}

/// Core scorer shared by `score_standing_rule_corgi_ddl` and `apply_corgi_deontic_seating`.
pub(super) fn score_standing_rule_with_cache(
    ix: &Index,
    rule: &StandingRule,
    modal: QueryModalBase,
    q_focus: AnswerFocus,
    cache: &QueryBridgeCache,
) -> CorgiRuleScore {
    let rule_text = ix
        .turns
        .get(rule.turn)
        .map(|t| t.body_for_headers.as_str())
        .unwrap_or("");
    let (output_type, rule_focus) = classify_rule_output_and_focus(rule_text);
    let k_gate_q16 = kratzer_gate_q16(modal, q_focus, output_type, rule_focus);

    let (slots, is_restrictor, slot_ics) = extract_rule_slots(ix, rule);
    let total_restrictors = is_restrictor.iter().filter(|&&r| r).count();
    if slots.is_empty() || k_gate_q16 == 0 {
        return CorgiRuleScore {
            modal_base: modal,
            query_focus: q_focus,
            output_type,
            rule_focus,
            k_gate_q16,
            match_corgi_q16: 0,
            focus_q16: 0,
            spec_norm_q16: 0,
            h_norm_q16: if total_restrictors > 0 { ONE } else { 0 },
            g_norm_q16: 0,
            score_ddl_q16: 0,
            grounded_q_mask: 0,
            matched_restrictors: 0,
            total_restrictors,
        };
    }

    let (alpha_star, grounded_q_mask) =
        corgi_injective_backward_join(&slots, &is_restrictor, &slot_ics, cache);

    // Soft-conjunctive CORGI score: `qmul(min_{s in restrictors} alpha*(s), weighted_avg_IC(alpha*))`.
    let mut min_restr = ONE;
    let mut num_w: i64 = 0;
    let mut den_w: i64 = 0;
    let mut unmatched_ic: i64 = 0;
    let mut total_restr_ic: i64 = 0;
    let mut grounded_spec_ic: i64 = 0;
    let mut matched_restrictors = 0usize;

    for ((&raw_ic, &a), &is_r) in slot_ics
        .iter()
        .zip(alpha_star.iter())
        .zip(is_restrictor.iter())
    {
        let ic = raw_ic.max(4_096);
        num_w = num_w.saturating_add(qmul(ic, a));
        den_w = den_w.saturating_add(ic);
        if is_r {
            total_restr_ic = total_restr_ic.saturating_add(ic);
            if a < min_restr {
                min_restr = a;
            }
            if a >= MATCH_THRESHOLD {
                matched_restrictors += 1;
                grounded_spec_ic = grounded_spec_ic.saturating_add(qmul(ic, a));
            } else {
                unmatched_ic = unmatched_ic.saturating_add(ic);
            }
        }
    }

    let weighted_avg = if den_w > 0 {
        qdiv(num_w, den_w).clamp(0, ONE)
    } else {
        0
    };
    let match_corgi_q16 = qmul(min_restr, weighted_avg);

    // DDL Concept Abduction penalty `H_norm` for unmatched rule restrictors.
    let h_norm_q16 = if total_restr_ic > 0 {
        qdiv(unmatched_ic, total_restr_ic).clamp(0, ONE)
    } else {
        0
    };

    // DDL Concept Contraction penalty `G_norm` for semantic focus incompatibility (`DatePoint` vs `TimeOfDay`, etc.).
    let g_norm_q16 = match (q_focus, rule_focus) {
        (AnswerFocus::DatePoint, AnswerFocus::TimeOfDay)
        | (AnswerFocus::TimeOfDay, AnswerFocus::DatePoint) => ONE,
        (AnswerFocus::DatePoint, AnswerFocus::MoneyAmount | AnswerFocus::Quantity)
        | (AnswerFocus::TimeOfDay, AnswerFocus::MoneyAmount)
        | (AnswerFocus::MoneyAmount, AnswerFocus::DatePoint | AnswerFocus::TimeOfDay) => 49_152,
        _ => 0,
    };

    // Action-Object Focus Alignment.
    let focus_q16 = if q_focus != AnswerFocus::General && q_focus == rule_focus {
        ONE
    } else if q_focus == AnswerFocus::General
        && rule_focus == AnswerFocus::General
        && match_corgi_q16 >= MATCH_THRESHOLD
    {
        32_768
    } else {
        0
    };

    // Monotonic grounded specificity `Spec_norm = grounded_spec_ic / (grounded_spec_ic + ONE)`.
    let spec_norm_q16 = if grounded_spec_ic > 0 {
        qdiv(grounded_spec_ic, grounded_spec_ic.saturating_add(ONE)).clamp(0, ONE)
    } else {
        0
    };

    let raw_ddl = match_corgi_q16
        .saturating_add(qmul(W_FOCUS, focus_q16))
        .saturating_add(qmul(W_SPEC, spec_norm_q16))
        .saturating_sub(qmul(W_ABDUCTION, h_norm_q16))
        .saturating_sub(qmul(W_CONTRACTION, g_norm_q16));
    let score_ddl_q16 = qmul(k_gate_q16, raw_ddl.max(0));

    CorgiRuleScore {
        modal_base: modal,
        query_focus: q_focus,
        output_type,
        rule_focus,
        k_gate_q16,
        match_corgi_q16,
        focus_q16,
        spec_norm_q16,
        h_norm_q16,
        g_norm_q16,
        score_ddl_q16,
        grounded_q_mask,
        matched_restrictors,
        total_restrictors,
    }
}

/// True when `r2` strictly defeats `r1` under Poole's Specificity Principle: `r2` subsumes all of `r1`'s grounded query evidence and covers an extra grounded restrictor with zero abduction (`H == 0`) and zero contraction (`G == 0`).
pub(in crate::retrieval) fn poole_strictly_defeats(
    r2: &CorgiRuleScore,
    r1: &CorgiRuleScore,
) -> bool {
    r2.k_gate_q16 > 0
        && r2.h_norm_q16 == 0
        && r2.g_norm_q16 == 0
        && r2.grounded_q_mask != 0
        && (r2.grounded_q_mask & r1.grounded_q_mask) == r1.grounded_q_mask
        && (r2.matched_restrictors > r1.matched_restrictors
            || r2.grounded_q_mask.count_ones() > r1.grounded_q_mask.count_ones())
}
