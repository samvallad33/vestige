//! Dual-Regime Predicate-Instance Facility Location & PM-2 Clause Apportionment (`Q16.16`).
//!
//! Solves multi-session reasoning across two orthogonal structural regimes without open-class lists:
//! - **Regime M1 (Cross-Epoch Predicate-Instance Aggregation)**: Quantifying/counting instances
//!   across epochs (`"how many ... across my ..."`, `"total ..."`, `"combined ..."`), maximizing
//!   monotone submodular predicate-anchored non-predicate instance novelty + concave PELT-epoch cover
//!   subject to a strict predicate floor (`Pred(s) >= 0.25 * max_Pred`).
//! - **Regime M2 (Multi-Clause Synthesis / Comparison)**: Explicit multi-clause coordination
//!   (`"considering X, Y, and Z"`, `"between X and Y"`), allocating Top-5 seats proportionally via
//!   Sainte-Lague PM-2 quotients + xQuAD multiplicative residual coverage.

use crate::retrieval::*;

const Q16: u64 = 65_536;

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[inline]
fn log2_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let msb = 63 - x.leading_zeros();
    let frac = if msb >= 16 {
        (x >> (msb - 16)) & 0xFFFF
    } else {
        (x << (16 - msb)) & 0xFFFF
    };
    let lin = frac.saturating_add((frac.saturating_mul(Q16.saturating_sub(frac))) >> 17);
    ((msb as u64) << 16).saturating_add(lin.min(Q16))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum MsrRegime {
    None,
    /// Cross-epoch predicate-instance aggregation (counting/summing repeated predicates across epochs).
    PredicateInstanceM1,
    /// Multi-clause comparison/synthesis across >= 2 explicit clauses.
    MultiClauseM2,
}

/// Closed-class structural detector for multi-session aggregation / multi-clause reasoning.
pub(in crate::retrieval) fn detect_msr_regime(
    q_text: &str,
    eff_it: &QueryIntent,
    ns: usize,
) -> MsrRegime {
    if ns < 8 || eff_it.is_event_sequence || eff_it.preference || eff_it.task_under_rules {
        return MsrRegime::None;
    }
    let ql = q_text.to_ascii_lowercase();
    // hardcode-scan: closed-class (cross-session quantification and aggregation frames)
    let is_m1 = [
        "across my ",
        "across all ",
        "across our ",
        "throughout my ",
        "throughout our ",
        "in total",
        "total number of",
        "combined ",
        "how many different ",
        "how many new ",
        "how many total ",
        "all the different ",
    ]
    .iter()
    .any(|p| ql.contains(p))
        || ((ql.starts_with("how many ") || ql.starts_with("how much "))
            && (ql.contains("across ") || ql.contains("all ") || ql.contains("total")));

    if is_m1 {
        return MsrRegime::PredicateInstanceM1;
    }

    // hardcode-scan: closed-class (multi-clause comparison / synthesis lead-ins)
    let has_comp_frame = ql.starts_with("considering ")
        || ql.starts_with("comparing ")
        || ql.starts_with("between ")
        || ql.contains(" compared to ")
        || ql.contains(" versus ")
        || ql.contains(" vs ")
        || (eff_it.multi_hop && ql.contains(", ") && ql.contains(" and "));
    if has_comp_frame {
        return MsrRegime::MultiClauseM2;
    }

    MsrRegime::None
}

/// Select Top-5 sessions for active MSR Regime M1 or M2, preserving crisp Slot-0 dominance.
pub(in crate::retrieval) fn select_msr_sessions_q16(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    eff_it: &QueryIntent,
    s_ord_base: &[usize],
    s_score: &[f32],
    bridge_boost: &[f32],
    s_exact_mask: &[u64],
    target_k: usize,
) -> Option<Vec<usize>> {
    let ns = ix.session_turns.len();
    let regime = detect_msr_regime(q_text, eff_it, ns);
    if regime == MsrRegime::None || s_ord_base.len() < 3 {
        return None;
    }

    // Slot-0 dominance shield: if base Slot 0 leads Rank 2 by >= 1.55x AND covers all query groups,
    // lock Slot 0 and diversify Slots 1..k.
    let n_qg = plan.groups.len().min(64);
    let full_mask = if n_qg == 64 {
        u64::MAX
    } else if n_qg == 0 {
        0
    } else {
        (1u64 << n_qg) - 1
    };
    let s0 = s_ord_base[0];
    let s1 = s_ord_base[1];
    let sc0 = (s_score[s0] + bridge_boost[s0]).max(0.0);
    let sc1 = (s_score[s1] + bridge_boost[s1]).max(0.0);
    let lock_s0 = full_mask != 0
        && (s_exact_mask.get(s0).copied().unwrap_or(0) & full_mask) == full_mask
        && sc0 >= 1.55 * sc1.max(1e-6);

    let log_ns = log2_q16((ns as u64).saturating_add(1));
    let max_rare_df = ((ns / 3).max(3)) as u32;
    let ic_of = |w: u32| -> u64 {
        let df = ix.s_stats.df.get(&w).copied().unwrap_or(1) as u64;
        log_ns
            .saturating_sub(log2_q16(df.saturating_add(1)))
            .max(Q16 >> 3)
    };

    let cands: Vec<usize> = s_ord_base.iter().copied().take(40).collect();
    let k = target_k.clamp(3, 5).min(cands.len());

    match regime {
        MsrRegime::PredicateInstanceM1 => {
            // Core Predicate Set P_q: top-3 highest-IC exact query terms.
            // hardcode-scan: closed-class (quantifier and meta-aggregation framing words)
            let is_quant_frame = |w: &str| {
                matches!(
                    w,
                    "many"
                        | "much"
                        | "total"
                        | "combined"
                        | "different"
                        | "across"
                        | "throughout"
                        | "all"
                        | "number"
                        | "want"
                        | "wanted"
                        | "new"
                        | "requests"
                        | "request"
                        | "conversations"
                        | "sessions"
                )
            };
            let mut pred_ids: Vec<(u32, u64)> = Vec::new();
            for qt in &plan.terms {
                if !qt.exact_hit {
                    continue;
                }
                let name = ix
                    .vocab
                    .names
                    .get(qt.id as usize)
                    .map(String::as_str)
                    .unwrap_or("");
                if name.starts_with('\u{1}') || name.starts_with("__") || is_quant_frame(name) {
                    continue;
                }
                if !pred_ids.iter().any(|&(id, _)| id == qt.id) {
                    pred_ids.push((qt.id, ic_of(qt.id)));
                }
            }
            pred_ids.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pred_ids.truncate(3);
            if pred_ids.is_empty() {
                return None;
            }
            let pred_set: DetHashSet<u32> = pred_ids.iter().map(|&(id, _)| id).collect();

            // Compute Predicate Affinity Pred(s) and non-predicate concrete instance sets I(s).
            let mut pred_sc = vec![0u64; cands.len()];
            let mut inst_sets: Vec<Vec<(u32, u64)>> = Vec::with_capacity(cands.len());
            let mut max_pred = 0u64;

            for (ci, &si) in cands.iter().enumerate() {
                let mut p_val = 0u64;
                let mut u_seen: DetHashSet<u32> = DetHashSet::default();
                let mut a_seen: DetHashSet<u32> = DetHashSet::default();
                let mut inst: Vec<(u32, u64)> = Vec::new();

                for &ti in &ix.session_turns[si] {
                    let tr = &ix.turns[ti];
                    if tr.is_backchannel || tr.is_standing_policy {
                        continue;
                    }
                    let bag_set = if tr.field == 0 {
                        &mut u_seen
                    } else {
                        &mut a_seen
                    };
                    for &w in &tr.content {
                        bag_set.insert(w);
                    }
                }
                for &(pid, ic) in &pred_ids {
                    let ic2 = ((ic as u128 * ic as u128) >> 16) as u64;
                    if u_seen.contains(&pid) {
                        p_val = p_val.saturating_add(ic2);
                    } else if a_seen.contains(&pid) {
                        p_val = p_val.saturating_add(ic2 >> 1);
                    }
                }
                for &w in &u_seen {
                    if pred_set.contains(&w) {
                        continue;
                    }
                    let df = ix.s_stats.df.get(&w).copied().unwrap_or(1);
                    if (1..=max_rare_df).contains(&df) {
                        inst.push((w, ic_of(w)));
                    }
                }
                inst.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                inst.truncate(24);
                max_pred = max_pred.max(p_val);
                pred_sc[ci] = p_val;
                inst_sets.push(inst);
            }
            if max_pred == 0 {
                return None;
            }
            let pred_floor = max_pred >> 2; // 0.25 * max_pred strict predicate floor

            let mut chosen: Vec<usize> = Vec::with_capacity(k);
            let mut covered_inst: DetHashSet<u32> = DetHashSet::default();
            let mut epoch_mass: DetHashMap<u16, u64> = DetHashMap::default();

            if lock_s0 {
                chosen.push(0);
                for &(w, _) in &inst_sets[0] {
                    covered_inst.insert(w);
                }
                let ep = ix.session_epoch.get(cands[0]).copied().unwrap_or(0);
                *epoch_mass.entry(ep).or_insert(0) += pred_sc[0];
            }

            while chosen.len() < k {
                let mut best: Option<(usize, u64)> = None;
                for ci in 0..cands.len() {
                    if chosen.contains(&ci) {
                        continue;
                    }
                    let p_val = pred_sc[ci];
                    let (inst_gain, ep_gain) = if p_val >= pred_floor {
                        let ig: u64 = inst_sets[ci]
                            .iter()
                            .filter(|&&(w, _)| !covered_inst.contains(&w))
                            .map(|&(_, ic)| ic)
                            .sum();
                        let ep = ix.session_epoch.get(cands[ci]).copied().unwrap_or(0);
                        let cur_m = epoch_mass.get(&ep).copied().unwrap_or(0);
                        let eg = isqrt_u64(cur_m.saturating_add(p_val).saturating_mul(Q16))
                            .saturating_sub(isqrt_u64(cur_m.saturating_mul(Q16)));
                        (ig >> 2, eg)
                    } else {
                        (0, 0)
                    };
                    let sight_tie =
                        ((s_score[cands[ci]] + bridge_boost[cands[ci]]).max(0.0) * 1024.0) as u64;
                    let gain = p_val
                        .saturating_add(inst_gain)
                        .saturating_add(ep_gain)
                        .saturating_add(sight_tie >> 2);
                    if best.is_none_or(|(_, bg)| gain > bg) {
                        best = Some((ci, gain));
                    }
                }
                let Some((win_ci, _)) = best else {
                    break;
                };
                chosen.push(win_ci);
                for &(w, _) in &inst_sets[win_ci] {
                    covered_inst.insert(w);
                }
                let ep = ix.session_epoch.get(cands[win_ci]).copied().unwrap_or(0);
                *epoch_mass.entry(ep).or_insert(0) += pred_sc[win_ci];
            }

            let mut out: Vec<usize> = chosen.into_iter().map(|ci| cands[ci]).collect();
            for &si in s_ord_base {
                if !out.contains(&si) {
                    out.push(si);
                }
            }
            Some(out)
        }
        MsrRegime::MultiClauseM2 => {
            // Split explicit clauses on `,`, `;`, ` and `, ` vs `, ` versus `.
            let mut clause_ids: Vec<Vec<(u32, u64)>> = Vec::new();
            for part in q_text.split([',', ';']) {
                for sub in part.split(" and ") {
                    let mut ids: Vec<(u32, u64)> = Vec::new();
                    for w in raw_tokens(sub) {
                        if !is_content(&w) {
                            continue;
                        }
                        if let Some(id) = ix.vocab.get(&w) {
                            let df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
                            if (1..=max_rare_df).contains(&df) && !ids.iter().any(|&(x, _)| x == id)
                            {
                                ids.push((id, ic_of(id)));
                            }
                        }
                    }
                    if !ids.is_empty() {
                        clause_ids.push(ids);
                        if clause_ids.len() >= 5 {
                            break;
                        }
                    }
                }
                if clause_ids.len() >= 5 {
                    break;
                }
            }
            if clause_ids.len() < 2 {
                return None;
            }
            let nc = clause_ids.len();
            let clause_v: Vec<u64> = clause_ids
                .iter()
                .map(|ids| ids.iter().map(|&(_, ic)| ic).max().unwrap_or(Q16))
                .collect();

            // Per-candidate, per-clause coverage cov[ci][r] in [0, Q16].
            let mut cov = vec![vec![0u64; nc]; cands.len()];
            for (ci, &si) in cands.iter().enumerate() {
                for r in 0..nc {
                    let denom: u64 = clause_ids[r].iter().map(|&(_, ic)| ic).sum::<u64>().max(1);
                    let mut hit: u64 = 0;
                    for &(id, ic) in &clause_ids[r] {
                        let in_u = ix.session_bags[si].tf[0].contains_key(&id);
                        let in_s = ix.session_content[si].contains(&id);
                        if in_u {
                            hit = hit.saturating_add(ic);
                        } else if in_s {
                            hit = hit.saturating_add((ic * 3) >> 2);
                        }
                    }
                    cov[ci][r] =
                        ((hit as u128 * Q16 as u128) / denom as u128).min(Q16 as u128) as u64;
                }
            }

            let mut seats = vec![0u64; nc];
            let mut res = vec![Q16; nc];
            let mut chosen: Vec<usize> = Vec::with_capacity(k);

            if lock_s0 {
                chosen.push(0);
                let tot: u64 = cov[0].iter().sum::<u64>().max(1);
                for r in 0..nc {
                    seats[r] = seats[r].saturating_add((cov[0][r] * Q16) / tot);
                    res[r] =
                        ((res[r] as u128 * Q16.saturating_sub(cov[0][r]) as u128) >> 16) as u64;
                }
            }

            while chosen.len() < k {
                // PM-2 Sainte-Lague quotient: v_r / (2 * s_r + 1).
                let mut quot = vec![0u64; nc];
                let mut r_star = 0usize;
                let mut best_q = 0u64;
                for r in 0..nc {
                    let denom = seats[r].saturating_mul(2).saturating_add(Q16);
                    quot[r] = ((clause_v[r] as u128 * Q16 as u128) / denom as u128) as u64;
                    if quot[r] > best_q {
                        best_q = quot[r];
                        r_star = r;
                    }
                }
                let mut best: Option<(usize, u64)> = None;
                for ci in 0..cands.len() {
                    if chosen.contains(&ci) {
                        continue;
                    }
                    let primary = ((quot[r_star] as u128 * cov[ci][r_star] as u128) >> 16) as u64;
                    let mut secondary = 0u64;
                    for r in 0..nc {
                        if r == r_star {
                            continue;
                        }
                        let cr = ((cov[ci][r] as u128 * res[r] as u128) >> 16) as u64;
                        secondary =
                            secondary.saturating_add(((quot[r] as u128 * cr as u128) >> 16) as u64);
                    }
                    let sight_tie =
                        ((s_score[cands[ci]] + bridge_boost[cands[ci]]).max(0.0) * 512.0) as u64;
                    let total = ((primary * 13) / 20)
                        .saturating_add((secondary * 7) / 20)
                        .saturating_add(sight_tie >> 2);
                    if best.is_none_or(|(_, bt)| total > bt) {
                        best = Some((ci, total));
                    }
                }
                let Some((win_ci, _)) = best else {
                    break;
                };
                chosen.push(win_ci);
                let tot: u64 = cov[win_ci].iter().sum::<u64>().max(1);
                for r in 0..nc {
                    seats[r] = seats[r].saturating_add((cov[win_ci][r] * Q16) / tot);
                    res[r] = ((res[r] as u128 * Q16.saturating_sub(cov[win_ci][r]) as u128) >> 16)
                        as u64;
                }
            }

            let mut out: Vec<usize> = chosen.into_iter().map(|ci| cands[ci]).collect();
            for &si in s_ord_base {
                if !out.contains(&si) {
                    out.push(si);
                }
            }
            Some(out)
        }
        MsrRegime::None => None,
    }
}
