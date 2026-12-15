//! Normalized Min-Sum LDPC Belief Propagation over Query-Lexicon-Turn Tanner Graph (`Q16.16`).
//!
//! Reference: Gallager (1962) Low-Density Parity-Check Codes; Fossorier, Mihaljevic & Imai (1999)
//! Reduced Complexity Iterative Decoding of Low-Density Parity Check Codes Based on Belief Propagation.
//!
//! Pure integer `Q16.16` message-passing decoder over a sparse bipartite Tanner graph:
//! - Check nodes `c in C`: uncovered or exact content query groups (`|C| <= 16`) expanded via
//!   Vestige's pinned offline CC0/public-domain lexicons (WordNet 3.1, ConceptNet 5.7, Roget 1911,
//!   GeoNames).
//! - Variable nodes `v in V`: bounded candidate sessions (`|V| <= 48`), including corpus-wide
//!   sessions that satisfy >= 2 check nodes even when lexical overlap placed them outside Top-10.
//! - Runs `T = 2` iterations of Normalized Min-Sum (`alpha = 0.75 Q16 = 49_152`) with a strict
//!   syndrome parity gate (`>= 2` satisfied checks including `>= 1` newly bridged non-exact check).
//! - Works identically on two-role (`user`/`assistant`) and named-speaker dialogues.

use std::collections::{BTreeMap, BTreeSet};

use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;
use crate::retrieval::{is_content, stem, stem_term};

const ALPHA_Q16: u64 = 49_152; // 0.75 in Q16.16
const BRIDGE_DISCOUNT_Q16: u64 = 52_429; // 0.80 in Q16.16
const MAX_CHECKS: usize = 16;
const MAX_VARS: usize = 48;
const BP_ITERS: usize = 2;

/// Output of the LDPC Min-Sum paraphrase decoder.
pub(in crate::retrieval) struct LdpcParaphraseResult {
    /// Per-session `Q16.16` lift scaled to `<= 0.24 * top0_ceiling_q16`.
    pub(in crate::retrieval) session_lifts_q16: Vec<u64>,
    /// Per-session matched bridged lexicon term IDs for upstream turn-level `t_scene` lift.
    pub(in crate::retrieval) session_matched_ids: Vec<(usize, Vec<u32>)>,
}

/// Core pure-math Normalized Min-Sum LDPC belief propagation kernel (`Q16.16`).
///
/// `prior_q16[v]` is the channel LLR prior for variable node `v` (`0..num_vars`).
/// `edges` lists `(check_idx, var_idx, weight_q16)` triples with `weight_q16 > 0`.
/// Returns posterior belief `Q_v` for each variable node after `BP_ITERS` iterations.
pub(in crate::retrieval) fn run_normalized_minsum_bp_q16(
    num_checks: usize,
    prior_q16: &[u64],
    edges: &[(usize, usize, u64)],
) -> Vec<u64> {
    let nv = prior_q16.len();
    if nv == 0 || num_checks == 0 || edges.is_empty() {
        return vec![0u64; nv];
    }

    let mut check_adj: Vec<Vec<usize>> = vec![Vec::new(); num_checks];
    let mut var_adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (ei, &(c, v, _)) in edges.iter().enumerate() {
        if c < num_checks && v < nv {
            check_adj[c].push(ei);
            var_adj[v].push(ei);
        }
    }

    let ne = edges.len();
    let mut q_v2c = vec![0u64; ne];
    let mut r_c2v = vec![0u64; ne];

    for (ei, &(_, v, w)) in edges.iter().enumerate() {
        if v < nv {
            q_v2c[ei] = prior_q16[v].saturating_add(w);
        }
    }

    for _iter in 0..BP_ITERS {
        // Check-to-Variable step: Normalized Min-Sum exclusivity message.
        // A check with low competing variable mass transmits a sharper positive parity message.
        for c in 0..num_checks {
            let adj = &check_adj[c];
            let deg = adj.len() as u64;
            if deg == 0 {
                continue;
            }
            // Find top-2 variable-to-check magnitudes on this check for exact extrinsic min/max.
            let mut min1 = u64::MAX;
            let mut min2 = u64::MAX;
            let mut min1_ei = usize::MAX;
            for &ei in adj {
                let val = q_v2c[ei];
                if val < min1 {
                    min2 = min1;
                    min1 = val;
                    min1_ei = ei;
                } else if val < min2 {
                    min2 = val;
                }
            }
            let deg_denom =
                Q16_ONE.saturating_add((deg.saturating_sub(1)).saturating_mul(Q16_ONE / 3));
            for &ei in adj {
                let w = edges[ei].2;
                let ext_min = if adj.len() == 1 {
                    w
                } else if ei == min1_ei {
                    min2
                } else {
                    min1
                };
                // Normalized Min-Sum: alpha * min(w, (w + ext_min)/2) scaled by check exclusivity.
                let combined = w.min(w.saturating_add(ext_min) >> 1).max(w >> 1);
                let scaled = ((combined as u128).saturating_mul(ALPHA_Q16 as u128) >> 16) as u64;
                r_c2v[ei] = ((scaled as u128).saturating_mul(Q16_ONE as u128)
                    / (deg_denom.max(1) as u128)) as u64;
            }
        }

        // Variable-to-Check extrinsic belief update.
        for v in 0..nv {
            let mut sum_r = prior_q16[v];
            for &ei in &var_adj[v] {
                sum_r = sum_r.saturating_add(r_c2v[ei]);
            }
            for &ei in &var_adj[v] {
                q_v2c[ei] = sum_r
                    .saturating_sub(r_c2v[ei])
                    .saturating_add(edges[ei].2 >> 1);
            }
        }
    }

    let mut posterior = vec![0u64; nv];
    for v in 0..nv {
        let mut tot = 0u64;
        for &ei in &var_adj[v] {
            tot = tot.saturating_add(r_c2v[ei]);
        }
        posterior[v] = tot;
    }
    posterior
}

/// Computes Normalized Min-Sum LDPC paraphrase lifts across all sessions in `ix`.
///
/// Un-gated from `has_named_speakers`: works on both two-role (`user`/`assistant`) and
/// named-speaker corpora, while enforcing a strict syndrome parity gate (`>= 2` satisfied
/// query checks including `>= 1` bridged non-exact check).
pub(in crate::retrieval) fn compute_ldpc_paraphrase_lifts_q16(
    ix: &Index,
    plan: &QueryPlan,
    s_exact_mask: &[u64],
    s_score: &[f32],
    s_ord_base: &[usize],
    top0: usize,
    top0_ceiling_q16: u64,
) -> LdpcParaphraseResult {
    let ns = ix.session_turns.len();
    let mut empty = LdpcParaphraseResult {
        session_lifts_q16: vec![0u64; ns],
        session_matched_ids: Vec::new(),
    };
    if ns < 2 || plan.groups.len() < 2 || top0_ceiling_q16 == 0 {
        return empty;
    }

    let ns_u32 = (ns as u32).max(1);
    let max_df = (ns_u32 / 5).clamp(2, 36);

    // 1. Build check nodes (content query groups, capped at MAX_CHECKS) + CC0 lexicon neighbors.
    struct CheckSpec {
        gi: usize,
        exact_ic_q16: u64,
        nbrs: Vec<(u32, u64)>,
    }
    let mut checks: Vec<CheckSpec> = Vec::new();
    for (gi, g_word) in plan.groups.iter().take(64).enumerate() {
        if checks.len() >= MAX_CHECKS {
            break;
        }
        if g_word.starts_with('\u{1}')
            || !is_content(g_word)
            || crate::retrieval::seating::preference_lattice::is_pref_framing_word(g_word)
        {
            continue;
        }
        let exact_df = ix
            .vocab
            .get(g_word)
            .and_then(|id| ix.s_stats.df.get(&id).copied())
            .unwrap_or(1);
        let exact_ic_q16 = aspect_ic_q16(exact_df.max(1), ns_u32);

        let mut nbrs: Vec<(u32, u64)> = Vec::new();
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut add_nbr = |lem: &str| {
            if lem.len() < 3 || lem.eq_ignore_ascii_case(g_word) {
                return;
            }
            let lst = stem(lem);
            for lid in [ix.vocab.get(lem), ix.vocab.get(&stem_term(&lst))]
                .into_iter()
                .flatten()
            {
                if seen.insert(lid) {
                    let df = ix.s_stats.df.get(&lid).copied().unwrap_or(0);
                    if (1..=max_df).contains(&df) {
                        let ic = aspect_ic_q16(df, ns_u32);
                        let w =
                            ((ic as u128).saturating_mul(BRIDGE_DISCOUNT_Q16 as u128) >> 16) as u64;
                        if w > 0 {
                            nbrs.push((lid, w));
                        }
                    }
                }
            }
        };

        for (lem, _) in crate::wordnet::full_lexicon_neighbors(g_word)
            .into_iter()
            .take(20)
        {
            add_nbr(lem);
        }
        for gc in crate::wordnet::gloss_and_compound_concepts(g_word)
            .into_iter()
            .take(16)
        {
            add_nbr(gc);
        }
        for (cn_lem, _) in crate::conceptnet::two_hop_neighbors(g_word, 12) {
            add_nbr(cn_lem);
        }
        for (rg_lem, _) in crate::roget::conceptual_neighbors(g_word, 14) {
            add_nbr(rg_lem);
        }
        for (glem, _) in crate::geonames::geo_neighbors(g_word) {
            add_nbr(glem);
        }

        checks.push(CheckSpec {
            gi,
            exact_ic_q16,
            nbrs,
        });
    }

    if checks.len() < 2 {
        return empty;
    }

    // Count how many content checks `top0` already satisfies exactly.
    let top0_exact_checks: u32 = checks
        .iter()
        .filter(|chk| (s_exact_mask[top0] & (1u64 << chk.gi)) != 0)
        .count() as u32;

    // 2. Scan sessions to find syndrome-satisfying variable nodes (exact + bridged checks >= 2,
    //    bridged checks >= 1, AND strictly exceeding top0_exact_checks by Pigeonhole surplus).
    let mut sess_syndrome: Vec<(usize, u32, u32, u64, Vec<(usize, u64)>, Vec<u32>)> = Vec::new();
    for si in 0..ns {
        if si == top0 {
            continue;
        }
        let em = s_exact_mask[si];
        let mut exact_cnt = 0u32;
        let mut bridged_cnt = 0u32;
        let mut raw_ic = 0u64;
        let mut c_edges: Vec<(usize, u64)> = Vec::new();
        let mut matched_ids: Vec<u32> = Vec::new();

        for (ci, chk) in checks.iter().enumerate() {
            if (em & (1u64 << chk.gi)) != 0 {
                exact_cnt += 1;
                raw_ic = raw_ic.saturating_add(chk.exact_ic_q16);
                c_edges.push((ci, chk.exact_ic_q16));
            } else {
                let mut best_w = 0u64;
                let mut best_lid = None;
                for &(lid, w) in &chk.nbrs {
                    if ix.session_content[si].contains(&lid)
                        || ix.session_bags[si].tf[0].contains_key(&lid)
                    {
                        if w > best_w {
                            best_w = w;
                            best_lid = Some(lid);
                        }
                    }
                }
                if best_w > 0 {
                    bridged_cnt += 1;
                    raw_ic = raw_ic.saturating_add(best_w);
                    c_edges.push((ci, best_w));
                    if let Some(lid) = best_lid {
                        matched_ids.push(lid);
                    }
                }
            }
        }

        // Strict Pigeonhole syndrome parity gate:
        // >= 2 checks satisfied, >= 1 newly bridged check, AND strictly more checks than top0.
        if bridged_cnt >= 1
            && (exact_cnt + bridged_cnt) >= 2
            && (exact_cnt + bridged_cnt) > top0_exact_checks
        {
            sess_syndrome.push((
                si,
                exact_cnt + bridged_cnt,
                bridged_cnt,
                raw_ic,
                c_edges,
                matched_ids,
            ));
        }
    }

    if sess_syndrome.is_empty() {
        return empty;
    }

    // Select up to MAX_VARS variable nodes deterministically (sorted by syndrome count, raw IC, session idx).
    sess_syndrome.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut selected_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut var_sessions: Vec<usize> = Vec::new();
    let mut var_edges: Vec<(usize, usize, u64)> = Vec::new();
    let mut var_matched: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut var_bridged_cnt: Vec<u32> = Vec::new();

    for (si, _tot_c, b_cnt, _raw_ic, c_edges, mids) in sess_syndrome.into_iter().take(MAX_VARS) {
        let vi = var_sessions.len();
        selected_map.insert(si, vi);
        var_sessions.push(si);
        var_bridged_cnt.push(b_cnt);
        for (ci, w) in c_edges {
            var_edges.push((ci, vi, w));
        }
        var_matched.push((si, mids));
    }

    // Also include top base sessions (up to remaining capacity) as competing variable nodes
    // so check-node exclusivity accurately penalizes generic checks already hit by top sessions.
    let base_max = s_score.get(top0).copied().unwrap_or(1.0).max(1e-6);
    for &si in s_ord_base.iter().take(12) {
        if var_sessions.len() >= MAX_VARS {
            break;
        }
        if si == top0 || selected_map.contains_key(&si) {
            continue;
        }
        let em = s_exact_mask[si];
        let mut c_edges: Vec<(usize, u64)> = Vec::new();
        for (ci, chk) in checks.iter().enumerate() {
            if (em & (1u64 << chk.gi)) != 0 {
                c_edges.push((ci, chk.exact_ic_q16));
            }
        }
        if !c_edges.is_empty() {
            let vi = var_sessions.len();
            selected_map.insert(si, vi);
            var_sessions.push(si);
            var_bridged_cnt.push(0);
            for (ci, w) in c_edges {
                var_edges.push((ci, vi, w));
            }
        }
    }

    let prior_q16: Vec<u64> = var_sessions
        .iter()
        .map(|&si| {
            let ratio = (s_score.get(si).copied().unwrap_or(0.0).max(0.0) / base_max).min(1.0);
            ((ratio * (Q16_ONE as f32)) as u64) >> 1
        })
        .collect();

    let posterior = run_normalized_minsum_bp_q16(checks.len(), &prior_q16, &var_edges);

    // Normalize positive posteriors ONLY for syndrome-satisfying bridged sessions (var_bridged_cnt > 0).
    let mut max_post = 0u64;
    for (vi, &p) in posterior.iter().enumerate() {
        if var_bridged_cnt[vi] > 0 && p > max_post {
            max_post = p;
        }
    }
    if max_post == 0 {
        return empty;
    }

    // Cap at 0.24 * top0_ceiling_q16 so crisp exact anchors remain respected.
    let cap_q16 = ((top0_ceiling_q16 as u128).saturating_mul(16) / 100).max(1) as u64;
    for (vi, &si) in var_sessions.iter().enumerate() {
        if var_bridged_cnt[vi] > 0 && posterior[vi] > 0 {
            let lift = ((posterior[vi] as u128).saturating_mul(cap_q16 as u128)
                / (max_post as u128)) as u64;
            empty.session_lifts_q16[si] = lift;
        }
    }
    empty.session_matched_ids = var_matched;
    empty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ldpc_minsum_prefers_multi_check_exclusive_variable() {
        // Variable 0 hits check 0 and check 1 (exclusive check 1).
        // Variable 1 hits only check 0 (shared with var 0 and var 2).
        // Variable 2 hits only check 0.
        let priors = vec![Q16_ONE / 4, Q16_ONE / 4, Q16_ONE / 4];
        let edges = vec![
            (0, 0, Q16_ONE),
            (1, 0, Q16_ONE),
            (0, 1, Q16_ONE),
            (0, 2, Q16_ONE),
        ];
        let post = run_normalized_minsum_bp_q16(2, &priors, &edges);
        assert!(
            post[0] > post[1] && post[1] == post[2],
            "multi-check variable must strictly dominate single-check competitors: {:?}",
            post
        );
    }

    #[test]
    fn ldpc_minsum_is_deterministic_and_zero_safe() {
        let empty = run_normalized_minsum_bp_q16(0, &[], &[]);
        assert!(empty.is_empty());
        let priors = vec![0, Q16_ONE / 2];
        let edges = vec![(0, 0, Q16_ONE), (0, 1, Q16_ONE / 2)];
        let a = run_normalized_minsum_bp_q16(1, &priors, &edges);
        let b = run_normalized_minsum_bp_q16(1, &priors, &edges);
        assert_eq!(a, b);
    }
}
