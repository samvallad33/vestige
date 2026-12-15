//! Spielman-Srivastava Effective Resistance & Foster Electrical Leverage (`Q16.16` / `Q32.32`).
//!
//! Reference: Foster (1949) The Average Impedance of an Electrical Network;
//! Spielman & Srivastava (2011) Graph Sparsification by Effective Resistances.
//!
//! Constructs the bipartite conductance graph `G = (S_q U F, E)` over the top `S <= 16` candidate
//! sessions and `F <= 16` selective query/witness facets (`N <= 32`), solves the grounded
//! graph Laplacian via exact integer `Q32.32` `LDL^T` decomposition, and computes each session's
//! Foster electrical leverage score `l_s = sum_{f ~ s} w(s, f) * R_eff(s, f)`.
//!
//! High-degree generic topic hubs have low effective resistance per edge, whereas sparse
//! multi-witness sessions bridging rare numerical/temporal/entity facets carry high electrical
//! leverage and are promoted into Ranks 2..5 in `stage05_submodular_sessions.rs`.

use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;

const MAX_SESSIONS: usize = 16;
const MAX_FACETS: usize = 16;
const Q32_ONE: i128 = 1i128 << 32;

/// Pure-math exact `Q32.32` `LDL^T` grounded-Laplacian solver for effective resistance leverage.
///
/// `edges` contains `(session_idx, facet_idx, weight_q16)` with `session_idx < num_s` and
/// `facet_idx < num_f`. Computes `l_s = sum_{(s, f)} w(s, f) * R_eff(s, f)` in `Q16.16`
/// using exact grounded Laplacian `L_reg = L + eps * I` (`eps = 1/16 Q32`) so disconnected
/// components remain strictly positive definite and deterministic.
pub(in crate::retrieval) fn compute_foster_leverage_q16(
    num_s: usize,
    num_f: usize,
    edges: &[(usize, usize, u64)],
) -> Vec<u64> {
    let n = num_s + num_f;
    if num_s == 0 || num_f == 0 || edges.is_empty() || n > (MAX_SESSIONS + MAX_FACETS) {
        return vec![0u64; num_s];
    }

    // Build symmetric positive-definite regularized Laplacian A = L + (1/16) I in Q32.32.
    let reg_q32: i128 = Q32_ONE >> 4;
    let mut a = vec![vec![0i128; n]; n];
    for i in 0..n {
        a[i][i] = reg_q32;
    }
    for &(s, f, w_q16) in edges {
        if s < num_s && f < num_f && w_q16 > 0 {
            let u = s;
            let v = num_s + f;
            let w32 = (w_q16 as i128) << 16;
            a[u][u] = a[u][u].saturating_add(w32);
            a[v][v] = a[v][v].saturating_add(w32);
            a[u][v] = a[u][v].saturating_sub(w32);
            a[v][u] = a[v][u].saturating_sub(w32);
        }
    }

    // Exact LDL^T factorization in Q32.32: A = L * D * L^T.
    let mut l_mat = vec![vec![0i128; n]; n];
    let mut d_vec = vec![0i128; n];
    for j in 0..n {
        l_mat[j][j] = Q32_ONE;
        let mut sum = a[j][j];
        for k in 0..j {
            let ljk = l_mat[j][k];
            let term = (ljk.saturating_mul(ljk) >> 32).saturating_mul(d_vec[k]) >> 32;
            sum = sum.saturating_sub(term);
        }
        d_vec[j] = sum.max(reg_q32 >> 4);
        for i in (j + 1)..n {
            let mut s_ij = a[i][j];
            for k in 0..j {
                let term =
                    (l_mat[i][k].saturating_mul(l_mat[j][k]) >> 32).saturating_mul(d_vec[k]) >> 32;
                s_ij = s_ij.saturating_sub(term);
            }
            l_mat[i][j] = (s_ij.saturating_mul(Q32_ONE)) / d_vec[j];
        }
    }

    // Solve A * x = e_u - e_v for each edge (u, v) to get R_eff(u, v) = x[u] - x[v].
    let mut leverage = vec![0u64; num_s];
    let mut y = vec![0i128; n];
    let mut x = vec![0i128; n];

    for &(s, f, w_q16) in edges {
        if s >= num_s || f >= num_f || w_q16 == 0 {
            continue;
        }
        let u = s;
        let v = num_s + f;

        // Forward substitution: L * y = (e_u - e_v) in Q32.32.
        for i in 0..n {
            let rhs = if i == u {
                Q32_ONE
            } else if i == v {
                -Q32_ONE
            } else {
                0
            };
            let mut acc = rhs;
            for k in 0..i {
                if y[k] != 0 && l_mat[i][k] != 0 {
                    acc = acc.saturating_sub((l_mat[i][k].saturating_mul(y[k])) >> 32);
                }
            }
            y[i] = acc;
        }

        // Diagonal divide: z[i] = y[i] / D[i] in Q32.32.
        for i in 0..n {
            y[i] = (y[i].saturating_mul(Q32_ONE)) / d_vec[i];
        }

        // Backward substitution: L^T * x = z.
        for i in (0..n).rev() {
            let mut acc = y[i];
            for k in (i + 1)..n {
                if x[k] != 0 && l_mat[k][i] != 0 {
                    acc = acc.saturating_sub((l_mat[k][i].saturating_mul(x[k])) >> 32);
                }
            }
            x[i] = acc;
        }

        let r_eff_q32 = (x[u].saturating_sub(x[v])).max(0);
        // Foster edge leverage = w(u, v) * R_eff(u, v) in [0, 1] Q16.16.
        let edge_lev_q16 =
            (((w_q16 as i128).saturating_mul(r_eff_q32)) >> 32).clamp(0, Q16_ONE as i128) as u64;
        leverage[s] = leverage[s].saturating_add(edge_lev_q16);
    }

    leverage
}

/// Upstream `stage05` refinement: promotes a high-Foster-leverage sparse witness session
/// from Ranks 5..12 into Rank 4 when generic high-degree topic hubs occupy Ranks 1..4
/// on multi-session / multi-hop queries. Strictly preserves Slot 0.
pub(in crate::retrieval) fn apply_stage05_foster_leverage_rebalance(
    ix: &Index,
    plan: &QueryPlan,
    s_exact_mask: &[u64],
    s_score: &[f32],
    bridge_boost: &[f32],
    final_session_indices: &mut Vec<usize>,
) {
    let pool_len = final_session_indices.len().min(MAX_SESSIONS);
    if pool_len < 6 || plan.groups.len() < 2 {
        return;
    }

    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let num_f = plan.groups.len().min(MAX_FACETS - 2);
    // Add 2 typed witness terminals: W_NUM (numeric evidence) and W_TEMP (temporal evidence).
    let w_num_f = num_f;
    let w_temp_f = num_f + 1;
    let total_f = num_f + 2;

    let mut edges: Vec<(usize, usize, u64)> = Vec::new();
    for (local_s, &si) in final_session_indices[..pool_len].iter().enumerate() {
        let em = s_exact_mask[si];
        for g in 0..num_f {
            if (em & (1u64 << g)) != 0 {
                let df = ix
                    .vocab
                    .get(&plan.groups[g])
                    .and_then(|id| ix.s_stats.df.get(&id).copied())
                    .unwrap_or(1);
                let ic = aspect_ic_q16(df.max(1), ns_u32).max(Q16_ONE / 4);
                edges.push((local_s, g, ic));
            }
        }
        let has_num = ix.session_turns[si]
            .iter()
            .any(|&ti| ix.turns[ti].has_numeric);
        let has_tmp = ix.session_turns[si]
            .iter()
            .any(|&ti| ix.turns[ti].has_temporal);
        if has_num && em != 0 {
            edges.push((local_s, w_num_f, Q16_ONE / 2));
        }
        if has_tmp && em != 0 {
            edges.push((local_s, w_temp_f, Q16_ONE / 2));
        }
    }

    if edges.len() < 4 {
        return;
    }
    let lev = compute_foster_leverage_q16(pool_len, total_f, &edges);

    // Find highest-leverage candidate in Ranks 5..pool_len with solid base score (>= 0.45 * top0).
    let s0 = final_session_indices[0];
    let top0_sc = (s_score[s0] + bridge_boost[s0]).max(1e-6);
    let mut best_cand: Option<(usize, u64)> = None;
    for pos in 5..pool_len {
        let si = final_session_indices[pos];
        if (s_score[si] + bridge_boost[si]) < 0.45 * top0_sc {
            continue;
        }
        if best_cand.is_none_or(|(_, bl)| lev[pos] > bl) {
            best_cand = Some((pos, lev[pos]));
        }
    }

    let Some((cand_pos, cand_lev)) = best_cand else {
        return;
    };

    // Find lowest-leverage redundant session in Ranks 2..5 (strictly preserving Slot 0 and Slot 1).
    let mut worst_pos = 4usize;
    let mut worst_lev = lev[4];
    for pos in 2..4 {
        if lev[pos] < worst_lev {
            worst_lev = lev[pos];
            worst_pos = pos;
        }
    }

    // Swap only when the outside witness session has strictly >= 1.35x the Foster leverage.
    if cand_lev > (worst_lev.saturating_mul(135) / 100) && cand_lev >= Q16_ONE {
        let si = final_session_indices.remove(cand_pos);
        final_session_indices.insert(worst_pos, si);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foster_leverage_favors_unique_witness_over_redundant_hub() {
        // Sessions 0, 1, 2 all share common facet 0 (redundant).
        // Session 3 uniquely bridges rare facet 1 + facet 2.
        let edges = vec![
            (0, 0, Q16_ONE),
            (1, 0, Q16_ONE),
            (2, 0, Q16_ONE),
            (3, 1, Q16_ONE),
            (3, 2, Q16_ONE),
        ];
        let lev = compute_foster_leverage_q16(4, 3, &edges);
        assert!(
            lev[3] > lev[0] && lev[3] > lev[1],
            "unique multi-witness session must have strictly higher Foster leverage: {:?}",
            lev
        );
    }
}
