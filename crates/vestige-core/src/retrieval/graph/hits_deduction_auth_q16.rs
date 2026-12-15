//! Kleinberg HITS Asymmetric Premise-to-Answer Deduction Authority Decomposition (`Q16.16`).
//!
//! Reference: Kleinberg (1999) Authoritative Sources in a Hyperlinked Environment, J. ACM 46(5):604-632.
//!
//! Constructs the directed `m x m` (`m <= 12`) Premise -> Answer Deduction Matrix `A_uv` over
//! Top-12 multi-hop candidates using non-query high-IC shared bridge entities weighted by the
//! asymmetric query-anchor-to-novel-payload gradient. Runs 8 exact deterministic `Q16.16` HITS
//! power iterations to separate Premise Hubs (`h_u`) from Conclusion Authorities (`a_v`),
//! seating the top Authority at Slot 0 and its strongest feeding Hub at Slot 1.

use std::collections::BTreeSet;

use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;

const MAX_NODES: usize = 12;
const HITS_ITERS: usize = 8;

/// Exact deterministic `Q16.16` L1 normalization of a non-negative vector.
fn l1_norm_q16(v: &mut [u64]) {
    let sum: u128 = v.iter().map(|&x| x as u128).sum();
    if sum == 0 {
        return;
    }
    for x in v.iter_mut() {
        *x = ((*x as u128).saturating_mul(Q16_ONE as u128) / sum) as u64;
    }
}

/// Pure-math exact `Q16.16` Kleinberg HITS coupled power iteration on directed matrix `adj[u][v]`.
/// Returns `(authority_q16, hub_q16)` normalized to L1 sum `= Q16_ONE`.
pub(in crate::retrieval) fn run_hits_q16(adj: &[Vec<u64>]) -> (Vec<u64>, Vec<u64>) {
    let m = adj.len().min(MAX_NODES);
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let init = (Q16_ONE / (m as u64)).max(1);
    let mut h = vec![init; m];
    let mut a = vec![0u64; m];

    for _ in 0..HITS_ITERS {
        // a_v = sum_u A[u][v] * h_u
        a.fill(0);
        for u in 0..m {
            if h[u] == 0 {
                continue;
            }
            for v in 0..m {
                let w = adj[u][v];
                if w > 0 {
                    let prod = ((w as u128).saturating_mul(h[u] as u128) >> 16) as u64;
                    a[v] = a[v].saturating_add(prod);
                }
            }
        }
        l1_norm_q16(&mut a);

        // h_u = sum_v A[u][v] * a_v
        let mut next_h = vec![0u64; m];
        for u in 0..m {
            for v in 0..m {
                let w = adj[u][v];
                if w > 0 && a[v] > 0 {
                    let prod = ((w as u128).saturating_mul(a[v] as u128) >> 16) as u64;
                    next_h[u] = next_h[u].saturating_add(prod);
                }
            }
        }
        l1_norm_q16(&mut next_h);
        if next_h.iter().all(|&x| x == 0) {
            break;
        }
        h = next_h;
    }

    (a, h)
}

/// Stage 11 post-GhostCurrent hook for multi-hop queries: separates Premise Hubs from
/// Conclusion Authorities in Top-12 and promotes a strictly dominant Authority into Slot 0
/// with its strongest feeding Hub immediately at Slot 1.
pub(in crate::retrieval) fn apply_stage11_hits_deduction_auth_q16(
    ix: &Index,
    plan: &QueryPlan,
    t_exact_mask: &[u64],
    t_scene: &[f32],
    final_turn_indices: &mut Vec<usize>,
) {
    let m = final_turn_indices.len().min(MAX_NODES);
    if m < 3 || plan.groups.len() < 2 || ix.has_tool_calls {
        return;
    }

    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let q_ids: BTreeSet<u32> = plan.group_of.keys().copied().collect();
    let q_mask = if plan.groups.len() >= 64 {
        u64::MAX
    } else {
        (1u64 << plan.groups.len()) - 1
    };

    // Precompute per-candidate anchor coverage and novel entity count.
    let nodes: Vec<usize> = final_turn_indices[..m].to_vec();
    let mut anchor_cov = vec![0u32; m];
    let mut novel_ent_cnt = vec![0u32; m];
    for (i, &ti) in nodes.iter().enumerate() {
        anchor_cov[i] = (t_exact_mask.get(ti).copied().unwrap_or(0) & q_mask).count_ones();
        novel_ent_cnt[i] = ix.turns[ti]
            .entities
            .iter()
            .filter(|id| !q_ids.contains(id))
            .count() as u32;
    }

    // Build asymmetric Premise -> Answer matrix A[u][v]:
    // u and v from different sessions sharing >= 1 rare non-query bridge entity/token,
    // directed from higher query-anchor Hub u to higher novel-payload Authority v.
    let mut adj = vec![vec![0u64; m]; m];
    let mut any_edge = false;
    let max_bridge_df = (ns_u32 / 4).clamp(2, 16);

    for u in 0..m {
        let tu = &ix.turns[nodes[u]];
        if tu.is_backchannel {
            continue;
        }
        for v in 0..m {
            if u == v {
                continue;
            }
            let tv = &ix.turns[nodes[v]];
            if tv.session == tu.session || tv.is_question || tv.is_backchannel {
                continue;
            }
            // Asymmetric gradient: u anchors more query groups than v, while v carries novel entities/facts.
            if anchor_cov[u] <= anchor_cov[v] || novel_ent_cnt[v] == 0 {
                continue;
            }
            let mut bridge_ic = 0u64;
            for &tid in &tu.content {
                if !q_ids.contains(&tid) && tv.content.contains(&tid) {
                    let df = ix.s_stats.df.get(&tid).copied().unwrap_or(0);
                    if (2..=max_bridge_df).contains(&df) {
                        bridge_ic = bridge_ic.saturating_add(aspect_ic_q16(df, ns_u32));
                    }
                }
            }
            if bridge_ic >= Q16_ONE {
                let grad = ((anchor_cov[u] - anchor_cov[v]) as u64).min(3);
                adj[u][v] = bridge_ic.saturating_mul(grad).min(8 * Q16_ONE);
                any_edge = true;
            }
        }
    }

    if !any_edge {
        return;
    }

    let (auth, hub) = run_hits_q16(&adj);
    let delta = |i: usize| -> i64 { (auth[i] as i64).saturating_sub((hub[i] >> 1) as i64) };

    let head_delta = delta(0);
    let head_scene = t_scene.get(nodes[0]).copied().unwrap_or(0.0);

    // Promote strictly dominant Authority v* (delta >= 0.35 Q16 and >= head_delta + 0.25 Q16)
    // inside Slots 1..5 with solid scene support into Slot 0, and seat its feeding Hub at Slot 1.
    let mut best_v: Option<usize> = None;
    let mut best_d = head_delta.saturating_add((Q16_ONE / 4) as i64);
    for v in 1..m.min(5) {
        let dv = delta(v);
        let sc = t_scene.get(nodes[v]).copied().unwrap_or(0.0);
        if dv >= ((Q16_ONE * 35) / 100) as i64
            && dv > best_d
            && sc >= head_scene * 0.72
            && anchor_cov[v] >= 1
        {
            best_d = dv;
            best_v = Some(v);
        }
    }

    if let Some(v_idx) = best_v {
        let winner_ti = nodes[v_idx];
        // Find strongest feeding Hub u* -> v_idx.
        let best_u_ti = (0..m)
            .filter(|&u| u != v_idx && adj[u][v_idx] > 0)
            .max_by_key(|&u| (adj[u][v_idx] as u128).saturating_mul(hub[u] as u128))
            .map(|u| nodes[u]);

        if let Some(p) = final_turn_indices.iter().position(|&t| t == winner_ti) {
            final_turn_indices.remove(p);
            final_turn_indices.insert(0, winner_ti);
        }
        if let Some(hub_ti) = best_u_ti {
            if let Some(p) = final_turn_indices.iter().position(|&t| t == hub_ti) {
                if p > 1 {
                    final_turn_indices.remove(p);
                    final_turn_indices.insert(1, hub_ti);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_separates_premise_hub_from_conclusion_authority() {
        // Nodes 0 and 1 are premise hubs pointing to conclusion authority node 2.
        let mut adj = vec![vec![0u64; 3]; 3];
        adj[0][2] = 2 * Q16_ONE;
        adj[1][2] = 2 * Q16_ONE;
        let (auth, hub) = run_hits_q16(&adj);
        assert!(
            auth[2] > auth[0] && auth[2] > auth[1],
            "conclusion node must hold all authority mass: {:?}",
            auth
        );
        assert!(
            hub[0] > hub[2] && hub[1] > hub[2],
            "premise nodes must hold hub mass: {:?}",
            hub
        );
    }
}
