//! Weighted Partition-x-Transversal Matroid Intersection Seating (`Q16.16`).
//!
//! Reference: Edmonds (1970) Submodular Functions, Matroids, and Certain Polyhedra;
//! Lawler (1975) Matroid Intersection Algorithms.
//!
//! Computes an exact maximum-weight independent set in the intersection of:
//! - Partition Matroid `M_1`: at most 1 non-question/non-echo turn per `(session, role_bucket)`
//!   so redundant echoes and interrogative turns cannot monopolize top slots.
//! - Transversal Matroid `M_2`: distinct selective query facets (`|F| <= 16`) matched by
//!   candidate turns (`N <= 24`).
//!
//! Seats Slot 0 by Hall-deficiency marginal when Slot 0 is currently a single-facet distractor
//! or interrogative turn on a multi-facet query, eliminating single-token distractor hijacks
//! and question-at-Rank-1 inversions upstream in `stage06_turn_cover_and_quota.rs`.

use std::collections::BTreeMap;

use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;

const MAX_ITEMS: usize = 24;
const MAX_FACETS: usize = 16;

/// Item in the weighted Partition-x-Transversal Matroid Intersection instance.
#[derive(Clone, Debug)]
pub(in crate::retrieval) struct MatroidItem {
    pub(in crate::retrieval) partition_id: usize,
    pub(in crate::retrieval) facet_mask: u64,
    pub(in crate::retrieval) weight_q16: i64,
}

/// Exact weighted Partition-x-Transversal Matroid Intersection via Lawler's SPFA augmentation.
///
/// `M_1`: at most 1 item per `partition_id`.
/// `M_2`: transversal matroid over bipartite edges `(item, facet)` where each selected item
/// is matched to a distinct facet bit in `item.facet_mask`.
/// Returns the indices of the selected maximum-weight independent transversal.
pub(in crate::retrieval) fn solve_weighted_matroid_intersection_q16(
    items: &[MatroidItem],
    num_facets: usize,
) -> Vec<usize> {
    let n = items.len().min(MAX_ITEMS);
    let f = num_facets.min(MAX_FACETS);
    if n == 0 || f == 0 {
        return Vec::new();
    }

    // Current independent set `in_set[i]` and its witness matching `item_to_facet[i]`, `facet_to_item[g]`.
    let mut in_set = vec![false; n];
    let mut part_owner: BTreeMap<usize, usize> = BTreeMap::new();
    let mut facet_owner: Vec<Option<usize>> = vec![None; f];
    let mut item_facet: Vec<Option<usize>> = vec![None; n];

    let max_rank = n.min(f);
    for _step in 0..max_rank {
        // Build exchange graph on 0..n (plus virtual source n, sink n+1) and find max-weight
        // augmenting path using Bellman-Ford / SPFA.
        let mut x1 = vec![false; n]; // Can add to M_1 (partition currently unoccupied)
        let mut x2 = vec![false; n]; // Can add to M_2 (has an unmatched facet)
        for i in 0..n {
            if !in_set[i] {
                if !part_owner.contains_key(&items[i].partition_id) {
                    x1[i] = true;
                }
                for g in 0..f {
                    if (items[i].facet_mask & (1u64 << g)) != 0 && facet_owner[g].is_none() {
                        x2[i] = true;
                        break;
                    }
                }
            }
        }

        let mut dist = vec![i64::MIN / 4; n];
        let mut hops = vec![usize::MAX; n];
        let mut prev: Vec<Option<usize>> = vec![None; n];

        for i in 0..n {
            if x1[i] {
                dist[i] = items[i].weight_q16;
                hops[i] = 0;
            }
        }

        // Bellman-Ford relaxation over M_1 (in -> out) and M_2 (out -> in) exchange arcs.
        for _relax in 0..n {
            let mut changed = false;
            for u in 0..n {
                if dist[u] <= i64::MIN / 8 {
                    continue;
                }
                if !in_set[u] {
                    // M_2 arc: u (outside) -> v (inside) if u can take v's matched facet.
                    for v in 0..n {
                        if in_set[v] {
                            if let Some(fv) = item_facet[v] {
                                if (items[u].facet_mask & (1u64 << fv)) != 0 {
                                    let nd = dist[u].saturating_sub(items[v].weight_q16);
                                    let nh = hops[u] + 1;
                                    if nd > dist[v] || (nd == dist[v] && nh < hops[v]) {
                                        dist[v] = nd;
                                        hops[v] = nh;
                                        prev[v] = Some(u);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // M_1 arc: u (inside) -> v (outside) if v shares u's partition.
                    for v in 0..n {
                        if !in_set[v] && items[v].partition_id == items[u].partition_id {
                            let nd = dist[u].saturating_add(items[v].weight_q16);
                            let nh = hops[u] + 1;
                            if nd > dist[v] || (nd == dist[v] && nh < hops[v]) {
                                dist[v] = nd;
                                hops[v] = nh;
                                prev[v] = Some(u);
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Pick highest positive-gain target in X_2.
        let mut best_t: Option<usize> = None;
        for i in 0..n {
            if x2[i] && dist[i] > 0 {
                if best_t.is_none_or(|bt| {
                    dist[i] > dist[bt] || (dist[i] == dist[bt] && hops[i] < hops[bt])
                }) {
                    best_t = Some(i);
                }
            }
        }
        let Some(t) = best_t else {
            break;
        };

        // Augment along simple path to `t` (guard against positive-weight exchange cycles).
        let mut path = Vec::new();
        let mut seen = vec![false; n];
        let mut cur = Some(t);
        let mut cycle_hit = false;
        while let Some(u) = cur {
            if seen[u] {
                cycle_hit = true;
                break;
            }
            seen[u] = true;
            path.push(u);
            cur = prev[u];
        }
        if cycle_hit || path.is_empty() {
            break;
        }
        path.reverse();

        for &u in &path {
            in_set[u] = !in_set[u];
        }

        // Rebuild exact M_1 partition ownership and M_2 facet matching cleanly.
        part_owner.clear();
        facet_owner.fill(None);
        item_facet.fill(None);
        for i in 0..n {
            if in_set[i] {
                part_owner.insert(items[i].partition_id, i);
            }
        }
        // Exact augmenting-path bipartite matching on `in_set` to maintain M_2 witness.
        for i in 0..n {
            if !in_set[i] {
                continue;
            }
            let mut visited = vec![false; f];
            fn dfs_match(
                u: usize,
                items: &[MatroidItem],
                f: usize,
                visited: &mut [bool],
                facet_owner: &mut [Option<usize>],
                item_facet: &mut [Option<usize>],
            ) -> bool {
                for g in 0..f {
                    if (items[u].facet_mask & (1u64 << g)) != 0 && !visited[g] {
                        visited[g] = true;
                        let can_assign = match facet_owner[g] {
                            None => true,
                            Some(owner) => {
                                dfs_match(owner, items, f, visited, facet_owner, item_facet)
                            }
                        };
                        if can_assign {
                            facet_owner[g] = Some(u);
                            item_facet[u] = Some(g);
                            return true;
                        }
                    }
                }
                false
            }
            let _ = dfs_match(i, items, f, &mut visited, &mut facet_owner, &mut item_facet);
        }
    }

    (0..n).filter(|&i| in_set[i]).collect()
}

/// Upstream `stage06` seating guard (before `Q4` & `stage08`):
/// Eliminates single-facet distractor hijacks and question-at-Rank-1 inversions by seating
/// the highest-weight declarative Hall-transversal turn from Top-5 into Slot 0.
pub(in crate::retrieval) fn apply_stage06_matroid_ir_seat(
    ix: &Index,
    plan: &QueryPlan,
    t_exact_mask: &[u64],
    t_scene: &[f32],
    final_turn_indices: &mut Vec<usize>,
) {
    let n = final_turn_indices.len().min(MAX_ITEMS);
    let num_f = plan.groups.len().min(MAX_FACETS);
    if n < 2 || num_f < 2 || ix.has_tool_calls {
        return;
    }

    let q_mask = if num_f == 64 {
        u64::MAX
    } else {
        (1u64 << num_f) - 1
    };

    let head_ti = final_turn_indices[0];
    let head_tr = &ix.turns[head_ti];
    let head_cov = (t_exact_mask.get(head_ti).copied().unwrap_or(0) & q_mask).count_ones();
    // Only intervene when Slot 0 is vulnerable: a question turn OR a single-facet (<= 1) hit.
    if !head_tr.is_question && head_cov >= 2 {
        return;
    }

    let head_scene = t_scene.get(head_ti).copied().unwrap_or(0.0);
    if head_scene <= 1e-6 {
        return;
    }

    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let mut facet_ic = vec![0u64; num_f];
    for g in 0..num_f {
        let df = ix
            .vocab
            .get(&plan.groups[g])
            .and_then(|id| ix.s_stats.df.get(&id).copied())
            .unwrap_or(1);
        facet_ic[g] = aspect_ic_q16(df.max(1), ns_u32);
    }

    let mut part_ids: BTreeMap<(usize, bool), usize> = BTreeMap::new();
    let mut items: Vec<MatroidItem> = Vec::with_capacity(n);
    for &ti in &final_turn_indices[..n] {
        let tr = &ix.turns[ti];
        let next_pid = part_ids.len();
        let pid = *part_ids
            .entry((tr.session, tr.is_question || tr.is_backchannel))
            .or_insert(next_pid);
        let fmask = t_exact_mask.get(ti).copied().unwrap_or(0) & q_mask;
        let mut ic_sum = 0u64;
        for g in 0..num_f {
            if (fmask & (1u64 << g)) != 0 {
                ic_sum = ic_sum.saturating_add(facet_ic[g]);
            }
        }
        let sc_q16 = ((t_scene.get(ti).copied().unwrap_or(0.0).max(0.0) / head_scene).min(2.0)
            * (Q16_ONE as f32)) as i64;
        let penalty = if tr.is_question || tr.is_backchannel {
            Q16_ONE as i64
        } else {
            0
        };
        items.push(MatroidItem {
            partition_id: pid,
            facet_mask: fmask,
            weight_q16: (ic_sum as i64)
                .saturating_add(sc_q16)
                .saturating_sub(penalty),
        });
    }

    let selected = solve_weighted_matroid_intersection_q16(&items, num_f);
    // Pick the strongest declarative turn in the optimal Matroid Intersection inside Top-5
    // that strictly covers more query facets than Slot 0 (or replaces a question head).
    let mut best_pos: Option<usize> = None;
    let mut best_w = items[0].weight_q16;
    for &pos in &selected {
        if pos == 0 || pos >= 5 {
            continue;
        }
        let ti = final_turn_indices[pos];
        let tr = &ix.turns[ti];
        if tr.is_question || tr.is_backchannel || tr.is_standing_policy {
            continue;
        }
        let cov = items[pos].facet_mask.count_ones();
        let sc = t_scene.get(ti).copied().unwrap_or(0.0);
        let beats_head = if head_tr.is_question {
            cov >= head_cov.max(1) && sc >= head_scene * 0.72
        } else {
            cov > head_cov && cov >= 2 && sc >= head_scene * 0.78
        };
        if beats_head && items[pos].weight_q16 > best_w {
            best_w = items[pos].weight_q16;
            best_pos = Some(pos);
        }
    }

    if let Some(pos) = best_pos {
        let winner = final_turn_indices.remove(pos);
        final_turn_indices.insert(0, winner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matroid_intersection_selects_disjoint_partition_and_facet_transversal() {
        // Items 0 and 1 share partition 0; item 2 is partition 1 covering facet 1.
        let items = vec![
            MatroidItem {
                partition_id: 0,
                facet_mask: 0b01,
                weight_q16: 2 * Q16_ONE as i64,
            },
            MatroidItem {
                partition_id: 0,
                facet_mask: 0b10,
                weight_q16: Q16_ONE as i64,
            },
            MatroidItem {
                partition_id: 1,
                facet_mask: 0b10,
                weight_q16: 2 * Q16_ONE as i64,
            },
        ];
        let sel = solve_weighted_matroid_intersection_q16(&items, 2);
        assert_eq!(sel, vec![0, 2]);
    }
}
