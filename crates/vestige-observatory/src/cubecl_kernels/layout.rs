use crate::gpu_types::{GpuCausalEdge, GpuStrataNode};

use super::{
    COL_STAGGER_X, COL_X, DEFAULT_Z_HALF_SPAN, LIVE_BIRTH_SENTINEL, MAX_SOLVER_NODES, MIN_SLAB_DZ,
    MIN_STAGGER_DZ, slab_elevation_y,
};

/// Project a sorted slice of node indices onto 1D `Z` so consecutive entries satisfy
/// `z[k] - z[k - 1] >= min_gap` while preserving their barycenter mean and staying
/// within `[-z_bound, +z_bound]`.
fn enforce_1d_min_spacing(
    order: &mut [usize],
    z_pos: &mut [f32; MAX_SOLVER_NODES],
    groups: &[u32; MAX_SOLVER_NODES],
    uids: &[u64; MAX_SOLVER_NODES],
    min_gap: f32,
) {
    let m = order.len();
    if m <= 1 {
        if m == 1 {
            let idx = order[0];
            z_pos[idx] = z_pos[idx].clamp(-DEFAULT_Z_HALF_SPAN, DEFAULT_Z_HALF_SPAN);
        }
        return;
    }

    // Deterministic insertion sort by current desired Z, breaking ties by (group_hash, uid64, idx)
    for k in 1..m {
        let cur = order[k];
        let mut j = k;
        while j > 0 {
            let prev = order[j - 1];
            let cmp = z_pos[prev]
                .total_cmp(&z_pos[cur])
                .then_with(|| groups[prev].cmp(&groups[cur]))
                .then_with(|| uids[prev].cmp(&uids[cur]))
                .then_with(|| prev.cmp(&cur));
            if cmp.is_gt() {
                order[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        order[j] = cur;
    }

    let mut desired_sum = 0.0_f32;
    for &idx in order.iter() {
        desired_sum += z_pos[idx];
    }
    let desired_mean = desired_sum / (m as f32);

    // Forward pass enforcing minimum gap
    for k in 1..m {
        let prev_z = z_pos[order[k - 1]];
        let cur_idx = order[k];
        if z_pos[cur_idx] < prev_z + min_gap {
            z_pos[cur_idx] = prev_z + min_gap;
        }
    }

    // Recenter around the sub-lane's desired causal barycenter mean
    let mut actual_sum = 0.0_f32;
    for &idx in order.iter() {
        actual_sum += z_pos[idx];
    }
    let shift = desired_mean - (actual_sum / (m as f32));
    for &idx in order.iter() {
        z_pos[idx] += shift;
    }

    let required_half = ((m - 1) as f32) * min_gap * 0.5;
    let z_bound = DEFAULT_Z_HALF_SPAN.max(required_half + 0.04);

    // Upper boundary push-back
    let last_idx = order[m - 1];
    if z_pos[last_idx] > z_bound {
        z_pos[last_idx] = z_bound;
        let mut k = m - 1;
        while k > 0 {
            let hi_z = z_pos[order[k]];
            let lo_idx = order[k - 1];
            if z_pos[lo_idx] > hi_z - min_gap {
                z_pos[lo_idx] = hi_z - min_gap;
            }
            k -= 1;
        }
    }

    // Lower boundary push-forward
    let first_idx = order[0];
    if z_pos[first_idx] < -z_bound {
        z_pos[first_idx] = -z_bound;
        for k in 1..m {
            let lo_z = z_pos[order[k - 1]];
            let hi_idx = order[k];
            if z_pos[hi_idx] < lo_z + min_gap {
                z_pos[hi_idx] = lo_z + min_gap;
            }
        }
    }
}

/// Deterministic 4-Column Sugiyama + Barycenter Causal Bus Layout solver over real
/// `GpuStrataNode` and `GpuCausalEdge` slices.
///
/// - Column X anchors: `COL_X = [-3.6, -1.2, +1.2, +3.6]`.
/// - Sorts/seeds initial `Z` rows (`z in -2.6..=+2.6`) deterministically by `(group_hash, uid64)`
///   so memories from the same `fileAnchor` cluster together in Column 0 and actions from the
///   same coding-agent runtime align cleanly on horizontal `Z` swimlanes across Columns 1 -> 2 -> 3.
/// - Runs forward/backward Sugiyama barycenter crossing-minimization + intra-column 1D
///   minimum-spacing repulsion (`min_dz = 0.52`) + mild `X` stagger (`±0.28` when `> 8` slabs
///   occupy one column) + FSRS-7 / suppressed terrace elevation `Y`.
pub fn solve_strata_causal_layout(
    nodes: &mut [GpuStrataNode],
    edges: &[GpuCausalEdge],
    iterations: u32,
) {
    let n = nodes.len().min(MAX_SOLVER_NODES);
    if n == 0 {
        return;
    }

    let mut cols = [0_usize; MAX_SOLVER_NODES];
    let mut groups = [0_u32; MAX_SOLVER_NODES];
    let mut uids = [0_u64; MAX_SOLVER_NODES];
    let mut x_pos = [0.0_f32; MAX_SOLVER_NODES];
    let mut y_pos = [0.0_f32; MAX_SOLVER_NODES];
    let mut z_pos = [0.0_f32; MAX_SOLVER_NODES];
    let mut seed_z = [0.0_f32; MAX_SOLVER_NODES];

    let mut col_members = [[0_usize; MAX_SOLVER_NODES]; 4];
    let mut col_counts = [0_usize; 4];

    // Collect unique non-zero runtime/session swimlane group_hashes across Columns 1..=3
    let mut runtime_lanes = [0_u32; 64];
    let mut runtime_lane_count = 0_usize;

    for i in 0..n {
        let node = &nodes[i];
        let c = (node.resolved_column() as usize).min(3);
        let gh = node.group_hash();
        cols[i] = c;
        groups[i] = gh;
        uids[i] = node.uid64();
        y_pos[i] = slab_elevation_y(node.target_retention[3], node.is_suppressed());

        let slot = col_counts[c];
        col_members[c][slot] = i;
        col_counts[c] = slot + 1;

        if c >= 1 && gh != 0 && runtime_lane_count < runtime_lanes.len() {
            let already = runtime_lanes[..runtime_lane_count].contains(&gh);
            if !already {
                runtime_lanes[runtime_lane_count] = gh;
                runtime_lane_count += 1;
            }
        }
    }

    // Sort runtime swimlanes ascending so every runtime gets a canonical horizontal Z lane
    for k in 1..runtime_lane_count {
        let cur = runtime_lanes[k];
        let mut j = k;
        while j > 0 && runtime_lanes[j - 1] > cur {
            runtime_lanes[j] = runtime_lanes[j - 1];
            j -= 1;
        }
        runtime_lanes[j] = cur;
    }

    let lookup_swimlane_z = |gh: u32| -> Option<f32> {
        if gh == 0 || runtime_lane_count == 0 {
            return None;
        }
        let pos_idx = runtime_lanes[..runtime_lane_count]
            .iter()
            .position(|&x| x == gh)?;
        if runtime_lane_count == 1 {
            Some(0.0)
        } else {
            let span = (((runtime_lane_count - 1) as f32) * 0.72).min(4.4);
            let frac = (pos_idx as f32) / ((runtime_lane_count - 1) as f32);
            Some(-0.5 * span + frac * span)
        }
    };

    // Sort each column deterministically by (group_hash, uid64, index) and seed initial X, Z
    for c in 0..4 {
        let cnt = col_counts[c];
        if cnt == 0 {
            continue;
        }
        let members = &mut col_members[c][..cnt];
        for k in 1..cnt {
            let cur = members[k];
            let mut j = k;
            while j > 0 {
                let prev = members[j - 1];
                let cmp = groups[prev]
                    .cmp(&groups[cur])
                    .then_with(|| uids[prev].cmp(&uids[cur]))
                    .then_with(|| prev.cmp(&cur));
                if cmp.is_gt() {
                    members[j] = prev;
                    j -= 1;
                } else {
                    break;
                }
            }
            members[j] = cur;
        }

        let staggered = cnt > 8;
        let base_x = COL_X[c];
        let pitch = if staggered { MIN_STAGGER_DZ } else { 0.56 };
        let span = (((cnt.saturating_sub(1)) as f32) * pitch).min(DEFAULT_Z_HALF_SPAN * 2.0);

        for (rank, &idx) in members.iter().enumerate() {
            x_pos[idx] = if staggered {
                if (rank & 1) == 0 {
                    base_x - COL_STAGGER_X
                } else {
                    base_x + COL_STAGGER_X
                }
            } else {
                base_x
            };

            let rank_z = if cnt == 1 {
                0.0
            } else {
                -0.5 * span + ((rank as f32) / ((cnt - 1) as f32)) * span
            };

            let init_z = if c >= 1
                && let Some(lane_z) = lookup_swimlane_z(groups[idx])
            {
                if cnt == 1 {
                    lane_z
                } else {
                    lane_z * 0.70 + rank_z * 0.30
                }
            } else {
                rank_z
            };

            z_pos[idx] = init_z;
            seed_z[idx] = init_z;
        }

        let min_gap = if staggered {
            MIN_STAGGER_DZ
        } else {
            MIN_SLAB_DZ
        };
        enforce_1d_min_spacing(members, &mut z_pos, &groups, &uids, min_gap);
    }

    // Sugiyama Forward / Backward Barycenter Sweeps + Intra-Column 1D Spacing Projection
    let sweeps = iterations.clamp(1, 96);
    for step in 0..sweeps {
        let forward = (step & 1) == 0;
        let alpha = (0.58 - 0.25 * ((step as f32) / (sweeps.max(1) as f32))).clamp(0.25, 0.60);

        for pass_i in 0..4 {
            let col_idx = if forward { pass_i } else { 3 - pass_i };
            let cnt = col_counts[col_idx];
            if cnt == 0 {
                continue;
            }

            for &node_u in col_members[col_idx].iter().take(cnt) {
                let mut weighted_z = 0.0_f32;
                let mut total_w = 0.0_f32;

                // 1. Causal edge barycenter attraction (cross-column primary + intra-column clustering)
                for edge in edges {
                    let src_i = edge.src_idx as usize;
                    let dst_i = edge.dst_idx as usize;
                    if src_i >= n || dst_i >= n || src_i == dst_i {
                        continue;
                    }
                    let nbr = if src_i == node_u {
                        dst_i
                    } else if dst_i == node_u {
                        src_i
                    } else {
                        continue;
                    };

                    let w_base = edge.weight();
                    let edge_w = if cols[nbr] == col_idx {
                        w_base * 0.65
                    } else {
                        w_base * 1.40
                    };
                    weighted_z += z_pos[nbr] * edge_w;
                    total_w += edge_w;
                }

                // 2. Group-hash swimlane cohesion (same fileAnchor in Col 0, same RuntimeKind in Cols 1..=3)
                let gh = groups[node_u];
                if gh != 0 {
                    if col_idx >= 1
                        && let Some(lane_z) = lookup_swimlane_z(gh)
                    {
                        weighted_z += lane_z * 0.42;
                        total_w += 0.42;
                    }

                    let mut grp_sum = 0.0_f32;
                    let mut grp_n = 0_u32;
                    for other in 0..n {
                        if other != node_u
                            && groups[other] == gh
                            && (cols[other] == col_idx || (col_idx >= 1 && cols[other] >= 1))
                        {
                            grp_sum += z_pos[other];
                            grp_n += 1;
                        }
                    }
                    if grp_n > 0 {
                        let grp_mean = grp_sum / (grp_n as f32);
                        weighted_z += grp_mean * 0.36;
                        total_w += 0.36;
                    }
                }

                // 3. Gentle deterministic seed anchor so isolated nodes retain canonical (group_hash, uid64) order
                let anchor_w = if total_w > 0.0 { 0.12 } else { 1.0 };
                weighted_z += seed_z[node_u] * anchor_w;
                total_w += anchor_w;

                let target_z = weighted_z / total_w.max(1e-4);
                z_pos[node_u] += (target_z - z_pos[node_u]) * alpha;
            }

            let staggered = cnt > 8;
            let members = &mut col_members[col_idx][..cnt];
            if staggered {
                // Reassign alternating ±0.28 sub-lanes in Z-sorted order, enforcing:
                // - >= 0.38 combined Z clearance across staggered neighbors (0% 2D box overlap!)
                // - >= 0.52 Z spacing within each individual sub-lane!
                enforce_1d_min_spacing(members, &mut z_pos, &groups, &uids, MIN_STAGGER_DZ);
                let base_x = COL_X[col_idx];
                let mut lane_even = [0_usize; MAX_SOLVER_NODES];
                let mut lane_odd = [0_usize; MAX_SOLVER_NODES];
                let mut n_even = 0_usize;
                let mut n_odd = 0_usize;

                for (rank, &idx) in members.iter().enumerate() {
                    if (rank & 1) == 0 {
                        x_pos[idx] = base_x - COL_STAGGER_X;
                        lane_even[n_even] = idx;
                        n_even += 1;
                    } else {
                        x_pos[idx] = base_x + COL_STAGGER_X;
                        lane_odd[n_odd] = idx;
                        n_odd += 1;
                    }
                }
                enforce_1d_min_spacing(
                    &mut lane_even[..n_even],
                    &mut z_pos,
                    &groups,
                    &uids,
                    MIN_SLAB_DZ,
                );
                enforce_1d_min_spacing(
                    &mut lane_odd[..n_odd],
                    &mut z_pos,
                    &groups,
                    &uids,
                    MIN_SLAB_DZ,
                );
                enforce_1d_min_spacing(members, &mut z_pos, &groups, &uids, MIN_STAGGER_DZ);
            } else {
                let base_x = COL_X[col_idx];
                for &idx in members.iter() {
                    x_pos[idx] = base_x;
                }
                enforce_1d_min_spacing(members, &mut z_pos, &groups, &uids, MIN_SLAB_DZ);
            }
        }
    }

    for i in 0..n {
        let solved = [x_pos[i], y_pos[i], z_pos[i]];
        nodes[i].target_retention[0] = solved[0];
        nodes[i].target_retention[1] = solved[1];
        nodes[i].target_retention[2] = solved[2];

        let live_birth = nodes[i].is_live_birth() && nodes[i].visual_state[0] > 0.05;
        if !live_birth {
            nodes[i].pos_stability[0] = solved[0];
            nodes[i].pos_stability[1] = solved[1];
            nodes[i].pos_stability[2] = solved[2];
        } else if (nodes[i].pos_stability[0] - LIVE_BIRTH_SENTINEL[0]).abs() < 1e-4
            && (nodes[i].pos_stability[1] - LIVE_BIRTH_SENTINEL[1]).abs() < 1e-3
            && (nodes[i].pos_stability[2] - LIVE_BIRTH_SENTINEL[2]).abs() < 1e-4
        {
            // Default live-birth entry glide offset along the causal bus if not yet docked to a parent
            nodes[i].pos_stability[0] = solved[0] - 0.85;
            nodes[i].pos_stability[1] = solved[1] + 0.28;
            nodes[i].pos_stability[2] = solved[2];
        }
    }

    // Dock fresh live-birth nodes to their causal parent slab so they glide cleanly across the bus
    for edge in edges {
        let s = edge.src_idx as usize;
        let d = edge.dst_idx as usize;
        if s >= n || d >= n || s == d {
            continue;
        }
        if nodes[d].is_live_birth() && nodes[d].visual_state[0] >= 0.95 && !nodes[s].is_live_birth()
        {
            let parent_pos = [
                nodes[s].pos_stability[0],
                nodes[s].pos_stability[1],
                nodes[s].pos_stability[2],
            ];
            let target = nodes[d].target_retention;
            let dist_to_target =
                ((parent_pos[0] - target[0]).powi(2) + (parent_pos[2] - target[2]).powi(2)).sqrt();
            if dist_to_target > 0.40 {
                nodes[d].pos_stability[0] = parent_pos[0];
                nodes[d].pos_stability[1] = parent_pos[1];
                nodes[d].pos_stability[2] = parent_pos[2];
            }
        }
    }
}
