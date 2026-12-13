//! Deterministic 2.5D 4-Column Sugiyama + Barycenter Causal Bus Layout solver,
//! real-time kinetic slab dynamics, and active `CubeCL` (`wgpu`) parallel bus
//! relaxation kernel.
//!
//! Zero random seeds, zero hardcoded node coordinates, and zero heap allocations
//! on the `solve_strata_causal_layout` / `step_kinetic_nodes` hot path.

use crate::gpu_types::{GpuCausalEdge, GpuStrataNode};

/// Maximum nodes supported by the zero-allocation stack layout solver.
pub const MAX_SOLVER_NODES: usize = 512;

/// World-X centers of the 4 vertical Causal Bus stage tracks:
/// - Col 0 (`-3.6`): `Strata` Memories & Constitutional Rules/Directives
/// - Col 1 (`-1.2`): Coding-Agent Runtime Intent / Passport Carriers
/// - Col 2 (`+1.2`): Operator Execution Gate Monoliths (`ALLOW` / `STOP`)
/// - Col 3 (`+3.6`): Verified Target Resources & Sealed Outcomes
pub const COL_X: [f32; 4] = [-3.6, -1.2, 1.2, 3.6];

/// Minimum intra-track Z spacing between adjacent `0.72 x 0.12 x 0.34` slabs.
pub const MIN_SLAB_DZ: f32 = 0.52;

/// Minimum Z clearance across staggered `±0.28` sub-lanes when `> 8` slabs occupy a column.
const MIN_STAGGER_DZ: f32 = 0.38;

/// Mild X stagger offset applied when `> 8` slabs occupy a single causal bus column.
pub const COL_STAGGER_X: f32 = 0.28;

/// Recessed sunken terrace elevation for suppressed/superseded slabs (`NODE_FLAG_SUPPRESSED`).
pub const SUPPRESSED_TERRACE_Y: f32 = -0.22;

/// Active workplane Z half-span (`z in -2.6..=+2.6` for standard population).
const DEFAULT_Z_HALF_SPAN: f32 = 2.60;

/// Live-birth sentinel coordinate before parent/bus docking.
pub const LIVE_BIRTH_SENTINEL: [f32; 3] = [0.0, 0.8, 0.0];

/// Deterministic 64-bit SplitMix64 mixer for `(uid_lo, uid_hi)` node identifiers.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute slab elevation `Y`:
/// - Active slabs: `y = 0.06 + 0.14 * retention`
/// - Suppressed slabs (`NODE_FLAG_SUPPRESSED`): recessed sunken terrace `y = -0.22`
#[inline]
#[must_use]
pub fn slab_elevation_y(retention: f32, suppressed: bool) -> f32 {
    if suppressed {
        SUPPRESSED_TERRACE_Y
    } else {
        0.06 + 0.14 * retention.clamp(0.0, 1.0)
    }
}

/// Return the canonical world-X center for causal bus column `0..=3`.
#[inline]
#[must_use]
pub const fn column_x_anchor(column: u32) -> f32 {
    let idx = if column <= 3 { column as usize } else { 3 };
    COL_X[idx]
}

/// Compute deterministic initial `(seed_xyz, col_x_anchor, phase_rad)` strictly from
/// a node's real 64-bit `(uid_lo, uid_hi)` hash, FSRS-7 retention, and `node_kind`.
#[inline]
#[must_use]
pub fn deterministic_node_seed(
    uid_lo: u32,
    uid_hi: u32,
    _stability: f32,
    retention: f32,
    node_kind: u32,
) -> ([f32; 3], f32, f32) {
    let uid64 = ((uid_hi as u64) << 32) | (uid_lo as u64);
    let h0 = splitmix64(uid64);
    let h1 = splitmix64(h0);

    let default_col = GpuStrataNode::default_column_for_kind(node_kind);
    let col_x = column_x_anchor(default_col);
    let y = slab_elevation_y(retention, false);

    let u_z = ((h0 & 0xFFFF) as f32 / 65_535.0) * 2.0 - 1.0;
    let z = u_z * 2.35;
    let phase = (((h1 >> 16) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;

    ([col_x, y, z], col_x, phase)
}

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
            let dist_to_target = ((parent_pos[0] - target[0]).powi(2)
                + (parent_pos[2] - target[2]).powi(2))
            .sqrt();
            if dist_to_target > 0.40 {
                nodes[d].pos_stability[0] = parent_pos[0];
                nodes[d].pos_stability[1] = parent_pos[1];
                nodes[d].pos_stability[2] = parent_pos[2];
            }
        }
    }
}

/// Real-time kinetic slab integration & incident causal PCB trace pulse propagation.
pub fn step_kinetic_nodes(
    nodes: &mut [GpuStrataNode],
    edges: &mut [GpuCausalEdge],
    dt_sec: f32,
) {
    let dt = dt_sec.clamp(0.0005, 0.1);
    let pos_alpha = 1.0 - (-dt * 8.4).exp();
    let birth_decay = (-dt * 1.95).exp();
    let hit_decay = (-dt * 2.15).exp();
    let edge_decay = (-dt * 1.85).exp();

    let n = nodes.len();
    for node in nodes.iter_mut() {
        let tx = node.target_retention[0];
        let ty = slab_elevation_y(node.target_retention[3], node.is_suppressed());
        node.target_retention[1] = ty;
        let tz = node.target_retention[2];

        let flare = node.visual_state[0];
        let bus_lift = if flare > 0.05 {
            flare * (1.0 - flare.min(1.0)) * 0.24 * dt * 6.0
        } else {
            0.0
        };

        node.pos_stability[0] += (tx - node.pos_stability[0]) * pos_alpha;
        node.pos_stability[1] += (ty - node.pos_stability[1]) * pos_alpha + bus_lift;
        node.pos_stability[2] += (tz - node.pos_stability[2]) * pos_alpha;

        let next_flare = flare * birth_decay;
        if next_flare < 0.01 {
            node.visual_state[0] = 0.0;
            node.clear_live_birth_flag();
        } else {
            node.visual_state[0] = next_flare;
        }

        let next_hit = node.visual_state[1] * hit_decay;
        node.visual_state[1] = if next_hit < 0.004 { 0.0 } else { next_hit };
    }

    for edge in edges.iter_mut() {
        let s = edge.src_idx as usize;
        let d = edge.dst_idx as usize;
        let mut pulse = edge.pulse() * edge_decay;

        if s < n && d < n {
            let s_energy = nodes[s].visual_state[1].max(nodes[s].visual_state[0] * 0.85);
            let d_energy = nodes[d].visual_state[1].max(nodes[d].visual_state[0] * 0.85);
            let surge = s_energy.max(d_energy);
            if surge > 0.25 {
                pulse = pulse.max((surge * 0.95).clamp(0.0, 1.0));
            }
        }

        if pulse < 0.004 {
            pulse = 0.0;
        }
        edge.set_pulse(pulse);
    }
}

/// Real `CubeCL` (`#[cube(launch)]`) GPU parallel 4-Column Causal Bus spacing & track
/// anchor relaxation kernel compilable across `cubecl::wgpu::WgpuRuntime` backends.
#[allow(
    clippy::all,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    missing_docs,
    reason = "CubeCL #[cube(launch)] procedural macro generates internal launcher plumbing"
)]
pub mod gpu_cube_kernel {
    use cubecl::prelude::*;

    #[cube(launch)]
    pub fn cubecl_strata_repulsion_step(
        pos_xyz_col: &Array<f32>,
        out_xyz_col: &mut Array<f32>,
        node_count: usize,
        dt_step: f32,
    ) {
        let i = ABSOLUTE_POS;
        if i < node_count {
            let base = i * 4;
            let px = pos_xyz_col[base];
            let py = pos_xyz_col[base + 1];
            let pz = pos_xyz_col[base + 2];
            let col_x_target = pos_xyz_col[base + 3];

            let mut fx = 0.0f32;
            let mut fz = 0.0f32;

            for j in 0..node_count {
                if j != i {
                    let jb = j * 4;
                    let dx = px - pos_xyz_col[jb];
                    let dz = pz - pos_xyz_col[jb + 2];
                    let abs_dx = f32::abs(dx);
                    let abs_dz = f32::abs(dz);
                    let mut sign_z = 1.0f32;
                    if dz < 0.0f32 {
                        sign_z = -1.0f32;
                    }

                    // Intra-track 1D minimum-spacing repulsion (min_dz = 0.52)
                    if abs_dx < 0.16f32 && abs_dz < 0.52f32 {
                        fz += sign_z * (0.52f32 - abs_dz) * 2.10f32;
                    } else if abs_dx < 0.72f32 && abs_dz < 0.38f32 {
                        // Staggered sub-lane clearance (0.38)
                        fz += sign_z * (0.38f32 - abs_dz) * 1.45f32;
                    }
                }
            }

            // Column X track restoring spring toward col_x_target
            fx -= (px - col_x_target) * 2.40f32;

            out_xyz_col[base] = px + fx * dt_step;
            out_xyz_col[base + 1] = py;
            out_xyz_col[base + 2] = pz + fz * dt_step;
            out_xyz_col[base + 3] = col_x_target;
        }
    }
}

/// Execute one GPU `CubeCL` (`WgpuRuntime`) 4-column bus relaxation step over `nodes`
/// on native `wgpu` when `nodes.len() >= 16`. Returns `true` when executed on GPU.
#[cfg(not(target_arch = "wasm32"))]
pub fn execute_native_cubecl_bus_relaxation(
    client: &cubecl::prelude::ComputeClient<cubecl::wgpu::WgpuRuntime>,
    nodes: &mut [GpuStrataNode],
    dt_step: f32,
) -> bool {
    use cubecl::prelude::*;
    use gpu_cube_kernel::cubecl_strata_repulsion_step;

    let n = nodes.len().min(MAX_SOLVER_NODES);
    if n < 16 {
        return false;
    }

    let mut packed = [0.0_f32; MAX_SOLVER_NODES * 4];
    for (i, node) in nodes[..n].iter().enumerate() {
        let b = i * 4;
        packed[b] = node.pos_stability[0];
        packed[b + 1] = node.pos_stability[1];
        packed[b + 2] = node.pos_stability[2];
        // Preserve solved sub-lane X target (`COL_X[c]` or `COL_X[c] ± 0.28`)
        packed[b + 3] = node.target_retention[0];
    }

    let slice = &packed[..n * 4];
    let in_handle = client.create_from_slice(bytemuck::cast_slice(slice));
    let out_handle = client.empty(std::mem::size_of_val(slice));

    let shape = [n * 4];
    let strides = [1_usize];
    let in_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
        handle: &in_handle,
        strides: &strides,
        shape: &shape,
        elem_size: size_of::<f32>(),
        runtime: std::marker::PhantomData,
    };
    let out_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
        handle: &out_handle,
        strides: &strides,
        shape: &shape,
        elem_size: size_of::<f32>(),
        runtime: std::marker::PhantomData,
    };

    let groups_x = (n as u32).div_ceil(64);
    let launched = cubecl_strata_repulsion_step::launch::<cubecl::wgpu::WgpuRuntime>(
        client,
        CubeCount::Static(groups_x, 1, 1),
        CubeDim::new_1d(64),
        in_ref.as_array_arg(1),
        out_ref.as_array_arg(1),
        ScalarArg::new(n),
        ScalarArg::new(dt_step),
    );
    if launched.is_err() {
        return false;
    }

    let bytes = client.read_one(out_handle);
    if bytes.len() != std::mem::size_of_val(slice) {
        return false;
    }
    let out_floats: &[f32] = bytemuck::cast_slice(&bytes);
    for (i, node) in nodes[..n].iter_mut().enumerate() {
        let b = i * 4;
        let nx = out_floats[b];
        let ny = out_floats[b + 1];
        let nz = out_floats[b + 2];
        if nx.is_finite() && ny.is_finite() && nz.is_finite() {
            node.pos_stability[0] = nx;
            node.pos_stability[1] = ny;
            node.pos_stability[2] = nz;
            if !node.is_live_birth() {
                node.target_retention[0] = nx;
                node.target_retention[1] = ny;
                node.target_retention[2] = nz;
            }
        }
    }
    true
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "unit test assertions"
)]
mod tests {
    use super::*;
    use crate::gpu_types::{
        EDGE_KIND_CAUSAL, NODE_KIND_DIRECTIVE, NODE_KIND_INTERCEPT, NODE_KIND_MEMORY,
        NODE_KIND_PASSPORT,
    };
    use bytemuck::Zeroable;

    fn make_test_node(
        uid: u64,
        stability: f32,
        retention: f32,
        kind: u32,
        live_birth: bool,
    ) -> GpuStrataNode {
        let uid_lo = (uid & 0xFFFF_FFFF) as u32;
        let uid_hi = (uid >> 32) as u32;
        let (seed_pos, _cx, phase) =
            deterministic_node_seed(uid_lo, uid_hi, stability, retention, kind);
        let init_pos = if live_birth {
            LIVE_BIRTH_SENTINEL
        } else {
            seed_pos
        };
        GpuStrataNode {
            pos_stability: [init_pos[0], init_pos[1], init_pos[2], stability],
            target_retention: [seed_pos[0], seed_pos[1], seed_pos[2], retention],
            ids_flags: [
                uid_lo,
                uid_hi,
                GpuStrataNode::pack_kind_flags(kind, false, live_birth),
                0,
            ],
            visual_state: [if live_birth { 1.0 } else { 0.0 }, 0.0, 0.0, phase],
        }
    }

    #[test]
    fn four_column_bus_assigns_canonical_x_anchors_and_suppressed_terrace_y() {
        let n_mem = make_test_node(0x1001, 12.0, 0.85, NODE_KIND_MEMORY, false);
        let mut n_sup = make_test_node(0x1002, 4.0, 0.50, NODE_KIND_MEMORY, false);
        n_sup.set_suppressed(true);
        let n_intent = make_test_node(0x2001, 2.0, 0.90, NODE_KIND_PASSPORT, false);
        let n_gate = make_test_node(0x3001, 1.0, 1.00, NODE_KIND_INTERCEPT, false);
        let mut n_out = make_test_node(0x4001, 6.0, 0.95, NODE_KIND_MEMORY, false);
        n_out.set_column(3);

        let mut nodes = [n_mem, n_sup, n_intent, n_gate, n_out];
        let edges = [
            GpuCausalEdge::new(0, 2, EDGE_KIND_CAUSAL, 1.0, 0.0),
            GpuCausalEdge::new(2, 3, EDGE_KIND_CAUSAL, 1.0, 0.0),
            GpuCausalEdge::new(3, 4, EDGE_KIND_CAUSAL, 1.0, 0.0),
        ];
        solve_strata_causal_layout(&mut nodes, &edges, 32);

        assert!((nodes[0].pos_stability[0] - (-3.6)).abs() < 1e-4);
        assert!((nodes[1].pos_stability[0] - (-3.6)).abs() < 1e-4);
        assert!((nodes[2].pos_stability[0] - (-1.2)).abs() < 1e-4);
        assert!((nodes[3].pos_stability[0] - 1.2).abs() < 1e-4);
        assert!((nodes[4].pos_stability[0] - 3.6).abs() < 1e-4);

        // Active elevation y = 0.06 + 0.14 * retention vs suppressed recessed terrace y = -0.22
        assert!((nodes[0].pos_stability[1] - (0.06 + 0.14 * 0.85)).abs() < 1e-4);
        assert!((nodes[1].pos_stability[1] - (-0.22)).abs() < 1e-4);

        // Connected swimlane chain 0 -> 2 -> 3 -> 4 aligns horizontally in Z
        let z2 = nodes[2].pos_stability[2];
        let z3 = nodes[3].pos_stability[2];
        let z4 = nodes[4].pos_stability[2];
        assert!((z2 - z3).abs() < 0.08, "z2={z2}, z3={z3}");
        assert!((z3 - z4).abs() < 0.08, "z3={z3}, z4={z4}");
        let _ = n_mem.pos_stability;
    }

    #[test]
    fn group_hash_clusters_file_anchors_and_staggers_dense_columns_without_overlap() {
        let mut nodes = [GpuStrataNode::zeroed(); 14];
        for (idx, slot) in nodes.iter_mut().enumerate() {
            let uid = 0x9000_0000_0000_0001_u64.wrapping_add((idx as u64) * 0x1_0007);
            let kind = if idx == 0 {
                NODE_KIND_DIRECTIVE
            } else {
                NODE_KIND_MEMORY
            };
            let mut n = make_test_node(uid, 6.0, 0.85, kind, false);
            // Alternate 3 fileAnchor groups so same-file memories must cluster together
            n.set_group_hash(match idx % 3 {
                0 => 0xAAAA_0001,
                1 => 0xBBBB_0002,
                _ => 0xCCCC_0003,
            });
            *slot = n;
        }

        let edges = [
            GpuCausalEdge::new(1, 4, EDGE_KIND_CAUSAL, 1.4, 0.0),
            GpuCausalEdge::new(2, 5, EDGE_KIND_CAUSAL, 1.4, 0.0),
        ];

        let mut nodes_clone = nodes;
        solve_strata_causal_layout(&mut nodes, &edges, 48);
        solve_strata_causal_layout(&mut nodes_clone, &edges, 48);

        for i in 0..nodes.len() {
            assert_eq!(nodes[i].pos_stability, nodes_clone[i].pos_stability);
            // > 8 slabs in Column 0 -> mild ±0.28 X stagger around -3.6
            let dx_col = (nodes[i].pos_stability[0] - (-3.6)).abs();
            assert!((dx_col - 0.28).abs() < 1e-4, "expected ±0.28 stagger, got dx={dx_col}");
        }

        // Verify zero 2D slab footprint overlap (slab is 0.72 x 0.34)
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let a = nodes[i].pos_stability;
                let b = nodes[j].pos_stability;
                let same_sublane = (a[0] - b[0]).abs() < 0.05;
                if same_sublane {
                    assert!(
                        (a[2] - b[2]).abs() >= 0.519,
                        "same-sublane slabs {i} and {j} violated min_dz=0.52: dz={}",
                        (a[2] - b[2]).abs()
                    );
                } else {
                    assert!(
                        (a[2] - b[2]).abs() >= 0.375,
                        "staggered slabs {i} and {j} overlapped in Z: dz={}",
                        (a[2] - b[2]).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn kinetic_live_birth_glides_to_equilibrium_and_surges_incident_edges() {
        let parent = make_test_node(0x1111_2222, 18.0, 0.95, NODE_KIND_MEMORY, false);
        let mut child = make_test_node(0x3333_4444, 1.2, 0.88, NODE_KIND_PASSPORT, true);
        child.set_column(1);
        let mut nodes = [parent, child];
        let mut edges = [GpuCausalEdge::new(0, 1, EDGE_KIND_CAUSAL, 1.0, 0.0)];

        solve_strata_causal_layout(&mut nodes, &edges, 48);

        let start_dist = ((nodes[1].pos_stability[0] - nodes[1].target_retention[0]).powi(2)
            + (nodes[1].pos_stability[2] - nodes[1].target_retention[2]).powi(2))
        .sqrt();
        assert!(
            start_dist > 0.35,
            "live-birth slab must start docked at parent away from final target, got {start_dist}"
        );

        nodes[0].visual_state[1] = 1.0;
        step_kinetic_nodes(&mut nodes, &mut edges, 0.032);
        assert!(
            edges[0].pulse() > 0.5,
            "incident causal PCB trace must surge when endpoint fires, got {}",
            edges[0].pulse()
        );

        for _ in 0..90 {
            step_kinetic_nodes(&mut nodes, &mut edges, 0.032);
        }

        let end_dist = ((nodes[1].pos_stability[0] - nodes[1].target_retention[0]).powi(2)
            + (nodes[1].pos_stability[1] - nodes[1].target_retention[1]).powi(2)
            + (nodes[1].pos_stability[2] - nodes[1].target_retention[2]).powi(2))
        .sqrt();
        assert!(
            end_dist < 0.02,
            "live-born slab must settle smoothly into solved equilibrium, got {end_dist}"
        );
        assert!(nodes[1].visual_state[0] < 0.05);
        assert!(!nodes[1].is_live_birth());
    }
}
