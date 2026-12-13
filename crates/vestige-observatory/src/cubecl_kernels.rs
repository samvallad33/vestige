//! Deterministic 3D `Strata` causal graph solver, real-time kinetic live-birth /
//! intercept dynamics, and `CubeCL` (`wgpu`) parallel force-relaxation kernel.
//!
//! Zero random seeds, zero hardcoded node coordinates, and zero heap allocations
//! on the `solve_strata_causal_layout` / `step_kinetic_nodes` hot path.

use crate::gpu_types::{
    GpuCausalEdge, GpuStrataNode, NODE_KIND_DIRECTIVE, NODE_KIND_INTERCEPT, NODE_KIND_PASSPORT,
};

/// Maximum nodes supported by the zero-allocation stack layout solver.
pub const MAX_SOLVER_NODES: usize = 512;

const GOLDEN_ANGLE: f32 = 2.399_963_1; // PI * (3 - sqrt(5))

/// Deterministic 64-bit SplitMix64 mixer for `(uid_lo, uid_hi)` node identifiers.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Map a real `Strata` node's FSRS-7 `stability` (storage strength) and `retention`
/// to concentric architectural horizon shells (`r in 1.10..=4.80`).
///
/// - Constitutional directives / antibodies (`node_kind == 1`) occupy the central
///   high-authority inner horizon (`r = 1.10..1.60`).
/// - Live tactical intercept targets (`node_kind == 2`) sit on the outer gate perimeter (`r = 3.20`).
/// - Subagent Passport fork branches (`node_kind == 3`) sit on causal fork horizons (`r = 2.10..3.40`).
/// - Verified `Strata` memories (`node_kind == 0`) map monotonically from high-stability
///   consolidated memories (`r -> 1.12`) to newer low-stability episodic memories (`r -> 4.76`).
#[inline]
#[must_use]
pub fn target_fsrs_horizon_radius(stability: f32, retention: f32, node_kind: u32) -> f32 {
    let s = stability.max(0.0);
    let ret = retention.clamp(0.0, 1.0);
    match node_kind {
        NODE_KIND_DIRECTIVE => (1.54 - 0.38 * (s / (s + 4.0))).clamp(1.10, 1.60),
        NODE_KIND_INTERCEPT => 3.20,
        NODE_KIND_PASSPORT => (2.95 - 0.55 * (s / (s + 6.0))).clamp(2.10, 3.40),
        _ => {
            let s_norm = (0.84 * (s / (s + 6.0)) + 0.16 * ret).clamp(0.0, 1.0);
            (4.76 - 3.64 * s_norm).clamp(1.10, 4.80)
        }
    }
}

/// Compute deterministic initial `(seed_xyz, shell_radius, phase_rad)` strictly from
/// a node's real 64-bit `(uid_lo, uid_hi)` hash and FSRS-7 parameters.
#[inline]
#[must_use]
pub fn deterministic_node_seed(
    uid_lo: u32,
    uid_hi: u32,
    stability: f32,
    retention: f32,
    node_kind: u32,
) -> ([f32; 3], f32, f32) {
    let uid64 = ((uid_hi as u64) << 32) | (uid_lo as u64);
    let h0 = splitmix64(uid64);
    let h1 = splitmix64(h0);

    let r_shell = target_fsrs_horizon_radius(stability, retention, node_kind);

    let golden_index = (h0 & 0xFFFF) as f32 + (((h0 >> 16) & 0xFF) as f32) * (1.0 / 256.0);
    let azimuth = (golden_index * GOLDEN_ANGLE).rem_euclid(std::f32::consts::TAU);

    let u_elev = ((h1 & 0xFFFF) as f32 / 65_535.0) - 0.5;
    let y = match node_kind {
        NODE_KIND_DIRECTIVE => 0.36 + u_elev * 0.40,
        NODE_KIND_INTERCEPT => 0.08 + u_elev * 0.34,
        NODE_KIND_PASSPORT => 0.18 + u_elev * 0.52,
        _ => u_elev * 0.84,
    };

    let phase = (((h1 >> 16) & 0xFFFF) as f32 / 65_535.0) * std::f32::consts::TAU;
    let pos = [azimuth.cos() * r_shell, y, azimuth.sin() * r_shell];
    (pos, r_shell, phase)
}

/// Deterministic 3D spring-repulsion causal layout solver over real `GpuStrataNode`
/// and `GpuCausalEdge` slices.
pub fn solve_strata_causal_layout(
    nodes: &mut [GpuStrataNode],
    edges: &[GpuCausalEdge],
    iterations: u32,
) {
    let n = nodes.len().min(MAX_SOLVER_NODES);
    if n == 0 {
        return;
    }

    let mut pos = [[0.0_f32; 3]; MAX_SOLVER_NODES];
    let mut shells = [2.4_f32; MAX_SOLVER_NODES];
    let mut elev_targets = [0.0_f32; MAX_SOLVER_NODES];
    let mut forces = [[0.0_f32; 3]; MAX_SOLVER_NODES];

    for i in 0..n {
        let node = &nodes[i];
        let (mut seed_p, r_shell, _phase) = deterministic_node_seed(
            node.ids_flags[0],
            node.ids_flags[1],
            node.pos_stability[3],
            node.target_retention[3],
            node.node_kind(),
        );

        let uid_i = node.uid64();
        let mut dup_count = 0_u32;
        for prev in &nodes[..i] {
            if prev.uid64() == uid_i {
                dup_count += 1;
            }
        }
        if dup_count > 0 {
            let extra_ang = (dup_count as f32) * GOLDEN_ANGLE;
            let ca = extra_ang.cos();
            let sa = extra_ang.sin();
            let rx = seed_p[0] * ca - seed_p[2] * sa;
            let rz = seed_p[0] * sa + seed_p[2] * ca;
            seed_p[0] = rx;
            seed_p[2] = rz;
        }

        pos[i] = seed_p;
        shells[i] = r_shell;
        elev_targets[i] = seed_p[1];
    }

    let iters = iterations.clamp(1, 256);
    for step in 0..iters {
        for f in &mut forces[..n] {
            *f = [0.0, 0.0, 0.0];
        }

        // 1. Pairwise inverse-square Coulomb repulsion + hard crystal exclusion
        for i in 0..n {
            let pi = pos[i];
            for j in (i + 1)..n {
                let pj = pos[j];
                let mut dx = pi[0] - pj[0];
                let mut dy = pi[1] - pj[1];
                let mut dz = pi[2] - pj[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < 1e-5 {
                    let fallback_a = ((i * 7 + j * 13) as f32) * GOLDEN_ANGLE;
                    dx = fallback_a.cos() * 0.02;
                    dz = fallback_a.sin() * 0.02;
                    dy = 0.01;
                }
                let dist2 = (dx * dx + dy * dy + dz * dz).max(1e-4);
                let dist = dist2.sqrt();
                let inv_d = 1.0 / dist;

                let coulomb = 0.22 / dist2;
                let hard_core = if dist < 0.56 {
                    (0.56 - dist) * 3.4
                } else {
                    0.0
                };
                let mag = (coulomb + hard_core).min(4.0);

                let fx = dx * inv_d * mag;
                let fy = dy * inv_d * mag * 0.72;
                let fz = dz * inv_d * mag;

                forces[i][0] += fx;
                forces[i][1] += fy;
                forces[i][2] += fz;

                forces[j][0] -= fx;
                forces[j][1] -= fy;
                forces[j][2] -= fz;
            }
        }

        // 2. Hooke spring attraction across real causal edges
        for edge in edges {
            let s_idx = edge.src_idx as usize;
            let d_idx = edge.dst_idx as usize;
            if s_idx >= n || d_idx >= n || s_idx == d_idx {
                continue;
            }
            let ps = pos[s_idx];
            let pd = pos[d_idx];
            let dx = pd[0] - ps[0];
            let dy = pd[1] - ps[1];
            let dz = pd[2] - ps[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);

            let shell_gap = (shells[d_idx] - shells[s_idx]).abs();
            let rest_len = shell_gap.max(0.68);
            let stretch = dist - rest_len;
            let k_hooke = 0.92 * edge.weight();
            let mag = (stretch * k_hooke) / dist;

            let fx = dx * mag;
            let fy = dy * mag * 0.85;
            let fz = dz * mag;

            forces[s_idx][0] += fx;
            forces[s_idx][1] += fy;
            forces[s_idx][2] += fz;

            forces[d_idx][0] -= fx;
            forces[d_idx][1] -= fy;
            forces[d_idx][2] -= fz;
        }

        // 3. Concentric FSRS-7 horizon shell & vertical datum restoring potential
        let cooling = 1.0 - 0.55 * ((step as f32) / (iters.max(1) as f32));
        let dt_step = 0.14 * cooling;

        for i in 0..n {
            let p = pos[i];
            let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt().max(1e-4);
            let radial_err = r_xz - shells[i];
            let k_shell = 1.85;

            forces[i][0] -= (p[0] / r_xz) * (radial_err * k_shell);
            forces[i][2] -= (p[2] / r_xz) * (radial_err * k_shell);
            forces[i][1] -= (p[1] - elev_targets[i]) * 0.95;

            let f = forces[i];
            let f_norm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            let scale = if f_norm > 3.2 {
                (3.2 / f_norm) * dt_step
            } else {
                dt_step
            };

            let mut nx = p[0] + f[0] * scale;
            let mut ny = (p[1] + f[1] * scale).clamp(-1.05, 1.48);
            let mut nz = p[2] + f[2] * scale;

            let new_r = (nx * nx + nz * nz).sqrt().max(1e-4);
            let clamped_r = new_r.clamp(0.95, 4.95);
            nx *= clamped_r / new_r;
            nz *= clamped_r / new_r;
            if !ny.is_finite() {
                ny = 0.0;
            }
            pos[i] = [nx, ny, nz];
        }
    }

    for i in 0..n {
        let solved = pos[i];
        nodes[i].target_retention[0] = solved[0];
        nodes[i].target_retention[1] = solved[1];
        nodes[i].target_retention[2] = solved[2];

        let live_birth = nodes[i].is_live_birth() && nodes[i].visual_state[0] > 0.05;
        if !live_birth {
            nodes[i].pos_stability[0] = solved[0];
            nodes[i].pos_stability[1] = solved[1];
            nodes[i].pos_stability[2] = solved[2];
        }
    }

    for edge in edges {
        let s = edge.src_idx as usize;
        let d = edge.dst_idx as usize;
        if s >= n || d >= n || s == d {
            continue;
        }
        if nodes[d].is_live_birth()
            && nodes[d].visual_state[0] >= 0.95
            && !nodes[s].is_live_birth()
            && (nodes[d].pos_stability[0].abs() < 1e-4)
            && ((nodes[d].pos_stability[1] - 0.8).abs() < 1e-3)
            && (nodes[d].pos_stability[2].abs() < 1e-4)
        {
            let parent_pos = [
                nodes[s].pos_stability[0],
                nodes[s].pos_stability[1],
                nodes[s].pos_stability[2],
            ];
            nodes[d].pos_stability[0] = parent_pos[0];
            nodes[d].pos_stability[1] = parent_pos[1];
            nodes[d].pos_stability[2] = parent_pos[2];
        } else if nodes[s].is_live_birth()
            && nodes[s].visual_state[0] >= 0.95
            && !nodes[d].is_live_birth()
            && (nodes[s].pos_stability[0].abs() < 1e-4)
            && ((nodes[s].pos_stability[1] - 0.8).abs() < 1e-3)
            && (nodes[s].pos_stability[2].abs() < 1e-4)
        {
            let parent_pos = [
                nodes[d].pos_stability[0],
                nodes[d].pos_stability[1],
                nodes[d].pos_stability[2],
            ];
            nodes[s].pos_stability[0] = parent_pos[0];
            nodes[s].pos_stability[1] = parent_pos[1];
            nodes[s].pos_stability[2] = parent_pos[2];
        }
    }
}

/// Real-time kinetic crystal integration & incident causal edge shockwave propagation.
pub fn step_kinetic_nodes(
    nodes: &mut [GpuStrataNode],
    edges: &mut [GpuCausalEdge],
    dt_sec: f32,
) {
    let dt = dt_sec.clamp(0.0005, 0.1);
    let pos_alpha = 1.0 - (-dt * 7.8).exp();
    let birth_decay = (-dt * 1.95).exp();
    let hit_decay = (-dt * 2.15).exp();
    let edge_decay = (-dt * 1.85).exp();

    let n = nodes.len();
    for node in nodes.iter_mut() {
        let tx = node.target_retention[0];
        let ty = node.target_retention[1];
        let tz = node.target_retention[2];

        let flare = node.visual_state[0];
        let arc_lift = if flare > 0.05 {
            flare * (1.0 - flare.min(1.0)) * 0.45 * dt * 6.0
        } else {
            0.0
        };

        node.pos_stability[0] += (tx - node.pos_stability[0]) * pos_alpha;
        node.pos_stability[1] += (ty - node.pos_stability[1]) * pos_alpha + arc_lift;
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

/// Real `CubeCL` (`#[cube(launch)]`) GPU parallel horizon & Coulomb relaxation kernel
/// compilable across `cubecl::wgpu::WgpuRuntime` backends.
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
        pos_xyz_r: &Array<f32>,
        out_xyz_r: &mut Array<f32>,
        node_count: usize,
        dt_step: f32,
    ) {
        let i = ABSOLUTE_POS;
        if i < node_count {
            let base = i * 4;
            let px = pos_xyz_r[base];
            let py = pos_xyz_r[base + 1];
            let pz = pos_xyz_r[base + 2];
            let r_target = pos_xyz_r[base + 3];

            let mut fx = 0.0f32;
            let mut fy = 0.0f32;
            let mut fz = 0.0f32;

            for j in 0..node_count {
                if j != i {
                    let jb = j * 4;
                    let dx = px - pos_xyz_r[jb];
                    let dy = py - pos_xyz_r[jb + 1];
                    let dz = pz - pos_xyz_r[jb + 2];
                    let d2 = f32::max(dx * dx + dy * dy + dz * dz, 0.001f32);
                    let inv_d = 1.0f32 / f32::sqrt(d2);
                    let rep = 0.20f32 / d2;
                    fx += dx * inv_d * rep;
                    fy += dy * inv_d * rep * 0.7f32;
                    fz += dz * inv_d * rep;
                }
            }

            let r_xz = f32::max(f32::sqrt(px * px + pz * pz), 0.001f32);
            let r_err = r_xz - r_target;
            fx -= (px / r_xz) * (r_err * 1.65f32);
            fz -= (pz / r_xz) * (r_err * 1.65f32);
            fy -= py * 0.45f32;

            out_xyz_r[base] = px + fx * dt_step;
            out_xyz_r[base + 1] = py + fy * dt_step;
            out_xyz_r[base + 2] = pz + fz * dt_step;
            out_xyz_r[base + 3] = r_target;
        }
    }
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
    use crate::gpu_types::{EDGE_KIND_CAUSAL, NODE_KIND_MEMORY};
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
        let (seed_pos, _r, phase) =
            deterministic_node_seed(uid_lo, uid_hi, stability, retention, kind);
        let init_pos = if live_birth {
            [0.0, 0.8, 0.0]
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
                1,
            ],
            visual_state: [if live_birth { 1.0 } else { 0.0 }, 0.0, 0.0, phase],
        }
    }

    #[test]
    fn fsrs_horizon_shells_order_authority_and_stability_monotonically() {
        let r_dir = target_fsrs_horizon_radius(25.0, 0.99, NODE_KIND_DIRECTIVE);
        let r_core = target_fsrs_horizon_radius(60.0, 0.95, NODE_KIND_MEMORY);
        let r_mid = target_fsrs_horizon_radius(6.0, 0.80, NODE_KIND_MEMORY);
        let r_episodic = target_fsrs_horizon_radius(0.3, 0.55, NODE_KIND_MEMORY);

        assert!((1.10..=1.60).contains(&r_dir), "directive radius {r_dir}");
        assert!(
            r_core < r_mid && r_mid < r_episodic,
            "expected monotonic FSRS-7 horizon shells: core={r_core}, mid={r_mid}, episodic={r_episodic}"
        );
        assert!((1.10..=4.80).contains(&r_episodic));
    }

    #[test]
    fn deterministic_layout_eliminates_crystal_overlap_and_clusters_connected_nodes() {
        let mut nodes = [GpuStrataNode::zeroed(); 12];
        for (idx, slot) in nodes.iter_mut().enumerate() {
            let uid = 0x9000_0000_0000_0001_u64.wrapping_add((idx as u64) * 0x1_0007);
            let stab = if idx == 0 {
                32.0
            } else {
                3.5 + (idx as f32) * 0.4
            };
            let kind = if idx == 0 {
                NODE_KIND_DIRECTIVE
            } else {
                NODE_KIND_MEMORY
            };
            *slot = make_test_node(uid, stab, 0.9, kind, false);
        }

        let edges = [
            GpuCausalEdge::new(0, 1, EDGE_KIND_CAUSAL, 1.5, 0.0),
            GpuCausalEdge::new(0, 2, EDGE_KIND_CAUSAL, 1.5, 0.0),
            GpuCausalEdge::new(1, 2, EDGE_KIND_CAUSAL, 1.5, 0.0),
        ];

        let mut nodes_clone = nodes;
        solve_strata_causal_layout(&mut nodes, &edges, 64);
        solve_strata_causal_layout(&mut nodes_clone, &edges, 64);

        for i in 0..nodes.len() {
            assert_eq!(nodes[i].pos_stability, nodes_clone[i].pos_stability);
        }

        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let a = nodes[i].pos_stability;
                let b = nodes[j].pos_stability;
                let dist = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                    .sqrt();
                assert!(
                    dist > 0.36,
                    "crystals {i} and {j} overlapped at distance {dist}"
                );
            }
        }

        let p1 = nodes[1].pos_stability;
        let p2 = nodes[2].pos_stability;
        let cluster_d =
            ((p1[0] - p2[0]).powi(2) + (p1[1] - p2[1]).powi(2) + (p1[2] - p2[2]).powi(2)).sqrt();
        assert!(
            cluster_d < 1.35,
            "causally linked crystals should cluster together, got dist={cluster_d}"
        );
    }

    #[test]
    fn kinetic_live_birth_glides_to_equilibrium_and_surges_incident_edges() {
        let parent = make_test_node(0x1111_2222, 18.0, 0.95, NODE_KIND_MEMORY, false);
        let child = make_test_node(0x3333_4444, 1.2, 0.88, NODE_KIND_MEMORY, true);
        let mut nodes = [parent, child];
        let mut edges = [GpuCausalEdge::new(0, 1, EDGE_KIND_CAUSAL, 1.0, 0.0)];

        solve_strata_causal_layout(&mut nodes, &edges, 48);

        let start_dist = ((nodes[1].pos_stability[0] - nodes[1].target_retention[0]).powi(2)
            + (nodes[1].pos_stability[2] - nodes[1].target_retention[2]).powi(2))
        .sqrt();
        assert!(
            start_dist > 0.35,
            "live-birth node must start away from final target"
        );

        nodes[0].visual_state[1] = 1.0;
        step_kinetic_nodes(&mut nodes, &mut edges, 0.032);
        assert!(
            edges[0].pulse() > 0.5,
            "incident causal edge must surge when endpoint fires, got {}",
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
            "live-born crystal must settle smoothly into solved equilibrium, got {end_dist}"
        );
        assert!(nodes[1].visual_state[0] < 0.05);
        assert!(!nodes[1].is_live_birth());
    }
}
