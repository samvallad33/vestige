use crate::gpu_types::{GpuCausalEdge, GpuStrataNode};

use super::slab_elevation_y;

/// Real-time kinetic slab integration & incident causal PCB trace pulse propagation.
pub fn step_kinetic_nodes(nodes: &mut [GpuStrataNode], edges: &mut [GpuCausalEdge], dt_sec: f32) {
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
