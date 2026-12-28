use crate::cubecl_kernels::step_kinetic_nodes;
use crate::gpu_types::{FOCUS_MASK_ACTIVE, NODE_KIND_INTERCEPT};

use super::math::{
    invert_mat4, mul_mat4_vec4, normalize3, perspective_look_at, ray_intersect_slab_aabb,
    slab_pick_half_extents, target_sector_weights,
};
use super::{
    DEFAULT_ORBIT_DISTANCE, DEFAULT_ORBIT_PITCH, DEFAULT_ORBIT_YAW, LiveBridge, TOP_DOWN_PLAN_PITCH,
};

impl LiveBridge {
    /// Toggle between `1.48` rad top-down 2D CAD schematic plan (`true`) and
    /// `0.62` rad 2.5D oblique execution bus perspective (`false`).
    pub fn set_top_down_plan(&mut self, plan_2d: bool) {
        self.top_down_plan = plan_2d;
        if plan_2d {
            self.target_orbit_pitch = TOP_DOWN_PLAN_PITCH;
            self.target_orbit_yaw = 0.0;
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE * 0.94;
        } else {
            self.target_orbit_pitch = DEFAULT_ORBIT_PITCH;
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
        }
    }

    #[must_use]
    pub const fn is_top_down_plan(&self) -> bool {
        self.top_down_plan
    }

    #[must_use]
    pub const fn orbit_pitch(&self) -> f32 {
        self.orbit_pitch
    }

    pub fn set_hovered_node(&mut self, idx: i32) {
        self.hovered_node = if idx >= 0 && (idx as usize) < self.node_count {
            Some(idx as u32)
        } else {
            None
        };
        self.uniforms.counts[2] = self.hovered_node.map_or(0, |i| i + 1);
    }

    pub fn set_selected_node(&mut self, idx: i32) {
        self.selected_node = if idx >= 0 && (idx as usize) < self.node_count {
            Some(idx as u32)
        } else {
            None
        };
        self.uniforms.counts[3] = self.selected_node.map_or(0, |i| i + 1);
    }

    #[must_use]
    pub fn hovered_node(&self) -> i32 {
        self.hovered_node.map_or(-1, |i| i as i32)
    }

    #[must_use]
    pub fn selected_node(&self) -> i32 {
        self.selected_node.map_or(-1, |i| i as i32)
    }

    /// Smoothly glide & zoom the 3D camera into node `idx` at a close-up oblique hero angle
    /// (or smoothly zoom back out to the 4-column macro bus if `idx < 0`).
    pub fn focus_on_node(&mut self, idx: i32) {
        if idx >= 0 && (idx as usize) < self.node_count {
            let p = self.nodes[idx as usize].target_retention;
            let cur = self.nodes[idx as usize].pos_stability;
            let tx = if p[0].abs() > 0.01 { p[0] } else { cur[0] };
            let ty = if p[1].abs() > 0.01 { p[1] } else { cur[1] };
            let tz = if p[2].abs() > 0.01 { p[2] } else { cur[2] };
            self.focus_target = [tx * 0.82, ty + 0.06, tz];
            self.target_orbit_distance = if self.top_down_plan { 4.2 } else { 2.55 };
            if !self.top_down_plan {
                self.target_orbit_pitch = 0.39;
                self.target_orbit_yaw = if tx < -0.2 { 0.26 } else { -0.26 };
            }
        } else {
            self.focus_target = [0.0, 0.0, 0.0];
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
            self.target_orbit_yaw = DEFAULT_ORBIT_YAW;
            self.target_orbit_pitch = if self.top_down_plan {
                TOP_DOWN_PLAN_PITCH
            } else {
                DEFAULT_ORBIT_PITCH
            };
        }
    }

    /// Incrementally orbit camera yaw/pitch around the active focus target.
    pub fn orbit_camera(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.target_orbit_yaw += delta_yaw;
        self.target_orbit_pitch = (self.target_orbit_pitch + delta_pitch).clamp(0.14, 1.52);
    }

    /// Incrementally zoom camera distance toward or away from the active focus target.
    pub fn zoom_camera(&mut self, delta_distance: f32) {
        self.target_orbit_distance =
            (self.target_orbit_distance + delta_distance).clamp(1.45, 16.0);
    }

    #[inline]
    #[must_use]
    pub fn node_uid_lo(&self, idx: u32) -> u32 {
        let i = idx as usize;
        if i < self.node_count {
            self.nodes[i].ids_flags[0]
        } else {
            0
        }
    }

    #[inline]
    #[must_use]
    pub fn node_uid_hi(&self, idx: u32) -> u32 {
        let i = idx as usize;
        if i < self.node_count {
            self.nodes[i].ids_flags[1]
        } else {
            0
        }
    }

    /// Project a 3D slab center into WebGPU NDC `[ndc_x, ndc_y, depth, visible]`
    /// for 60fps SVG leader-line tethering.
    #[must_use]
    pub fn project_node_to_ndc(&self, idx: u32) -> [f32; 4] {
        let i = idx as usize;
        if i >= self.node_count {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let p = self.nodes[i].pos_stability;
        let clip = mul_mat4_vec4(self.uniforms.view_proj, [p[0], p[1], p[2], 1.0]);
        if clip[3] <= 1e-4 {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let inv_w = 1.0 / clip[3];
        let ndc_x = clip[0] * inv_w;
        let ndc_y = clip[1] * inv_w;
        let depth = clip[2] * inv_w;
        let visible = if (-1.15..=1.15).contains(&ndc_x)
            && (-1.15..=1.15).contains(&ndc_y)
            && (0.0..=1.0).contains(&depth)
        {
            1.0
        } else {
            0.0
        };
        [ndc_x, ndc_y, depth, visible]
    }

    /// `< 15 µs` allocation-free 3D ray-AABB intersection matching the exact extruded
    /// `0.72 x 0.12 x 0.34` CAD logic slab bounds at `(ndc_x, ndc_y)`.
    /// Returns `0..node_count` on hit, or `-1` when no slab is intersected.
    #[must_use]
    pub fn pick_node_at_ndc(&self, ndc_x: f32, ndc_y: f32) -> i32 {
        if self.node_count == 0 {
            return -1;
        }

        let near_h = mul_mat4_vec4(self.uniforms.inv_view_proj, [ndc_x, ndc_y, 0.0, 1.0]);
        let far_h = mul_mat4_vec4(self.uniforms.inv_view_proj, [ndc_x, ndc_y, 1.0, 1.0]);
        let nw = if near_h[3].abs() > 1e-6 {
            1.0 / near_h[3]
        } else {
            1.0
        };
        let fw = if far_h[3].abs() > 1e-6 {
            1.0 / far_h[3]
        } else {
            1.0
        };

        let ro = [near_h[0] * nw, near_h[1] * nw, near_h[2] * nw];
        let far_w = [far_h[0] * fw, far_h[1] * fw, far_h[2] * fw];
        let rd = normalize3([far_w[0] - ro[0], far_w[1] - ro[1], far_w[2] - ro[2]]);

        let mut best_idx: i32 = -1;
        let mut best_t = f32::MAX;

        for (i, node) in self.nodes[..self.node_count].iter().enumerate() {
            let center = [
                node.pos_stability[0],
                node.pos_stability[1],
                node.pos_stability[2],
            ];
            let mut half_extents = slab_pick_half_extents(node.node_kind());
            if node.node_kind() == NODE_KIND_INTERCEPT && node.visual_state[2] < -0.1 {
                half_extents[1] = 0.29;
            }

            if let Some(t_hit) = ray_intersect_slab_aabb(ro, rd, center, half_extents)
                && t_hit < best_t
            {
                best_t = t_hit;
                best_idx = i as i32;
            }
        }

        best_idx
    }

    pub fn set_active_sector(&mut self, sector_id: u32) {
        self.active_sector = sector_id.min(7);
        self.sync_counts_and_flux();
    }

    #[must_use]
    pub fn active_sector(&self) -> u32 {
        self.active_sector
    }

    pub fn set_camera_orbit(&mut self, yaw: f32, pitch: f32, distance: f32) {
        let clamped_pitch = pitch.clamp(-1.25, 1.53);
        let clamped_dist = distance.clamp(1.45, 22.0);
        self.orbit_yaw = yaw;
        self.target_orbit_yaw = yaw;
        self.orbit_yaw_vel = 0.0;
        self.orbit_pitch = clamped_pitch;
        self.target_orbit_pitch = clamped_pitch;
        self.orbit_pitch_vel = 0.0;
        self.orbit_distance = clamped_dist;
        self.target_orbit_distance = clamped_dist;
        self.orbit_distance_vel = 0.0;
        self.sync_uniforms_and_matrices(0.016);
    }

    pub fn reset_camera(&mut self) {
        self.top_down_plan = false;
        self.target_orbit_yaw = DEFAULT_ORBIT_YAW;
        self.target_orbit_pitch = DEFAULT_ORBIT_PITCH;
        self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
        self.focus_target = [0.0, 0.0, 0.0];
    }

    pub fn step(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.001, 0.1);
        self.time_sec += dt;

        // 1. Step real-time kinetic slab springs & incident PCB trace pulses
        if self.node_count > 0 {
            step_kinetic_nodes(
                &mut self.nodes[..self.node_count],
                &mut self.edges[..self.edge_count],
                dt,
            );
        }

        // 2. Critically-damped harmonic glide of `camera_target` and `orbit_pitch` (omega = 10.5)
        let omega = 10.5_f32;
        let exp_term = (-omega * dt).exp();
        for k in 0..3 {
            let diff = self.camera_target[k] - self.focus_target[k];
            let temp = (self.camera_target_vel[k] + omega * diff) * dt;
            self.camera_target_vel[k] = (self.camera_target_vel[k] - omega * temp) * exp_term;
            self.camera_target[k] = self.focus_target[k] + (diff + temp) * exp_term;
        }

        let cam_omega = 7.4_f32;
        let cam_exp = (-cam_omega * dt).exp();

        let p_diff = self.orbit_pitch - self.target_orbit_pitch;
        if p_diff.abs() > 1e-6 || self.orbit_pitch_vel.abs() > 1e-6 {
            let p_temp = (self.orbit_pitch_vel + cam_omega * p_diff) * dt;
            self.orbit_pitch_vel = (self.orbit_pitch_vel - cam_omega * p_temp) * cam_exp;
            self.orbit_pitch =
                (self.target_orbit_pitch + (p_diff + p_temp) * cam_exp).clamp(-1.25, 1.53);
        } else {
            self.orbit_pitch = self.target_orbit_pitch;
            self.orbit_pitch_vel = 0.0;
        }

        let y_diff = self.orbit_yaw - self.target_orbit_yaw;
        if y_diff.abs() > 1e-6 || self.orbit_yaw_vel.abs() > 1e-6 {
            let y_temp = (self.orbit_yaw_vel + cam_omega * y_diff) * dt;
            self.orbit_yaw_vel = (self.orbit_yaw_vel - cam_omega * y_temp) * cam_exp;
            self.orbit_yaw = self.target_orbit_yaw + (y_diff + y_temp) * cam_exp;
        } else {
            self.orbit_yaw = self.target_orbit_yaw;
            self.orbit_yaw_vel = 0.0;
        }

        let d_diff = self.orbit_distance - self.target_orbit_distance;
        if d_diff.abs() > 1e-6 || self.orbit_distance_vel.abs() > 1e-6 {
            let d_temp = (self.orbit_distance_vel + cam_omega * d_diff) * dt;
            self.orbit_distance_vel = (self.orbit_distance_vel - cam_omega * d_temp) * cam_exp;
            self.orbit_distance =
                (self.target_orbit_distance + (d_diff + d_temp) * cam_exp).clamp(1.45, 22.0);
        } else {
            self.orbit_distance = self.target_orbit_distance;
            self.orbit_distance_vel = 0.0;
        }

        // 3. Smoothly interpolate sector emphasis weights
        let targets = target_sector_weights(self.active_sector);
        let alpha = (dt * 6.5).min(1.0);
        for (w, tgt) in self.sector_weights.iter_mut().zip(targets.iter()) {
            *w += (*tgt - *w) * alpha;
        }

        // 4. Decay real-event HDR flux envelopes cleanly to 0.0 (100% calm instrument when idle!)
        let decay_gate = (-dt * 1.55).exp();
        let decay_block = (-dt * 1.25).exp();
        let decay_rsb = (-dt * 1.45).exp();
        let decay_commit = (-dt * 1.35).exp();
        let decays = [decay_gate, decay_block, decay_rsb, decay_commit];
        for (flux, d) in self.energy_flux.iter_mut().zip(decays.iter()) {
            *flux *= *d;
            if *flux < 0.004 {
                *flux = 0.0;
            }
        }

        self.sync_uniforms_and_matrices(dt);
    }

    pub fn update_viewport(&mut self, width: u32, height: u32, dt_sec: f32) {
        self.viewport_w = width.max(1);
        self.viewport_h = height.max(1);
        self.sync_uniforms_and_matrices(dt_sec.clamp(0.001, 0.1));
    }

    pub(super) fn sync_counts_and_flux(&mut self) {
        self.uniforms.counts = [
            self.node_count as u32,
            self.edge_count as u32,
            self.hovered_node.map_or(0, |i| i + 1),
            self.selected_node.map_or(0, |i| i + 1),
        ];
        self.uniforms.energy_flux = self.energy_flux;
        let sector_word = (self.active_sector & 0xFF)
            | if self.causal_focus_active {
                FOCUS_MASK_ACTIVE
            } else {
                0
            };
        self.uniforms.sector_and_flags = [
            sector_word,
            self.pass_count,
            self.block_count,
            self.commit_count,
        ];
        self.uniforms.focus_impulse_pos = self.focus_impulse_pos;
    }

    pub(super) fn sync_uniforms_and_matrices(&mut self, dt: f32) {
        // ZERO automatic rotation: camera azimuth is strictly user-controlled `self.orbit_yaw`.
        let cam_angle = self.orbit_yaw;
        let pitch = self.orbit_pitch.clamp(-1.25, 1.53);
        let dist = self.orbit_distance.clamp(1.6, 22.0);
        let horiz = dist * pitch.cos();

        let cam_x = self.camera_target[0] + cam_angle.sin() * horiz;
        let cam_y = self.camera_target[1] + dist * pitch.sin();
        let cam_z = self.camera_target[2] + cam_angle.cos() * horiz;

        let w = self.viewport_w.max(1) as f32;
        let h = self.viewport_h.max(1) as f32;
        let aspect = w / h;

        let vp = perspective_look_at(
            [cam_x, cam_y, cam_z],
            self.camera_target,
            [0.0, 1.0, 0.0],
            aspect,
        );
        self.uniforms.view_proj = vp;
        self.uniforms.inv_view_proj = invert_mat4(vp);
        self.uniforms.camera_pos = [cam_x, cam_y, cam_z, self.time_sec];
        self.uniforms.camera_target = [
            self.camera_target[0],
            self.camera_target[1],
            self.camera_target[2],
            dt,
        ];
        self.uniforms.viewport = [w, h, 1.0 / w, 1.0 / h];
        self.uniforms.sector_weights = self.sector_weights;
        self.sync_counts_and_flux();
    }
}
