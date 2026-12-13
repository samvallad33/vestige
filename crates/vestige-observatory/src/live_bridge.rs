//! Allocation-free `live_bridge`: consumes `/ws` binary `TelemetryFrame`s into
//! pre-allocated fixed-size ring buffers and maps them 1:1 into GPU uniform/storage
//! slices via `bytemuck::cast_slice` / `bytemuck::bytes_of`.

use bytemuck::Zeroable;
use vestige_telemetry::{
    EventKind, GateVerdict, PassportEventKind, TELEMETRY_FRAME_BYTES, TelemetryFrame,
};

use crate::gpu_types::{AudioTrigger, GpuOperatorImpulse, GpuStrataNode, ObservatoryUniforms};
use crate::pty_quad::PtyQuadBuffer;

pub const MAX_NODES: usize = 256;
pub const MAX_IMPULSES: usize = 8;
pub const RING_FRAMES: usize = 1024;
pub const AUDIO_RING_CAP: usize = 32;

pub struct LiveBridge {
    frame_ring: Box<[TelemetryFrame]>,
    ring_head: usize,
    ring_count: usize,

    nodes: Box<[GpuStrataNode]>,
    node_count: usize,

    impulses: [GpuOperatorImpulse; MAX_IMPULSES],
    impulse_cursor: usize,

    audio_ring: [AudioTrigger; AUDIO_RING_CAP],
    audio_head: usize,
    audio_tail: usize,

    uniforms: ObservatoryUniforms,
    time_sec: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,

    active_sector: u32,
    sector_weights: [f32; 4],
    energy_flux: [f32; 4],

    pass_count: u32,
    block_count: u32,
    passport_count: u32,
    commit_count: u32,
    merkle_seed_lo: u32,
    frame_index: u32,
    events_dropped: u64,
    last_post_idx: Option<usize>,
}

impl Default for LiveBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveBridge {
    #[must_use]
    pub fn new() -> Self {
        let mut nodes = vec![GpuStrataNode::zeroed(); MAX_NODES].into_boxed_slice();
        // Seed 48 deterministic 3D Strata attractor nodes across 3 harmonic Fibonacci shells
        for (i, node) in nodes.iter_mut().take(48).enumerate() {
            let fi = i as f32;
            let phi = (1.0 - (2.0 * (fi + 0.5)) / 48.0).acos();
            let theta = std::f32::consts::PI * (1.0 + 5.0_f32.sqrt()) * fi;
            let shell = 1.25 + ((i % 3) as f32) * 0.72;
            let x = shell * phi.sin() * theta.cos();
            let y = shell * phi.cos() * 0.72;
            let z = shell * phi.sin() * theta.sin();

            let sealed = u32::from(i % 5 == 0);
            let color = match i % 4 {
                0 => [0.12, 0.88, 1.0],
                1 => [0.16, 0.95, 0.68],
                2 => [1.0, 0.82, 0.42],
                _ => [0.64, 0.42, 1.0],
            };

            node.pos_stability = [x, y, z, 0.75 + ((i % 4) as f32) * 0.32];
            node.vel_salience = [0.0, 0.0, 0.0, 0.35 + ((i % 3) as f32) * 0.2];
            node.flags_ids = [(i as u32) + 1, sealed, 0, ((i % 6) as u32) + 1];
            node.color_phase = [color[0], color[1], color[2], theta];
        }

        let initial_weights = target_sector_weights(0);

        Self {
            frame_ring: vec![TelemetryFrame::zeroed(); RING_FRAMES].into_boxed_slice(),
            ring_head: 0,
            ring_count: 0,
            nodes,
            node_count: 48,
            impulses: [GpuOperatorImpulse::zeroed(); MAX_IMPULSES],
            impulse_cursor: 0,
            audio_ring: [AudioTrigger::default(); AUDIO_RING_CAP],
            audio_head: 0,
            audio_tail: 0,
            uniforms: ObservatoryUniforms::zeroed(),
            time_sec: 0.0,
            orbit_yaw: 0.0,
            orbit_pitch: 0.35,
            orbit_distance: 6.2,
            active_sector: 0,
            sector_weights: initial_weights,
            energy_flux: [0.35, 0.0, 0.25, 0.0],
            pass_count: 0,
            block_count: 0,
            passport_count: 0,
            commit_count: 0,
            merkle_seed_lo: 0xa4f9_1c2e,
            frame_index: 0,
            events_dropped: 0,
            last_post_idx: None,
        }
    }

    pub fn set_active_sector(&mut self, sector_id: u32) {
        self.active_sector = sector_id.min(7);
    }

    #[must_use]
    pub fn active_sector(&self) -> u32 {
        self.active_sector
    }

    /// Ingest a 256-byte binary `TelemetryFrame` with zero heap allocations.
    pub fn ingest_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() != TELEMETRY_FRAME_BYTES {
            return false;
        }
        let Some(frame) = TelemetryFrame::from_bytes(bytes) else {
            return false;
        };
        let frame = *frame;
        self.frame_ring[self.ring_head] = frame;
        self.ring_head = (self.ring_head + 1) % RING_FRAMES;
        if self.ring_count < RING_FRAMES {
            self.ring_count += 1;
        }
        self.last_post_idx = Some((self.ring_head + RING_FRAMES - 1) % RING_FRAMES);
        self.apply_frame(&frame);
        true
    }

    fn push_audio(&mut self, trig: AudioTrigger) {
        self.audio_ring[self.audio_head] = trig;
        self.audio_head = (self.audio_head + 1) % AUDIO_RING_CAP;
        if self.audio_head == self.audio_tail {
            self.audio_tail = (self.audio_tail + 1) % AUDIO_RING_CAP;
        }
    }

    #[allow(clippy::too_many_arguments, reason = "flat zero-alloc node upsert parameter list")]
    fn upsert_node(
        &mut self,
        id_lo: u32,
        pos: [f32; 3],
        stability: f32,
        salience: f32,
        sealed: u32,
        verdict: u32,
        runtime_id: u32,
        color: [f32; 3],
    ) {
        for node in &mut self.nodes[..self.node_count] {
            if node.flags_ids[0] == id_lo {
                node.pos_stability[3] = stability;
                node.vel_salience[3] = salience;
                node.flags_ids[1] = sealed;
                node.flags_ids[2] = verdict;
                node.flags_ids[3] = runtime_id;
                node.color_phase[0] = color[0];
                node.color_phase[1] = color[1];
                node.color_phase[2] = color[2];
                return;
            }
        }
        let idx = if self.node_count < MAX_NODES {
            let i = self.node_count;
            self.node_count += 1;
            i
        } else {
            (id_lo as usize) % MAX_NODES
        };
        self.nodes[idx] = GpuStrataNode {
            pos_stability: [pos[0], pos[1], pos[2], stability],
            vel_salience: [0.0, 0.0, 0.0, salience],
            flags_ids: [id_lo, sealed, verdict, runtime_id],
            color_phase: [color[0], color[1], color[2], (id_lo as f32) * 0.1],
        };
    }

    fn apply_frame(&mut self, frame: &TelemetryFrame) {
        self.energy_flux[0] = (self.energy_flux[0] + 0.55).min(1.8);
        match frame.kind() {
            EventKind::RsbHydration => {
                if let Some(p) = frame.as_rsb_hydration() {
                    self.uniforms.rsb_anchor_q16 = [
                        p.query_anchor[0],
                        p.query_anchor[1],
                        p.query_anchor[2],
                        p.retroactive_salience_boost,
                    ];
                    let boost = (p.retroactive_salience_boost as f32) / 65536.0;
                    self.energy_flux[2] = (self.energy_flux[2] + 0.95).min(2.0);
                    let win_n = (p.winning_count as usize).min(4);
                    for i in 0..win_n {
                        let nid = (p.winning_node_ids[i] & 0xFFFF_FFFF) as u32;
                        let stab = ((p.fsrs_stability_deltas[i] as f32) / 65536.0).clamp(0.1, 2.5);
                        let angle = (nid as f32) * 0.618_034;
                        self.upsert_node(
                            nid,
                            [
                                angle.cos() * 2.1,
                                ((i as f32) - 1.5) * 0.45,
                                angle.sin() * 2.1,
                            ],
                            stab,
                            boost.clamp(0.2, 2.2),
                            0,
                            0,
                            1,
                            [1.0, 0.84, 0.48],
                        );
                    }
                    self.push_audio(AudioTrigger {
                        voice_kind: 2.0,
                        azimuth_rad: 0.0,
                        elevation_rad: 0.2,
                        gain_or_stability: boost.clamp(0.15, 0.98),
                    });
                }
            }
            EventKind::OperatorPreToolUse => {
                if let Some(p) = frame.as_pre_tool_use() {
                    let id_lo = (p.tool_name_hash & 0xFFFF_FFFF) as u32;
                    let angle = ((id_lo % 360) as f32).to_radians() - std::f32::consts::PI;
                    let is_block = p.verdict == GateVerdict::Block as u8;
                    if is_block {
                        self.block_count = self.block_count.saturating_add(1);
                        self.energy_flux[1] = (self.energy_flux[1] + 1.15).min(2.0);
                    } else {
                        self.pass_count = self.pass_count.saturating_add(1);
                    }
                    let color = if is_block {
                        [1.0, 0.24, 0.36]
                    } else {
                        [0.16, 0.95, 0.66]
                    };
                    let pos = [angle.cos() * 1.9, 0.3, angle.sin() * 1.9];
                    self.upsert_node(
                        id_lo,
                        pos,
                        1.1,
                        if is_block { 1.7 } else { 0.7 },
                        0,
                        u32::from(p.verdict),
                        u32::from(p.runtime_id),
                        color,
                    );
                    self.impulses[self.impulse_cursor] = GpuOperatorImpulse {
                        origin_verdict: [pos[0], pos[1], pos[2], f32::from(p.verdict)],
                        params: [
                            0.001,
                            (p.latency_us as f32) * 0.001,
                            f32::from(p.block_reason),
                            angle,
                        ],
                    };
                    self.impulse_cursor = (self.impulse_cursor + 1) % MAX_IMPULSES;

                    if is_block {
                        self.push_audio(AudioTrigger {
                            voice_kind: 1.0,
                            azimuth_rad: angle,
                            elevation_rad: 0.15,
                            gain_or_stability: 0.95,
                        });
                    } else {
                        self.push_audio(AudioTrigger {
                            voice_kind: 3.0,
                            azimuth_rad: angle,
                            elevation_rad: 0.0,
                            gain_or_stability: 0.35,
                        });
                    }
                }
            }
            EventKind::StrataCommit => {
                if let Some(p) = frame.as_strata_commit() {
                    let id_lo = u32::from_le_bytes([
                        p.merkle_tip[0],
                        p.merkle_tip[1],
                        p.merkle_tip[2],
                        p.merkle_tip[3],
                    ]);
                    self.commit_count = self.commit_count.saturating_add(1);
                    self.merkle_seed_lo = id_lo;
                    self.energy_flux[3] = (self.energy_flux[3] + 1.0).min(2.0);
                    let angle = ((id_lo % 360) as f32).to_radians();
                    self.upsert_node(
                        id_lo,
                        [angle.cos() * 2.5, 0.0, angle.sin() * 2.5],
                        1.9,
                        1.0,
                        1,
                        0,
                        1,
                        [0.55, 0.62, 1.0],
                    );
                }
            }
            EventKind::PassportLifecycle => {
                if let Some(p) = frame.as_passport_lifecycle() {
                    if p.lifecycle_kind == PassportEventKind::Fork as u8 {
                        self.passport_count = self.passport_count.saturating_add(1);
                    } else if p.lifecycle_kind == PassportEventKind::Join as u8 {
                        self.passport_count = self.passport_count.saturating_sub(1);
                    }
                }
            }
            EventKind::EventsDropped => {
                if let Some(p) = frame.as_events_dropped() {
                    self.events_dropped = self.events_dropped.saturating_add(p.missed_count);
                }
            }
            _ => {}
        }
    }

    pub fn feed_pty(&self, pty: &mut PtyQuadBuffer) {
        let Some(idx) = self.last_post_idx else {
            return;
        };
        let frame = &self.frame_ring[idx];
        match frame.kind() {
            EventKind::OperatorPostToolUse => {
                if let Some(p) = frame.as_post_tool_use() {
                    let len = usize::from(p.slice_len).min(128);
                    pty.push_line(&p.stdout_diff_slice[..len], p.exit_code != 0);
                }
            }
            EventKind::OperatorPreToolUse => {
                if let Some(p) = frame.as_pre_tool_use()
                    && p.verdict == GateVerdict::Block as u8
                {
                    let len = usize::from(p.tool_label_len).min(32);
                    let mut line = [b' '; 48];
                    line[..8].copy_from_slice(b"[BLOCK] ");
                    line[8..8 + len].copy_from_slice(&p.tool_label[..len]);
                    pty.push_line(&line[..8 + len], true);
                }
            }
            _ => {}
        }
    }

    pub fn set_camera_orbit(&mut self, yaw: f32, pitch: f32, distance: f32) {
        self.orbit_yaw = yaw;
        self.orbit_pitch = pitch.clamp(-1.15, 1.15);
        self.orbit_distance = distance.clamp(2.2, 14.0);
    }

    pub fn reset_camera(&mut self) {
        self.orbit_yaw = 0.0;
        self.orbit_pitch = 0.35;
        self.orbit_distance = 6.2;
    }

    pub fn step(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.001, 0.1);
        self.time_sec += dt;
        self.frame_index = self.frame_index.wrapping_add(1);

        for imp in &mut self.impulses {
            if imp.params[0] > 0.0 {
                imp.params[0] += dt;
            }
        }

        // Smoothly morph 4D sector blend weights for cinematic world transitions
        let targets = target_sector_weights(self.active_sector);
        let alpha = (dt * 6.5).min(1.0);
        for (w, tgt) in self.sector_weights.iter_mut().zip(targets.iter()) {
            *w += (*tgt - *w) * alpha;
        }

        // Exponentially decay HDR flux envelopes down to vibrant ambient baseline
        let decay = (-dt * 1.45).exp();
        self.energy_flux[0] = 0.25 + (self.energy_flux[0] - 0.25).max(0.0) * decay;
        self.energy_flux[1] *= (-dt * 1.15).exp();
        self.energy_flux[2] *= (-dt * 1.25).exp();
        self.energy_flux[3] *= (-dt * 1.25).exp();

        let cam_angle = self.time_sec * 0.14 + self.orbit_yaw;
        let pitch = self.orbit_pitch.clamp(-1.15, 1.15);
        let dist = self.orbit_distance.clamp(2.2, 14.0);
        let horiz = dist * pitch.cos();
        let cam_x = cam_angle.sin() * horiz;
        let cam_y = dist * pitch.sin();
        let cam_z = cam_angle.cos() * horiz;
        let fwd = normalize3([-cam_x, -cam_y, -cam_z]);
        let fov_tan = (58.0_f32.to_radians() * 0.5).tan();

        self.uniforms.camera_pos = [cam_x, cam_y, cam_z, self.time_sec];
        self.uniforms.camera_forward = [fwd[0], fwd[1], fwd[2], fov_tan];
        self.uniforms.telemetry_counts = [
            self.node_count as u32,
            self.pass_count,
            self.block_count,
            self.passport_count,
        ];
        self.uniforms.sector_and_commits = [
            self.active_sector,
            self.commit_count,
            self.merkle_seed_lo,
            self.frame_index,
        ];
        self.uniforms.sector_weights = self.sector_weights;
        self.uniforms.energy_flux = self.energy_flux;
    }

    pub fn update_viewport(&mut self, width: u32, height: u32, dt_sec: f32) {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let aspect = w / h;
        self.uniforms.resolution_dt = [w, h, dt_sec, aspect];
        let vp = perspective_look_at(
            [
                self.uniforms.camera_pos[0],
                self.uniforms.camera_pos[1],
                self.uniforms.camera_pos[2],
            ],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            aspect,
        );
        self.uniforms.view_proj = vp;
        self.uniforms.inv_view_proj = invert_mat4(vp);
    }

    #[must_use]
    pub fn uniforms(&self) -> &ObservatoryUniforms {
        &self.uniforms
    }

    #[must_use]
    pub fn uniforms_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(&self.uniforms)
    }

    #[must_use]
    pub fn nodes_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.nodes)
    }

    #[must_use]
    pub fn impulses_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.impulses)
    }

    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.node_count as u32
    }

    #[must_use]
    pub fn events_dropped(&self) -> u64 {
        self.events_dropped
    }

    /// Drain pending audio triggers into a flat `[voice_kind, azimuth, elevation, gain, ...]` slice.
    pub fn drain_audio_triggers(&mut self, out: &mut [f32]) -> usize {
        let mut written = 0;
        while self.audio_tail != self.audio_head && written + 4 <= out.len() {
            let t = self.audio_ring[self.audio_tail];
            self.audio_tail = (self.audio_tail + 1) % AUDIO_RING_CAP;
            out[written] = t.voice_kind;
            out[written + 1] = t.azimuth_rad;
            out[written + 2] = t.elevation_rad;
            out[written + 3] = t.gain_or_stability;
            written += 4;
        }
        written / 4
    }
}

fn target_sector_weights(sector: u32) -> [f32; 4] {
    match sector {
        // 0 = Palace: unified 2100 Neural Cathedral
        0 => [1.0, 0.28, 0.52, 0.26],
        // 1 = Guard: full-screen Kerr black hole (a = 0.999) & Sellmeier shockwaves
        1 => [0.12, 1.0, 0.06, 0.0],
        // 2 = Graph: dense Chladni lattice + causal plasma edges + Physarum mycelium
        2 => [1.0, 0.08, 0.24, 0.12],
        // 3 = Field: horizon-to-horizon obsidian Ferrofluid & Gray-Scott Turing ocean
        3 => [0.22, 0.04, 1.0, 0.0],
        // 4 = Trace: Subagent Passport hyperbolic fork/join tree
        4 => [0.85, 0.08, 0.16, 0.18],
        // 5 = Ledger: towering 3D BLAKE3 double-helix & Ed25519 sealing pillars
        5 => [0.18, 0.0, 0.12, 1.0],
        // 6 = Memories: concentric golden FSRS-7 planetary memory orbitals
        _ => [0.92, 0.12, 0.30, 0.16],
    }
}

fn perspective_look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3], aspect: f32) -> [[f32; 4]; 4] {
    let f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let s = normalize3(cross3(f, up));
    let u = cross3(s, f);

    let fov_y = 58.0_f32.to_radians();
    let t = (fov_y * 0.5).tan();
    let near = 0.1_f32;
    let far = 140.0_f32;

    let p00 = 1.0 / (aspect * t);
    let p11 = 1.0 / t;
    let p22 = far / (near - far);
    let p32 = (near * far) / (near - far);

    let view = [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ];
    let proj = [
        [p00, 0.0, 0.0, 0.0],
        [0.0, p11, 0.0, 0.0],
        [0.0, 0.0, p22, -1.0],
        [0.0, 0.0, p32, 0.0],
    ];
    mul4(proj, view)
}

/// Exact cofactor 4x4 matrix inverse (`M * inv(M) = I`) for unprojecting clip-space rays on GPU.
pub(crate) fn invert_mat4(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0_f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = m[c][r];
        }
    }

    let mut inv = [0.0_f32; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-12 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = inv[c * 4 + r] * inv_det;
        }
    }
    out
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}
pub(crate) fn mul4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}
