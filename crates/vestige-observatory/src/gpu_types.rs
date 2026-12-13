//! `#[repr(C)]` `bytemuck::Pod + Zeroable` GPU buffer structs matching `shaders/common.slang`.

use bytemuck::{Pod, Zeroable};

/// Node kind discriminant packed in bits `0..8` of `GpuStrataNode::ids_flags[2]`.
pub const NODE_KIND_MEMORY: u32 = 0;
pub const NODE_KIND_DIRECTIVE: u32 = 1;
pub const NODE_KIND_INTERCEPT: u32 = 2;
pub const NODE_KIND_PASSPORT: u32 = 3;

/// Bit flags packed in `GpuStrataNode::ids_flags[2]`.
pub const NODE_FLAG_SEALED: u32 = 1 << 8;
pub const NODE_FLAG_LIVE_BIRTH: u32 = 1 << 9;

/// Causal edge kind constants (`GpuCausalEdge::edge_kind`).
pub const EDGE_KIND_CAUSAL: u32 = 0;
pub const EDGE_KIND_SUPERSEDES: u32 = 1;
pub const EDGE_KIND_CONTRADICTS_BLOCK: u32 = 2;
pub const EDGE_KIND_PASSPORT_FORK: u32 = 3;

/// 256-byte frame uniform buffer matching `ObservatoryUniforms` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ObservatoryUniforms {
    /// World-to-clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// Clip-to-world inverse matrix (`inv(proj * view)`) for 3D ray unprojection.
    pub inv_view_proj: [[f32; 4]; 4],
    /// `[x, y, z, time_s]` — world camera eye position and elapsed seconds.
    pub camera_pos: [f32; 4],
    /// `[tx, ty, tz, dt]` — critically-damped camera focus target and frame `dt`.
    pub camera_target: [f32; 4],
    /// `[w, h, 1.0 / w, 1.0 / h]` — viewport dimensions and reciprocal texel size.
    pub viewport: [f32; 4],
    /// `[node_count, edge_count, hovered_idx_plus1, selected_idx_plus1]`.
    pub counts: [u32; 4],
    /// `[gate_pulse, block_alert, rsb_flash, commit_flash]` — real-event decaying HDR envelopes.
    pub energy_flux: [f32; 4],
    /// `[active_sector, pass_count, block_count, commit_count]`.
    pub sector_and_flags: [u32; 4],
    /// `[ix, iy, iz, kind]` — world origin and discriminant of the most recent real telemetry event.
    pub focus_impulse_pos: [f32; 4],
    /// `[palace_w, guard_w, graph_w, trace_w]` — smoothly interpolated sector emphasis weights.
    pub sector_weights: [f32; 4],
}

/// 64-byte per-node GPU state matching `GpuStrataNode` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuStrataNode {
    /// `[x, y, z, stability]` — current 3D world position and FSRS-7 stability.
    pub pos_stability: [f32; 4],
    /// `[tx, ty, tz, retention]` — solved 3D equilibrium target and FSRS-7 retrievability `[0, 1]`.
    pub target_retention: [f32; 4],
    /// `[uid_lo, uid_hi, kind_and_sealed_bits, runtime_id]`.
    pub ids_flags: [u32; 4],
    /// `[birth_flare, hit_energy, verdict_state, phase]`.
    pub visual_state: [f32; 4],
}

impl GpuStrataNode {
    #[inline]
    #[must_use]
    pub const fn pack_kind_flags(node_kind: u32, sealed: bool, is_live_birth: bool) -> u32 {
        let mut bits = node_kind & 0xFF;
        if sealed {
            bits |= NODE_FLAG_SEALED;
        }
        if is_live_birth {
            bits |= NODE_FLAG_LIVE_BIRTH;
        }
        bits
    }

    #[inline]
    #[must_use]
    pub const fn uid64(&self) -> u64 {
        ((self.ids_flags[1] as u64) << 32) | (self.ids_flags[0] as u64)
    }

    #[inline]
    #[must_use]
    pub const fn node_kind(&self) -> u32 {
        self.ids_flags[2] & 0xFF
    }

    #[inline]
    #[must_use]
    pub const fn is_sealed(&self) -> bool {
        (self.ids_flags[2] & NODE_FLAG_SEALED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_live_birth(&self) -> bool {
        (self.ids_flags[2] & NODE_FLAG_LIVE_BIRTH) != 0
    }

    #[inline]
    pub fn set_sealed(&mut self, sealed: bool) {
        if sealed {
            self.ids_flags[2] |= NODE_FLAG_SEALED;
        } else {
            self.ids_flags[2] &= !NODE_FLAG_SEALED;
        }
    }

    #[inline]
    pub fn clear_live_birth_flag(&mut self) {
        self.ids_flags[2] &= !NODE_FLAG_LIVE_BIRTH;
    }
}

/// 16-byte real causal edge matching `GpuCausalEdge` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuCausalEdge {
    pub src_idx: u32,
    pub dst_idx: u32,
    /// `0 = Causal/Semantic`, `1 = Supersedes`, `2 = Contradicts/Block`, `3 = PassportFork`.
    pub edge_kind: u32,
    /// Integer centi-weight (`floor(v) * 0.01`) + fractional live pulse (`frac(v) / 0.95`).
    pub weight_and_pulse: f32,
}

impl GpuCausalEdge {
    #[inline]
    #[must_use]
    pub fn pack_weight_pulse(weight: f32, pulse: f32) -> f32 {
        let w_int = (weight.clamp(0.10, 2.50) * 100.0).round();
        let p_frac = pulse.clamp(0.0, 1.0) * 0.95;
        w_int + p_frac
    }

    #[inline]
    #[must_use]
    pub fn new(src_idx: u32, dst_idx: u32, edge_kind: u32, weight: f32, pulse: f32) -> Self {
        Self {
            src_idx,
            dst_idx,
            edge_kind: edge_kind.min(3),
            weight_and_pulse: Self::pack_weight_pulse(weight, pulse),
        }
    }

    #[inline]
    #[must_use]
    pub fn weight(&self) -> f32 {
        let wp = self.weight_and_pulse;
        if wp >= 5.0 {
            (wp.floor() * 0.01).clamp(0.10, 2.50)
        } else {
            wp.clamp(0.10, 2.50)
        }
    }

    #[inline]
    #[must_use]
    pub fn pulse(&self) -> f32 {
        let wp = self.weight_and_pulse;
        if wp >= 5.0 {
            ((wp - wp.floor()) / 0.95).clamp(0.0, 1.0)
        } else {
            (wp - 1.0).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn set_pulse(&mut self, pulse: f32) {
        let w = self.weight();
        self.weight_and_pulse = Self::pack_weight_pulse(w, pulse);
    }
}

/// Compact audio trigger emitted by `live_bridge` into the `AudioWorklet` SharedArrayBuffer ring.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct AudioTrigger {
    /// `0.0 = none`, `1.0 = gateBlock` (5-mode modal + KEMAR), `2.0 = rsbHydration` (Karplus-Strong), `3.0 = gatePass`
    pub voice_kind: f32,
    /// Azimuth in radians `[-PI, PI]` relative to camera
    pub azimuth_rad: f32,
    /// Elevation in radians `[-PI/2, PI/2]`
    pub elevation_rad: f32,
    /// FSRS-7 stability feedback gain / resonant intensity `[0.0, 1.0]`
    pub gain_or_stability: f32,
}

const _: () = {
    assert!(size_of::<ObservatoryUniforms>() == 256);
    assert!(size_of::<GpuStrataNode>() == 64);
    assert!(size_of::<GpuCausalEdge>() == 16);
    assert!(size_of::<AudioTrigger>() == 16);
};
