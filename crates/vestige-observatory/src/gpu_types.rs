//! `#[repr(C)]` `bytemuck::Pod + Zeroable` GPU buffer structs matching `shaders/common.slang`.

use bytemuck::{Pod, Zeroable};

/// 256-byte frame uniform buffer matching `ObservatoryUniforms` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ObservatoryUniforms {
    /// World-to-clip matrix (`proj * view`).
    pub view_proj: [[f32; 4]; 4],
    /// Clip-to-world inverse matrix (`inv(proj * view)`) for full-screen 3D ray unprojection.
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xyz` = world camera position, `w` = elapsed seconds.
    pub camera_pos: [f32; 4],
    /// `xyz` = normalized camera forward vector, `w` = `tan(fov_y * 0.5)`.
    pub camera_forward: [f32; 4],
    /// `[width, height, dt_sec, aspect]`.
    pub resolution_dt: [f32; 4],
    /// `Q16.16` fixed-point `[anchor_x, anchor_y, anchor_z, retroactive_salience_boost]`.
    pub rsb_anchor_q16: [i32; 4],
    /// `[node_count, pass_count, block_count, passport_count]`.
    pub telemetry_counts: [u32; 4],
    /// `[active_sector, commit_count, merkle_seed_lo, frame_index]`.
    pub sector_and_commits: [u32; 4],
    /// Smoothly morphed sector blend weights: `[palace_w, guard_w, field_w, ledger_w]`.
    pub sector_weights: [f32; 4],
    /// Decaying HDR impulse envelopes: `[pulse_energy, block_shock, rsb_flash, commit_flash]`.
    pub energy_flux: [f32; 4],
}

/// 64-byte per-node GPU state matching `GpuStrataNode` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuStrataNode {
    pub pos_stability: [f32; 4],
    pub vel_salience: [f32; 4],
    pub flags_ids: [u32; 4],
    pub color_phase: [f32; 4],
}

/// 32-byte active Operator impulse matching `GpuOperatorImpulse` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuOperatorImpulse {
    pub origin_verdict: [f32; 4],
    pub params: [f32; 4],
}

/// 32-byte 3D multi-species Physarum agent state matching `GpuPhysarumAgent` in `common.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuPhysarumAgent {
    /// `xyz` = 3D position, `w` = azimuth heading (radians).
    pub pos_heading: [f32; 4],
    /// `xyz` = 3D velocity / pitch, `w` = species index `[0..11]`.
    pub vel_species: [f32; 4],
}

/// 16-byte bloom / post-pass push parameter uniform.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostPassParams {
    /// `[texel_w, texel_h, threshold_or_radius, anamorphic_gain]`
    pub params: [f32; 4],
}

/// Compact audio trigger emitted by `live_bridge` into the `AudioWorklet` SharedArrayBuffer ring.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct AudioTrigger {
    /// 0.0 = none, 1.0 = gateBlock (5-mode modal + KEMAR), 2.0 = rsbHydration (Karplus-Strong), 3.0 = gatePass
    pub voice_kind: f32,
    /// Azimuth in radians [-PI, PI] relative to camera
    pub azimuth_rad: f32,
    /// Elevation in radians [-PI/2, PI/2]
    pub elevation_rad: f32,
    /// FSRS-7 stability feedback gain / resonant intensity [0.0, 1.0]
    pub gain_or_stability: f32,
}

const _: () = {
    assert!(size_of::<ObservatoryUniforms>() == 256);
    assert!(size_of::<GpuStrataNode>() == 64);
    assert!(size_of::<GpuOperatorImpulse>() == 32);
    assert!(size_of::<GpuPhysarumAgent>() == 32);
    assert!(size_of::<PostPassParams>() == 16);
    assert!(size_of::<AudioTrigger>() == 16);
};
