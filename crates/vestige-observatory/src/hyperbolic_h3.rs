//! Hyperbolic `H3` Poincare-ball / Klein-disk tree embedding and compile/runtime
//! `bytemuck` struct layout verification matching `shaders/common.slang`.

use core::mem::{offset_of, size_of};

use crate::gpu_types::{AudioTrigger, GpuCausalEdge, GpuStrataNode, ObservatoryUniforms};

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm2_3(v: [f32; 3]) -> f32 {
    dot3(v, v)
}

fn clamp_ball(v: [f32; 3]) -> [f32; 3] {
    let r2 = norm2_3(v);
    let max_r = 0.995_f32;
    if r2 > max_r * max_r {
        let inv = max_r / r2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        v
    }
}

/// Mobius gyrovector addition `x (+) y` strictly inside the Poincare open unit 3-ball.
#[must_use]
pub fn mobius_add(x: [f32; 3], y: [f32; 3]) -> [f32; 3] {
    let x2 = norm2_3(x).min(0.99);
    let y2 = norm2_3(y).min(0.99);
    let xy = dot3(x, y);
    let denom = (1.0 + 2.0 * xy + x2 * y2).max(1e-5);
    let alpha = 1.0 + 2.0 * xy + y2;
    let beta = 1.0 - x2;
    clamp_ball([
        (alpha * x[0] + beta * y[0]) / denom,
        (alpha * x[1] + beta * y[1]) / denom,
        (alpha * x[2] + beta * y[2]) / denom,
    ])
}

/// Exact hyperbolic geodesic distance `d_H(x, y)` inside the Poincare 3-ball.
#[must_use]
pub fn poincare_distance(x: [f32; 3], y: [f32; 3]) -> f32 {
    let diff = [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let num = 2.0 * norm2_3(diff);
    let denom = ((1.0 - norm2_3(x).min(0.999)) * (1.0 - norm2_3(y).min(0.999))).max(1e-6);
    let arg = (1.0 + num / denom).max(1.0);
    arg.acosh()
}

/// Maps a point in the Poincare ball to the Klein-Beltrami projective disk model.
#[must_use]
pub fn poincare_to_klein(p: [f32; 3]) -> [f32; 3] {
    let r2 = norm2_3(p).min(0.998);
    let scale = 2.0 / (1.0 + r2);
    [p[0] * scale, p[1] * scale, p[2] * scale]
}

/// Embeds hierarchical causal tree nodes into the H3 Poincare ball with exponentially
/// growing sibling separation radius (`tanh`-bounded strictly `< 1.0`).
#[must_use]
pub fn embed_tree_node_poincare(
    depth: u32,
    sibling_idx: u32,
    sibling_count: u32,
    azimuth_offset_rad: f32,
) -> [f32; 3] {
    let count = sibling_count.max(1);
    let frac = ((sibling_idx % count) as f32) / (count as f32);
    let phi = frac * core::f32::consts::TAU + azimuth_offset_rad;
    let theta = if depth == 0 {
        0.0
    } else {
        (((depth % 5) as f32) - 2.0) * 0.24
    };
    let radial = if depth == 0 {
        0.0
    } else {
        (0.32 * (depth as f32)).tanh().min(0.96)
    };
    let cos_t = theta.cos();
    clamp_ball([
        radial * cos_t * phi.cos(),
        radial * theta.sin(),
        radial * cos_t * phi.sin(),
    ])
}

/// Byte-layout verification report asserting Rust-to-WGSL `bytemuck` parity against `common.slang`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuStructLayoutAudit {
    /// Byte size of `ObservatoryUniforms` (expected 256).
    pub uniforms_bytes: usize,
    /// Byte size of `GpuStrataNode` (expected 64).
    pub node_bytes: usize,
    /// Byte size of `GpuCausalEdge` (expected 16).
    pub edge_bytes: usize,
    /// Byte size of `AudioTrigger` (expected 16).
    pub audio_trigger_bytes: usize,
    /// Verified offsets inside `ObservatoryUniforms` match std140/WGSL alignment.
    pub offsets_aligned: bool,
}

/// Audits all GPU structs shared across CPU, Slang/WGSL, and WebGPU uniform/storage rings.
#[must_use]
pub fn audit_gpu_struct_layouts() -> GpuStructLayoutAudit {
    let uniforms_bytes = size_of::<ObservatoryUniforms>();
    let node_bytes = size_of::<GpuStrataNode>();
    let edge_bytes = size_of::<GpuCausalEdge>();
    let audio_trigger_bytes = size_of::<AudioTrigger>();

    let offsets_aligned = uniforms_bytes == 256
        && node_bytes == 64
        && edge_bytes == 16
        && audio_trigger_bytes == 16
        && offset_of!(ObservatoryUniforms, view_proj) == 0
        && offset_of!(ObservatoryUniforms, inv_view_proj) == 64
        && offset_of!(ObservatoryUniforms, camera_pos) == 128
        && offset_of!(ObservatoryUniforms, camera_target) == 144
        && offset_of!(ObservatoryUniforms, viewport) == 160
        && offset_of!(ObservatoryUniforms, counts) == 176
        && offset_of!(ObservatoryUniforms, energy_flux) == 192
        && offset_of!(ObservatoryUniforms, sector_and_flags) == 208
        && offset_of!(ObservatoryUniforms, focus_impulse_pos) == 224
        && offset_of!(ObservatoryUniforms, sector_weights) == 240
        && offset_of!(GpuStrataNode, ids_flags) == 32
        && offset_of!(GpuCausalEdge, weight_and_pulse) == 12;

    GpuStructLayoutAudit {
        uniforms_bytes,
        node_bytes,
        edge_bytes,
        audio_trigger_bytes,
        offsets_aligned,
    }
}
