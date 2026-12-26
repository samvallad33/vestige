//! Deterministic 2.5D 4-Column Sugiyama + Barycenter Causal Bus Layout solver,
//! real-time kinetic slab dynamics, and active `CubeCL` (`wgpu`) parallel bus
//! relaxation kernel.
//!
//! Zero random seeds, zero hardcoded node coordinates, and zero heap allocations
//! on the `solve_strata_causal_layout` / `step_kinetic_nodes` hot path.

mod gpu_kernel;
mod kinetics;
mod layout;

use crate::gpu_types::GpuStrataNode;

#[cfg(not(target_arch = "wasm32"))]
pub use gpu_kernel::execute_native_cubecl_bus_relaxation;
pub use gpu_kernel::gpu_cube_kernel;
pub use kinetics::step_kinetic_nodes;
pub use layout::solve_strata_causal_layout;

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
pub(super) const MIN_STAGGER_DZ: f32 = 0.38;

/// Mild X stagger offset applied when `> 8` slabs occupy a single causal bus column.
pub const COL_STAGGER_X: f32 = 0.28;

/// Recessed sunken terrace elevation for suppressed/superseded slabs (`NODE_FLAG_SUPPRESSED`).
pub const SUPPRESSED_TERRACE_Y: f32 = -0.22;

/// Active workplane Z half-span (`z in -2.6..=+2.6` for standard population).
pub(super) const DEFAULT_Z_HALF_SPAN: f32 = 2.60;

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
