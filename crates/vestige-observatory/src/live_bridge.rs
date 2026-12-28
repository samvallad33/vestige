//! Allocation-free `LiveBridge`: manages the real 2.5D 4-Column `Strata` Causal Bus DAG,
//! octilinear PCB edges, binary `/ws` `TelemetryFrame` ingestion, critically-damped
//! 2.5D/2D camera glide, `< 15 µs` 3D ray-slab picking, 2D NDC projection,
//! deterministic timeline replay reset, and spatial `AudioTrigger` emission.

mod camera;
mod graph_ops;
mod ingest;
mod ingest_events;
mod math;
mod summary;

use bytemuck::Zeroable;
use vestige_telemetry::TelemetryFrame;

use crate::gpu_types::{AudioTrigger, GpuCausalEdge, GpuStrataNode, ObservatoryUniforms};

use math::target_sector_weights;

pub use math::{invert_mat4, mul4};
pub use summary::{DecodedFrameSummary, decode_frame_summary};

pub const MAX_NODES: usize = 512;
pub const MAX_EDGES: usize = 2048;
pub const RING_FRAMES: usize = 1024;
pub const AUDIO_RING_CAP: usize = 32;
pub(super) const SESSION_HYDRATION_CAP: usize = 32;
pub(super) const INTERCEPT_POOL_CAP: usize = 64;

/// Default 2.5D oblique CAD drafting camera parameters looking cleanly across `x = -3.6..+3.6`.
pub const DEFAULT_ORBIT_YAW: f32 = 0.0;
pub const DEFAULT_ORBIT_PITCH: f32 = 0.62;
pub const TOP_DOWN_PLAN_PITCH: f32 = 1.48;
pub const DEFAULT_ORBIT_DISTANCE: f32 = 7.6;

#[derive(Clone, Copy, Default)]
pub(super) struct SessionHydrationSlot {
    pub(super) session_hash: u64,
    pub(super) uids: [u64; 4],
    pub(super) count: usize,
    pub(super) active: bool,
}

pub struct LiveBridge {
    pub(super) frame_ring: Box<[TelemetryFrame]>,
    pub(super) ring_head: usize,
    pub(super) ring_count: usize,

    pub(super) nodes: Box<[GpuStrataNode]>,
    pub(super) node_transient: Box<[bool]>,
    pub(super) node_base_stability: Box<[f32]>,
    pub(super) node_base_sealed: Box<[bool]>,
    pub(super) node_count: usize,

    pub(super) edges: Box<[GpuCausalEdge]>,
    pub(super) edge_transient: Box<[bool]>,
    pub(super) edge_count: usize,

    pub(super) session_hydrated_uids: [SessionHydrationSlot; SESSION_HYDRATION_CAP],
    pub(super) session_hydration_head: usize,
    pub(super) unclaimed_hydrated_uids: ([u64; 4], usize),

    pub(super) intercept_pool: [u64; INTERCEPT_POOL_CAP],
    pub(super) intercept_pool_head: usize,
    pub(super) intercept_pool_len: usize,

    pub(super) hovered_node: Option<u32>,
    pub(super) selected_node: Option<u32>,
    pub(super) causal_focus_active: bool,

    pub(super) audio_ring: [AudioTrigger; AUDIO_RING_CAP],
    pub(super) audio_head: usize,
    pub(super) audio_tail: usize,

    pub(super) uniforms: ObservatoryUniforms,
    pub(super) time_sec: f32,
    pub(super) orbit_yaw: f32,
    pub(super) target_orbit_yaw: f32,
    pub(super) orbit_yaw_vel: f32,
    pub(super) orbit_pitch: f32,
    pub(super) target_orbit_pitch: f32,
    pub(super) orbit_pitch_vel: f32,
    pub(super) orbit_distance: f32,
    pub(super) target_orbit_distance: f32,
    pub(super) orbit_distance_vel: f32,
    pub(super) top_down_plan: bool,

    pub(super) camera_target: [f32; 3],
    pub(super) focus_target: [f32; 3],
    pub(super) camera_target_vel: [f32; 3],

    pub(super) viewport_w: u32,
    pub(super) viewport_h: u32,

    pub(super) active_sector: u32,
    pub(super) sector_weights: [f32; 4],
    pub(super) energy_flux: [f32; 4],
    pub(super) focus_impulse_pos: [f32; 4],

    pub(super) pass_count: u32,
    pub(super) block_count: u32,
    pub(super) passport_count: u32,
    pub(super) commit_count: u32,
    pub(super) events_dropped: u64,
}

impl Default for LiveBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveBridge {
    #[must_use]
    pub fn new() -> Self {
        let mut bridge = Self {
            frame_ring: vec![TelemetryFrame::zeroed(); RING_FRAMES].into_boxed_slice(),
            ring_head: 0,
            ring_count: 0,
            nodes: vec![GpuStrataNode::zeroed(); MAX_NODES].into_boxed_slice(),
            node_transient: vec![false; MAX_NODES].into_boxed_slice(),
            node_base_stability: vec![0.0; MAX_NODES].into_boxed_slice(),
            node_base_sealed: vec![false; MAX_NODES].into_boxed_slice(),
            node_count: 0,
            edges: vec![GpuCausalEdge::zeroed(); MAX_EDGES].into_boxed_slice(),
            edge_transient: vec![false; MAX_EDGES].into_boxed_slice(),
            edge_count: 0,
            session_hydrated_uids: [SessionHydrationSlot::default(); SESSION_HYDRATION_CAP],
            session_hydration_head: 0,
            unclaimed_hydrated_uids: ([0; 4], 0),
            intercept_pool: [0; INTERCEPT_POOL_CAP],
            intercept_pool_head: 0,
            intercept_pool_len: 0,
            hovered_node: None,
            selected_node: None,
            causal_focus_active: false,
            audio_ring: [AudioTrigger::default(); AUDIO_RING_CAP],
            audio_head: 0,
            audio_tail: 0,
            uniforms: ObservatoryUniforms::zeroed(),
            time_sec: 0.0,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            target_orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_yaw_vel: 0.0,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            target_orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_pitch_vel: 0.0,
            orbit_distance: DEFAULT_ORBIT_DISTANCE,
            target_orbit_distance: DEFAULT_ORBIT_DISTANCE,
            orbit_distance_vel: 0.0,
            top_down_plan: false,
            camera_target: [0.0, 0.0, 0.0],
            focus_target: [0.0, 0.0, 0.0],
            camera_target_vel: [0.0, 0.0, 0.0],
            viewport_w: 1440,
            viewport_h: 900,
            active_sector: 0,
            sector_weights: target_sector_weights(0),
            energy_flux: [0.0, 0.0, 0.0, 0.0],
            focus_impulse_pos: [0.0, 0.0, 0.0, 0.0],
            pass_count: 0,
            block_count: 0,
            passport_count: 0,
            commit_count: 0,
            events_dropped: 0,
        };
        bridge.sync_uniforms_and_matrices(0.016);
        bridge
    }

    /// Remove all nodes, causal edges, hover/selection reticles, and focus masks.
    pub fn clear_strata_graph(&mut self) {
        for i in 0..self.node_count {
            self.nodes[i] = GpuStrataNode::zeroed();
            self.node_transient[i] = false;
            self.node_base_stability[i] = 0.0;
            self.node_base_sealed[i] = false;
        }
        for i in 0..self.edge_count {
            self.edges[i] = GpuCausalEdge::zeroed();
            self.edge_transient[i] = false;
        }
        self.node_count = 0;
        self.edge_count = 0;
        self.hovered_node = None;
        self.selected_node = None;
        self.causal_focus_active = false;
        self.session_hydrated_uids = [SessionHydrationSlot::default(); SESSION_HYDRATION_CAP];
        self.session_hydration_head = 0;
        self.unclaimed_hydrated_uids = ([0; 4], 0);
        self.intercept_pool = [0; INTERCEPT_POOL_CAP];
        self.intercept_pool_head = 0;
        self.intercept_pool_len = 0;
        self.focus_target = [0.0, 0.0, 0.0];
        self.sync_uniforms_and_matrices(0.016);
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
        bytemuck::cast_slice(&self.nodes[..self.node_count])
    }

    #[must_use]
    pub fn edges_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.edges[..self.edge_count])
    }

    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.node_count as u32
    }

    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.edge_count as u32
    }

    #[must_use]
    pub fn nodes(&self) -> &[GpuStrataNode] {
        &self.nodes[..self.node_count]
    }

    #[must_use]
    pub fn edges(&self) -> &[GpuCausalEdge] {
        &self.edges[..self.edge_count]
    }

    /// Returns the packed node kind for the node at `idx` or `0` if out of bounds.
    #[must_use]
    pub fn node_kind_at(&self, idx: u32) -> u32 {
        self.nodes
            .get(idx as usize)
            .map_or(0, GpuStrataNode::node_kind)
    }

    /// Ingest a 256-byte binary `TelemetryFrame` and return its decoded summary in one step.
    pub fn ingest_and_summarize(&mut self, bytes: &[u8]) -> Option<DecodedFrameSummary> {
        let summary = decode_frame_summary(bytes)?;
        if self.ingest_bytes(bytes) {
            Some(summary)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn pass_count(&self) -> u32 {
        self.pass_count
    }

    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.block_count
    }

    #[must_use]
    pub const fn passport_count(&self) -> u32 {
        self.passport_count
    }

    #[must_use]
    pub const fn commit_count(&self) -> u32 {
        self.commit_count
    }

    #[must_use]
    pub const fn ring_frame_count(&self) -> usize {
        self.ring_count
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
