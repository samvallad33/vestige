//! `wgpu` 2.5D Architectural Causal DAG & PCB Execution Bus rendering pipeline driven 100% by
//! Slang-compiled WGSL shaders (`environment_sky`, `strata_chladni`, `causal_edges`, `tonemap`)
//! and native `CubeCL` (`wgpu`) parallel layout relaxation (`node_count >= 16`).
//!
//! Zero ungrounded screensaver compute passes, zero forced dummy instances (`0` nodes -> `0` draws,
//! `0` edges -> `0` draws), zero additive edge soup, and zero chromatic aberration blur.

mod canvas;
mod gpu_core;
mod offscreen;

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use crate::gpu_types::GpuStrataNode;

pub use canvas::ObservatoryRenderer;
#[cfg(target_arch = "wasm32")]
pub use offscreen::BufferMapFuture;
pub use offscreen::ObservatoryOffscreenRenderer;

#[derive(Clone, Copy)]
pub(super) enum BlendMode {
    Replace,
    Alpha,
}

pub(super) struct ResizableTargets {
    pub(super) hdr_scene_view: wgpu::TextureView,
    pub(super) depth_view: wgpu::TextureView,
    pub(super) tonemap_bg: wgpu::BindGroup,
}

pub struct ObservatoryGpuCore {
    pub(super) device: Arc<wgpu::Device>,
    pub(super) queue: Arc<wgpu::Queue>,
    pub(super) width: u32,
    pub(super) height: u32,

    pub(super) uniform_buf: wgpu::Buffer,
    pub(super) node_buf: wgpu::Buffer,
    pub(super) edge_buf: wgpu::Buffer,
    pub(super) sampler: wgpu::Sampler,

    pub(super) sky_pipeline: wgpu::RenderPipeline,
    pub(super) sky_bg: wgpu::BindGroup,
    pub(super) strata_pipeline: wgpu::RenderPipeline,
    pub(super) strata_bg: wgpu::BindGroup,
    pub(super) edges_pipeline: wgpu::RenderPipeline,
    pub(super) edges_bg: wgpu::BindGroup,
    pub(super) tonemap_pipeline: wgpu::RenderPipeline,

    pub(super) targets: ResizableTargets,

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) cubecl_client: Option<cubecl::prelude::ComputeClient<cubecl::wgpu::WgpuRuntime>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) cubecl_last_digest: u64,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) cubecl_scratch: Box<[GpuStrataNode]>,
}

pub fn aligned_bytes_per_row(width: u32) -> u32 {
    let raw = width.max(2) * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    raw.div_ceil(align) * align
}
