//! `wgpu` 2.5D Architectural Causal DAG & PCB Execution Bus rendering pipeline driven 100% by
//! Slang-compiled WGSL shaders (`environment_sky`, `strata_chladni`, `causal_edges`, `tonemap`)
//! and native `CubeCL` (`wgpu`) parallel layout relaxation (`node_count >= 16`).
//!
//! Zero ungrounded screensaver compute passes, zero forced dummy instances (`0` nodes -> `0` draws,
//! `0` edges -> `0` draws), zero additive edge soup, and zero chromatic aberration blur.

use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use vestige_telemetry::fnv1a_64;

use crate::gpu_types::{GpuCausalEdge, GpuStrataNode, ObservatoryUniforms};
use crate::live_bridge::{LiveBridge, MAX_EDGES, MAX_NODES};
use crate::shaders;

#[derive(Clone, Copy)]
enum BlendMode {
    Replace,
    Alpha,
}

struct ResizableTargets {
    hdr_scene_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    tonemap_bg: wgpu::BindGroup,
}

pub struct ObservatoryGpuCore {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    width: u32,
    height: u32,

    uniform_buf: wgpu::Buffer,
    node_buf: wgpu::Buffer,
    edge_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,

    sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    strata_pipeline: wgpu::RenderPipeline,
    strata_bg: wgpu::BindGroup,
    edges_pipeline: wgpu::RenderPipeline,
    edges_bg: wgpu::BindGroup,
    tonemap_pipeline: wgpu::RenderPipeline,

    targets: ResizableTargets,

    #[cfg(not(target_arch = "wasm32"))]
    cubecl_client: Option<cubecl::prelude::ComputeClient<cubecl::wgpu::WgpuRuntime>>,
    #[cfg(not(target_arch = "wasm32"))]
    cubecl_last_digest: u64,
    #[cfg(not(target_arch = "wasm32"))]
    cubecl_scratch: Box<[GpuStrataNode]>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[cfg_attr(
    not(target_arch = "wasm32"),
    allow(dead_code, reason = "used on wasm32 WebGPU offscreen target")
)]
pub struct ObservatoryOffscreenRenderer {
    _instance: wgpu::Instance,
    out_tex: wgpu::Texture,
    out_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
    width: u32,
    height: u32,
    mapping_active: std::sync::atomic::AtomicBool,
    core: ObservatoryGpuCore,
}

fn aligned_bytes_per_row(width: u32) -> u32 {
    let raw = width.max(2) * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    raw.div_ceil(align) * align
}

#[cfg(target_arch = "wasm32")]
type BufferMapSlot = (
    Option<Result<(), wgpu::BufferAsyncError>>,
    Option<std::task::Waker>,
);

#[cfg(target_arch = "wasm32")]
pub struct BufferMapFuture {
    state: Arc<std::sync::Mutex<BufferMapSlot>>,
}

#[cfg(target_arch = "wasm32")]
impl std::future::Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(res) = guard.0.take() {
            std::task::Poll::Ready(res)
        } else {
            guard.1 = Some(cx.waker().clone());
            std::task::Poll::Pending
        }
    }
}

impl ObservatoryOffscreenRenderer {
    #[cfg(target_arch = "wasm32")]
    pub async fn new_headless(width: u32, height: u32) -> Result<Self, String> {
        let w = width.max(2);
        let h = height.max(2);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| format!("offscreen request_adapter failed: {e}"))?;

        let limits = wgpu::Limits::default()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vestige-observatory-offscreen"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("offscreen request_device failed: {e}"))?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (out_tex, out_view, readback_buf, padded_bytes_per_row) =
            Self::alloc_targets(&device, w, h);
        let core = ObservatoryGpuCore::new(device, queue, format, w, h);

        Ok(Self {
            _instance: instance,
            out_tex,
            out_view,
            readback_buf,
            padded_bytes_per_row,
            width: w,
            height: h,
            mapping_active: std::sync::atomic::AtomicBool::new(false),
            core,
        })
    }

    #[cfg_attr(
        not(target_arch = "wasm32"),
        allow(dead_code, reason = "used on wasm32 WebGPU offscreen target")
    )]
    fn alloc_targets(
        device: &wgpu::Device,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Buffer, u32) {
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_rgba8"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let padded = aligned_bytes_per_row(w);
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        (out_tex, out_view, readback_buf, padded)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn submit_frame(
        &mut self,
        bridge: &LiveBridge,
        width: u32,
        height: u32,
    ) -> Option<BufferMapFuture> {
        if self
            .mapping_active
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return None;
        }
        let w = width.max(2);
        let h = height.max(2);
        if self.width != w || self.height != h {
            self.width = w;
            self.height = h;
            let (tex, view, buf, padded) = Self::alloc_targets(&self.core.device, w, h);
            self.out_tex = tex;
            self.out_view = view;
            self.readback_buf = buf;
            self.padded_bytes_per_row = padded;
        }

        self.core.render_to_view(&self.out_view, bridge, w, h);

        let mut enc = self
            .core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen_copy_encoder"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.core.queue.submit(std::iter::once(enc.finish()));

        let state = Arc::new(std::sync::Mutex::new((None, None::<std::task::Waker>)));
        let state_cb = Arc::clone(&state);

        let slice = self.readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut guard = state_cb
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.0 = Some(res);
            if let Some(waker) = guard.1.take() {
                waker.wake();
            }
        });

        Some(BufferMapFuture { state })
    }

    #[cfg(target_arch = "wasm32")]
    pub fn finish_readback(&self) -> Vec<u8> {
        let slice = self.readback_buf.slice(..);
        let mapped = slice.get_mapped_range();
        let row_bytes = (self.width * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;
        let mut tight = Vec::with_capacity(row_bytes * (self.height as usize));
        for row in 0..(self.height as usize) {
            let start = row * stride;
            tight.extend_from_slice(&mapped[start..start + row_bytes]);
        }
        drop(mapped);
        self.readback_buf.unmap();
        self.mapping_active
            .store(false, std::sync::atomic::Ordering::SeqCst);
        tight
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl ObservatoryOffscreenRenderer {
    pub fn clear_strata_graph(&mut self) {
        crate::wasm_api::clear_strata_graph();
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "matches flat #[wasm_bindgen] FFI signature"
    )]
    pub fn upsert_strata_node(
        &mut self,
        uid_lo: u32,
        uid_hi: u32,
        stability: f32,
        retention: f32,
        node_kind: u32,
        sealed: u32,
        is_live_birth: bool,
    ) -> i32 {
        crate::wasm_api::upsert_strata_node(
            uid_lo,
            uid_hi,
            stability,
            retention,
            node_kind,
            sealed,
            is_live_birth,
        )
    }

    pub fn set_node_column_and_group(
        &mut self,
        idx: u32,
        column: u32,
        group_hash: u32,
        suppressed: bool,
    ) {
        crate::wasm_api::set_node_column_and_group(idx, column, group_hash, suppressed);
    }

    pub fn set_causal_focus_uids(&mut self, flat_uid_pairs: &[u32]) {
        crate::wasm_api::set_causal_focus_uids(flat_uid_pairs);
    }

    pub fn mark_node_suppressed(&mut self, uid_lo: u32, uid_hi: u32, suppressed: bool) {
        crate::wasm_api::mark_node_suppressed(uid_lo, uid_hi, suppressed);
    }

    pub fn reset_replay_state(&mut self) {
        crate::wasm_api::reset_replay_state();
    }

    pub fn set_top_down_plan(&mut self, plan_2d: bool) {
        crate::wasm_api::set_top_down_plan(plan_2d);
    }

    pub fn set_strata_edges(&mut self, flat_quads: &[u32]) {
        crate::wasm_api::set_strata_edges(flat_quads);
    }

    pub fn solve_strata_layout(&mut self, iterations: u32) {
        crate::wasm_api::solve_strata_layout(iterations);
    }

    pub fn pick_node_at_ndc(&self, ndc_x: f32, ndc_y: f32) -> i32 {
        crate::wasm_api::pick_node_at_ndc(ndc_x, ndc_y)
    }

    pub fn node_uid_lo(&self, idx: u32) -> u32 {
        crate::wasm_api::node_uid_lo(idx)
    }

    pub fn node_uid_hi(&self, idx: u32) -> u32 {
        crate::wasm_api::node_uid_hi(idx)
    }

    pub fn project_node_to_ndc(&self, idx: u32) -> Box<[f32]> {
        crate::wasm_api::project_node_to_ndc(idx)
    }

    pub fn set_hovered_node(&mut self, idx: i32) {
        crate::wasm_api::set_hovered_node(idx);
    }

    pub fn set_selected_node(&mut self, idx: i32) {
        crate::wasm_api::set_selected_node(idx);
    }

    pub fn focus_on_node(&mut self, idx: i32) {
        crate::wasm_api::focus_on_node(idx);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct ObservatoryRenderer {
    _instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    core: ObservatoryGpuCore,
}

impl ObservatoryRenderer {
    #[cfg(target_arch = "wasm32")]
    pub async fn from_canvas(canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
        let width = canvas.width().max(2);
        let height = canvas.height().max(2);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("create_surface failed: {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| format!("request_adapter failed: {e}"))?;

        let limits = wgpu::Limits::default()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vestige-observatory-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let core =
            ObservatoryGpuCore::new(Arc::new(device), Arc::new(queue), format, width, height);
        Ok(Self {
            _instance: instance,
            surface,
            config,
            core,
        })
    }

    pub fn render_frame(&mut self, bridge: &LiveBridge, width: u32, height: u32) {
        let w = width.max(2);
        let h = height.max(2);
        if self.config.width != w || self.config.height != h {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.core.device, &self.config);
        }
        let Ok(output) = self.surface.get_current_texture() else {
            return;
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.core.render_to_view(&swap_view, bridge, w, h);
        output.present();
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl ObservatoryRenderer {
    pub fn clear_strata_graph(&mut self) {
        crate::wasm_api::clear_strata_graph();
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "matches flat #[wasm_bindgen] FFI signature"
    )]
    pub fn upsert_strata_node(
        &mut self,
        uid_lo: u32,
        uid_hi: u32,
        stability: f32,
        retention: f32,
        node_kind: u32,
        sealed: u32,
        is_live_birth: bool,
    ) -> i32 {
        crate::wasm_api::upsert_strata_node(
            uid_lo,
            uid_hi,
            stability,
            retention,
            node_kind,
            sealed,
            is_live_birth,
        )
    }

    pub fn set_node_column_and_group(
        &mut self,
        idx: u32,
        column: u32,
        group_hash: u32,
        suppressed: bool,
    ) {
        crate::wasm_api::set_node_column_and_group(idx, column, group_hash, suppressed);
    }

    pub fn set_causal_focus_uids(&mut self, flat_uid_pairs: &[u32]) {
        crate::wasm_api::set_causal_focus_uids(flat_uid_pairs);
    }

    pub fn mark_node_suppressed(&mut self, uid_lo: u32, uid_hi: u32, suppressed: bool) {
        crate::wasm_api::mark_node_suppressed(uid_lo, uid_hi, suppressed);
    }

    pub fn reset_replay_state(&mut self) {
        crate::wasm_api::reset_replay_state();
    }

    pub fn set_top_down_plan(&mut self, plan_2d: bool) {
        crate::wasm_api::set_top_down_plan(plan_2d);
    }

    pub fn set_strata_edges(&mut self, flat_quads: &[u32]) {
        crate::wasm_api::set_strata_edges(flat_quads);
    }

    pub fn solve_strata_layout(&mut self, iterations: u32) {
        crate::wasm_api::solve_strata_layout(iterations);
    }

    pub fn pick_node_at_ndc(&self, ndc_x: f32, ndc_y: f32) -> i32 {
        crate::wasm_api::pick_node_at_ndc(ndc_x, ndc_y)
    }

    pub fn node_uid_lo(&self, idx: u32) -> u32 {
        crate::wasm_api::node_uid_lo(idx)
    }

    pub fn node_uid_hi(&self, idx: u32) -> u32 {
        crate::wasm_api::node_uid_hi(idx)
    }

    pub fn project_node_to_ndc(&self, idx: u32) -> Box<[f32]> {
        crate::wasm_api::project_node_to_ndc(idx)
    }

    pub fn set_hovered_node(&mut self, idx: i32) {
        crate::wasm_api::set_hovered_node(idx);
    }

    pub fn set_selected_node(&mut self, idx: i32) {
        crate::wasm_api::set_selected_node(idx);
    }

    pub fn focus_on_node(&mut self, idx: i32) {
        crate::wasm_api::focus_on_node(idx);
    }
}

impl ObservatoryGpuCore {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("observatory_uniforms"),
            size: size_of::<ObservatoryUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let node_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_nodes"),
            size: (MAX_NODES * size_of::<GpuStrataNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let edge_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("causal_edges"),
            size: (MAX_EDGES * size_of::<GpuCausalEdge>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("observatory_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sky_mod = mk_mod("environment_sky.slang", shaders::ENVIRONMENT_SKY_WGSL);
        let strata_mod = mk_mod("strata_chladni.slang", shaders::STRATA_CHLADNI_WGSL);
        let edges_mod = mk_mod("causal_edges.slang", shaders::CAUSAL_EDGES_WGSL);
        let tonemap_mod = mk_mod("tonemap.slang", shaders::TONEMAP_WGSL);

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let sky_pipeline = make_render_pipeline(
            &device,
            "environment_sky",
            &sky_mod,
            hdr_fmt,
            BlendMode::Replace,
            Some((false, wgpu::CompareFunction::Always)),
        );
        let strata_pipeline = make_render_pipeline(
            &device,
            "strata_chladni",
            &strata_mod,
            hdr_fmt,
            BlendMode::Alpha,
            Some((true, wgpu::CompareFunction::LessEqual)),
        );
        // Standard alpha blending with LessEqual depth test so PCB traces never wash out into additive white soup!
        let edges_pipeline = make_render_pipeline(
            &device,
            "causal_edges",
            &edges_mod,
            hdr_fmt,
            BlendMode::Alpha,
            Some((false, wgpu::CompareFunction::LessEqual)),
        );
        let tonemap_pipeline = make_render_pipeline(
            &device,
            "tonemap",
            &tonemap_mod,
            target_format,
            BlendMode::Replace,
            None,
        );

        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let strata_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_bg"),
            layout: &strata_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: node_buf.as_entire_binding(),
                },
            ],
        });

        let edges_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("edges_bg"),
            layout: &edges_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: node_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: edge_buf.as_entire_binding(),
                },
            ],
        });

        let w = width.max(2);
        let h = height.max(2);
        let targets =
            create_resizable_targets(&device, w, h, &uniform_buf, &sampler, &tonemap_pipeline);

        #[cfg(not(target_arch = "wasm32"))]
        let cubecl_client = std::panic::catch_unwind(|| {
            use cubecl::Runtime;
            cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice)
        })
        .ok();

        Self {
            device,
            queue,
            width: w,
            height: h,
            uniform_buf,
            node_buf,
            edge_buf,
            sampler,
            sky_pipeline,
            sky_bg,
            strata_pipeline,
            strata_bg,
            edges_pipeline,
            edges_bg,
            tonemap_pipeline,
            targets,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_client,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_last_digest: 0,
            #[cfg(not(target_arch = "wasm32"))]
            cubecl_scratch: vec![bytemuck::Zeroable::zeroed(); MAX_NODES].into_boxed_slice(),
        }
    }

    /// Invoke GPU `CubeCL` (`WgpuRuntime`) 4-column bus relaxation directly on `nodes`
    /// when `nodes.len() >= 16` on native `wgpu`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn relax_nodes_with_cubecl(&self, nodes: &mut [GpuStrataNode], dt_step: f32) -> bool {
        if nodes.len() < 16 {
            return false;
        }
        let Some(client) = self.cubecl_client.as_ref() else {
            return false;
        };
        crate::cubecl_kernels::execute_native_cubecl_bus_relaxation(client, nodes, dt_step)
    }

    pub fn render_to_view(
        &mut self,
        swap_view: &wgpu::TextureView,
        bridge: &LiveBridge,
        width: u32,
        height: u32,
    ) {
        let w = width.max(2);
        let h = height.max(2);
        if self.width != w || self.height != h {
            self.width = w;
            self.height = h;
            self.targets = create_resizable_targets(
                &self.device,
                w,
                h,
                &self.uniform_buf,
                &self.sampler,
                &self.tonemap_pipeline,
            );
        }

        let n_nodes = bridge.node_count();
        let n_edges = bridge.edge_count();

        self.queue
            .write_buffer(&self.uniform_buf, 0, bridge.uniforms_bytes());

        if n_nodes > 0 {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let count_usize = n_nodes as usize;
                if count_usize >= 16 && self.cubecl_client.is_some() {
                    let raw_bytes = bridge.nodes_bytes();
                    let digest = fnv1a_64(raw_bytes);
                    if digest != self.cubecl_last_digest {
                        self.cubecl_scratch[..count_usize]
                            .copy_from_slice(&bridge.nodes()[..count_usize]);
                        if let Some(client) = self.cubecl_client.as_ref() {
                            let _ = crate::cubecl_kernels::execute_native_cubecl_bus_relaxation(
                                client,
                                &mut self.cubecl_scratch[..count_usize],
                                0.04,
                            );
                        }
                        self.cubecl_last_digest = digest;
                    }
                    self.queue.write_buffer(
                        &self.node_buf,
                        0,
                        bytemuck::cast_slice(&self.cubecl_scratch[..count_usize]),
                    );
                } else {
                    self.queue
                        .write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.queue
                    .write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
            }
        }

        if n_edges > 0 {
            self.queue
                .write_buffer(&self.edge_buf, 0, bridge.edges_bytes());
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("observatory_precision_encoder"),
            });

        // 1. HDR 2.5D CAD Lithography Workplane + Extruded Logic Slabs + 45-Degree Octilinear PCB Traces
        {
            let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.00273,
                            g: 0.00334,
                            b: 0.00425,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // 1a. 4-Column Oxide / CAD Architectural Lithography Workplane
            hdr_pass.set_pipeline(&self.sky_pipeline);
            hdr_pass.set_bind_group(0, &self.sky_bg, &[]);
            hdr_pass.draw(0..3, 0..1);

            // 1b. 42-vertex 2.5D Extruded Chamfered Logic Slabs & Gate Monoliths (0 when empty!)
            if n_nodes > 0 {
                hdr_pass.set_pipeline(&self.strata_pipeline);
                hdr_pass.set_bind_group(0, &self.strata_bg, &[]);
                hdr_pass.draw(0..96, 0..n_nodes);
            }

            // 1c. 18-vertex (3-segment) 45-Degree Octilinear PCB Traces (0 when empty!)
            if n_edges > 0 && n_nodes > 0 {
                hdr_pass.set_pipeline(&self.edges_pipeline);
                hdr_pass.set_bind_group(0, &self.edges_bg, &[]);
                hdr_pass.draw(0..18, 0..n_edges);
            }
        }

        // 2. Clean Neutral AgX Optical Composite + 1-LSB IGN Dithering
        {
            let mut tm_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("agx_tonemap_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: swap_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            tm_pass.set_pipeline(&self.tonemap_pipeline);
            tm_pass.set_bind_group(0, &self.targets.tonemap_bg, &[]);
            tm_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn create_resizable_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    uniform_buf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    tonemap_pipeline: &wgpu::RenderPipeline,
) -> ResizableTargets {
    let w = width.max(2);
    let h = height.max(2);

    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("observatory_hdr_scene"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_scene_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("observatory_depth32f"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap_bg"),
        layout: &tonemap_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hdr_scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    ResizableTargets {
        hdr_scene_view,
        depth_view,
        tonemap_bg,
    }
}

fn make_render_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend_mode: BlendMode,
    depth: Option<(bool, wgpu::CompareFunction)>,
) -> wgpu::RenderPipeline {
    let blend = match blend_mode {
        BlendMode::Replace => Some(wgpu::BlendState::REPLACE),
        BlendMode::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
    };

    let depth_stencil = depth.map(|(write_enabled, compare)| wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: write_enabled,
        depth_compare: compare,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "unit and headless Vulkan Lavapipe GPU integration test assertions"
)]
mod tests {
    use super::*;
    use crate::gpu_types::{
        EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK, FOCUS_MASK_ACTIVE,
        NODE_KIND_DIRECTIVE, NODE_KIND_INTERCEPT, NODE_KIND_MEMORY, NODE_KIND_PASSPORT,
    };
    use crate::live_bridge::{
        DEFAULT_ORBIT_PITCH, TOP_DOWN_PLAN_PITCH, invert_mat4, mul4,
    };
    use vestige_telemetry::{
        BlockReason, GateVerdict, OperatorPreToolUsePayload, PassportEventKind,
        PassportLifecyclePayload, RsbHydrationPayload, RuntimeKind, StrataCommitPayload,
        TelemetryFrame, copy_truncated_utf8, fnv1a_64,
    };

    #[test]
    fn naga_validates_all_bespoke_slang_wgsl_under_strict_webgpu() {
        let modules = [
            ("environment_sky", shaders::ENVIRONMENT_SKY_WGSL),
            ("strata_chladni", shaders::STRATA_CHLADNI_WGSL),
            ("causal_edges", shaders::CAUSAL_EDGES_WGSL),
            ("tonemap", shaders::TONEMAP_WGSL),
        ];
        for (name, wgsl) in modules {
            let parsed = wgpu::naga::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("naga failed to parse {name}.wgsl: {e:?}"));
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            );
            validator.validate(&parsed).unwrap_or_else(|e| {
                panic!("strict WebGPU naga validation failed for {name}.wgsl: {e:?}")
            });
        }
    }

    #[test]
    fn oblique_cad_camera_and_top_down_plan_glide_without_auto_rotation() {
        let mut bridge = LiveBridge::new();
        assert_eq!(bridge.node_count(), 0);
        assert_eq!(bridge.edge_count(), 0);
        assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);
        assert!((bridge.orbit_pitch() - DEFAULT_ORBIT_PITCH).abs() < 1e-5);

        bridge.update_viewport(1440, 900, 0.016);
        let initial_cam = [
            bridge.uniforms().camera_pos[0],
            bridge.uniforms().camera_pos[1],
            bridge.uniforms().camera_pos[2],
        ];

        for _ in 0..60 {
            bridge.step(0.05);
        }
        let after_cam = [
            bridge.uniforms().camera_pos[0],
            bridge.uniforms().camera_pos[1],
            bridge.uniforms().camera_pos[2],
        ];
        for k in 0..3 {
            assert!(
                (initial_cam[k] - after_cam[k]).abs() < 1e-5,
                "camera auto-rotated along axis {k}: {initial_cam:?} -> {after_cam:?}"
            );
        }

        // Toggle top-down 2D CAD schematic plan (1.48 rad) and verify smooth glide
        bridge.set_top_down_plan(true);
        for _ in 0..80 {
            bridge.step(0.016);
        }
        assert!(
            (bridge.orbit_pitch() - TOP_DOWN_PLAN_PITCH).abs() < 0.01,
            "expected pitch ~1.48, got {}",
            bridge.orbit_pitch()
        );

        // Toggle back to 0.62 rad 2.5D oblique bus
        bridge.set_top_down_plan(false);
        for _ in 0..80 {
            bridge.step(0.016);
        }
        assert!(
            (bridge.orbit_pitch() - DEFAULT_ORBIT_PITCH).abs() < 0.01,
            "expected pitch ~0.62, got {}",
            bridge.orbit_pitch()
        );

        let vp = bridge.uniforms().view_proj;
        let inv = invert_mat4(vp);
        let prod = mul4(vp, inv);
        for (col_idx, col) in prod.iter().enumerate() {
            for (row_idx, &val) in col.iter().enumerate() {
                let expected = if col_idx == row_idx { 1.0 } else { 0.0 };
                assert!((val - expected).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn slab_aabb_picking_projection_suppression_focus_and_replay_reset() {
        let mut bridge = LiveBridge::new();
        bridge.update_viewport(1440, 900, 0.016);
        assert_eq!(bridge.pick_node_at_ndc(0.0, 0.0), -1);

        let i0 = bridge.upsert_strata_node(0x1010_2020, 0xAAAA_BBBB, 42.0, 0.96, NODE_KIND_DIRECTIVE, 1, false);
        let i1 = bridge.upsert_strata_node(0x3030_4040, 0xCCCC_DDDD, 8.5, 0.88, NODE_KIND_MEMORY, 0, false);
        let i2 = bridge.upsert_strata_node(0x5050_6060, 0xEEEE_FFFF, 1.1, 0.62, NODE_KIND_MEMORY, 1, false);
        assert_eq!((i0, i1, i2), (0, 1, 2));

        bridge.set_node_column_and_group(0, 0, 0xF11E_0001, false);
        bridge.set_node_column_and_group(1, 0, 0xF11E_0001, false);
        bridge.set_node_column_and_group(2, 3, 0xF11E_0002, false);

        bridge.set_strata_edges(&[0, 1, 0, 1000, 1, 2, 0, 850]);
        assert_eq!(bridge.edge_count(), 2);
        bridge.solve_strata_layout(48);
        bridge.update_viewport(1440, 900, 0.016);

        let t0 = std::time::Instant::now();
        for idx in 0..3_u32 {
            let proj = bridge.project_node_to_ndc(idx);
            assert_eq!(proj[3], 1.0, "slab {idx} must be visible in 2.5D viewport: {proj:?}");
            let picked = bridge.pick_node_at_ndc(proj[0], proj[1]);
            assert_eq!(picked, idx as i32, "projected NDC center must pick slab {idx}");
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / 3.0;
        assert!(elapsed_us < 50.0, "ray-AABB slab pick took {elapsed_us:.2} us");

        // Test mark_node_suppressed -> recessed terrace y = -0.22
        bridge.mark_node_suppressed(0x3030_4040, 0xCCCC_DDDD, true);
        bridge.solve_strata_layout(16);
        assert!(bridge.nodes()[1].is_suppressed());
        assert!((bridge.nodes()[1].pos_stability[1] - (-0.22)).abs() < 1e-4);

        // Test set_causal_focus_uids -> sets FOCUS_MASK_ACTIVE and NODE_FLAG_CAUSAL_FOCUS
        bridge.set_causal_focus_uids(&[0x1010_2020, 0xAAAA_BBBB, 0x5050_6060, 0xEEEE_FFFF]);
        assert_ne!(bridge.uniforms().sector_and_flags[0] & FOCUS_MASK_ACTIVE, 0);
        assert!(bridge.nodes()[0].is_causal_focus());
        assert!(!bridge.nodes()[1].is_causal_focus());
        assert!(bridge.nodes()[2].is_causal_focus());

        bridge.set_causal_focus_uids(&[]);
        assert_eq!(bridge.uniforms().sector_and_flags[0] & FOCUS_MASK_ACTIVE, 0);
        assert!(!bridge.nodes()[0].is_causal_focus());
    }

    #[test]
    fn operator_pre_tool_use_prevents_false_directive_attribution_and_replays_deterministically() {
        let mut bridge = LiveBridge::new();

        // Bootstrap two Col 0 nodes: an unrelated high-stability directive OP-999 and a memory M1
        let unrelated_dir = fnv1a_64(b"OP-999");
        let mem_uid = 0xCAFE_0001_0000_0042_u64;
        bridge.upsert_strata_node(
            (unrelated_dir & 0xFFFF_FFFF) as u32,
            (unrelated_dir >> 32) as u32,
            99.0,
            0.99,
            NODE_KIND_DIRECTIVE,
            1,
            false,
        );
        bridge.upsert_strata_node(
            (mem_uid & 0xFFFF_FFFF) as u32,
            (mem_uid >> 32) as u32,
            8.0,
            0.92,
            NODE_KIND_MEMORY,
            1,
            false,
        );
        bridge.solve_strata_layout(24);

        // 1. Tool call with NO prior hydration and NO matching rule_id -> MUST NOT link to OP-999!
        let mut allow_a: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        allow_a.runtime_id = RuntimeKind::ClaudeCode as u8;
        allow_a.verdict = GateVerdict::Pass as u8;
        allow_a.session_hash = fnv1a_64(b"session-alpha");
        allow_a.tool_name_hash = fnv1a_64(b"Bash");
        allow_a.target_resource_id = fnv1a_64(b"cargo check");
        allow_a.tool_label_len = copy_truncated_utf8(b"Bash", &mut allow_a.tool_label) as u8;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes()));

        // Verify OP-999 (idx 0) has ZERO incident edges!
        assert!(
            !bridge.edges().iter().any(|e| e.src_idx == 0 || e.dst_idx == 0),
            "unrelated highest-stability directive OP-999 must NEVER receive false causal edges!"
        );
        // Verify Col 1 Agent Intent (-1.2), Col 2 Gate Monolith (+1.2, verdict +1.0), and Col 3 Outcome (+3.6) exist
        assert!(bridge.nodes().iter().any(|n| n.node_kind() == NODE_KIND_PASSPORT && (n.pos_stability[0] - (-1.2)).abs() < 0.05));
        assert!(bridge.nodes().iter().any(|n| n.node_kind() == NODE_KIND_INTERCEPT && (n.pos_stability[0] - 1.2).abs() < 0.05 && n.visual_state[2] > 0.5));
        assert!(bridge.nodes().iter().any(|n| n.resolved_column() == 3 && (n.pos_stability[0] - 3.6).abs() < 0.05));

        // 2. Second distinct Bash command in same session -> spawns a DISTINCT Gate Monolith in Col 2 (does NOT overwrite!)
        let mut block_b: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        block_b.runtime_id = RuntimeKind::ClaudeCode as u8;
        block_b.verdict = GateVerdict::Block as u8;
        block_b.block_reason = BlockReason::VestigeRules as u8;
        block_b.session_hash = fnv1a_64(b"session-alpha");
        block_b.tool_name_hash = fnv1a_64(b"Bash");
        block_b.target_resource_id = fnv1a_64(b"git push --force origin main");
        block_b.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_b.tool_label) as u8;
        block_b.set_rule_id("OP-999");

        // Hydrate M1 first so session-beta links Memory (Col 0) -> Agent Intent (Col 1)
        let rsb = RsbHydrationPayload {
            query_anchor: [65_536, 0, 0, 0],
            candidate_count: 16,
            winning_count: 1,
            winning_node_ids: [mem_uid, 0, 0, 0],
            fsrs_stability_deltas: [65_536, 0, 0, 0],
            retroactive_salience_boost: 65_536,
            _pad: 0,
            query_hash: 0x1234,
        };
        block_b.session_hash = fnv1a_64(b"session-beta");
        assert!(bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes()));
        assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes()));

        let gate_nodes: Vec<&GpuStrataNode> = bridge
            .nodes()
            .iter()
            .filter(|n| n.node_kind() == NODE_KIND_INTERCEPT)
            .collect();
        assert_eq!(gate_nodes.len(), 2, "two distinct Bash commands must create two distinct Col 2 Gate Monoliths");
        assert!(gate_nodes.iter().any(|g| g.visual_state[2] < -0.5)); // STOP = -1.0
        assert!(gate_nodes.iter().any(|g| g.visual_state[2] > 0.5));  // ALLOW = +1.0

        // OP-999 matched exact fnv1a_64("OP-999") on block_b -> linked with EDGE_KIND_CONTRADICTS_BLOCK
        assert!(
            bridge
                .edges()
                .iter()
                .any(|e| e.src_idx == 0 && e.edge_kind == EDGE_KIND_CONTRADICTS_BLOCK)
        );
        // M1 (idx 1) was hydrated -> linked to session-beta Agent Intent with EDGE_KIND_CAUSAL
        assert!(
            bridge
                .edges()
                .iter()
                .any(|e| e.src_idx == 1 && e.edge_kind == EDGE_KIND_CAUSAL)
        );

        // Verify AudioTrigger consistency: 3.0 = gatePass, 2.0 = rsbHydration, 1.0 = gateBlock
        let mut triggers = [0.0_f32; 16];
        let trig_n = bridge.drain_audio_triggers(&mut triggers);
        assert_eq!(trig_n, 3);
        assert_eq!(triggers[0], 3.0); // gatePass
        assert_eq!(triggers[4], 2.0); // rsbHydration
        assert_eq!(triggers[8], 1.0); // gateBlock

        // Verify StrataCommit & PassportLifecycle still wire cleanly
        let mut commit_p: StrataCommitPayload = bytemuck::Zeroable::zeroed();
        commit_p.parent_count = 1;
        commit_p.parent_edge_ids[0] = mem_uid;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_strata_commit(4, 400, &commit_p).as_bytes()));

        let mut pass_p: PassportLifecyclePayload = bytemuck::Zeroable::zeroed();
        pass_p.lifecycle_kind = PassportEventKind::Fork as u8;
        pass_p.parent_branch_id = mem_uid;
        pass_p.branch_id = 0x7777_8888_9999_AAAA;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_passport_lifecycle(5, 500, &pass_p).as_bytes()));
        assert!(bridge.edges().iter().any(|e| e.edge_kind == EDGE_KIND_PASSPORT_FORK));

        // 3. Test reset_replay_state() -> strips transient live col 1/2/live-spawned nodes, keeps bootstrapped col 0 nodes,
        // and replaying frames 1..=3 produces bit-identical state!
        bridge.reset_replay_state();
        assert_eq!(bridge.node_count(), 2, "only the 2 bootstrapped Strata nodes must remain after reset_replay_state");
        assert_eq!(bridge.edge_count(), 0);
        assert_eq!(bridge.uniforms().sector_and_flags[1], 0); // pass_count reset
        assert_eq!(bridge.uniforms().sector_and_flags[2], 0); // block_count reset

        // Replay frames 1, 2, 3 twice and verify 100% deterministic node & edge tables!
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes());
        bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes());
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes());
        let snap_nodes_1 = bridge.nodes().to_vec();
        let snap_edges_1 = bridge.edges().to_vec();

        bridge.reset_replay_state();
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &allow_a).as_bytes());
        bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes());
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_b).as_bytes());
        assert_eq!(bridge.nodes(), snap_nodes_1.as_slice());
        assert_eq!(bridge.edges(), snap_edges_1.as_slice());
    }

    #[test]
    fn vulkan_lavapipe_verifies_4_column_cad_workplane_focus_dimming_octilinear_pcb_and_cubecl() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let Some(adapter) = futures_poll_block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
        ))
        .ok() else {
            return;
        };

        let limits = wgpu::Limits::default()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());
        let (device, queue) = futures_poll_block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("headless-vulkan-wave2b-test"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                ..Default::default()
            },
        ))
        .unwrap();

        let w = 640_u32;
        let h = 384_u32;
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let mut core = ObservatoryGpuCore::new(
            Arc::clone(&device),
            Arc::clone(&queue),
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
        );

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_out"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Phase A: Empty idle CAD Lithography Workplane -> 0.0 motion across time steps,
        // deep carbon #090B0E upper background, and crisp #1A222D / divider grid on workplane.
        let mut bridge = LiveBridge::new();
        bridge.update_viewport(w, h, 0.016);
        core.render_to_view(&out_view, &bridge, w, h);
        let idle_rgba_t0 = readback_rgba(&device, &queue, &out_tex, w, h);

        bridge.step(0.75);
        bridge.update_viewport(w, h, 0.75);
        core.render_to_view(&out_view, &bridge, w, h);
        let idle_rgba_t1 = readback_rgba(&device, &queue, &out_tex, w, h);

        assert_eq!(
            idle_rgba_t0, idle_rgba_t1,
            "idle CAD lithography workplane must have 0.0 motion across frames"
        );

        // Top-left sky background pixel must match flat deep carbon #090B0E (~9, 11, 14) with zero glowing fog
        let bg_px = &idle_rgba_t0[0..4];
        assert!(
            bg_px[0].abs_diff(9) <= 3 && bg_px[1].abs_diff(11) <= 3 && bg_px[2].abs_diff(14) <= 3,
            "expected deep carbon #090B0E background, got rgba={bg_px:?}"
        );

        // Workplane must contain crisp rectilinear grid & lane divider pixels above #0D1117 base
        let grid_pixels = idle_rgba_t0
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] >= 24 && px[2] <= 95)
            .count();
        assert!(
            grid_pixels > 400,
            "CAD workplane must render rectilinear grid hairlines and 4-column lane dividers (got {grid_pixels})"
        );

        // Phase B: Populate >= 16 nodes across all 4 columns + octilinear PCB edges (exercises active CubeCL GPU relaxation in render_to_view!)
        for k in 0..16_u32 {
            let col = k % 4;
            let kind = match col {
                0 => if k == 0 { NODE_KIND_DIRECTIVE } else { NODE_KIND_MEMORY },
                1 => NODE_KIND_PASSPORT,
                2 => NODE_KIND_INTERCEPT,
                _ => NODE_KIND_MEMORY,
            };
            let idx = bridge.upsert_strata_node(
                0xA000 + k * 97,
                0xB000 + k,
                16.0 / (k as f32 + 1.0),
                0.92 - (k as f32) * 0.03,
                kind,
                u32::from(col == 3 || k == 0),
                false,
            );
            bridge.set_node_column_and_group(idx as u32, col, (k / 4) + 1, false);
        }
        bridge.set_strata_edges(&[
            0, 1, EDGE_KIND_CAUSAL, 1000,
            1, 2, EDGE_KIND_CAUSAL, 1000,
            2, 3, EDGE_KIND_CAUSAL, 1000,
            4, 5, EDGE_KIND_CAUSAL, 1000,
            5, 6, EDGE_KIND_CONTRADICTS_BLOCK, 1000,
        ]);
        bridge.solve_strata_layout(48);

        // Settle all transient pulses to 0.0 and verify 100% motionless PCB traces & slabs when idle!
        bridge.update_viewport(w, h, 0.016);
        core.render_to_view(&out_view, &bridge, w, h);
        let populated_t0 = readback_rgba(&device, &queue, &out_tex, w, h);

        bridge.step(0.60);
        bridge.update_viewport(w, h, 0.60);
        core.render_to_view(&out_view, &bridge, w, h);
        let populated_t1 = readback_rgba(&device, &queue, &out_tex, w, h);

        assert_eq!(
            populated_t0, populated_t1,
            "populated 4-column slabs and octilinear PCB traces must have 0.0 perpetual motion when idle!"
        );

        let slab_edge_diff = populated_t0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(idle_rgba_t0.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 12 || a[1].abs_diff(b[1]) > 12 || a[2].abs_diff(b[2]) > 12
            })
            .count();
        assert!(
            slab_edge_diff > 1_200,
            "16 extruded slabs and 3-segment PCB traces must render clearly across the 4 columns (diff={slab_edge_diff})"
        );

        // Phase C: Verify Focus-Cone Dimming (`FOCUS_MASK_ACTIVE`) dims unfocused slabs while illuminating focused lineage
        let unfocused_proj = bridge.project_node_to_ndc(12); // node 12 is NOT in focus chain 0->1->2->3
        assert_eq!(unfocused_proj[3], 1.0);
        let uf_px_x = (((unfocused_proj[0] * 0.5) + 0.5) * (w as f32)).clamp(0.0, (w - 1) as f32) as usize;
        let uf_px_y = (((-unfocused_proj[1] * 0.5) + 0.5) * (h as f32)).clamp(0.0, (h - 1) as f32) as usize;
        let uf_offset = (uf_px_y * (w as usize) + uf_px_x) * 4;
        let luma_before = u32::from(populated_t0[uf_offset])
            + u32::from(populated_t0[uf_offset + 1])
            + u32::from(populated_t0[uf_offset + 2]);

        bridge.set_causal_focus_uids(&[
            bridge.node_uid_lo(0), bridge.node_uid_hi(0),
            bridge.node_uid_lo(1), bridge.node_uid_hi(1),
            bridge.node_uid_lo(2), bridge.node_uid_hi(2),
            bridge.node_uid_lo(3), bridge.node_uid_hi(3),
        ]);
        core.render_to_view(&out_view, &bridge, w, h);
        let focused_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

        let luma_after = u32::from(focused_rgba[uf_offset])
            + u32::from(focused_rgba[uf_offset + 1])
            + u32::from(focused_rgba[uf_offset + 2]);
        assert!(
            luma_after < luma_before,
            "unfocused slab at ({uf_px_x},{uf_px_y}) must dim under FOCUS_MASK_ACTIVE (before={luma_before}, after={luma_after})"
        );

        // Focused cyan PCB trace / bevel rim pixels (#36BFFA -> high B & G) must increase under WHY causal focus!
        let cyan_before = populated_t0
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] > 170 && px[1] > 120 && px[0] < 110)
            .count();
        let cyan_after = focused_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] > 170 && px[1] > 120 && px[0] < 110)
            .count();
        assert!(
            cyan_after > cyan_before,
            "active WHY causal focus must illuminate #36BFFA cyan bevel rims and octilinear PCB conductors (before={cyan_before}, after={cyan_after})"
        );

        // Phase D: Verify 3-segment 45-degree octilinear PCB trace routing on GPU pixels!
        // Place two focused nodes across Col 0 (-3.6, z=-1.0) -> Col 1 (-1.2, z=+0.6):
        // Port P0 = (-3.255, y, -1.0), Port P3 = (-1.545, y, +0.6) => dx = 1.71, dz = 1.60 (adz <= adx).
        // Horizontal segment 0 runs at z = -1.0, 45-degree diagonal segment 1 bends across center, horizontal segment 2 docks at z = +0.6.
        let mut pcb_bridge = LiveBridge::new();
        pcb_bridge.set_camera_orbit(0.0, TOP_DOWN_PLAN_PITCH, 7.6);
        let a0_idx = pcb_bridge.upsert_strata_node(0x1111, 0x0001, 10.0, 0.90, NODE_KIND_MEMORY, 1, false);
        let a1_idx = pcb_bridge.upsert_strata_node(0x1112, 0x0001, 8.0, 0.55, NODE_KIND_DIRECTIVE, 1, false);
        let b_idx = pcb_bridge.upsert_strata_node(0x2222, 0x0002, 5.0, 0.90, NODE_KIND_PASSPORT, 0, false);
        let c_idx = pcb_bridge.upsert_strata_node(0x3333, 0x0003, 2.0, 1.00, NODE_KIND_INTERCEPT, 0, false);
        pcb_bridge.set_node_column_and_group(a0_idx as u32, 0, 10, false);
        pcb_bridge.set_node_column_and_group(a1_idx as u32, 0, 10, false);
        pcb_bridge.set_node_column_and_group(b_idx as u32, 1, 20, false);
        pcb_bridge.set_node_column_and_group(c_idx as u32, 2, 20, false);
        pcb_bridge.set_strata_edges(&[
            0, 2, EDGE_KIND_CAUSAL, 1000,
            1, 3, EDGE_KIND_CONTRADICTS_BLOCK, 1000,
            2, 3, EDGE_KIND_CONTRADICTS_BLOCK, 1000,
        ]);
        pcb_bridge.solve_strata_layout(32);

        // First render with 0 edges at identical 2-row fan-in coordinates
        pcb_bridge.set_strata_edges(&[]);
        pcb_bridge.update_viewport(w, h, 0.016);
        core.render_to_view(&out_view, &pcb_bridge, w, h);
        let no_edge_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

        // Re-enable fan-in 3-segment 45-degree octilinear PCB edges (`dz != 0` forces horizontal -> 45° diagonal -> horizontal bends!)
        pcb_bridge.set_strata_edges(&[
            0, 2, EDGE_KIND_CAUSAL, 1000,
            1, 3, EDGE_KIND_CONTRADICTS_BLOCK, 1000,
            2, 3, EDGE_KIND_CONTRADICTS_BLOCK, 1000,
        ]);
        pcb_bridge.set_causal_focus_uids(&[
            0x1111, 0x0001,
            0x1112, 0x0001,
            0x2222, 0x0002,
            0x3333, 0x0003,
        ]);
        core.render_to_view(&out_view, &pcb_bridge, w, h);
        let with_pcb_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

        let pcb_trace_pixels = with_pcb_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(no_edge_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                // Cyan (#36BFFA) or Crimson (#F04438) illuminated 3-segment PCB trace pixels
                (a[2] > b[2].saturating_add(70)) || (a[0] > b[0].saturating_add(90))
            })
            .count();
        assert!(
            pcb_trace_pixels > 120,
            "3-segment 45-degree octilinear PCB traces must illuminate cyan & crimson spans between columns (got {pcb_trace_pixels})"
        );

        if let Ok(dump_dir) = std::env::var("OBSERVATORY_DUMP_DIR") {
            use std::io::Write;
            for (fname, buf) in [("populated.ppm", &populated_t0), ("focused.ppm", &focused_rgba), ("pcb_topdown.ppm", &with_pcb_rgba)] {
                let mut f = std::fs::File::create(format!("{dump_dir}/{fname}")).unwrap();
                writeln!(f, "P6
{w} {h}
255").unwrap();
                for px in buf.as_chunks::<4>().0 {
                    f.write_all(&px[..3]).unwrap();
                }
            }
        }

        // Phase E: Explicitly verify ObservatoryGpuCore::relax_nodes_with_cubecl on 16 nodes
        let mut nodes_copy = bridge.nodes().to_vec();
        assert!(core.relax_nodes_with_cubecl(&mut nodes_copy, 0.04));
        assert!(nodes_copy.iter().all(|n| n.pos_stability[0].is_finite() && n.pos_stability[2].is_finite()));
    }

    fn readback_rgba(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let bytes_per_row = aligned_bytes_per_row(w);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(enc.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::Wait);
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..(h as usize) {
            let start = row * (bytes_per_row as usize);
            out.extend_from_slice(&data[start..start + (w as usize) * 4]);
        }
        drop(data);
        readback.unmap();
        out
    }

    fn futures_poll_block_on<F: std::future::Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, Waker};
        let waker = Waker::noop();
        let mut ctx = Context::from_waker(waker);
        let mut fut = std::pin::pin!(fut);
        loop {
            match fut.as_mut().poll(&mut ctx) {
                Poll::Ready(v) => return v,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }
}
