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

pub fn aligned_bytes_per_row(width: u32) -> u32 {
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
        let cubecl_client = match std::panic::catch_unwind(|| {
            use cubecl::Runtime;
            cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice)
        }) {
            Ok(c) => Some(c),
            Err(_) => {
                eprintln!(
                    "vestige-observatory: CubeCL client init panicked; falling back to CPU layout"
                );
                None
            }
        };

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
                            if crate::cubecl_kernels::execute_native_cubecl_bus_relaxation(
                                client,
                                &mut self.cubecl_scratch[..count_usize],
                                0.04,
                            ) {
                                self.cubecl_last_digest = digest;
                            } else {
                                eprintln!(
                                    "vestige-observatory: cubecl relaxation failed; will retry on next frame"
                                );
                            }
                        }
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
