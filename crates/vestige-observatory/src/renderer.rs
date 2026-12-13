//! `wgpu` precision 3D `Strata` Causal Observatory rendering pipeline driven 100% by
//! Slang-compiled WGSL shaders (`environment_sky`, `strata_chladni`, `causal_edges`, `tonemap`).
//!
//! Zero ungrounded screensaver compute passes, zero forced dummy instances (`0` nodes -> `0` draws,
//! `0` edges -> `0` draws), zero temporal ghost smear, and zero chromatic aberration blur.

use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::gpu_types::{GpuCausalEdge, GpuStrataNode, ObservatoryUniforms};
use crate::live_bridge::{LiveBridge, MAX_EDGES, MAX_NODES};
use crate::shaders;

#[derive(Clone, Copy)]
enum BlendMode {
    Replace,
    Alpha,
    Additive,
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
        let mut guard = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
            let mut guard = state_cb.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let edges_pipeline = make_render_pipeline(
            &device,
            "causal_edges",
            &edges_mod,
            hdr_fmt,
            BlendMode::Additive,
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
        }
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
            self.queue
                .write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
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

        // 1. HDR 3D Astrolabe + Machined Crystalline Polyhedra + Causal Optical Waveguides
        {
            let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.001,
                            g: 0.002,
                            b: 0.004,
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

            // 1a. Precision machined titanium-obsidian astrolabe stage & FSRS-7 horizon rings
            hdr_pass.set_pipeline(&self.sky_pipeline);
            hdr_pass.set_bind_group(0, &self.sky_bg, &[]);
            hdr_pass.draw(0..3, 0..1);

            // 1b. Real Strata crystalline polyhedra + 45-degree diamond Vernier reticles (0 when empty!)
            if n_nodes > 0 {
                hdr_pass.set_pipeline(&self.strata_pipeline);
                hdr_pass.set_bind_group(0, &self.strata_bg, &[]);
                hdr_pass.draw(0..42, 0..n_nodes);
            }

            // 1c. Real causal optical waveguide ribbons with directional chevrons (0 when empty!)
            if n_edges > 0 && n_nodes > 0 {
                hdr_pass.set_pipeline(&self.edges_pipeline);
                hdr_pass.set_bind_group(0, &self.edges_bg, &[]);
                hdr_pass.draw(0..6, 0..n_edges);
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
        BlendMode::Additive => Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        }),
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
    reason = "unit and headless Vulkan GPU integration test assertions"
)]
mod tests {
    use super::*;
    use crate::gpu_types::{
        EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK, NODE_KIND_DIRECTIVE,
        NODE_KIND_INTERCEPT, NODE_KIND_MEMORY,
    };
    use crate::live_bridge::{invert_mat4, mul4};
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
    fn inverse_view_proj_roundtrips_and_camera_never_auto_rotates() {
        let mut bridge = LiveBridge::new();
        assert_eq!(bridge.node_count(), 0);
        assert_eq!(bridge.edge_count(), 0);
        assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);

        bridge.set_camera_orbit(0.65, 0.38, 6.4);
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
    fn ray_picking_projection_and_critically_damped_focus_glide() {
        let mut bridge = LiveBridge::new();
        bridge.update_viewport(1440, 900, 0.016);
        assert_eq!(bridge.pick_node_at_ndc(0.0, 0.0), -1);

        let i0 = bridge.upsert_strata_node(0x1010_2020, 0xAAAA_BBBB, 42.0, 0.96, NODE_KIND_DIRECTIVE, 1, false);
        let i1 = bridge.upsert_strata_node(0x3030_4040, 0xCCCC_DDDD, 8.5, 0.88, NODE_KIND_MEMORY, 0, false);
        let i2 = bridge.upsert_strata_node(0x5050_6060, 0xEEEE_FFFF, 1.1, 0.62, NODE_KIND_MEMORY, 0, false);
        assert_eq!((i0, i1, i2), (0, 1, 2));

        bridge.set_strata_edges(&[0, 1, 0, 1000, 1, 2, 1, 850]);
        assert_eq!(bridge.edge_count(), 2);
        bridge.solve_strata_layout(64);
        bridge.update_viewport(1440, 900, 0.016);

        let t0 = std::time::Instant::now();
        for idx in 0..3_u32 {
            let proj = bridge.project_node_to_ndc(idx);
            assert_eq!(proj[3], 1.0, "node {idx} should be visible in viewport: {proj:?}");
            let picked = bridge.pick_node_at_ndc(proj[0], proj[1]);
            assert_eq!(picked, idx as i32, "projected NDC center must pick node {idx}");
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / 3.0;
        assert!(elapsed_us < 50.0, "ray pick took {elapsed_us:.2} us");

        assert_eq!(bridge.node_uid_lo(0), 0x1010_2020);
        assert_eq!(bridge.node_uid_hi(0), 0xAAAA_BBBB);

        bridge.set_hovered_node(1);
        bridge.set_selected_node(2);
        assert_eq!(bridge.uniforms().counts[2], 2);
        assert_eq!(bridge.uniforms().counts[3], 3);

        // Focus glide onto node 2
        let target_pos = bridge.nodes()[2].pos_stability;
        bridge.focus_on_node(2);
        for _ in 0..80 {
            bridge.step(0.016);
        }
        let ct = bridge.uniforms().camera_target;
        assert!((ct[0] - target_pos[0]).abs() < 0.02);
        assert!((ct[1] - target_pos[1]).abs() < 0.02);
        assert!((ct[2] - target_pos[2]).abs() < 0.02);

        bridge.clear_strata_graph();
        assert_eq!(bridge.node_count(), 0);
        assert_eq!(bridge.edge_count(), 0);
    }

    #[test]
    fn live_telemetry_ingestion_wires_intercept_shards_commits_and_passports() {
        let mut bridge = LiveBridge::new();

        // Hydrate a constitutional directive rule OP-004
        let rule_hash = fnv1a_64(b"OP-004");
        let r_idx = bridge.upsert_strata_node(
            (rule_hash & 0xFFFF_FFFF) as u32,
            (rule_hash >> 32) as u32,
            30.0,
            0.99,
            NODE_KIND_DIRECTIVE,
            1,
            false,
        );
        assert_eq!(r_idx, 0);
        bridge.solve_strata_layout(24);

        // 1. OperatorPreToolUse(BLOCK) targeting a new resource -> spawns kind=2 shard at r=3.2 + block edge!
        let mut block_p: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        block_p.runtime_id = RuntimeKind::ClaudeCode as u8;
        block_p.verdict = GateVerdict::Block as u8;
        block_p.block_reason = BlockReason::VestigeRules as u8;
        block_p.latency_us = 410;
        block_p.tool_name_hash = fnv1a_64(b"Bash");
        block_p.target_resource_id = fnv1a_64(b"git push --force origin main");
        block_p.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_p.tool_label) as u8;
        block_p.set_rule_id("OP-004");
        assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &block_p).as_bytes()));

        assert_eq!(bridge.node_count(), 2);
        assert_eq!(bridge.nodes()[1].node_kind(), NODE_KIND_INTERCEPT);
        let intercept_r =
            (bridge.nodes()[1].pos_stability[0].powi(2) + bridge.nodes()[1].pos_stability[2].powi(2)).sqrt();
        assert!((intercept_r - 3.2).abs() < 0.05);
        assert_eq!(bridge.edge_count(), 1);
        assert_eq!(bridge.edges()[0].edge_kind, EDGE_KIND_CONTRADICTS_BLOCK);
        assert!(bridge.edges()[0].pulse() > 0.9);

        // 2. RsbHydration matching rule_hash surges hit_energy and incident edge
        let rsb = RsbHydrationPayload {
            query_anchor: [65_536, 0, 0, 0],
            candidate_count: 16,
            winning_count: 1,
            winning_node_ids: [rule_hash, 0, 0, 0],
            fsrs_stability_deltas: [65_536, 0, 0, 0],
            retroactive_salience_boost: 65_536,
            _pad: 0,
            query_hash: 0x1234,
        };
        assert!(bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(2, 200, &rsb).as_bytes()));
        assert!(bridge.nodes()[0].visual_state[1] > 0.95);

        // 3. StrataCommit seals and flares a newly saved memory node
        let mem_uid = 0xCAFE_BABE_1234_5678_u64;
        bridge.upsert_strata_node(
            (mem_uid & 0xFFFF_FFFF) as u32,
            (mem_uid >> 32) as u32,
            4.0,
            0.92,
            NODE_KIND_MEMORY,
            0,
            true,
        );
        let mut commit_p: StrataCommitPayload = bytemuck::Zeroable::zeroed();
        commit_p.parent_count = 1;
        commit_p.parent_edge_ids[0] = mem_uid;
        assert!(
            bridge.ingest_bytes(TelemetryFrame::from_strata_commit(3, 300, &commit_p).as_bytes())
        );
        let mem_idx = bridge
            .find_node_by_uid((mem_uid & 0xFFFF_FFFF) as u32, (mem_uid >> 32) as u32)
            .unwrap();
        assert!(bridge.nodes()[mem_idx].is_sealed());
        assert!(bridge.nodes()[mem_idx].visual_state[0] > 0.95);
        assert!(bridge.uniforms().energy_flux[3] > 0.95);

        // 4. PassportLifecycle(Fork) connects edge_kind == 3 (PassportFork)
        let mut pass_p: PassportLifecyclePayload = bytemuck::Zeroable::zeroed();
        pass_p.lifecycle_kind = PassportEventKind::Fork as u8;
        pass_p.parent_branch_id = mem_uid;
        pass_p.branch_id = 0x7777_8888_9999_AAAA;
        assert!(
            bridge.ingest_bytes(
                TelemetryFrame::from_passport_lifecycle(4, 400, &pass_p).as_bytes()
            )
        );
        assert!(
            bridge
                .edges()
                .iter()
                .any(|e| e.edge_kind == EDGE_KIND_PASSPORT_FORK)
        );

        let mut triggers = [0.0_f32; 16];
        let trig_n = bridge.drain_audio_triggers(&mut triggers);
        assert_eq!(trig_n, 2);
        assert_eq!(triggers[0], 1.0); // gateBlock
        assert_eq!(triggers[4], 2.0); // rsbHydration
    }

    #[test]
    fn vulkan_executes_bespoke_slang_pipelines_and_cubecl_kernel() {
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
                label: Some("headless-vulkan-test"),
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

        // Phase A: Render empty idle astrolabe (0 nodes, 0 edges) across two time steps
        let mut bridge = LiveBridge::new();
        bridge.update_viewport(w, h, 0.016);
        core.render_to_view(&out_view, &bridge, w, h);
        let idle_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

        bridge.step(0.50);
        bridge.update_viewport(w, h, 0.50);
        core.render_to_view(&out_view, &bridge, w, h);
        let idle_rgba_later = readback_rgba(&device, &queue, &out_tex, w, h);

        // 100% calm precision instrument when idle: zero animated screensaver drift!
        assert_eq!(
            idle_rgba, idle_rgba_later,
            "idle empty observatory must be 100% calm with zero screensaver motion"
        );
        // Upper sky hemisphere above horizon must contain zero fake floating crystals
        let upper_rows_bytes = ((h * 38 / 100) * w * 4) as usize;
        let upper_lit = idle_rgba[..upper_rows_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 32 || px[1] > 40 || px[2] > 60)
            .count();
        assert_eq!(upper_lit, 0, "idle sky must have zero fake floating nodes");

        let idle_engraved_rings = idle_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[2] > 45)
            .count();
        assert!(
            idle_engraved_rings > 200,
            "idle astrolabe must render engraved FSRS-7 horizon rings and Vernier ticks"
        );

        // Phase B: Hydrate real Strata nodes + causal edges + live Operator block impulse
        for k in 0..8_u32 {
            let kind = if k == 0 {
                NODE_KIND_DIRECTIVE
            } else {
                NODE_KIND_MEMORY
            };
            bridge.upsert_strata_node(
                0xA000 + k * 97,
                0xB000 + k,
                24.0 / (k as f32 + 1.0),
                0.95 - (k as f32) * 0.08,
                kind,
                u32::from(k % 2 == 0),
                false,
            );
        }
        bridge.set_strata_edges(&[
            0, 1, 0, 1000, 0, 2, 0, 1000, 1, 3, 1, 900, 2, 4, 0, 950, 3, 5, 0, 850, 4, 6, 3, 1000,
            5, 7, 2, 1000,
        ]);
        bridge.solve_strata_layout(48);
        bridge.set_selected_node(0);

        let mut block_p: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        block_p.runtime_id = RuntimeKind::Codex as u8;
        block_p.verdict = GateVerdict::Block as u8;
        block_p.latency_us = 310;
        block_p.target_resource_id = fnv1a_64(b"rm -rf /");
        block_p.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_p.tool_label) as u8;
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &block_p).as_bytes());

        bridge.step(0.016);
        bridge.update_viewport(w, h, 0.016);
        core.render_to_view(&out_view, &bridge, w, h);

        let active_rgba = readback_rgba(&device, &queue, &out_tex, w, h);
        let changed_pixels = active_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(idle_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 20 || a[1].abs_diff(b[1]) > 20 || a[2].abs_diff(b[2]) > 20
            })
            .count();
        assert!(
            changed_pixels > 800,
            "populated observatory must render bright crystals, edges, and shockwaves (changed={changed_pixels})"
        );
        if let Ok(ppm_path) = std::env::var("OBSERVATORY_DUMP_PPM") {
            use std::io::Write;
            let mut f = std::fs::File::create(ppm_path).unwrap();
            writeln!(f, "P6
{w} {h}
255").unwrap();
            for px in active_rgba.as_chunks::<4>().0 {
                f.write_all(&px[..3]).unwrap();
            }
        }

        // Phase C: Exercise CubeCL parallel WgpuRuntime repulsion kernel on headless Vulkan
        {
            use crate::cubecl_kernels::gpu_cube_kernel::cubecl_strata_repulsion_step;
            use cubecl::prelude::*;
            use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

            let c_dev = WgpuDevice::DefaultDevice;
            let client = WgpuRuntime::client(&c_dev);
            let input_floats: [f32; 16] = [
                1.2, 0.1, 0.0, 1.2, -1.2, -0.1, 0.2, 1.2, 0.0, 0.2, 2.4, 2.4, 0.3, -0.2, -3.0, 3.0,
            ];
            let in_handle = client.create_from_slice(bytemuck::cast_slice(&input_floats));
            let out_handle = client.empty(size_of_val(&input_floats));

            unsafe_free_cubecl_launch(&client, &in_handle, &out_handle, 4);

            let bytes = client.read_one(out_handle);
            let out_floats: &[f32] = bytemuck::cast_slice(&bytes);
            assert_eq!(out_floats.len(), 16);
            assert!(out_floats.iter().all(|v| v.is_finite()));
            let _ = cubecl_strata_repulsion_step::launch::<WgpuRuntime>;
        }
    }

    fn unsafe_free_cubecl_launch(
        client: &cubecl::prelude::ComputeClient<cubecl::wgpu::WgpuRuntime>,
        in_handle: &cubecl::server::Handle,
        out_handle: &cubecl::server::Handle,
        n: usize,
    ) {
        use crate::cubecl_kernels::gpu_cube_kernel::cubecl_strata_repulsion_step;
        use cubecl::prelude::*;
        let shape = [n * 4];
        let strides = [1_usize];
        let in_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
            handle: in_handle,
            strides: &strides,
            shape: &shape,
            elem_size: size_of::<f32>(),
            runtime: std::marker::PhantomData,
        };
        let out_ref = TensorHandleRef::<cubecl::wgpu::WgpuRuntime> {
            handle: out_handle,
            strides: &strides,
            shape: &shape,
            elem_size: size_of::<f32>(),
            runtime: std::marker::PhantomData,
        };
        cubecl_strata_repulsion_step::launch::<cubecl::wgpu::WgpuRuntime>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(16),
            in_ref.as_array_arg(1),
            out_ref.as_array_arg(1),
            ScalarArg::new(n),
            ScalarArg::new(0.05_f32),
        )
        .unwrap();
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
