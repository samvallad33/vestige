//! `wgpu` 2100 HDR + Compute rendering pipeline driven 100% by Slang-compiled WGSL shaders.
//!
//! Per-frame GPU execution graph:
//! 1. **Compute Physics**:
//!    - `sim_gray_scott.slang`: `128x128` ping-pong Gray-Scott reaction-diffusion.
//!    - `sim_physarum_decay.slang` + `sim_physarum_agents.slang`: `16,384` 12-species 3D Physarum
//!      mycelium swarm + `256x256` atomic pheromone field.
//! 2. **HDR 3D Scene Pass** (`Rgba16Float` + `Depth32Float`):
//!    - `environment_sky.slang` (full-bleed 3D cyber-nebula, lensed starfield, H^3 hyperbolic dome)
//!    - `guard_kerr.slang` (unlocked 3D `a=0.999` Kerr black hole + 32-band Sellmeier shockwaves)
//!    - `field_ferrofluid.slang` (40x40 horizon-to-horizon liquid-metal ocean + Gray-Scott + Physarum)
//!    - `ledger_helix.slang` (towering 3D `BLAKE3` double-helix & `Ed25519` sealing pillars)
//!    - `causal_edges.slang` (3D causal plasma beams with traveling data packets)
//!    - `physarum_flow.slang` (16,384 instanced 3D bioluminescent filaments)
//!    - `strata_chladni.slang` (24-vertex 3D octahedral crystal shards + ReSTIR GI)
//!    - `pty_quad.slang` (curved world-space 3D holographic terminal visor)
//! 3. **Temporal Persistence Pass** (`persistence.slang` ping-pong HDR light trails).
//! 4. **4-Mip Dual-Kawase HDR Bloom + Anamorphic Flares** (`bloom_downsample` + `bloom_upsample`).
//! 5. **Final AgX + Chromatic Dispersion + Visor Rim + IGN Dither Composite** (`tonemap.slang`).

use std::sync::Arc;
use wgpu::util::DeviceExt;

use crate::gpu_types::{GpuPhysarumAgent, ObservatoryUniforms, PostPassParams};
use crate::live_bridge::{LiveBridge, MAX_IMPULSES, MAX_NODES};
use crate::pty_quad::{PTY_TEX_H, PTY_TEX_W, PtyQuadBuffer};
use crate::shaders;

const RD_DIM: usize = 128;
const RD_CELLS: usize = RD_DIM * RD_DIM;
const TRAIL_DIM: usize = 256;
const TRAIL_CELLS: usize = TRAIL_DIM * TRAIL_DIM;
const PHYSARUM_AGENTS: usize = 16_384;
const BLOOM_MIPS: usize = 4;

#[derive(Clone, Copy)]
enum BlendMode {
    Replace,
    Alpha,
    Additive,
}

struct ResizableTargets {
    hdr_scene_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    history_views: [wgpu::TextureView; 2],
    bloom_views: [wgpu::TextureView; BLOOM_MIPS],
    bloom_sizes: [(u32, u32); BLOOM_MIPS],
    persistence_bgs: [wgpu::BindGroup; 2],
    downsample_bgs: [[wgpu::BindGroup; BLOOM_MIPS]; 2],
    upsample_bgs: [wgpu::BindGroup; BLOOM_MIPS - 1],
    tonemap_bgs: [wgpu::BindGroup; 2],
}

pub struct ObservatoryGpuCore {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    width: u32,
    height: u32,

    uniform_buf: wgpu::Buffer,
    node_buf: wgpu::Buffer,
    impulse_buf: wgpu::Buffer,

    downsample_param_bufs: [wgpu::Buffer; BLOOM_MIPS],
    upsample_param_bufs: [wgpu::Buffer; BLOOM_MIPS - 1],

    pty_tex: wgpu::Texture,
    sampler: wgpu::Sampler,

    // Compute pipelines & ping-pong bind groups
    rd_pipeline: wgpu::ComputePipeline,
    rd_bgs: [wgpu::BindGroup; 2],
    phys_decay_pipeline: wgpu::ComputePipeline,
    phys_decay_bgs: [wgpu::BindGroup; 2],
    phys_agents_pipeline: wgpu::ComputePipeline,
    phys_agents_bgs: [wgpu::BindGroup; 2],

    // Scene render pipelines & bind groups
    sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    guard_pipeline: wgpu::RenderPipeline,
    guard_bg: wgpu::BindGroup,
    ferro_pipeline: wgpu::RenderPipeline,
    ferro_bgs: [wgpu::BindGroup; 2],
    ledger_pipeline: wgpu::RenderPipeline,
    ledger_bg: wgpu::BindGroup,
    edges_pipeline: wgpu::RenderPipeline,
    edges_bg: wgpu::BindGroup,
    phys_flow_pipeline: wgpu::RenderPipeline,
    phys_flow_bg: wgpu::BindGroup,
    strata_pipeline: wgpu::RenderPipeline,
    strata_bg: wgpu::BindGroup,
    pty_pipeline: wgpu::RenderPipeline,
    pty_bg: wgpu::BindGroup,

    // Post-processing pipelines
    persistence_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    upsample_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,

    targets: ResizableTargets,
    ping_pong: usize,
}


#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code, reason = "used on wasm32 WebGPU target"))]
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
pub struct BufferMapFuture {
    state: Arc<std::sync::Mutex<(Option<Result<(), wgpu::BufferAsyncError>>, Option<std::task::Waker>)>>,
}

#[cfg(target_arch = "wasm32")]
impl std::future::Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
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

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code, reason = "used on wasm32 WebGPU target"))]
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
        pty: &mut PtyQuadBuffer,
        width: u32,
        height: u32,
    ) -> Option<BufferMapFuture> {
        if self.mapping_active.swap(true, std::sync::atomic::Ordering::SeqCst) {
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

        self.core
            .render_to_view(&self.out_view, bridge, pty, w, h);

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
            let mut guard = state_cb.lock().unwrap_or_else(|e| e.into_inner());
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
        self.mapping_active.store(false, std::sync::atomic::Ordering::SeqCst);
        tight
    }
}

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

        let core = ObservatoryGpuCore::new(Arc::new(device), Arc::new(queue), format, width, height);
        Ok(Self {
            _instance: instance,
            surface,
            config,
            core,
        })
    }

    pub fn render_frame(
        &mut self,
        bridge: &LiveBridge,
        pty: &mut PtyQuadBuffer,
        width: u32,
        height: u32,
    ) {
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
        self.core.render_to_view(&swap_view, bridge, pty, w, h);
        output.present();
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
            size: (MAX_NODES * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let impulse_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("operator_impulses"),
            size: (MAX_IMPULSES * 32) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Seed Gray-Scott 128x128 initial mitotic Turing spots
        let rd_init = build_initial_gray_scott();
        let rd_buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rd_buf_a"),
            contents: bytemuck::cast_slice(&rd_init),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let rd_buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rd_buf_b"),
            contents: bytemuck::cast_slice(&rd_init),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // Seed 16,384 12-species 3D Physarum mycelium agents + 256x256 trail buffers
        let agents_init = build_initial_physarum_agents();
        let agents_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("physarum_agents"),
            contents: bytemuck::cast_slice(&agents_init),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let trail_zero = vec![180_u32; TRAIL_CELLS];
        let trail_buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("trail_buf_a"),
            contents: bytemuck::cast_slice(&trail_zero),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let trail_buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("trail_buf_b"),
            contents: bytemuck::cast_slice(&trail_zero),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let downsample_param_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("bloom_down_params_{i}")),
                size: size_of::<PostPassParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let upsample_param_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("bloom_up_params_{i}")),
                size: size_of::<PostPassParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let pty_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pty_quad_tex"),
            size: wgpu::Extent3d {
                width: PTY_TEX_W as u32,
                height: PTY_TEX_H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pty_view = pty_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("observatory_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Compile all 15 Slang-generated WGSL modules
        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sky_mod = mk_mod("environment_sky.slang", shaders::ENVIRONMENT_SKY_WGSL);
        let rd_mod = mk_mod("sim_gray_scott.slang", shaders::SIM_GRAY_SCOTT_WGSL);
        let phys_decay_mod = mk_mod("sim_physarum_decay.slang", shaders::SIM_PHYSARUM_DECAY_WGSL);
        let phys_agents_mod =
            mk_mod("sim_physarum_agents.slang", shaders::SIM_PHYSARUM_AGENTS_WGSL);
        let phys_flow_mod = mk_mod("physarum_flow.slang", shaders::PHYSARUM_FLOW_WGSL);
        let guard_mod = mk_mod("guard_kerr.slang", shaders::GUARD_KERR_WGSL);
        let ferro_mod = mk_mod("field_ferrofluid.slang", shaders::FIELD_FERROFLUID_WGSL);
        let strata_mod = mk_mod("strata_chladni.slang", shaders::STRATA_CHLADNI_WGSL);
        let edges_mod = mk_mod("causal_edges.slang", shaders::CAUSAL_EDGES_WGSL);
        let ledger_mod = mk_mod("ledger_helix.slang", shaders::LEDGER_HELIX_WGSL);
        let pty_mod = mk_mod("pty_quad.slang", shaders::PTY_QUAD_WGSL);
        let persistence_mod = mk_mod("persistence.slang", shaders::PERSISTENCE_WGSL);
        let down_mod = mk_mod("bloom_downsample.slang", shaders::BLOOM_DOWNSAMPLE_WGSL);
        let up_mod = mk_mod("bloom_upsample.slang", shaders::BLOOM_UPSAMPLE_WGSL);
        let tonemap_mod = mk_mod("tonemap.slang", shaders::TONEMAP_WGSL);

        // Compute pipelines
        let mk_compute = |label: &str, module: &wgpu::ShaderModule| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let rd_pipeline = mk_compute("sim_gray_scott", &rd_mod);
        let phys_decay_pipeline = mk_compute("sim_physarum_decay", &phys_decay_mod);
        let phys_agents_pipeline = mk_compute("sim_physarum_agents", &phys_agents_mod);

        let rd_bgs = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rd_bg_0"),
                layout: &rd_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rd_buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rd_buf_b.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rd_bg_1"),
                layout: &rd_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rd_buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rd_buf_a.as_entire_binding() },
                ],
            }),
        ];

        let phys_decay_bgs = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phys_decay_0"),
                layout: &phys_decay_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: trail_buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_b.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phys_decay_1"),
                layout: &phys_decay_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: trail_buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_a.as_entire_binding() },
                ],
            }),
        ];

        let phys_agents_bgs = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phys_agents_0"),
                layout: &phys_agents_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: agents_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: trail_buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: node_buf.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phys_agents_1"),
                layout: &phys_agents_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: agents_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: trail_buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: node_buf.as_entire_binding() },
                ],
            }),
        ];

        // Scene render pipelines (with Depth32Float attachment!)
        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let sky_pipeline = make_render_pipeline(&device, "sky", &sky_mod, hdr_fmt, BlendMode::Replace, Some((false, wgpu::CompareFunction::Always)));
        let guard_pipeline = make_render_pipeline(&device, "guard_kerr", &guard_mod, hdr_fmt, BlendMode::Alpha, Some((false, wgpu::CompareFunction::Always)));
        let ferro_pipeline = make_render_pipeline(&device, "ferrofluid", &ferro_mod, hdr_fmt, BlendMode::Alpha, Some((true, wgpu::CompareFunction::LessEqual)));
        let strata_pipeline = make_render_pipeline(&device, "strata_chladni", &strata_mod, hdr_fmt, BlendMode::Alpha, Some((true, wgpu::CompareFunction::LessEqual)));
        let ledger_pipeline = make_render_pipeline(&device, "ledger_helix", &ledger_mod, hdr_fmt, BlendMode::Additive, Some((false, wgpu::CompareFunction::LessEqual)));
        let edges_pipeline = make_render_pipeline(&device, "causal_edges", &edges_mod, hdr_fmt, BlendMode::Additive, Some((false, wgpu::CompareFunction::LessEqual)));
        let phys_flow_pipeline = make_render_pipeline(&device, "physarum_flow", &phys_flow_mod, hdr_fmt, BlendMode::Additive, Some((false, wgpu::CompareFunction::LessEqual)));
        let pty_pipeline = make_render_pipeline(&device, "pty_quad", &pty_mod, hdr_fmt, BlendMode::Alpha, Some((false, wgpu::CompareFunction::LessEqual)));

        // Post-processing pipelines (no depth attachment)
        let persistence_pipeline = make_render_pipeline(&device, "persistence", &persistence_mod, hdr_fmt, BlendMode::Replace, None);
        let downsample_pipeline = make_render_pipeline(&device, "bloom_downsample", &down_mod, hdr_fmt, BlendMode::Replace, None);
        let upsample_pipeline = make_render_pipeline(&device, "bloom_upsample", &up_mod, hdr_fmt, BlendMode::Additive, None);
        let tonemap_pipeline = make_render_pipeline(&device, "tonemap", &tonemap_mod, target_format, BlendMode::Replace, None);

        // Bind groups
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &sky_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() }],
        });
        let guard_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("guard_bg"),
            layout: &guard_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: impulse_buf.as_entire_binding() },
            ],
        });
        // Note: on ping_pong = 0, compute writes into rd_buf_b and trail_buf_b, so ferrofluid reads B!
        let ferro_bgs = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ferro_bg_0"),
                layout: &ferro_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rd_buf_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_b.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ferro_bg_1"),
                layout: &ferro_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rd_buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trail_buf_a.as_entire_binding() },
                ],
            }),
        ];
        let ledger_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ledger_bg"),
            layout: &ledger_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() }],
        });
        let edges_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("edges_bg"),
            layout: &edges_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: node_buf.as_entire_binding() },
            ],
        });
        let phys_flow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phys_flow_bg"),
            layout: &phys_flow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: agents_buf.as_entire_binding() },
            ],
        });
        let strata_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_bg"),
            layout: &strata_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: node_buf.as_entire_binding() },
            ],
        });
        let pty_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pty_bg"),
            layout: &pty_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pty_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        let targets = create_resizable_targets(
            &device,
            width.max(2),
            height.max(2),
            &uniform_buf,
            &downsample_param_bufs,
            &upsample_param_bufs,
            &sampler,
            &persistence_pipeline,
            &downsample_pipeline,
            &upsample_pipeline,
            &tonemap_pipeline,
        );

        Self {
            device,
            queue,
            width: width.max(2),
            height: height.max(2),
            uniform_buf,
            node_buf,
            impulse_buf,
            downsample_param_bufs,
            upsample_param_bufs,
            pty_tex,
            sampler,
            rd_pipeline,
            rd_bgs,
            phys_decay_pipeline,
            phys_decay_bgs,
            phys_agents_pipeline,
            phys_agents_bgs,
            sky_pipeline,
            sky_bg,
            guard_pipeline,
            guard_bg,
            ferro_pipeline,
            ferro_bgs,
            ledger_pipeline,
            ledger_bg,
            edges_pipeline,
            edges_bg,
            phys_flow_pipeline,
            phys_flow_bg,
            strata_pipeline,
            strata_bg,
            pty_pipeline,
            pty_bg,
            persistence_pipeline,
            downsample_pipeline,
            upsample_pipeline,
            tonemap_pipeline,
            targets,
            ping_pong: 0,
        }
    }

    pub fn render_to_view(
        &mut self,
        swap_view: &wgpu::TextureView,
        bridge: &LiveBridge,
        pty: &mut PtyQuadBuffer,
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
                &self.downsample_param_bufs,
                &self.upsample_param_bufs,
                &self.sampler,
                &self.persistence_pipeline,
                &self.downsample_pipeline,
                &self.upsample_pipeline,
                &self.tonemap_pipeline,
            );
        }

        self.queue.write_buffer(&self.uniform_buf, 0, bridge.uniforms_bytes());
        self.queue.write_buffer(&self.node_buf, 0, bridge.nodes_bytes());
        self.queue.write_buffer(&self.impulse_buf, 0, bridge.impulses_bytes());

        // Update bloom & anamorphic flare uniform parameters for all mip stages
        let flux = bridge.uniforms().energy_flux;
        let anamorphic = 0.28 + (flux[1] + flux[2] + flux[3]) * 0.65;
        for m in 0..BLOOM_MIPS {
            let (src_w, src_h) = if m == 0 {
                (w, h)
            } else {
                self.targets.bloom_sizes[m - 1]
            };
            let p = PostPassParams {
                params: [
                    1.0 / (src_w.max(1) as f32),
                    1.0 / (src_h.max(1) as f32),
                    if m == 0 { 1.05 } else { 0.0 },
                    if m <= 1 { anamorphic } else { 0.0 },
                ],
            };
            self.queue.write_buffer(&self.downsample_param_bufs[m], 0, bytemuck::bytes_of(&p));
        }
        for u_idx in 0..(BLOOM_MIPS - 1) {
            // u_idx = 0 upsamples mip 3 -> mip 2; u_idx = 1 upsamples mip 2 -> mip 1; u_idx = 2 upsamples mip 1 -> mip 0
            let low_mip = (BLOOM_MIPS - 1) - u_idx;
            let (lw, lh) = self.targets.bloom_sizes[low_mip];
            let p = PostPassParams {
                params: [
                    1.0 / (lw.max(1) as f32),
                    1.0 / (lh.max(1) as f32),
                    1.25,
                    0.58,
                ],
            };
            self.queue.write_buffer(&self.upsample_param_bufs[u_idx], 0, bytemuck::bytes_of(&p));
        }

        if pty.dirty {
            pty.rasterize();
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.pty_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &pty.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((PTY_TEX_W * 4) as u32),
                    rows_per_image: Some(PTY_TEX_H as u32),
                },
                wgpu::Extent3d {
                    width: PTY_TEX_W as u32,
                    height: PTY_TEX_H as u32,
                    depth_or_array_layers: 1,
                },
            );
        }

        let pp = self.ping_pong;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("observatory_2100_encoder"),
            });

        // 1. Live GPU Compute Physics Pass (Gray-Scott RD + 16,384-Agent 3D Physarum Mycelium)
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compute_physics_pass"),
                timestamp_writes: None,
            });

            cpass.set_pipeline(&self.rd_pipeline);
            cpass.set_bind_group(0, &self.rd_bgs[pp], &[]);
            cpass.dispatch_workgroups(16, 16, 1);

            cpass.set_pipeline(&self.phys_decay_pipeline);
            cpass.set_bind_group(0, &self.phys_decay_bgs[pp], &[]);
            cpass.dispatch_workgroups((TRAIL_CELLS / 64) as u32, 1, 1);

            cpass.set_pipeline(&self.phys_agents_pipeline);
            cpass.set_bind_group(0, &self.phys_agents_bgs[pp], &[]);
            cpass.dispatch_workgroups((PHYSARUM_AGENTS / 64) as u32, 1, 1);
        }

        // 2. HDR 3D World Scene Pass (Rgba16Float + Depth32Float)
        {
            let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.026,
                            b: 0.065,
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

            // 2a. Full-viewport 3D Cyber-Nebula, Starfield & H^3 Poincare Dome
            hdr_pass.set_pipeline(&self.sky_pipeline);
            hdr_pass.set_bind_group(0, &self.sky_bg, &[]);
            hdr_pass.draw(0..3, 0..1);

            // 2b. Unlocked 3D Kerr Black Hole (a = 0.999) + 32-Band Sellmeier Shockwaves
            hdr_pass.set_pipeline(&self.guard_pipeline);
            hdr_pass.set_bind_group(0, &self.guard_bg, &[]);
            hdr_pass.draw(0..3, 0..1);

            // 2c. Horizon-to-Horizon Obsidian Ferrofluid & Gray-Scott Turing Ocean (96x96 cells)
            hdr_pass.set_pipeline(&self.ferro_pipeline);
            hdr_pass.set_bind_group(0, &self.ferro_bgs[pp], &[]);
            hdr_pass.draw(0..(96 * 96 * 6), 0..1);

            // 2d. Octahedral 3D Chladni Crystal Shards (24 verts per instanced node, writes depth)
            let n_nodes = bridge.node_count().max(2);
            hdr_pass.set_pipeline(&self.strata_pipeline);
            hdr_pass.set_bind_group(0, &self.strata_bg, &[]);
            hdr_pass.draw(0..24, 0..n_nodes);

            // 2e. Towering 3D BLAKE3 Merkle Double-Helix & Ed25519 Laser Pillars (additive)
            hdr_pass.set_pipeline(&self.ledger_pipeline);
            hdr_pass.set_bind_group(0, &self.ledger_bg, &[]);
            hdr_pass.draw(0..6, 0..(64 * 3));

            // 2f. 3D Causal Plasma Beams & Traveling Data Packets (additive)
            hdr_pass.set_pipeline(&self.edges_pipeline);
            hdr_pass.set_bind_group(0, &self.edges_bg, &[]);
            hdr_pass.draw(0..6, 0..(n_nodes * 2));

            // 2g. 16,384 Instanced 3D Bioluminescent Physarum Filaments (additive)
            hdr_pass.set_pipeline(&self.phys_flow_pipeline);
            hdr_pass.set_bind_group(0, &self.phys_flow_bg, &[]);
            hdr_pass.draw(0..6, 0..(PHYSARUM_AGENTS as u32));

            // 2h. Curved World-Space 3D Holographic PTY Terminal Glass
            hdr_pass.set_pipeline(&self.pty_pipeline);
            hdr_pass.set_bind_group(0, &self.pty_bg, &[]);
            hdr_pass.draw(0..(16 * 6), 0..1);
        }

        // 3. Temporal HDR Light-Trail Persistence Pass (hdr_scene + history[prev] -> history[pp])
        {
            let mut p_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_persistence_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.history_views[pp],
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
            p_pass.set_pipeline(&self.persistence_pipeline);
            p_pass.set_bind_group(0, &self.targets.persistence_bgs[pp], &[]);
            p_pass.draw(0..3, 0..1);
        }

        // 4a. 4-Mip Dual-Kawase HDR Bloom Downsample + Anamorphic Flares
        for m in 0..BLOOM_MIPS {
            let mut d_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_downsample_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_views[m],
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
            d_pass.set_pipeline(&self.downsample_pipeline);
            d_pass.set_bind_group(0, &self.targets.downsample_bgs[pp][m], &[]);
            d_pass.draw(0..3, 0..1);
        }

        // 4b. Progressive 9-Tap Tent HDR Bloom Upsample (mip3 -> mip2 -> mip1 -> mip0, additive LoadOp::Load)
        for u_idx in 0..(BLOOM_MIPS - 1) {
            let dst_mip = (BLOOM_MIPS - 2) - u_idx;
            let mut u_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_upsample_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_views[dst_mip],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            u_pass.set_pipeline(&self.upsample_pipeline);
            u_pass.set_bind_group(0, &self.targets.upsample_bgs[u_idx], &[]);
            u_pass.draw(0..3, 0..1);
        }

        // 5. Final Composite: HDR + Bloom + Chromatic Dispersion + Visor Rim + AgX + IGN Dithering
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
            tm_pass.set_bind_group(0, &self.targets.tonemap_bgs[pp], &[]);
            tm_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.ping_pong = 1 - self.ping_pong;
    }
}

#[allow(clippy::too_many_arguments, reason = "passes all offscreen HDR pipeline references")]
fn create_resizable_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    uniform_buf: &wgpu::Buffer,
    downsample_param_bufs: &[wgpu::Buffer; BLOOM_MIPS],
    upsample_param_bufs: &[wgpu::Buffer; BLOOM_MIPS - 1],
    sampler: &wgpu::Sampler,
    persistence_pipeline: &wgpu::RenderPipeline,
    downsample_pipeline: &wgpu::RenderPipeline,
    upsample_pipeline: &wgpu::RenderPipeline,
    tonemap_pipeline: &wgpu::RenderPipeline,
) -> ResizableTargets {
    let w = width.max(2);
    let h = height.max(2);

    let hdr_scene_view = create_hdr_view(device, "hdr_scene", w, h);
    let history_views = [
        create_hdr_view(device, "hdr_history_0", w, h),
        create_hdr_view(device, "hdr_history_1", w, h),
    ];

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

    let mut bloom_sizes = [(1_u32, 1_u32); BLOOM_MIPS];
    let bloom_views = std::array::from_fn(|m| {
        let mw = (w >> (m + 1)).max(1);
        let mh = (h >> (m + 1)).max(1);
        bloom_sizes[m] = (mw, mh);
        create_hdr_view(device, &format!("bloom_mip_{m}"), mw, mh)
    });

    // Persistence bind groups: pp=0 reads history[1] and writes history[0]; pp=1 reads history[0] and writes history[1]
    let persistence_bgs = [
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persistence_bg_0"),
            layout: &persistence_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_scene_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&history_views[1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        }),
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persistence_bg_1"),
            layout: &persistence_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_scene_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&history_views[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        }),
    ];

    let downsample_bgs = std::array::from_fn(|pp| {
        std::array::from_fn(|m| {
            let src_view = if m == 0 {
                &history_views[pp]
            } else {
                &bloom_views[m - 1]
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bloom_down_bg_{pp}_{m}")),
                layout: &downsample_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: downsample_param_bufs[m].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        })
    });

    let upsample_bgs = std::array::from_fn(|u_idx| {
        let low_mip = (BLOOM_MIPS - 1) - u_idx;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("bloom_up_bg_{u_idx}")),
            layout: &upsample_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: upsample_param_bufs[u_idx].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bloom_views[low_mip]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    });

    let tonemap_bgs = std::array::from_fn(|pp| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("tonemap_bg_{pp}")),
            layout: &tonemap_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&history_views[pp]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    });

    ResizableTargets {
        hdr_scene_view,
        depth_view,
        history_views,
        bloom_views,
        bloom_sizes,
        persistence_bgs,
        downsample_bgs,
        upsample_bgs,
        tonemap_bgs,
    }
}

fn create_hdr_view(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code, reason = "used on wasm32 WebGPU target"))]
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
                src_factor: wgpu::BlendFactor::One,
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

fn build_initial_gray_scott() -> Vec<[f32; 2]> {
    let mut cells = vec![[1.0_f32, 0.0_f32]; RD_CELLS];
    // Seed 16 mitotic spots around a golden spiral so organic Turing ridges bloom immediately
    for k in 0..16 {
        let ang = (k as f32) * 2.399_963;
        let rad = 10.0 + (k as f32) * 2.8;
        let cx = ((64.0 + ang.cos() * rad) as isize).clamp(4, 123);
        let cy = ((64.0 + ang.sin() * rad) as isize).clamp(4, 123);
        for dy in -3..=3 {
            for dx in -3..=3 {
                let idx = ((cy + dy) as usize) * RD_DIM + ((cx + dx) as usize);
                cells[idx] = [0.50, 0.28];
            }
        }
    }
    cells
}

fn build_initial_physarum_agents() -> Vec<GpuPhysarumAgent> {
    let mut agents = Vec::with_capacity(PHYSARUM_AGENTS);
    for i in 0..PHYSARUM_AGENTS {
        let fi = i as f32;
        let species = (i % 12) as f32;
        let ang = fi * 2.399_963;
        let r = 1.2 + ((fi / (PHYSARUM_AGENTS as f32)).sqrt()) * 13.2;
        let x = ang.cos() * r;
        let z = ang.sin() * r;
        let y = (r * 0.45 + species).sin() * 0.65 - 0.55;
        let heading = ang + std::f32::consts::FRAC_PI_2;
        agents.push(GpuPhysarumAgent {
            pos_heading: [x, y, z, heading],
            vel_species: [heading.cos() * 2.0, 0.0, heading.sin() * 2.0, species],
        });
    }
    agents
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_bridge::{invert_mat4, mul4};
    use vestige_telemetry::{
        BlockReason, GateVerdict, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
        RsbHydrationPayload, RuntimeKind, StrataCommitPayload, TelemetryFrame, copy_truncated_utf8,
        fnv1a_64,
    };

    #[test]
    fn naga_validates_all_15_slang_generated_wgsl_under_strict_webgpu() {
        let modules = [
            ("environment_sky", shaders::ENVIRONMENT_SKY_WGSL),
            ("sim_gray_scott", shaders::SIM_GRAY_SCOTT_WGSL),
            ("sim_physarum_decay", shaders::SIM_PHYSARUM_DECAY_WGSL),
            ("sim_physarum_agents", shaders::SIM_PHYSARUM_AGENTS_WGSL),
            ("physarum_flow", shaders::PHYSARUM_FLOW_WGSL),
            ("guard_kerr", shaders::GUARD_KERR_WGSL),
            ("field_ferrofluid", shaders::FIELD_FERROFLUID_WGSL),
            ("strata_chladni", shaders::STRATA_CHLADNI_WGSL),
            ("causal_edges", shaders::CAUSAL_EDGES_WGSL),
            ("ledger_helix", shaders::LEDGER_HELIX_WGSL),
            ("pty_quad", shaders::PTY_QUAD_WGSL),
            ("persistence", shaders::PERSISTENCE_WGSL),
            ("bloom_downsample", shaders::BLOOM_DOWNSAMPLE_WGSL),
            ("bloom_upsample", shaders::BLOOM_UPSAMPLE_WGSL),
            ("tonemap", shaders::TONEMAP_WGSL),
        ];
        for (name, wgsl) in modules {
            let parsed = wgpu::naga::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("naga failed to parse {name}.wgsl: {e:?}"));
            // Validate strictly with empty capabilities (baseline WebGPU spec!)
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            );
            validator
                .validate(&parsed)
                .unwrap_or_else(|e| panic!("strict WebGPU naga validation failed for {name}.wgsl: {e:?}"));
        }
    }

    #[test]
    fn inverse_view_proj_roundtrips_to_identity() {
        let mut bridge = LiveBridge::new();
        bridge.set_camera_orbit(0.72, -0.41, 6.4);
        bridge.step(0.016);
        bridge.update_viewport(1440, 900, 0.016);

        let vp = bridge.uniforms().view_proj;
        let inv = invert_mat4(vp);
        let prod = mul4(vp, inv);

        for c in 0..4 {
            for r in 0..4 {
                let expected = if c == r { 1.0 } else { 0.0 };
                assert!(
                    (prod[c][r] - expected).abs() < 1e-3,
                    "M * inv(M) mismatch at [{c}][{r}]: got {}, expected {expected}",
                    prod[c][r]
                );
            }
        }
    }

    #[test]
    fn live_bridge_and_sector_morph_and_audio_smoke() {
        let mut bridge = LiveBridge::new();
        let mut pty = PtyQuadBuffer::new();

        // 1. RsbHydration
        let rsb = RsbHydrationPayload {
            query_anchor: [65_536, 0, -65_536, 0],
            candidate_count: 12,
            winning_count: 2,
            winning_node_ids: [101, 202, 0, 0],
            fsrs_stability_deltas: [65_536, 98_304, 0, 0],
            retroactive_salience_boost: 81_920,
            _pad: 0,
            query_hash: 0xdead_beef,
        };
        assert!(bridge.ingest_bytes(TelemetryFrame::from_rsb_hydration(1, 100, &rsb).as_bytes()));
        bridge.feed_pty(&mut pty);

        // 2. OperatorPreToolUse(PASS)
        let pre_pass: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        let mut pass_p = pre_pass;
        pass_p.runtime_id = RuntimeKind::ClaudeCode as u8;
        pass_p.verdict = GateVerdict::Pass as u8;
        pass_p.latency_us = 900;
        pass_p.tool_name_hash = fnv1a_64(b"Read");
        pass_p.tool_label_len = copy_truncated_utf8(b"Read", &mut pass_p.tool_label) as u8;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(2, 200, &pass_p).as_bytes()));

        // 3. OperatorPreToolUse(BLOCK)
        let mut block_p = pre_pass;
        block_p.runtime_id = RuntimeKind::Codex as u8;
        block_p.verdict = GateVerdict::Block as u8;
        block_p.block_reason = BlockReason::VestigeRules as u8;
        block_p.latency_us = 1100;
        block_p.tool_name_hash = fnv1a_64(b"Bash");
        block_p.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_p.tool_label) as u8;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(3, 300, &block_p).as_bytes()));
        bridge.feed_pty(&mut pty);

        // 4. OperatorPostToolUse with OSC 133 boundary
        let mut post_p: OperatorPostToolUsePayload = bytemuck::Zeroable::zeroed();
        post_p.runtime_id = RuntimeKind::ClaudeCode as u8;
        post_p.exit_code = 0;
        post_p.slice_len =
            copy_truncated_utf8(b"\x1b]133;C\x07cargo test ok", &mut post_p.stdout_diff_slice)
                as u16;
        assert!(bridge.ingest_bytes(TelemetryFrame::from_post_tool_use(4, 400, &post_p).as_bytes()));
        bridge.feed_pty(&mut pty);
        pty.rasterize();

        // 5. StrataCommit + Guard sector morph
        let mut commit_p: StrataCommitPayload = bytemuck::Zeroable::zeroed();
        commit_p.merkle_tip[..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        assert!(
            bridge.ingest_bytes(TelemetryFrame::from_strata_commit(5, 500, &commit_p).as_bytes())
        );

        bridge.set_active_sector(1); // Guard
        for _ in 0..20 {
            bridge.step(0.05);
        }
        bridge.update_viewport(1440, 900, 0.016);
        assert!(bridge.uniforms().sector_weights[1] > 0.90);

        let mut triggers = [0.0f32; 32];
        let count = bridge.drain_audio_triggers(&mut triggers);
        assert_eq!(count, 3);
        assert_eq!(triggers[0], 2.0);
        assert_eq!(triggers[4], 3.0);
        assert_eq!(triggers[8], 1.0);
    }

    #[test]
    fn vulkan_executes_all_15_slang_pipelines_and_renders_non_empty_cosmic_frame() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let Some(adapter) = futures_poll_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })).ok() else {
            return;
        };

        let limits = wgpu::Limits::default()
            .using_resolution(adapter.limits())
            .using_alignment(adapter.limits());
        let (device, queue) = futures_poll_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("headless-vulkan-test"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        })).expect("request_device");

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
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut bridge = LiveBridge::new();
        let mut pty = PtyQuadBuffer::new();
        pty.rasterize();

        let mut block_p: OperatorPreToolUsePayload = bytemuck::Zeroable::zeroed();
        block_p.runtime_id = RuntimeKind::Codex as u8;
        block_p.verdict = GateVerdict::Block as u8;
        block_p.latency_us = 380;
        block_p.tool_name_hash = fnv1a_64(b"Bash");
        block_p.tool_label_len = copy_truncated_utf8(b"Bash", &mut block_p.tool_label) as u8;
        bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &block_p).as_bytes());

        for sector in [0_u32, 1_u32, 3_u32, 5_u32] {
            bridge.set_active_sector(sector);
            for _ in 0..8 {
                bridge.step(0.04);
                bridge.update_viewport(w, h, 0.04);
                core.render_to_view(&out_view, &bridge, &mut pty, w, h);
            }

            let bytes_per_row = w * 4;
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: u64::from(bytes_per_row * h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &out_tex,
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
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            queue.submit(std::iter::once(enc.finish()));

            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::Wait);
            let data = slice.get_mapped_range();

            let mut non_black = 0_usize;
            let mut non_white = 0_usize;
            let mut corner_energy = 0_u64;
            for y in 0..h {
                for x in 0..w {
                    let off = ((y * w + x) * 4) as usize;
                    let r = data[off];
                    let g = data[off + 1];
                    let b = data[off + 2];
                    if r > 8 || g > 12 || b > 24 {
                        non_black += 1;
                    }
                    if r < 250 || g < 250 || b < 250 {
                        non_white += 1;
                    }
                    if x < 64 && y < 64 {
                        corner_energy += u64::from(r) + u64::from(g) + u64::from(b);
                    }
                }
            }
            let total_px = (w * h) as usize;
            assert!(non_black > total_px * 75 / 100, "sector {sector}: outer margins too dark ({non_black}/{total_px})");
            assert!(non_white > total_px * 80 / 100, "sector {sector}: exposure blown out ({non_white}/{total_px})");
            assert!(corner_energy > 18_000, "sector {sector}: top-left corner has dead black void ({corner_energy})");

            if std::env::var("DUMP_VULKAN_PPM").is_ok() {
                use std::io::Write;
                let path = format!("/tmp/slang_sector_{sector}.ppm");
                let mut f = std::fs::File::create(&path).unwrap();
                writeln!(f, "P6
{w} {h}
255").unwrap();
                for px in data.chunks_exact(4) {
                    f.write_all(&px[..3]).unwrap();
                }
            }
            drop(data);
            readback.unmap();
        }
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
