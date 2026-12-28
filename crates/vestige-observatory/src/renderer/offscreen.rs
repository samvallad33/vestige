#[cfg(target_arch = "wasm32")]
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
use crate::live_bridge::LiveBridge;

use super::{ObservatoryGpuCore, aligned_bytes_per_row};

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
