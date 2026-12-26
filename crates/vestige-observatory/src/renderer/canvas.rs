#[cfg(target_arch = "wasm32")]
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::live_bridge::LiveBridge;

use super::ObservatoryGpuCore;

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
