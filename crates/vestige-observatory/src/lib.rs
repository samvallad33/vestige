//! `vestige-observatory`: Rust `wgpu` + `CubeCL` (`wasm32`) 2.5D Architectural Causal DAG
//! & PCB Execution Bus Engine.
//!
//! Zero Three.js, zero TS WebGPU pipelines, zero fake seeded nodes or screensaver shaders,
//! 100% Slang-compiled WGSL shaders (`environment_sky`, `strata_chladni`, `causal_edges`, `tonemap`),
//! and deterministic 4-column Sugiyama + Barycenter causal bus layout (`cubecl_kernels`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing,
    clippy::pub_underscore_fields,
    reason = "fixed-size wire/GPU ring buffers and numeric math kernels; P0 panic/unwrap/unsafe denies remain active"
)]

pub mod cubecl_kernels;
pub mod gpu_types;
pub mod hyperbolic_h3;
pub mod live_bridge;
pub mod renderer;

/// Compiled WGSL sources generated from `shaders/*.slang` by `build.rs` via `slangc -target wgsl`.
pub mod shaders {
    pub const ENVIRONMENT_SKY_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/environment_sky.wgsl"));
    pub const STRATA_CHLADNI_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/strata_chladni.wgsl"));
    pub const CAUSAL_EDGES_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/causal_edges.wgsl"));
    pub const TONEMAP_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/tonemap.wgsl"));
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_api {
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;

    use crate::live_bridge::LiveBridge;
    use crate::renderer::{ObservatoryOffscreenRenderer, ObservatoryRenderer};

    thread_local! {
        static BRIDGE: RefCell<LiveBridge> = RefCell::new(LiveBridge::new());
        static RENDERER: RefCell<Option<ObservatoryRenderer>> = const { RefCell::new(None) };
        static OFFSCREEN: RefCell<Option<ObservatoryOffscreenRenderer>> = const { RefCell::new(None) };
    }

    #[wasm_bindgen]
    pub async fn mount_observatory(canvas: web_sys::HtmlCanvasElement) -> Result<(), JsValue> {
        let renderer = ObservatoryRenderer::from_canvas(canvas)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        RENDERER.with(|r| {
            *r.borrow_mut() = Some(renderer);
        });
        Ok(())
    }

    #[wasm_bindgen]
    pub async fn mount_observatory_offscreen(width: u32, height: u32) -> Result<(), JsValue> {
        let already_mounted = OFFSCREEN.with(|o| o.borrow().is_some());
        if already_mounted {
            return Ok(());
        }
        let off = ObservatoryOffscreenRenderer::new_headless(width, height)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        OFFSCREEN.with(|o| {
            *o.borrow_mut() = Some(off);
        });
        Ok(())
    }

    #[wasm_bindgen]
    pub fn push_telemetry_frame(bytes: &[u8]) -> bool {
        BRIDGE.with(|b| b.borrow_mut().ingest_bytes(bytes))
    }

    #[wasm_bindgen]
    pub fn clear_strata_graph() {
        BRIDGE.with(|b| b.borrow_mut().clear_strata_graph());
    }

    #[wasm_bindgen]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches flat #[wasm_bindgen] FFI signature"
    )]
    pub fn upsert_strata_node(
        uid_lo: u32,
        uid_hi: u32,
        stability: f32,
        retention: f32,
        node_kind: u32,
        sealed: u32,
        is_live_birth: bool,
    ) -> i32 {
        BRIDGE.with(|b| {
            b.borrow_mut().upsert_strata_node(
                uid_lo,
                uid_hi,
                stability,
                retention,
                node_kind,
                sealed,
                is_live_birth,
            )
        })
    }

    #[wasm_bindgen]
    pub fn set_node_column_and_group(idx: u32, column: u32, group_hash: u32, suppressed: bool) {
        BRIDGE.with(|b| {
            b.borrow_mut()
                .set_node_column_and_group(idx, column, group_hash, suppressed);
        });
    }

    #[wasm_bindgen]
    pub fn set_causal_focus_uids(flat_uid_pairs: &[u32]) {
        BRIDGE.with(|b| {
            b.borrow_mut().set_causal_focus_uids(flat_uid_pairs);
        });
    }

    #[wasm_bindgen]
    pub fn mark_node_suppressed(uid_lo: u32, uid_hi: u32, suppressed: bool) {
        BRIDGE.with(|b| {
            b.borrow_mut()
                .mark_node_suppressed(uid_lo, uid_hi, suppressed);
        });
    }

    #[wasm_bindgen]
    pub fn reset_replay_state() {
        BRIDGE.with(|b| {
            b.borrow_mut().reset_replay_state();
        });
    }

    #[wasm_bindgen]
    pub fn set_top_down_plan(plan_2d: bool) {
        BRIDGE.with(|b| {
            b.borrow_mut().set_top_down_plan(plan_2d);
        });
    }

    #[wasm_bindgen]
    pub fn set_strata_edges(flat_quads: &[u32]) {
        BRIDGE.with(|b| b.borrow_mut().set_strata_edges(flat_quads));
    }

    #[wasm_bindgen]
    pub fn solve_strata_layout(iterations: u32) {
        BRIDGE.with(|b| b.borrow_mut().solve_strata_layout(iterations));
    }

    #[wasm_bindgen]
    pub fn solve_causal_layout(iterations: u32) {
        BRIDGE.with(|b| b.borrow_mut().solve_strata_layout(iterations));
    }

    #[wasm_bindgen]
    pub fn node_count() -> u32 {
        BRIDGE.with(|b| b.borrow().node_count())
    }

    #[wasm_bindgen]
    pub fn edge_count() -> u32 {
        BRIDGE.with(|b| b.borrow().edge_count())
    }

    #[wasm_bindgen]
    pub fn node_kind_at(idx: u32) -> u32 {
        BRIDGE.with(|b| b.borrow().node_kind_at(idx))
    }

    #[wasm_bindgen]
    pub fn pick_node_at_ndc(ndc_x: f32, ndc_y: f32) -> i32 {
        BRIDGE.with(|b| b.borrow().pick_node_at_ndc(ndc_x, ndc_y))
    }

    #[wasm_bindgen]
    pub fn node_uid_lo(idx: u32) -> u32 {
        BRIDGE.with(|b| b.borrow().node_uid_lo(idx))
    }

    #[wasm_bindgen]
    pub fn node_uid_hi(idx: u32) -> u32 {
        BRIDGE.with(|b| b.borrow().node_uid_hi(idx))
    }

    #[wasm_bindgen]
    pub fn project_node_to_ndc(idx: u32) -> Box<[f32]> {
        let coords = BRIDGE.with(|b| b.borrow().project_node_to_ndc(idx));
        Box::new(coords)
    }

    #[wasm_bindgen]
    pub fn set_hovered_node(idx: i32) {
        BRIDGE.with(|b| b.borrow_mut().set_hovered_node(idx));
    }

    #[wasm_bindgen]
    pub fn set_selected_node(idx: i32) {
        BRIDGE.with(|b| b.borrow_mut().set_selected_node(idx));
    }

    #[wasm_bindgen]
    pub fn focus_on_node(idx: i32) {
        BRIDGE.with(|b| b.borrow_mut().focus_on_node(idx));
    }

    #[wasm_bindgen]
    pub fn set_active_sector(sector_id: u32) {
        BRIDGE.with(|b| {
            b.borrow_mut().set_active_sector(sector_id);
        });
    }

    #[wasm_bindgen]
    pub fn set_camera_orbit(yaw: f32, pitch: f32, distance: f32) {
        BRIDGE.with(|b| {
            b.borrow_mut().set_camera_orbit(yaw, pitch, distance);
        });
    }

    #[wasm_bindgen]
    pub fn orbit_camera(delta_yaw: f32, delta_pitch: f32) {
        BRIDGE.with(|b| {
            b.borrow_mut().orbit_camera(delta_yaw, delta_pitch);
        });
    }

    #[wasm_bindgen]
    pub fn zoom_camera(delta_distance: f32) {
        BRIDGE.with(|b| {
            b.borrow_mut().zoom_camera(delta_distance);
        });
    }

    #[wasm_bindgen]
    pub fn reset_camera() {
        BRIDGE.with(|b| {
            b.borrow_mut().reset_camera();
        });
    }

    #[wasm_bindgen]
    pub fn step_and_render(dt_sec: f32, width: u32, height: u32) {
        BRIDGE.with(|b| {
            let mut bridge = b.borrow_mut();
            bridge.step(dt_sec);
            bridge.update_viewport(width, height, dt_sec);
            RENDERER.with(|r| {
                if let Some(renderer) = r.borrow_mut().as_mut() {
                    renderer.render_frame(&bridge, width, height);
                }
            });
        });
    }

    #[wasm_bindgen]
    pub async fn step_and_render_offscreen(
        dt_sec: f32,
        width: u32,
        height: u32,
    ) -> Result<js_sys::Uint8Array, JsValue> {
        let maybe_fut = BRIDGE.with(|b| {
            let mut bridge = b.borrow_mut();
            bridge.step(dt_sec);
            bridge.update_viewport(width, height, dt_sec);
            OFFSCREEN.with(|o| {
                let mut off_ref = o.borrow_mut();
                let off = off_ref
                    .as_mut()
                    .ok_or_else(|| JsValue::from_str("offscreen renderer not mounted"))?;
                Ok::<_, JsValue>(off.submit_frame(&bridge, width, height))
            })
        })?;
        let Some(map_fut) = maybe_fut else {
            return Ok(js_sys::Uint8Array::new_with_length(0));
        };

        map_fut
            .await
            .map_err(|e| JsValue::from_str(&format!("map_async failed: {e}")))?;

        let pixels = OFFSCREEN.with(|o| {
            let off_ref = o.borrow();
            let off = off_ref
                .as_ref()
                .ok_or_else(|| JsValue::from_str("offscreen renderer missing"))?;
            Ok::<Vec<u8>, JsValue>(off.finish_readback())
        })?;

        Ok(js_sys::Uint8Array::from(pixels.as_slice()))
    }

    #[wasm_bindgen]
    pub fn drain_audio_triggers(out_floats: &mut [f32]) -> usize {
        BRIDGE.with(|b| b.borrow_mut().drain_audio_triggers(out_floats))
    }

    #[wasm_bindgen]
    pub fn events_dropped_count() -> u64 {
        BRIDGE.with(|b| b.borrow().events_dropped())
    }
}
