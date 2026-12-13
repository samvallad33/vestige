//! `vestige-observatory`: Rust `wgpu` + `CubeCL` (`wasm32`) GPU host.
//!
//! Zero Three.js, zero TS WebGPU pipelines, zero per-frame heap allocations in
//! `live_bridge`, 100% Slang-compiled WGSL shaders (render, compute, and HDR post-chain),
//! and CubeCL compute physics (`strata_layout`, `causal_physarum`, `field_reaction_diffusion`).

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
pub mod live_bridge;
pub mod pty_quad;
pub mod renderer;

/// Compiled WGSL sources generated from `shaders/*.slang` by `build.rs` via `slangc -target wgsl`.
pub mod shaders {
    pub const ENVIRONMENT_SKY_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/environment_sky.wgsl"));
    pub const SIM_GRAY_SCOTT_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/sim_gray_scott.wgsl"));
    pub const SIM_PHYSARUM_DECAY_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/sim_physarum_decay.wgsl"));
    pub const SIM_PHYSARUM_AGENTS_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/sim_physarum_agents.wgsl"));
    pub const PHYSARUM_FLOW_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/physarum_flow.wgsl"));
    pub const GUARD_KERR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/guard_kerr.wgsl"));
    pub const FIELD_FERROFLUID_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/field_ferrofluid.wgsl"));
    pub const STRATA_CHLADNI_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/strata_chladni.wgsl"));
    pub const CAUSAL_EDGES_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/causal_edges.wgsl"));
    pub const LEDGER_HELIX_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/ledger_helix.wgsl"));
    pub const PTY_QUAD_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/pty_quad.wgsl"));
    pub const PERSISTENCE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/persistence.wgsl"));
    pub const BLOOM_DOWNSAMPLE_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/bloom_downsample.wgsl"));
    pub const BLOOM_UPSAMPLE_WGSL: &str =
        include_str!(concat!(env!("OUT_DIR"), "/bloom_upsample.wgsl"));
    pub const TONEMAP_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/tonemap.wgsl"));
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;

    use crate::live_bridge::LiveBridge;
    use crate::pty_quad::PtyQuadBuffer;
    use crate::renderer::{ObservatoryOffscreenRenderer, ObservatoryRenderer};

    thread_local! {
        static BRIDGE: RefCell<LiveBridge> = RefCell::new(LiveBridge::new());
        static PTY: RefCell<PtyQuadBuffer> = RefCell::new(PtyQuadBuffer::new());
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
        // Reuse existing headless WebGPU device across SPA sector navigations if already initialized!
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
        BRIDGE.with(|b| {
            let mut bridge = b.borrow_mut();
            let ok = bridge.ingest_bytes(bytes);
            if ok {
                PTY.with(|p| {
                    bridge.feed_pty(&mut p.borrow_mut());
                });
            }
            ok
        })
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
                    PTY.with(|p| {
                        renderer.render_frame(&bridge, &mut p.borrow_mut(), width, height);
                    });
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
                PTY.with(|p| Ok::<_, JsValue>(off.submit_frame(&bridge, &mut p.borrow_mut(), width, height)))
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
