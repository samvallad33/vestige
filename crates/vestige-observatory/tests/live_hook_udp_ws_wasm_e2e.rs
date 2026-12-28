#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "Gate 10 live hook UDP -> WS -> WASM LiveBridge and WGSL shader validation integration tests"
)]

use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytemuck::Zeroable;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use vestige_observatory::gpu_types::{
    EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK, NODE_KIND_DIRECTIVE,
    NODE_KIND_INTERCEPT, NODE_KIND_MEMORY, NODE_KIND_PASSPORT,
};
use vestige_observatory::live_bridge::{LiveBridge, decode_frame_summary};
use vestige_observatory::renderer::{ObservatoryGpuCore, aligned_bytes_per_row};
use vestige_observatory::shaders;
use vestige_telemetry::{
    BlockReason, EventKind, GateVerdict, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
    PassportEventKind, PassportLifecyclePayload, RsbHydrationPayload, RuntimeKind,
    TELEMETRY_FRAME_BYTES, TELEMETRY_MAGIC, TELEMETRY_VERSION, TelemetryFrame, copy_truncated_utf8,
    encode_hex_32, fnv1a_64, q16_from_int,
};

#[path = "live_hook_udp_ws_wasm_e2e/udp_progression.rs"]
mod udp_progression;

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_source_files(&path, out);
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext, "rs" | "ts" | "js" | "svelte" | "wgsl" | "slang")
        {
            out.push(path);
        }
    }
}

fn udp_roundtrip_frame(tx: &UdpSocket, rx: &UdpSocket, frame: &TelemetryFrame) -> [u8; 256] {
    let wire = frame.as_bytes();
    assert_eq!(wire.len(), TELEMETRY_FRAME_BYTES);
    let sent = tx.send(wire).expect("UDP send 256B TelemetryFrame");
    assert_eq!(sent, TELEMETRY_FRAME_BYTES);

    let mut recv_buf = [0_u8; 512];
    let (n, _peer) = rx
        .recv_from(&mut recv_buf)
        .expect("UDP recv 256B TelemetryFrame");
    assert_eq!(
        n, TELEMETRY_FRAME_BYTES,
        "wire datagram must be fixed 256-byte TelemetryFrame"
    );
    let mut exact = [0_u8; TELEMETRY_FRAME_BYTES];
    exact.copy_from_slice(&recv_buf[..TELEMETRY_FRAME_BYTES]);
    exact
}

#[test]
fn gate10_zero_mock_idle_honesty_and_source_hygiene() {
    // 1. Brand-new LiveBridge starts 100% calm and empty: zero fake nodes, zero fake edges,
    //    zero synthetic hashes, zero artificial pulse flux.
    let mut bridge = LiveBridge::new();
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.nodes().len(), 0);
    assert_eq!(bridge.edges().len(), 0);
    assert_eq!(bridge.nodes_bytes(), &[] as &[u8]);
    assert_eq!(bridge.edges_bytes(), &[] as &[u8]);
    assert_eq!(bridge.pass_count(), 0);
    assert_eq!(bridge.block_count(), 0);
    assert_eq!(bridge.passport_count(), 0);
    assert_eq!(bridge.commit_count(), 0);
    assert_eq!(bridge.events_dropped(), 0);
    assert_eq!(bridge.ring_frame_count(), 0);
    assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(bridge.uniforms().counts, [0, 0, 0, 0]);

    // Stepping an idle LiveBridge must never synthesize background demo nodes or motion flux.
    for _ in 0..10 {
        bridge.step(0.05);
    }
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.edge_count(), 0);
    assert_eq!(bridge.uniforms().energy_flux, [0.0, 0.0, 0.0, 0.0]);

    // 2. Legacy 64-byte packets, truncated packets, oversized packets, and bad headers are rejected.
    let mut legacy_64 = [0_u8; 64];
    legacy_64[0..4].copy_from_slice(&TELEMETRY_MAGIC);
    legacy_64[4] = TELEMETRY_VERSION;
    legacy_64[5] = EventKind::OperatorPreToolUse as u8;
    assert!(!bridge.ingest_bytes(&[]));
    assert!(!bridge.ingest_bytes(&legacy_64));
    assert!(decode_frame_summary(&legacy_64).is_none());
    assert!(!bridge.ingest_bytes(&[0_u8; 255]));
    assert!(!bridge.ingest_bytes(&[0_u8; 257]));

    let mut bad_magic = [0_u8; TELEMETRY_FRAME_BYTES];
    bad_magic[0..4].copy_from_slice(b"FAKE");
    bad_magic[4] = TELEMETRY_VERSION;
    assert!(!bridge.ingest_bytes(&bad_magic));
    assert!(decode_frame_summary(&bad_magic).is_none());

    let mut bad_version = [0_u8; TELEMETRY_FRAME_BYTES];
    bad_version[0..4].copy_from_slice(&TELEMETRY_MAGIC);
    bad_version[4] = 99;
    assert!(!bridge.ingest_bytes(&bad_version));
    assert_eq!(bridge.node_count(), 0);
    assert_eq!(bridge.ring_frame_count(), 0);

    // 3. Static hygiene scan across owned Observatory & Dashboard sources:
    //    zero synthetic hash prefixes, zero burst simulators, zero scan-suppression comments, zero 64B checks.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let scan_roots = [
        manifest_dir.join("src"),
        repo_root.join("apps/dashboard/src"),
    ];
    let mut files = Vec::new();
    for root in &scan_roots {
        collect_source_files(root, &mut files);
    }
    assert!(
        !files.is_empty(),
        "expected observatory and dashboard source files to exist"
    );

    let forbidden_markers = [
        ["strata", "-sim-"].concat(),
        ["simulate", "Burst"].concat(),
        ["// ", "hardcode", "-scan:"].concat(),
        ["byteLength", " !== 64"].concat(),
        ["byteLength", "!==64"].concat(),
    ];

    for path in &files {
        let Ok(contents) = std::fs::read_to_string(path) else {
            continue;
        };
        for needle in &forbidden_markers {
            assert!(
                !contents.contains(needle),
                "forbidden mock/legacy marker `{needle}` found in {}",
                path.display()
            );
        }
    }
}

#[test]
fn gate10_all_observatory_wgsl_shaders_parse_and_validate_via_naga_and_headless_wgpu() {
    type ExpectedEntries = &'static [(&'static str, naga::ShaderStage)];
    let shader_suite: [(&str, &str, ExpectedEntries); 4] = [
        (
            "environment_sky.wgsl",
            shaders::ENVIRONMENT_SKY_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "strata_chladni.wgsl",
            shaders::STRATA_CHLADNI_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "causal_edges.wgsl",
            shaders::CAUSAL_EDGES_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
        (
            "tonemap.wgsl",
            shaders::TONEMAP_WGSL,
            &[
                ("vs_main", naga::ShaderStage::Vertex),
                ("fs_main", naga::ShaderStage::Fragment),
            ],
        ),
    ];

    // 1. Unconditional deterministic WGSL AST parse + full Naga IR validation (never skipped!)
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    for (name, wgsl_src, expected_entries) in shader_suite {
        assert!(
            !wgsl_src.trim().is_empty(),
            "shader `{name}` must not be empty"
        );
        let module = wgsl::parse_str(wgsl_src).unwrap_or_else(|err| {
            panic!(
                "WGSL parse failed for `{name}`:\n{}",
                err.emit_to_string(wgsl_src)
            )
        });
        validator.reset();
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "Naga WGSL validation failed for `{name}`:\n{}",
                err.emit_to_string(wgsl_src)
            )
        });
        for &(ep_name, stage) in expected_entries {
            assert!(
                module
                    .entry_points
                    .iter()
                    .any(|ep| ep.name == ep_name && ep.stage == stage),
                "shader `{name}` missing required {stage:?} entry point `{ep_name}`"
            );
        }
    }

    // 2. Also exercise full wgpu pipeline compilation & offscreen render pass when a Vulkan/GL adapter is present
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let Some(adapter) = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok() else {
        return;
    };

    let limits = wgpu::Limits::default()
        .using_resolution(adapter.limits())
        .using_alignment(adapter.limits());
    let (device, queue) = block_on_future(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gate10-headless-wgpu"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .expect("request headless wgpu device");

    let w = 320_u32;
    let h = 192_u32;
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
        label: Some("gate10_out"),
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

    let mut bridge = LiveBridge::new();
    let mut pre = OperatorPreToolUsePayload::zeroed();
    pre.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre.verdict = GateVerdict::Pass as u8;
    pre.target_resource_id = 0x1234_5678_9ABC_DEF0;
    pre.tool_label_len = copy_truncated_utf8(b"Read", &mut pre.tool_label) as u8;
    pre.session_hash = 0x42;
    assert!(bridge.ingest_bytes(TelemetryFrame::from_pre_tool_use(1, 100, &pre).as_bytes()));
    bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &bridge, w, h);

    let bytes_per_row = aligned_bytes_per_row(w);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gate10_rb"),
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
    let mapped = slice.get_mapped_range();
    assert!(
        mapped.iter().any(|&b| b > 0),
        "headless offscreen render pass must emit non-zero RGBA pixels"
    );
    drop(mapped);
    readback.unmap();
}

fn block_on_future<F: std::future::Future>(fut: F) -> F::Output {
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
