use super::*;

#[test]
fn vulkan_lavapipe_verifies_4_column_cad_workplane_focus_dimming_octilinear_pcb_and_cubecl() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..Default::default()
    });
    let Some(adapter) =
        futures_poll_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()
    else {
        return;
    };

    let limits = wgpu::Limits::default()
        .using_resolution(adapter.limits())
        .using_alignment(adapter.limits());
    let (device, queue) = futures_poll_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("headless-vulkan-wave2b-test"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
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
            0 => {
                if k == 0 {
                    NODE_KIND_DIRECTIVE
                } else {
                    NODE_KIND_MEMORY
                }
            }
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
        0,
        1,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        2,
        3,
        EDGE_KIND_CAUSAL,
        1000,
        4,
        5,
        EDGE_KIND_CAUSAL,
        1000,
        5,
        6,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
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
    let uf_px_x =
        (((unfocused_proj[0] * 0.5) + 0.5) * (w as f32)).clamp(0.0, (w - 1) as f32) as usize;
    let uf_px_y =
        (((-unfocused_proj[1] * 0.5) + 0.5) * (h as f32)).clamp(0.0, (h - 1) as f32) as usize;
    let uf_offset = (uf_px_y * (w as usize) + uf_px_x) * 4;
    let luma_before = u32::from(populated_t0[uf_offset])
        + u32::from(populated_t0[uf_offset + 1])
        + u32::from(populated_t0[uf_offset + 2]);

    bridge.set_causal_focus_uids(&[
        bridge.node_uid_lo(0),
        bridge.node_uid_hi(0),
        bridge.node_uid_lo(1),
        bridge.node_uid_hi(1),
        bridge.node_uid_lo(2),
        bridge.node_uid_hi(2),
        bridge.node_uid_lo(3),
        bridge.node_uid_hi(3),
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
    let a0_idx =
        pcb_bridge.upsert_strata_node(0x1111, 0x0001, 10.0, 0.90, NODE_KIND_MEMORY, 1, false);
    let a1_idx =
        pcb_bridge.upsert_strata_node(0x1112, 0x0001, 8.0, 0.55, NODE_KIND_DIRECTIVE, 1, false);
    let b_idx =
        pcb_bridge.upsert_strata_node(0x2222, 0x0002, 5.0, 0.90, NODE_KIND_PASSPORT, 0, false);
    let c_idx =
        pcb_bridge.upsert_strata_node(0x3333, 0x0003, 2.0, 1.00, NODE_KIND_INTERCEPT, 0, false);
    pcb_bridge.set_node_column_and_group(a0_idx as u32, 0, 10, false);
    pcb_bridge.set_node_column_and_group(a1_idx as u32, 0, 10, false);
    pcb_bridge.set_node_column_and_group(b_idx as u32, 1, 20, false);
    pcb_bridge.set_node_column_and_group(c_idx as u32, 2, 20, false);
    pcb_bridge.set_strata_edges(&[
        0,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
        2,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
    ]);
    pcb_bridge.solve_strata_layout(32);

    // First render with 0 edges at identical 2-row fan-in coordinates
    pcb_bridge.set_strata_edges(&[]);
    pcb_bridge.update_viewport(w, h, 0.016);
    core.render_to_view(&out_view, &pcb_bridge, w, h);
    let no_edge_rgba = readback_rgba(&device, &queue, &out_tex, w, h);

    // Re-enable fan-in 3-segment 45-degree octilinear PCB edges (`dz != 0` forces horizontal -> 45° diagonal -> horizontal bends!)
    pcb_bridge.set_strata_edges(&[
        0,
        2,
        EDGE_KIND_CAUSAL,
        1000,
        1,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
        2,
        3,
        EDGE_KIND_CONTRADICTS_BLOCK,
        1000,
    ]);
    pcb_bridge.set_causal_focus_uids(&[
        0x1111, 0x0001, 0x1112, 0x0001, 0x2222, 0x0002, 0x3333, 0x0003,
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
        for (fname, buf) in [
            ("populated.ppm", &populated_t0),
            ("focused.ppm", &focused_rgba),
            ("pcb_topdown.ppm", &with_pcb_rgba),
        ] {
            let mut f = std::fs::File::create(format!("{dump_dir}/{fname}")).unwrap();
            writeln!(f, "P6\n{w} {h}\n255").unwrap();
            for px in buf.as_chunks::<4>().0 {
                f.write_all(&px[..3]).unwrap();
            }
        }
    }

    // Phase E: Explicitly verify ObservatoryGpuCore::relax_nodes_with_cubecl on 16 nodes
    let mut nodes_copy = bridge.nodes().to_vec();
    assert!(core.relax_nodes_with_cubecl(&mut nodes_copy, 0.04));
    assert!(
        nodes_copy
            .iter()
            .all(|n| n.pos_stability[0].is_finite() && n.pos_stability[2].is_finite())
    );
}

pub(super) fn readback_rgba(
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

pub(super) fn futures_poll_block_on<F: std::future::Future>(fut: F) -> F::Output {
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
