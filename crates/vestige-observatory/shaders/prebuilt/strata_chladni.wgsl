// Prebuilt WGSL fallback mirror for `strata_chladni.slang` + `common.slang`.

struct ObservatoryUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_target: vec4<f32>,
    viewport: vec4<f32>,
    counts: vec4<u32>,
    energy_flux: vec4<f32>,
    sector_and_flags: vec4<u32>,
    focus_impulse_pos: vec4<f32>,
    sector_weights: vec4<f32>,
};

struct GpuStrataNode {
    pos_stability: vec4<f32>,
    target_retention: vec4<f32>,
    ids_flags: vec4<u32>,
    visual_state: vec4<f32>,
};

const NODE_FLAG_SEALED: u32       = 1u << 8u;
const NODE_FLAG_CAUSAL_FOCUS: u32 = 1u << 10u;
const NODE_FLAG_SUPPRESSED: u32   = 1u << 11u;
const FOCUS_MASK_ACTIVE: u32      = 1u << 16u;

struct VertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) local_pos: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) geom_meta: vec4<f32>,
    @location(4) state_a: vec4<f32>,
    @location(5) state_b: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_frame: ObservatoryUniforms;

@group(0) @binding(1)
var<storage, read> u_nodes: array<GpuStrataNode>;

fn srgb_to_linear_exact(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn srgb_u8(r: f32, g: f32, b: f32) -> vec3<f32> {
    return srgb_to_linear_exact(vec3<f32>(r / 255.0, g / 255.0, b / 255.0));
}

fn cad_slab_deck() -> vec3<f32>     { return srgb_u8(21.0, 29.0, 40.0); }
fn cad_slab_bevel() -> vec3<f32>    { return srgb_u8(43.0, 58.0, 78.0); }
fn cad_slate_muted() -> vec3<f32>   { return srgb_u8(71.0, 84.0, 103.0); }
fn cad_cyan() -> vec3<f32>          { return srgb_u8(54.0, 191.0, 250.0); }
fn cad_emerald() -> vec3<f32>       { return srgb_u8(40.0, 199.0, 128.0); }
fn cad_amber() -> vec3<f32>         { return srgb_u8(247.0, 144.0, 9.0); }
fn cad_crimson() -> vec3<f32>       { return srgb_u8(240.0, 68.0, 56.0); }
fn cad_gate_stop_bg() -> vec3<f32>  { return srgb_u8(58.0, 18.0, 22.0); }
fn cad_gate_allow_bg() -> vec3<f32> { return srgb_u8(16.0, 40.0, 30.0); }

fn slab_half_extents(node_kind: u32, verdict_state: f32) -> vec3<f32> {
    if (node_kind == 2u) {
        return vec3<f32>(0.39, select(0.054, 0.088, verdict_state < -0.1), 0.21);
    } else if (node_kind == 3u) {
        return vec3<f32>(0.45, 0.064, 0.20);
    } else if (node_kind == 1u) {
        return vec3<f32>(0.43, 0.068, 0.17);
    }
    return vec3<f32>(0.42, 0.062, 0.175);
}

fn poly6_vertex(idx: u32, node_kind: u32, scale: f32) -> vec2<f32> {
    var p = vec2<f32>(0.0, 0.0);
    if (node_kind == 3u) {
        if      (idx == 0u) { p = vec2<f32>(-0.41, -0.195); }
        else if (idx == 1u) { p = vec2<f32>( 0.15, -0.195); }
        else if (idx == 2u) { p = vec2<f32>( 0.45,  0.000); }
        else if (idx == 3u) { p = vec2<f32>( 0.15,  0.195); }
        else if (idx == 4u) { p = vec2<f32>(-0.41,  0.195); }
        else                { p = vec2<f32>(-0.17,  0.000); }
    } else if (node_kind == 2u) {
        if      (idx == 0u) { p = vec2<f32>(-0.22, -0.205); }
        else if (idx == 1u) { p = vec2<f32>( 0.22, -0.205); }
        else if (idx == 2u) { p = vec2<f32>( 0.39,  0.000); }
        else if (idx == 3u) { p = vec2<f32>( 0.22,  0.205); }
        else if (idx == 4u) { p = vec2<f32>(-0.22,  0.205); }
        else                { p = vec2<f32>(-0.39,  0.000); }
    } else if (node_kind == 1u) {
        if      (idx == 0u) { p = vec2<f32>(-0.24, -0.165); }
        else if (idx == 1u) { p = vec2<f32>( 0.24, -0.165); }
        else if (idx == 2u) { p = vec2<f32>( 0.43,  0.000); }
        else if (idx == 3u) { p = vec2<f32>( 0.24,  0.165); }
        else if (idx == 4u) { p = vec2<f32>(-0.24,  0.165); }
        else                { p = vec2<f32>(-0.43,  0.000); }
    } else {
        if      (idx == 0u) { p = vec2<f32>(-0.38, -0.172); }
        else if (idx == 1u) { p = vec2<f32>( 0.20, -0.172); }
        else if (idx == 2u) { p = vec2<f32>( 0.42,  0.000); }
        else if (idx == 3u) { p = vec2<f32>( 0.20,  0.172); }
        else if (idx == 4u) { p = vec2<f32>(-0.38,  0.172); }
        else                { p = vec2<f32>(-0.25,  0.000); }
    }
    return p * scale;
}

struct CrestQuad {
    t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>, t3: vec3<f32>,
    b0: vec3<f32>, b1: vec3<f32>, b2: vec3<f32>, b3: vec3<f32>,
};

fn crest_quad(node_kind: u32, verdict_state: f32, hy: f32) -> CrestQuad {
    var q: CrestQuad;
    let is_stop = (node_kind == 2u) && (verdict_state < -0.1);
    if (is_stop) {
        let by = hy - 0.004;
        let ty = hy + 0.195;
        q.b0 = vec3<f32>(-0.085, by, -0.168); q.b1 = vec3<f32>( 0.085, by, -0.168);
        q.b2 = vec3<f32>( 0.085, by,  0.168); q.b3 = vec3<f32>(-0.085, by,  0.168);
        q.t0 = vec3<f32>(-0.036, ty, -0.132); q.t1 = vec3<f32>( 0.036, ty, -0.132);
        q.t2 = vec3<f32>( 0.036, ty,  0.132); q.t3 = vec3<f32>(-0.036, ty,  0.132);
    } else if (node_kind == 2u) {
        let by = hy - 0.003;
        let ty = hy + 0.026;
        q.b0 = vec3<f32>(-0.33, by, -0.048); q.b1 = vec3<f32>( 0.33, by, -0.048);
        q.b2 = vec3<f32>( 0.33, by,  0.048); q.b3 = vec3<f32>(-0.33, by,  0.048);
        q.t0 = vec3<f32>(-0.30, ty, -0.030); q.t1 = vec3<f32>( 0.30, ty, -0.030);
        q.t2 = vec3<f32>( 0.30, ty,  0.030); q.t3 = vec3<f32>(-0.30, ty,  0.030);
    } else if (node_kind == 3u) {
        let by = hy - 0.003;
        let ty = hy + 0.042;
        q.b0 = vec3<f32>(-0.14, by, -0.046); q.b1 = vec3<f32>( 0.33, by, -0.022);
        q.b2 = vec3<f32>( 0.33, by,  0.022); q.b3 = vec3<f32>(-0.14, by,  0.046);
        q.t0 = vec3<f32>(-0.10, ty, -0.026); q.t1 = vec3<f32>( 0.28, ty, -0.012);
        q.t2 = vec3<f32>( 0.28, ty,  0.012); q.t3 = vec3<f32>(-0.10, ty,  0.026);
    } else if (node_kind == 1u) {
        let by = hy - 0.003;
        let ty = hy + 0.036;
        q.b0 = vec3<f32>(-0.27, by, -0.048); q.b1 = vec3<f32>( 0.27, by, -0.048);
        q.b2 = vec3<f32>( 0.27, by,  0.048); q.b3 = vec3<f32>(-0.27, by,  0.048);
        q.t0 = vec3<f32>(-0.23, ty, -0.030); q.t1 = vec3<f32>( 0.23, ty, -0.030);
        q.t2 = vec3<f32>( 0.23, ty,  0.030); q.t3 = vec3<f32>(-0.23, ty,  0.030);
    } else {
        let by = hy - 0.003;
        let ty = hy + 0.032;
        q.b0 = vec3<f32>(-0.21, by, -0.108); q.b1 = vec3<f32>(-0.13, by, -0.108);
        q.b2 = vec3<f32>(-0.13, by,  0.108); q.b3 = vec3<f32>(-0.21, by,  0.108);
        q.t0 = vec3<f32>(-0.195, ty, -0.092); q.t1 = vec3<f32>(-0.145, ty, -0.092);
        q.t2 = vec3<f32>(-0.145, ty,  0.092); q.t3 = vec3<f32>(-0.195, ty,  0.092);
    }
    return q;
}

struct BuiltTri {
    p0: vec3<f32>,
    p1: vec3<f32>,
    p2: vec3<f32>,
    face_n: vec3<f32>,
    part_id: f32,
};

fn build_sculpted_triangle(tri: u32, node_kind: u32, verdict_state: f32, hy: f32) -> BuiltTri {
    var r: BuiltTri;
    let top_scale = 0.87;
    if (tri < 6u) {
        let e = tri;
        let en = (e + 1u) % 6u;
        let a = poly6_vertex(e, node_kind, top_scale);
        let b = poly6_vertex(en, node_kind, top_scale);
        r.p0 = vec3<f32>(0.0, hy, 0.0);
        r.p1 = vec3<f32>(b.x, hy, b.y);
        r.p2 = vec3<f32>(a.x, hy, a.y);
        r.face_n = vec3<f32>(0.0, 1.0, 0.0);
        r.part_id = 0.0;
        return r;
    }
    if (tri < 12u) {
        let e = tri - 6u;
        let en = (e + 1u) % 6u;
        let a = poly6_vertex(e, node_kind, 1.0);
        let b = poly6_vertex(en, node_kind, 1.0);
        r.p0 = vec3<f32>(0.0, -hy, 0.0);
        r.p1 = vec3<f32>(a.x, -hy, a.y);
        r.p2 = vec3<f32>(b.x, -hy, b.y);
        r.face_n = vec3<f32>(0.0, -1.0, 0.0);
        r.part_id = 1.0;
        return r;
    }
    if (tri < 24u) {
        r.part_id = 1.0;
        let seg = (tri - 12u) / 2u;
        let next_seg = (seg + 1u) % 6u;
        let second = (tri & 1u) != 0u;
        let ta = poly6_vertex(seg, node_kind, top_scale);
        let tb = poly6_vertex(next_seg, node_kind, top_scale);
        let ba = poly6_vertex(seg, node_kind, 1.0);
        let bb = poly6_vertex(next_seg, node_kind, 1.0);
        let t_a = vec3<f32>(ta.x, hy, ta.y);
        let t_b = vec3<f32>(tb.x, hy, tb.y);
        let b_a = vec3<f32>(ba.x, -hy, ba.y);
        let b_b = vec3<f32>(bb.x, -hy, bb.y);
        if (!second) {
            r.p0 = t_a; r.p1 = t_b; r.p2 = b_b;
        } else {
            r.p0 = t_a; r.p1 = b_b; r.p2 = b_a;
        }
        r.face_n = normalize(cross(r.p1 - r.p0, r.p2 - r.p0) + vec3<f32>(0.0, 1e-5, 0.0));
        return r;
    }

    let q = crest_quad(node_kind, verdict_state, hy);
    let sub = tri - 24u;
    if (sub == 0u) {
        r.part_id = 2.0; r.p0 = q.t0; r.p1 = q.t3; r.p2 = q.t2; r.face_n = vec3<f32>(0.0, 1.0, 0.0);
        return r;
    }
    if (sub == 1u) {
        r.part_id = 2.0; r.p0 = q.t0; r.p1 = q.t2; r.p2 = q.t1; r.face_n = vec3<f32>(0.0, 1.0, 0.0);
        return r;
    }
    r.part_id = 3.0;
    if      (sub == 2u) { r.p0 = q.t3; r.p1 = q.b3; r.p2 = q.b2; }
    else if (sub == 3u) { r.p0 = q.t3; r.p1 = q.b2; r.p2 = q.t2; }
    else if (sub == 4u) { r.p0 = q.t0; r.p1 = q.b0; r.p2 = q.b3; }
    else if (sub == 5u) { r.p0 = q.t0; r.p1 = q.b3; r.p2 = q.t3; }
    else if (sub == 6u) { r.p0 = q.t2; r.p1 = q.b2; r.p2 = q.b1; }
    else                { r.p0 = q.t2; r.p1 = q.b1; r.p2 = q.t1; }
    r.face_n = normalize(cross(r.p1 - r.p0, r.p2 - r.p0) + vec3<f32>(0.0, 1e-5, 0.0));
    return r;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VertOut {
    let node = u_nodes[iid];
    let center = node.pos_stability.xyz;
    let retention = clamp(node.target_retention.w, 0.0, 1.0);
    let kind_bits = node.ids_flags.z;
    let node_kind = kind_bits & 0xFFu;
    let compact_flags = select(0u, 1u, (kind_bits & NODE_FLAG_SEALED) != 0u)
        | select(0u, 2u, (kind_bits & NODE_FLAG_CAUSAL_FOCUS) != 0u)
        | select(0u, 4u, (kind_bits & NODE_FLAG_SUPPRESSED) != 0u);

    let birth_flare = clamp(node.visual_state.x, 0.0, 1.5);
    let hit_energy = clamp(node.visual_state.y, 0.0, 1.5);
    let verdict_st = node.visual_state.z;
    let is_hovered = select(0.0, 1.0, u_frame.counts.z == (iid + 1u));
    let is_selected = select(0.0, 1.0, u_frame.counts.w == (iid + 1u));

    let ext = slab_half_extents(node_kind, verdict_st);
    let hx = ext.x; let hy = ext.y; let hz = ext.z;

    let tri = min(vid / 3u, 31u);
    let corner = vid % 3u;
    let bt = build_sculpted_triangle(tri, node_kind, verdict_st, hy);

    var local_v = bt.p2;
    if (corner == 0u) { local_v = bt.p0; }
    else if (corner == 1u) { local_v = bt.p1; }
    let world_pos = center + local_v;

    var o: VertOut;
    o.world_pos = world_pos;
    o.local_pos = local_v;
    o.normal = bt.face_n;
    o.geom_meta = vec4<f32>(hx, hy, hz, bt.part_id);
    o.state_a = vec4<f32>(retention, birth_flare, hit_energy, verdict_st);
    o.state_b = vec4<f32>(f32(node_kind), f32(compact_flags), is_hovered, is_selected);
    o.pos = u_frame.view_proj * vec4<f32>(world_pos, 1.0);
    return o;
}

@fragment
fn fs_main(inp: VertOut) -> @location(0) vec4<f32> {
    let hx = inp.geom_meta.x; let hz = inp.geom_meta.z; let part_id = inp.geom_meta.w;
    let retention = inp.state_a.x; let birth_flare = inp.state_a.y;
    let hit_energy = inp.state_a.z; let verdict_st = inp.state_a.w;
    let node_kind = u32(inp.state_b.x + 0.5);
    let compact_flags = u32(inp.state_b.y + 0.5);
    let is_hovered = inp.state_b.z; let is_selected = inp.state_b.w;

    let is_sealed = (compact_flags & 1u) != 0u;
    let in_causal_focus = (compact_flags & 2u) != 0u;
    let is_suppressed = (compact_flags & 4u) != 0u;
    let focus_mask_on = (u_frame.sector_and_flags.x & FOCUS_MASK_ACTIVE) != 0u;
    let is_stop_gate = (node_kind == 2u) && (verdict_st < -0.1);

    let norm_xz = vec2<f32>(inp.local_pos.x / max(hx, 1e-3), inp.local_pos.z / max(hz, 1e-3));
    let chev_x = inp.local_pos.x + abs(inp.local_pos.z) * 0.85;
    let hex_m = max(abs(norm_xz.y), abs(norm_xz.x) * 0.72 + abs(norm_xz.y) * 0.45);
    let fw_hex = max(fwidth(hex_m), 1e-3);
    let fw_chev = max(fwidth(chev_x), 1e-4);
    let fw_lx = max(fwidth(inp.local_pos.xz), vec2<f32>(1e-4, 1e-4));

    let n = normalize(inp.normal);
    let view_dir = normalize(u_frame.camera_pos.xyz - inp.world_pos);
    let key_dir = normalize(vec3<f32>(-0.36, 0.84, 0.40));
    let rim_dir = normalize(vec3<f32>(0.62, 0.44, -0.65));
    let diff_key = max(dot(n, key_dir), 0.0);
    let diff_rim = max(dot(n, rim_dir), 0.0);
    let half_v = normalize(key_dir + view_dir);
    let spec = pow(max(dot(n, half_v), 0.0), 28.0);

    var deck_col = cad_slab_deck();
    var bevel_col = cad_slab_bevel();
    if (node_kind == 1u) {
        deck_col = srgb_u8(24.0, 33.0, 46.0);
        bevel_col = mix(cad_slab_bevel(), cad_amber(), 0.34);
    } else if (node_kind == 3u) {
        deck_col = srgb_u8(17.0, 29.0, 44.0);
        bevel_col = mix(cad_slab_bevel(), cad_cyan(), 0.38);
    } else if (node_kind == 2u) {
        if (is_stop_gate) {
            deck_col = cad_gate_stop_bg();
            bevel_col = mix(cad_gate_stop_bg(), cad_crimson(), 0.62);
        } else {
            deck_col = cad_gate_allow_bg();
            bevel_col = mix(cad_gate_allow_bg(), cad_emerald(), 0.56);
        }
    }

    var surf_col = deck_col;
    if (part_id > 1.5) {
        let is_tower_wall = part_id > 2.5;
        let wall_shade = select(1.05, 0.58 + 0.55 * diff_key + 0.32 * diff_rim, is_tower_wall);
        if (node_kind == 0u) {
            var ret_accent = cad_slate_muted();
            if (!is_suppressed && retention >= 0.7) { ret_accent = cad_emerald() * 1.42; }
            else if (!is_suppressed && retention >= 0.3) { ret_accent = cad_amber() * 1.40; }
            let bar_u = clamp((inp.local_pos.z + 0.095) / 0.190, 0.0, 1.0);
            let fill_thresh = select(clamp(retention, 0.18, 1.0), 0.25, is_suppressed);
            let in_fill = 1.0 - smoothstep(fill_thresh - 0.04, fill_thresh + 0.04, bar_u);
            surf_col = mix(cad_slab_bevel() * 0.8, ret_accent, in_fill) * wall_shade;
        } else if (node_kind == 1u) {
            let split = smoothstep(-fw_lx.x, fw_lx.x, inp.local_pos.x);
            surf_col = mix(cad_amber() * 1.45, cad_cyan() * 1.42, split) * wall_shade;
        } else if (node_kind == 3u) {
            let fin_rib = smoothstep(0.15, 0.55, abs(fract(inp.local_pos.x * 16.0) - 0.5));
            surf_col = mix(cad_cyan() * 0.95, cad_cyan() * 1.52, fin_rib) * wall_shade;
        } else if (is_stop_gate) {
            let hz_phase = fract((inp.local_pos.y + inp.local_pos.z) * 14.0);
            let stripe = smoothstep(0.32, 0.42, hz_phase) * (1.0 - smoothstep(0.72, 0.82, hz_phase));
            surf_col = mix(cad_crimson() * 1.65, mix(cad_gate_stop_bg(), cad_crimson(), 0.48), stripe * 0.52) * wall_shade;
        } else {
            surf_col = (cad_emerald() * 1.46) * wall_shade;
        }
        surf_col += vec3<f32>(spec * 0.22);
    } else if (part_id > 0.5) {
        surf_col = bevel_col * (0.46 + 0.66 * diff_key + 0.34 * diff_rim) + vec3<f32>(spec * 0.26);
    } else {
        surf_col = deck_col * (0.64 + 0.42 * diff_key + 0.14 * diff_rim) + vec3<f32>(spec * 0.12);
        if (node_kind == 0u) {
            let rib_wave = abs(fract(chev_x * 13.0) - 0.5);
            let rib_line = (1.0 - smoothstep(0.06, 0.06 + fw_chev * 13.0, rib_wave))
                * step(-0.10, inp.local_pos.x) * step(inp.local_pos.x, 0.28);
            let prow_pin = 1.0 - smoothstep(0.024, 0.040, length(inp.local_pos.xz - vec2<f32>(0.30, 0.0)));
            let pin_col = select(cad_cyan() * 1.35, cad_slate_muted(), is_suppressed);
            surf_col = mix(surf_col, bevel_col * 1.25, rib_line * 0.52);
            surf_col = mix(surf_col, pin_col, prow_pin * 0.88);
        } else if (node_kind == 1u) {
            let hex_groove = 1.0 - smoothstep(0.0, fw_hex * 1.4, abs(hex_m - 0.68) - fw_hex * 0.5);
            surf_col = mix(surf_col, mix(bevel_col, cad_amber(), 0.60), hex_groove * 0.78);
        } else if (node_kind == 3u) {
            let v_track = abs(abs(inp.local_pos.z) - (0.12 - max(inp.local_pos.x, -0.25) * 0.26));
            let v_line = (1.0 - smoothstep(0.004, 0.004 + fw_lx.y * 1.3, v_track))
                * step(-0.30, inp.local_pos.x) * step(inp.local_pos.x, 0.36);
            surf_col = mix(surf_col, cad_cyan() * 1.30, v_line * 0.78);
        } else if (node_kind == 2u) {
            let hex_ring = 1.0 - smoothstep(0.0, fw_hex * 1.4, abs(hex_m - 0.72) - fw_hex * 0.55);
            let gate_accent = select(cad_emerald() * 1.32, cad_crimson() * 1.42, is_stop_gate);
            surf_col = mix(surf_col, gate_accent, hex_ring * 0.85);
        }
        if (is_sealed && node_kind != 2u) {
            let d_diamond = abs(inp.local_pos.x - 0.22) + abs(inp.local_pos.z + 0.085);
            let seal_pip = 1.0 - smoothstep(0.022, 0.030, d_diamond);
            surf_col = mix(surf_col, cad_emerald() * 1.30, seal_pip * 0.85);
        }
    }

    let bevel_rim = clamp(
        select(0.0, 0.42, part_id > 0.5 && part_id < 1.5)
        + (1.0 - smoothstep(0.0, fw_hex * 1.5, abs(hex_m - 0.84) - fw_hex * 0.6)) * 0.65,
        0.0, 1.0,
    );
    surf_col = mix(surf_col, bevel_col * 1.22, bevel_rim * 0.35);

    if (is_suppressed) {
        surf_col = mix(surf_col * 0.55, cad_slate_muted() * 0.34, 0.28);
    }

    let rim_accent = select(cad_cyan() * 1.50, cad_crimson() * 1.60, is_stop_gate);
    let focus_rim_gain = select(0.0, 0.96, focus_mask_on && in_causal_focus);
    let ui_rim_gain = max(is_selected * 1.05, is_hovered * 0.72);
    let live_rim_gain = clamp(birth_flare * 0.85 + hit_energy * 0.75, 0.0, 1.2);
    let total_rim_gain = max(max(focus_rim_gain, ui_rim_gain), live_rim_gain);

    if (total_rim_gain > 0.01) {
        surf_col += rim_accent * (bevel_rim * total_rim_gain);
        surf_col *= (1.0 + 0.16 * max(is_selected, focus_rim_gain));
    }
    if (focus_mask_on && !in_causal_focus) {
        surf_col *= 0.22;
    }

    return vec4<f32>(surf_col, 1.0);
}
