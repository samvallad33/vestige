// Prebuilt WGSL fallback mirror for `causal_edges.slang` + `common.slang`.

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

struct GpuCausalEdge {
    src_idx: u32,
    dst_idx: u32,
    edge_kind: u32,
    weight_and_pulse: f32,
};

const NODE_FLAG_CAUSAL_FOCUS: u32 = 1u << 10u;
const FOCUS_MASK_ACTIVE: u32      = 1u << 16u;

struct VertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) edge_meta: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_frame: ObservatoryUniforms;

@group(0) @binding(1)
var<storage, read> u_nodes: array<GpuStrataNode>;

@group(0) @binding(2)
var<storage, read> u_edges: array<GpuCausalEdge>;

fn srgb_to_linear_exact(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn srgb_u8(r: f32, g: f32, b: f32) -> vec3<f32> {
    return srgb_to_linear_exact(vec3<f32>(r / 255.0, g / 255.0, b / 255.0));
}

fn cad_pcb_idle() -> vec3<f32> { return srgb_u8(40.0, 53.0, 70.0); }
fn cad_cyan() -> vec3<f32>     { return srgb_u8(54.0, 191.0, 250.0); }
fn cad_emerald() -> vec3<f32>  { return srgb_u8(40.0, 199.0, 128.0); }
fn cad_amber() -> vec3<f32>    { return srgb_u8(247.0, 144.0, 9.0); }
fn cad_crimson() -> vec3<f32>  { return srgb_u8(240.0, 68.0, 56.0); }

fn unpack_edge_weight_pulse(wp: f32) -> vec2<f32> {
    if (wp >= 5.0) {
        let w_int = floor(wp);
        return vec2<f32>(clamp(w_int * 0.01, 0.10, 2.50), clamp((wp - w_int) / 0.95, 0.0, 1.0));
    }
    return vec2<f32>(clamp(wp, 0.10, 2.50), clamp(wp - 1.0, 0.0, 1.0));
}

struct Waypoints {
    p0: vec3<f32>,
    p1: vec3<f32>,
    p2: vec3<f32>,
    p3: vec3<f32>,
};

fn compute_octilinear_waypoints(pa: vec3<f32>, pb: vec3<f32>, iid: u32) -> Waypoints {
    var w: Waypoints;
    let raw_dx = pb.x - pa.x;
    let y_a = pa.y + 0.014;
    let y_b = pb.y + 0.014;
    let lane_bias = (f32(iid & 3u) - 1.5) * 0.032;

    if (abs(raw_dx) > 0.72) {
        let sx = select(-1.0, 1.0, raw_dx >= 0.0);
        w.p0 = vec3<f32>(pa.x + sx * 0.345, y_a, pa.z);
        w.p3 = vec3<f32>(pb.x - sx * 0.345, y_b, pb.z);
        let dx = w.p3.x - w.p0.x;
        let dz = w.p3.z - w.p0.z;
        let adx = abs(dx);
        let adz = abs(dz);
        let sz = select(-1.0, 1.0, dz >= 0.0);
        let sdx = select(-1.0, 1.0, dx >= 0.0);
        if (adz <= adx) {
            let rem_x = adx - adz;
            let lead_x = clamp(0.5 * rem_x + lane_bias, 0.0, rem_x);
            let trail_x = rem_x - lead_x;
            w.p1 = vec3<f32>(w.p0.x + sdx * lead_x, mix(y_a, y_b, 0.32), w.p0.z);
            w.p2 = vec3<f32>(w.p3.x - sdx * trail_x, mix(y_a, y_b, 0.68), w.p3.z);
        } else {
            let half_x = 0.5 * adx;
            let mid_x = w.p0.x + sdx * half_x;
            w.p1 = vec3<f32>(mid_x, mix(y_a, y_b, 0.28), w.p0.z + sz * half_x);
            w.p2 = vec3<f32>(mid_x, mix(y_a, y_b, 0.72), w.p3.z - sz * half_x);
        }
    } else {
        w.p0 = vec3<f32>(pa.x + 0.345, y_a, pa.z);
        w.p3 = vec3<f32>(pb.x + 0.345, y_b, pb.z);
        let dz = w.p3.z - w.p0.z;
        let adz = max(abs(dz), 0.06);
        let sz = select(-1.0, 1.0, dz >= 0.0);
        let chamfer = min(clamp(0.13 + abs(lane_bias) * 1.5, 0.11, 0.24), 0.45 * adz);
        let bus_x = max(w.p0.x, w.p3.x) + chamfer;
        w.p1 = vec3<f32>(bus_x, mix(y_a, y_b, 0.25), w.p0.z + sz * chamfer);
        w.p2 = vec3<f32>(bus_x, mix(y_a, y_b, 0.75), w.p3.z - sz * chamfer);
    }
    return w;
}

fn select_illuminated_trace_color(edge_kind: u32, na: GpuStrataNode, nb: GpuStrataNode) -> vec3<f32> {
    if (edge_kind == 2u) { return cad_crimson() * 1.48; }
    if (edge_kind == 1u) { return cad_amber() * 1.42; }
    let ka = na.ids_flags.z & 0xFFu;
    let kb = nb.ids_flags.z & 0xFFu;
    let gate_allow = ((ka == 2u) && (na.visual_state.z >= -0.1))
        || ((kb == 2u) && (nb.visual_state.z >= -0.1) && (edge_kind == 0u) && (ka != 0u && ka != 3u));
    if (gate_allow) { return cad_emerald() * 1.42; }
    return cad_cyan() * 1.44;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VertOut {
    let edge = u_edges[iid];
    let max_n = max(u_frame.counts.x, 1u);
    let src_i = min(edge.src_idx, max_n - 1u);
    let dst_i = min(edge.dst_idx, max_n - 1u);
    let na = u_nodes[src_i];
    let nb = u_nodes[dst_i];

    let wp = unpack_edge_weight_pulse(edge.weight_and_pulse);
    let endpoint_surge = max(max(na.visual_state.x, na.visual_state.y), max(nb.visual_state.x, nb.visual_state.y));
    var pulse = clamp(max(wp.y, endpoint_surge * 0.80), 0.0, 1.0);
    if (pulse <= 0.004) { pulse = 0.0; }

    let src_causal_focus = (na.ids_flags.z & NODE_FLAG_CAUSAL_FOCUS) != 0u;
    let dst_causal_focus = (nb.ids_flags.z & NODE_FLAG_CAUSAL_FOCUS) != 0u;
    let both_causal_focus = src_causal_focus && dst_causal_focus;
    let focus_mask_on = (u_frame.sector_and_flags.x & FOCUS_MASK_ACTIVE) != 0u;

    let touches_hover = (u_frame.counts.z != 0u) && ((u_frame.counts.z == src_i + 1u) || (u_frame.counts.z == dst_i + 1u));
    let touches_select = (u_frame.counts.w != 0u) && ((u_frame.counts.w == src_i + 1u) || (u_frame.counts.w == dst_i + 1u));
    let is_illuminated = both_causal_focus || (pulse > 0.01) || touches_select || touches_hover;
    let highlight_level = select(
        max(pulse, select(select(0.0, 0.65, touches_hover), 0.90, touches_select)),
        1.0,
        both_causal_focus,
    );
    let dim_factor = select(1.0, 0.22, focus_mask_on && !both_causal_focus && pulse <= 0.01);

    let wps = compute_octilinear_waypoints(na.pos_stability.xyz, nb.pos_stability.xyz, iid);
    let seg_idx = min(vid / 6u, 2u);
    let corner = vid % 6u;

    let a = select(select(wps.p2, wps.p1, seg_idx == 1u), wps.p0, seg_idx == 0u);
    let b = select(select(wps.p3, wps.p2, seg_idx == 1u), wps.p1, seg_idx == 0u);
    let l0 = length(wps.p1 - wps.p0);
    let l1 = length(wps.p2 - wps.p1);
    let l2 = length(wps.p3 - wps.p2);
    let total_len = max(l0 + l1 + l2, 1e-4);
    let seg_start_len = select(select(l0 + l1, l0, seg_idx == 1u), 0.0, seg_idx == 0u);
    let seg_len = select(select(l2, l1, seg_idx == 1u), l0, seg_idx == 0u);

    var o: VertOut;
    if (seg_len < 1e-4) {
        o.pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        o.uv = vec2<f32>(0.0, 0.0);
        o.color = cad_pcb_idle();
        o.edge_meta = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return o;
    }

    let t = select(0.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
    let s = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
    let seg_dir = (b - a) / seg_len;
    let pt = mix(a, b, t);

    let cam_dist = max(length(pt - u_frame.camera_pos.xyz), 0.5);
    let px_world = cam_dist * 1.019 * max(u_frame.viewport.w, 1.0 / 2160.0);
    let px_radius = select(0.95, 1.65 + 0.45 * pulse, is_illuminated);
    let half_w = max(px_world * px_radius, 0.0028);

    let pt_ext = pt + seg_dir * (select(-0.55, 0.55, t > 0.5) * half_w);
    let view_dir = normalize(pt_ext - u_frame.camera_pos.xyz);
    let side = normalize(cross(view_dir, seg_dir) + vec3<f32>(0.0, 1e-5, 0.0));
    let world_pos = pt_ext + side * (s * half_w);

    var clip_pos = u_frame.view_proj * vec4<f32>(world_pos, 1.0);
    if (is_illuminated) {
        clip_pos.z -= 0.0004 * clip_pos.w;
    }

    let path_u = (seg_start_len + t * seg_len) / total_len;
    let base_col = select(
        cad_pcb_idle(),
        mix(cad_pcb_idle(), select_illuminated_trace_color(edge.edge_kind, na, nb), clamp(highlight_level * 1.25, 0.35, 1.0)),
        is_illuminated,
    );

    o.pos = clip_pos;
    o.uv = vec2<f32>(t, s);
    o.color = base_col;
    o.edge_meta = vec4<f32>(path_u, pulse, highlight_level, dim_factor);
    return o;
}

@fragment
fn fs_main(inp: VertOut) -> @location(0) vec4<f32> {
    let abs_s = abs(inp.uv.y);
    let path_u = inp.edge_meta.x;
    let pulse = inp.edge_meta.y;
    let highlight_level = inp.edge_meta.z;
    let dim_factor = inp.edge_meta.w;

    let fw_s = max(fwidth(inp.uv.y), 1e-3);
    let conductor_mask = 1.0 - smoothstep(1.0 - fw_s * 1.25, 1.0, abs_s);

    var col = inp.color;
    var alpha = conductor_mask * 0.92 * dim_factor;

    if (pulse > 0.001) {
        let scroll = fract(u_frame.camera_pos.w * (0.55 + pulse * 0.95));
        let d_pkt = abs(path_u - scroll);
        let pkt = exp(-d_pkt * d_pkt * 36.0) * pulse;
        col += inp.color * (pkt * 0.85);
        alpha = clamp(conductor_mask * (0.94 + 0.06 * pulse), 0.0, 1.0);
    } else if (highlight_level > 0.01) {
        alpha = clamp(conductor_mask * 0.96, 0.0, 1.0);
    }

    return vec4<f32>(col * dim_factor, alpha);
}
