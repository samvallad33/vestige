// causal_edges.slang — 18-vertex (3-segment) 45-Degree Octilinear PCB Traces:
// - Routes each real GpuCausalEdge as 3 octilinear segments (src -> mid_bend_1 -> mid_bend_2 -> dst)
//   so every conductor runs strictly at 0, 45, or 90 degrees like a Foundry / PCB schematic.
// - ZERO perpetual motion: when pulse <= 0.001 and neither endpoint is focused, scroll = 0.0 and
//   conductors render as 100% motionless 1px #283546 architectural PCB traces.
// - When an edge connects two NODE_FLAG_CAUSAL_FOCUS nodes (or has active pulse > 0.01),
//   illuminates in crisp #36BFFA cyan (#F04438 crimson for EDGE_KIND_CONTRADICTS_BLOCK,
//   #28C780 emerald for gate pass-through, #F79009 amber for EDGE_KIND_SUPERSEDES).
// - Standard alpha blending with LessEqual depth test (zero additive white-out).

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    // [seg_t (0..1), s (-1..1)]
    float2 uv        : TEXCOORD0;
    float3 color     : COLOR0;
    // [path_u (0..1), pulse, highlight_level, dim_factor]
    float4 edge_meta : TEXCOORD1;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuCausalEdge> u_edges;

// Compute 4 octilinear waypoints P0 -> P1 -> P2 -> P3 (strictly 0, 45, or 90 deg in XZ).
void compute_octilinear_waypoints(
    float3 pa,
    float3 pb,
    uint iid,
    out float3 p0,
    out float3 p1,
    out float3 p2,
    out float3 p3
)
{
    float raw_dx = pb.x - pa.x;
    float raw_dz = pb.z - pa.z;
    float y_a = pa.y + 0.014;
    float y_b = pb.y + 0.014;

    // Slight deterministic bus-lane stagger so parallel traces stay visually distinct
    float lane_bias = (float(iid & 3u) - 1.5) * 0.032;

    if (abs(raw_dx) > 0.72)
    {
        // Inter-column bus trace: dock cleanly at right/left slab edge terminals (hx ~= 0.35)
        float sx = (raw_dx >= 0.0) ? 1.0 : -1.0;
        p0 = float3(pa.x + sx * 0.345, y_a, pa.z);
        p3 = float3(pb.x - sx * 0.345, y_b, pb.z);

        float dx = p3.x - p0.x;
        float dz = p3.z - p0.z;
        float adx = abs(dx);
        float adz = abs(dz);
        float sz = (dz >= 0.0) ? 1.0 : -1.0;
        float sdx = (dx >= 0.0) ? 1.0 : -1.0;

        if (adz <= adx)
        {
            // Horizontal -> Exact 45-degree diagonal -> Horizontal
            float rem_x = adx - adz;
            float lead_x = clamp(0.5 * rem_x + lane_bias, 0.0, rem_x);
            float trail_x = rem_x - lead_x;
            p1 = float3(p0.x + sdx * lead_x, lerp(y_a, y_b, 0.32), p0.z);
            p2 = float3(p3.x - sdx * trail_x, lerp(y_a, y_b, 0.68), p3.z);
        }
        else
        {
            // Steep Z jump: Exact 45-degree lead-out -> 90-degree vertical lane trunk -> 45-degree lead-in
            float half_x = 0.5 * adx;
            float mid_x = p0.x + sdx * half_x;
            p1 = float3(mid_x, lerp(y_a, y_b, 0.28), p0.z + sz * half_x);
            p2 = float3(mid_x, lerp(y_a, y_b, 0.72), p3.z - sz * half_x);
        }
    }
    else
    {
        // Intra-column trace (e.g. Col 0 memory supersession / causal chain):
        // 45-degree chamfered U-bus bracket outside the right edge of the column slabs
        p0 = float3(pa.x + 0.345, y_a, pa.z);
        p3 = float3(pb.x + 0.345, y_b, pb.z);
        float dz = p3.z - p0.z;
        float adz = max(abs(dz), 0.06);
        float sz = (dz >= 0.0) ? 1.0 : -1.0;
        float chamfer = min(clamp(0.13 + abs(lane_bias) * 1.5, 0.11, 0.24), 0.45 * adz);
        float bus_x = max(p0.x, p3.x) + chamfer;

        p1 = float3(bus_x, lerp(y_a, y_b, 0.25), p0.z + sz * chamfer);
        p2 = float3(bus_x, lerp(y_a, y_b, 0.75), p3.z - sz * chamfer);
    }
}

float3 select_illuminated_trace_color(uint edge_kind, GpuStrataNode na, GpuStrataNode nb)
{
    if (edge_kind == 2u)
    {
        return cad_crimson() * 1.48; // #F04438 Contradicts / Block
    }
    if (edge_kind == 1u)
    {
        return cad_amber() * 1.42;   // #F79009 Supersedes
    }
    uint ka = na.ids_flags.z & 0xFFu;
    uint kb = nb.ids_flags.z & 0xFFu;
    bool gate_allow = ((ka == 2u) && (na.visual_state.z >= -0.1))
                   || ((kb == 2u) && (nb.visual_state.z >= -0.1) && (edge_kind == 0u) && (ka != 0u && ka != 3u));
    if (gate_allow)
    {
        return cad_emerald() * 1.42; // #28C780 Gate pass-through conductor
    }
    return cad_cyan() * 1.44;        // #36BFFA Active causal / intent / focus trace
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    GpuCausalEdge edge = u_edges[iid];
    uint max_n = max(u_frame.counts.x, 1u);
    uint src_i = min(edge.src_idx, max_n - 1u);
    uint dst_i = min(edge.dst_idx, max_n - 1u);

    GpuStrataNode na = u_nodes[src_i];
    GpuStrataNode nb = u_nodes[dst_i];

    float weight;
    float pulse;
    unpack_edge_weight_pulse(edge.weight_and_pulse, weight, pulse);

    float endpoint_surge = max(max(na.visual_state.x, na.visual_state.y), max(nb.visual_state.x, nb.visual_state.y));
    pulse = clamp(max(pulse, endpoint_surge * 0.80), 0.0, 1.0);
    if (pulse <= 0.004)
    {
        pulse = 0.0;
    }

    bool src_causal_focus = (na.ids_flags.z & NODE_FLAG_CAUSAL_FOCUS) != 0u;
    bool dst_causal_focus = (nb.ids_flags.z & NODE_FLAG_CAUSAL_FOCUS) != 0u;
    bool both_causal_focus = src_causal_focus && dst_causal_focus;
    bool focus_mask_on = (u_frame.sector_and_flags.x & FOCUS_MASK_ACTIVE) != 0u;

    bool touches_hover  = (u_frame.counts.z != 0u) && ((u_frame.counts.z == src_i + 1u) || (u_frame.counts.z == dst_i + 1u));
    bool touches_select = (u_frame.counts.w != 0u) && ((u_frame.counts.w == src_i + 1u) || (u_frame.counts.w == dst_i + 1u));

    bool is_illuminated = both_causal_focus || (pulse > 0.01) || touches_select || touches_hover;
    float highlight_level = both_causal_focus ? 1.0
                          : max(pulse, touches_select ? 0.90 : (touches_hover ? 0.65 : 0.0));

    float dim_factor = (focus_mask_on && !both_causal_focus && pulse <= 0.01) ? 0.22 : 1.0;

    float3 p0;
    float3 p1;
    float3 p2;
    float3 p3;
    compute_octilinear_waypoints(na.pos_stability.xyz, nb.pos_stability.xyz, iid, p0, p1, p2, p3);

    uint seg_idx = min(vid / 6u, 2u);
    uint corner  = vid % 6u;

    float3 a = (seg_idx == 0u) ? p0 : ((seg_idx == 1u) ? p1 : p2);
    float3 b = (seg_idx == 0u) ? p1 : ((seg_idx == 1u) ? p2 : p3);

    float l0 = length(p1 - p0);
    float l1 = length(p2 - p1);
    float l2 = length(p3 - p2);
    float total_len = max(l0 + l1 + l2, 1e-4);

    float seg_start_len = (seg_idx == 0u) ? 0.0 : ((seg_idx == 1u) ? l0 : (l0 + l1));
    float seg_len = (seg_idx == 0u) ? l0 : ((seg_idx == 1u) ? l1 : l2);

    VertOut o;
    if (seg_len < 1e-4)
    {
        // Degenerate zero-length bend segment -> cull cleanly
        o.pos       = float4(0.0, 0.0, 2.0, 1.0);
        o.uv        = float2(0.0, 0.0);
        o.color     = cad_pcb_idle();
        o.edge_meta = float4(0.0, 0.0, 0.0, 0.0);
        return o;
    }

    float t = (corner == 1u || corner == 2u || corner == 4u) ? 1.0 : 0.0;
    float s = (corner == 2u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    float3 seg_dir = (b - a) / seg_len;
    float3 pt = lerp(a, b, t);

    // Exact screen-pixel-calibrated world half-width (1px idle #283546 PCB trace, ~1.8px illuminated)
    float cam_dist = max(length(pt - u_frame.camera_pos.xyz), 0.5);
    float px_world = cam_dist * 1.019 * max(u_frame.viewport.w, 1.0 / 2160.0);
    float px_radius = is_illuminated ? (1.65 + 0.45 * pulse) : 0.95;
    float half_w = max(px_world * px_radius, 0.0028);

    // Extend segment endpoints by 0.5 * half_w so 45-degree corners miter seamlessly without notches
    float3 pt_ext = pt + seg_dir * ((t > 0.5 ? 0.55 : -0.55) * half_w);

    float3 view_dir = normalize(pt_ext - u_frame.camera_pos.xyz);
    float3 side = normalize(cross(view_dir, seg_dir) + float3(0.0, 1e-5, 0.0));
    float3 world_pos = pt_ext + side * (s * half_w);

    // Slight depth bias lift for illuminated traces so focused paths render cleanly above dimmed ones
    float4 clip_pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    if (is_illuminated)
    {
        clip_pos.z -= 0.0004 * clip_pos.w;
    }

    float path_u = (seg_start_len + t * seg_len) / total_len;
    float3 base_col = is_illuminated
                    ? lerp(cad_pcb_idle(), select_illuminated_trace_color(edge.edge_kind, na, nb), clamp(highlight_level * 1.25, 0.35, 1.0))
                    : cad_pcb_idle();

    o.pos       = clip_pos;
    o.uv        = float2(t, s);
    o.color     = base_col;
    o.edge_meta = float4(path_u, pulse, highlight_level, dim_factor);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float abs_s           = abs(inp.uv.y);
    float path_u          = inp.edge_meta.x;
    float pulse           = inp.edge_meta.y;
    float highlight_level = inp.edge_meta.z;
    float dim_factor      = inp.edge_meta.w;

    // Uniform-control-flow screen-space derivative for crisp anti-aliased PCB conductor edges
    float fw_s = max(fwidth(inp.uv.y), 1e-3);

    // Crisp anti-aliased trace profile across [-1..+1]
    float conductor_mask = 1.0 - smoothstep(1.0 - fw_s * 1.25, 1.0, abs_s);

    // Perpetual-motion fix: strictly scroll = 0.0 whenever pulse <= 0.001!
    // When idle (pulse <= 0.001 and highlight_level <= 0.001): 100% motionless 1px #283546 PCB conductor!
    float3 col = inp.color;
    float alpha = conductor_mask * 0.92 * dim_factor;

    if (pulse > 0.001)
    {
        float scroll = frac(u_frame.camera_pos.w * (0.55 + pulse * 0.95));
        float d_pkt = abs(path_u - scroll);
        float pkt = exp(-d_pkt * d_pkt * 36.0) * pulse;
        col += inp.color * (pkt * 0.85);
        alpha = clamp(conductor_mask * (0.94 + 0.06 * pulse), 0.0, 1.0);
    }
    else if (highlight_level > 0.01)
    {
        // Motionless illuminated focus conductor (scroll = 0.0)
        alpha = clamp(conductor_mask * 0.96, 0.0, 1.0);
    }

    return float4(col * dim_factor, alpha);
}
