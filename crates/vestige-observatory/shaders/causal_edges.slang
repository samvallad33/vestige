// causal_edges.slang — Data-bound camera-facing tapered optical waveguide ribbons (6 vertices
// per real GpuCausalEdge) with directional chevron phase ticks traveling src -> dst (> > >),
// colored by edge_kind:
//   0 = Causal/Semantic   -> Ice-Cyan (#38bdf8)
//   1 = Supersedes        -> Royal-Violet (#a855f7)
//   2 = Contradicts/Block -> Crimson-Rose (#f43f5e)
//   3 = PassportFork      -> Gold (#fbbf24)
// Draws 0 instances when edge_count == 0.

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    float2 uv        : TEXCOORD0;
    float3 color     : COLOR0;
    // [edge_len, weight, pulse, focus_boost]
    float4 edge_meta : TEXCOORD1;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuCausalEdge> u_edges;

float3 edge_kind_color(uint kind)
{
    if (kind == 1u)
    {
        return COL_ROYAL_VIOLET;
    }
    if (kind == 2u)
    {
        return COL_CRIMSON_ROSE;
    }
    if (kind == 3u)
    {
        return COL_PASSPORT_GOLD;
    }
    return COL_ICE_CYAN;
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

    float3 pa = na.pos_stability.xyz;
    float3 pb = nb.pos_stability.xyz;

    float weight;
    float pulse;
    unpack_edge_weight_pulse(edge.weight_and_pulse, weight, pulse);

    // Boost live pulse if either connected crystal is actively hit or crystallizing
    float endpoint_surge = max(max(na.visual_state.x, na.visual_state.y), max(nb.visual_state.x, nb.visual_state.y));
    pulse = clamp(max(pulse, endpoint_surge * 0.85), 0.0, 1.0);

    bool touches_hover  = (u_frame.counts.z != 0u) && ((u_frame.counts.z == src_i + 1u) || (u_frame.counts.z == dst_i + 1u));
    bool touches_select = (u_frame.counts.w != 0u) && ((u_frame.counts.w == src_i + 1u) || (u_frame.counts.w == dst_i + 1u));
    float focus_boost   = (touches_select ? 1.0 : 0.0) + (touches_hover ? 0.55 : 0.0);

    uint corner = vid % 6u;
    float t = (corner == 1u || corner == 2u || corner == 4u) ? 1.0 : 0.0;
    float s = (corner == 2u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    float3 span = pb - pa;
    float edge_len = max(length(span), 1e-3);
    float3 seg_dir = span / edge_len;

    // Gentle precision geodesic arch above the astrolabe horizon plane
    float arch_h = sin(t * PI) * min(edge_len * 0.075, 0.20);
    float3 p_curve = lerp(pa, pb, t) + float3(0.0, arch_h, 0.0);

    // Local tangent of the arched waveguide
    float d_arch = (PI * cos(t * PI) * min(edge_len * 0.075, 0.20)) / edge_len;
    float3 tangent = normalize(seg_dir + float3(0.0, d_arch, 0.0));

    float3 view_dir = normalize(p_curve - u_frame.camera_pos.xyz);
    float3 side = normalize(cross(view_dir, tangent) + float3(0.0, 1e-5, 0.0));

    // Tapered optical waveguide ribbon width
    float taper = 0.52 + 0.48 * sin(t * PI);
    float half_w = (0.016 + 0.008 * clamp(weight, 0.2, 1.8)) * taper * (1.0 + pulse * 0.65 + focus_boost * 0.30);
    float3 world_pos = p_curve + side * (s * half_w);

    VertOut o;
    o.pos       = mul(u_frame.view_proj, float4(world_pos, 1.0));
    o.uv        = float2(t, s);
    o.color     = edge_kind_color(edge.edge_kind);
    o.edge_meta = float4(edge_len, weight, pulse, focus_boost);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float t = inp.uv.x;
    float s = inp.uv.y;
    float abs_s = abs(s);

    float edge_len    = inp.edge_meta.x;
    float weight      = inp.edge_meta.y;
    float pulse       = inp.edge_meta.z;
    float focus_boost = inp.edge_meta.w;
    float time_s      = u_frame.camera_pos.w;

    // Directional chevron phase coordinate: '>' pointing strictly from src (t=0) -> dst (t=1)
    // At s=0 (center), phase is ahead; at |s|>0 (wings), phase trails behind -> forward chevron '>'!
    float scroll = time_s * (0.28 + pulse * 1.95);
    float chev_coord = t * max(edge_len * 3.4, 2.0) - abs_s * 0.46 - scroll;
    float fw_chev = max(fwidth(chev_coord), 1e-3);

    float chev_dist = abs(frac(chev_coord) - 0.5);
    float chevron = (1.0 - smoothstep(0.07, 0.07 + fw_chev * 1.35, chev_dist))
                  * (1.0 - smoothstep(0.68, 0.92, abs_s));

    // Optical waveguide core filament + twin outer cladding rails
    float core = exp(-abs_s * 7.5);
    float rails = exp(-abs(abs_s - 0.72) * 14.0) * 0.34;

    // Traveling live photon surge packet when pulse > 0.01
    float surge_t = frac(time_s * 1.45);
    float surge_pkt = (pulse > 0.01)
                    ? (exp(-pow((t - surge_t) * 5.5, 2.0)) * pulse)
                    : 0.0;

    // Socket taper near crystal centers so edges dock cleanly without burying crystal cores
    float socket_fade = smoothstep(0.0, 0.10, t) * smoothstep(1.0, 0.90, t);

    float base_gain = (0.34 + 0.18 * clamp(weight, 0.2, 1.5)) + focus_boost * 0.45 + pulse * 1.15;
    float3 waveguide = inp.color * ((core * 0.85 + rails) * base_gain);
    float3 chev_col  = lerp(inp.color, float3(1.25, 1.32, 1.42), 0.42 + pulse * 0.38)
                     * (chevron * (0.48 + focus_boost * 0.45 + pulse * 1.65));
    float3 flare_col = lerp(inp.color, float3(1.6, 1.5, 1.3), 0.55) * (surge_pkt * core * 1.85);

    float3 col = (waveguide + chev_col + flare_col) * socket_fade;
    float alpha = clamp((core + chevron * 0.75 + rails) * socket_fade, 0.0, 0.95);
    return float4(col, alpha);
}
