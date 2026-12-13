// causal_edges.slang — Instanced 3D volumetric plasma beams connecting causally linked
// Strata nodes, RSB query anchors, and Subagent Passport branches with traveling light packets.

import common;

struct VertOut
{
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float3 color : COLOR0;
    float  phase : TEXCOORD1;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

float3 node_pos_for_sector(GpuStrataNode node, uint iid, uint active_sector, float time_s)
{
    float3 base_p = node.pos_stability.xyz * 1.45;
    float fi = float(iid);

    if (active_sector == 1u)
    {
        float ang = fi * (TAU / 48.0) + time_s * 0.22;
        float rad = 3.8 + 0.55 * sin(fi * 2.1);
        return float3(cos(ang) * rad, 0.35 * sin(ang * 3.0 + time_s), sin(ang) * rad);
    }
    if (active_sector == 4u)
    {
        float branch = float(iid % 5u) - 2.0;
        float depth = floor(fi / 5.0);
        float spread = 1.15 + depth * 0.55;
        return float3(
            branch * spread + 0.35 * sin(time_s + fi),
            1.8 - depth * 0.52,
            (depth - 2.5) * 1.15 + 0.35 * cos(time_s * 0.8 + fi)
        );
    }
    if (active_sector == 6u)
    {
        float ring = 1.4 + float(iid % 6u) * 0.85;
        float speed = 0.38 / (0.6 + ring * 0.35);
        float ang = fi * 0.83 + time_s * speed;
        return float3(cos(ang) * ring, 0.25 * sin(ang * 2.0 + fi), sin(ang) * ring);
    }
    if (active_sector == 5u)
    {
        float ang = fi * 0.55 - time_s * 0.32;
        float rad = 3.4 + 0.7 * sin(fi * 1.7);
        return float3(cos(ang) * rad, ((fi / 24.0) - 0.5) * 5.5, sin(ang) * rad);
    }

    float orbit_a = time_s * 0.16 + node.color_phase.w * 0.25;
    float ca = cos(orbit_a);
    float sa = sin(orbit_a);
    return float3(
        base_p.x * ca - base_p.z * sa,
        base_p.y + 0.22 * sin(time_s * 1.4 + fi * 0.7) + 0.35,
        base_p.x * sa + base_p.z * ca
    );
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    uint node_count = max(u_frame.telemetry_counts.x, 2u);
    uint a_idx = iid % node_count;
    uint stride = ((iid / node_count) == 0u) ? 1u : 5u;
    uint b_idx = (a_idx + stride) % node_count;

    float time_s = u_frame.camera_pos.w;
    uint sector = u_frame.sector_and_commits.x;

    GpuStrataNode na = u_nodes[a_idx];
    GpuStrataNode nb = u_nodes[b_idx];

    float3 pa = node_pos_for_sector(na, a_idx, sector, time_s);
    float3 pb = node_pos_for_sector(nb, b_idx, sector, time_s);

    uint corner = vid % 6u;
    float t = (corner == 1u || corner == 2u || corner == 4u) ? 1.0 : 0.0;
    float s = (corner == 2u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    float3 p_line = lerp(pa, pb, t);
    p_line += normalize(p_line + float3(0.0, 0.25, 0.0)) * (sin(t * PI) * 0.18);

    float3 seg_dir = normalize(pb - pa + float3(1e-4, 0.0, 0.0));
    float3 view_dir = normalize(p_line - u_frame.camera_pos.xyz);
    float3 side = normalize(cross(view_dir, seg_dir) + float3(0.0, 1e-4, 0.0));

    float width = 0.018 * (1.0 + u_frame.energy_flux.x * 0.45);
    float3 world_pos = p_line + side * (s * width);

    VertOut o;
    o.pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    o.uv = float2(t, s);
    o.color = lerp(na.color_phase.rgb, nb.color_phase.rgb, t);
    o.phase = float(iid) * 0.37;
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float time_s = u_frame.camera_pos.w;
    float core = exp(-inp.uv.y * inp.uv.y * 6.5);

    float packet_pos = frac(time_s * 0.85 + inp.phase);
    float packet = exp(-pow((inp.uv.x - packet_pos) * 8.5, 2.0));

    float3 base_beam = inp.color * (0.24 + u_frame.energy_flux.x * 0.32);
    float3 photon_col = float3(1.15, 0.92, 0.54) * packet * 1.35;
    float end_fade = sin(inp.uv.x * PI);

    float3 col = (base_beam + photon_col) * core * end_fade;
    return float4(col, clamp(core * end_fade * 0.75, 0.0, 0.90));
}
