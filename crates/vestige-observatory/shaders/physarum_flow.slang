// physarum_flow.slang — Renders 16,384 instanced 3D velocity-stretched bioluminescent
// Physarum spore filaments across the entire [-15, +15] 3D observatory volume.

import common;

struct VertOut
{
    float4 pos   : SV_Position;
    float2 uv    : TEXCOORD0;
    float3 color : COLOR0;
    float  alpha : TEXCOORD1;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuPhysarumAgent> agents;

float3 species_palette(float sp)
{
    float t = frac(sp / 12.0);
    float3 c0 = float3(0.08, 0.88, 1.00); // electric cyan
    float3 c1 = float3(0.14, 0.96, 0.64); // emerald plasma
    float3 c2 = float3(0.64, 0.32, 1.00); // ultraviolet
    float3 c3 = float3(1.00, 0.78, 0.34); // champagne gold
    if (t < 0.33)
    {
        return lerp(c0, c1, t * 3.0);
    }
    if (t < 0.66)
    {
        return lerp(c1, c2, (t - 0.33) * 3.0);
    }
    return lerp(c2, c3, (t - 0.66) * 3.0);
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    GpuPhysarumAgent ag = agents[iid];
    float3 center = ag.pos_heading.xyz;
    float3 vel = ag.vel_species.xyz;
    float sp = ag.vel_species.w;

    uint corner = vid % 6u;
    float ux = (corner == 1u || corner == 2u || corner == 4u) ? 1.0 : -1.0;
    float uy = (corner == 2u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    float3 cam_to_p = normalize(center - u_frame.camera_pos.xyz);
    float3 dir = normalize(vel + float3(1e-4, 0.0, 0.0));
    float3 side = normalize(cross(cam_to_p, dir) + float3(0.0, 1e-4, 0.0));

    float len = 0.085 + length(vel) * 0.025;
    float thickness = 0.015;
    float3 world_pos = center + dir * (ux * len) + side * (uy * thickness);

    float dist = length(center - u_frame.camera_pos.xyz);
    float sector_gain = clamp(u_frame.sector_weights.x * 0.75 + u_frame.sector_weights.z * 1.0 + 0.15, 0.0, 1.15);
    float vis = exp(-dist * 0.075) * sector_gain;

    VertOut o;
    o.pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    o.uv = float2(ux, uy);
    o.color = species_palette(sp) * (0.34 + u_frame.energy_flux.x * 0.28);
    o.alpha = clamp(vis * 0.42, 0.02, 0.55);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float d2 = dot(inp.uv, inp.uv);
    float glow = exp(-d2 * 4.5);
    return float4(inp.color * glow * inp.alpha, glow * inp.alpha);
}
