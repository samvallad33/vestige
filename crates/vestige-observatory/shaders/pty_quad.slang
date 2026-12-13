// pty_quad.slang — World-space curved 3D holographic terminal visor glass
// Sampling offscreen VT/OSC-133 terminal texture with CRT scanlines, registration ticks, and HDR bloom border.

import common;

struct VertOut
{
    float4 pos          : SV_Position;
    float2 uv           : TEXCOORD0;
    float  blocked_glow : TEXCOORD1;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
Texture2D<float4> pty_tex;

[[vk::binding(2, 0)]]
SamplerState pty_sampler;

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    uint seg = vid / 6u;
    uint corner = vid % 6u;
    uint ox = (corner == 1u || corner == 2u || corner == 4u) ? 1u : 0u;
    uint oy = (corner == 2u || corner == 4u || corner == 5u) ? 1u : 0u;

    float u = float(seg + ox) / 16.0;
    float v = float(oy);

    float time_s = u_frame.camera_pos.w;
    float theta = (u - 0.5) * 0.85;
    float radius = 2.6;
    float hover = 0.08 * sin(time_s * 1.4);

    float3 local_pos = float3(
        sin(theta) * radius + 2.15,
        (v - 0.5) * 1.45 + 0.72 + hover,
        -cos(theta) * radius + 1.15
    );

    VertOut o;
    o.pos = mul(u_frame.view_proj, float4(local_pos, 1.0));
    o.uv = float2(u, 1.0 - v);
    o.blocked_glow = clamp(u_frame.energy_flux.y + (u_frame.telemetry_counts.z > 0u ? 0.35 : 0.0), 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float4 texel = pty_tex.Sample(pty_sampler, inp.uv);
    float scanline = 0.88 + 0.12 * sin(inp.uv.y * 256.0 + u_frame.camera_pos.w * 8.0);

    float bx = min(inp.uv.x, 1.0 - inp.uv.x);
    float by = min(inp.uv.y, 1.0 - inp.uv.y);
    float border_mask = exp(-min(bx, by) * 65.0);
    float corner_reticle = (bx < 0.06 && by < 0.06) ? exp(-min(bx, by) * 120.0) : 0.0;

    float3 frame_col = lerp(float3(0.12, 0.92, 1.15), float3(1.45, 0.24, 0.42), inp.blocked_glow);
    float3 glass_bg = float3(0.015, 0.045, 0.095) * 0.65;
    float3 content = max(texel.rgb * 1.35 * scanline, glass_bg);

    float3 col = content + frame_col * (border_mask * 1.15 + corner_reticle * 1.4);
    return float4(col, 0.88);
}
