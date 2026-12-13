// ledger_helix.slang — Towering 3D BLAKE3 Double-Helix Cryptographic Crystal Spine
// with Ed25519 / ML-DSA-65 vertical sealing pillars spanning floor-to-ceiling in Ledger
// and standing as a glowing peripheral audit spire in Palace.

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

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    float ledger_w = u_frame.sector_weights.w;
    float vis = clamp(ledger_w + u_frame.sector_weights.x * 0.30, 0.0, 1.0);

    float time_s = u_frame.camera_pos.w;
    uint part = iid % 3u; // 0 = Strand A crystal, 1 = Strand B crystal, 2 = Merkle cross-rung / Ed25519 pillar
    uint rung = iid / 3u; // 0..63

    float p = float(rung) / 63.0;
    float y = (p - 0.5) * 11.5; // Towers from -5.75 to +5.75 vertically!
    float theta = p * TAU * 3.5 - time_s * 0.75;
    float radius = lerp(1.15, 2.05, ledger_w);

    // Offset to peripheral background spire when in Palace, centered monument when in Ledger
    float3 spire_offset = lerp(float3(-5.8, 0.0, 4.2), float3(0.0, 0.0, 0.0), ledger_w);

    float3 a_pos = spire_offset + float3(cos(theta) * radius, y, sin(theta) * radius);
    float3 b_pos = spire_offset + float3(cos(theta + PI) * radius, y, sin(theta + PI) * radius);

    uint corner = vid % 6u;
    float ux = (corner == 1u || corner == 2u || corner == 4u) ? 1.0 : -1.0;
    float uy = (corner == 2u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    float3 world_pos;
    float3 col;

    uint seed = pcg_hash(rung ^ u_frame.sector_and_commits.z);
    bool is_sealed_commit = ((seed & 3u) == 0u);

    if (part < 2u)
    {
        float3 center = (part == 0u) ? a_pos : b_pos;
        float3 view_dir = normalize(center - u_frame.camera_pos.xyz);
        float3 right = normalize(cross(float3(0.0, 1.0, 0.0), view_dir) + float3(1e-4, 0.0, 0.0));
        float3 up = cross(view_dir, right);
        float sz = is_sealed_commit ? 0.22 : 0.14;
        world_pos = center + (right * ux + up * uy) * sz;

        col = (part == 0u)
            ? float3(0.12, 0.88, 1.15)
            : (is_sealed_commit ? float3(1.35, 0.92, 0.38) : float3(0.68, 0.38, 1.25));
    }
    else
    {
        // Cross-rung connecting Strand A <-> Strand B (or towering Ed25519 vertical laser pillar every 8th rung)
        if ((rung % 8u) == 0u)
        {
            float3 pillar_c = spire_offset + float3(cos(theta) * (radius * 1.35), 0.0, sin(theta) * (radius * 1.35));
            float3 view_dir = normalize(pillar_c - u_frame.camera_pos.xyz);
            float3 right = normalize(cross(float3(0.0, 1.0, 0.0), view_dir) + float3(1e-4, 0.0, 0.0));
            world_pos = pillar_c + right * (ux * 0.045) + float3(0.0, uy * 6.5, 0.0);
            col = float3(1.25, 0.86, 0.40) * (0.65 + u_frame.energy_flux.w * 1.4);
        }
        else
        {
            float t = ux * 0.5 + 0.5;
            float3 line_p = lerp(a_pos, b_pos, t);
            float3 seg_dir = normalize(b_pos - a_pos + float3(1e-4, 0.0, 0.0));
            float3 view_dir = normalize(line_p - u_frame.camera_pos.xyz);
            float3 side = normalize(cross(view_dir, seg_dir) + float3(0.0, 1e-4, 0.0));
            world_pos = line_p + side * (uy * 0.035);
            col = float3(1.10, 0.78, 0.34);
        }
    }

    VertOut o;
    o.pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    o.uv = float2(ux, uy);
    o.color = col * (1.0 + u_frame.energy_flux.w * 0.9);
    o.alpha = vis;
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    if (inp.alpha < 0.02)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float glow = exp(-dot(inp.uv, inp.uv) * 2.6);
    return float4(inp.color * glow * inp.alpha, glow * inp.alpha * 0.9);
}
