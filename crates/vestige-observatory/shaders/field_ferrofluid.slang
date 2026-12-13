// field_ferrofluid.slang — Horizon-to-horizon (40x40 world units, 96x96 tessellation)
// Specular magnetic ferrofluid ocean sculpted by Slang [Differentiable] fwd_diff normals,
// live 128x128 Gray-Scott reaction-diffusion Turing ridges, and 256x256 Physarum mycelium luminescence.

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float2 grid_uv   : TEXCOORD2;
    float  turing_v  : TEXCOORD3;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<float2> rd_state;

[[vk::binding(2, 0)]]
StructuredBuffer<uint> trail_state;

static const uint GRID_N = 96u;
static const float OCEAN_SPAN = 40.0;

float sample_rd_v(float2 uv)
{
    float2 wuv = frac(uv * 2.0);
    float2 p = wuv * 127.0;
    int x0 = int(floor(p.x)) & 127;
    int y0 = int(floor(p.y)) & 127;
    int x1 = (x0 + 1) & 127;
    int y1 = (y0 + 1) & 127;
    float2 f = frac(p);

    float v00 = rd_state[uint(y0 * 128 + x0)].y;
    float v10 = rd_state[uint(y0 * 128 + x1)].y;
    float v01 = rd_state[uint(y1 * 128 + x0)].y;
    float v11 = rd_state[uint(y1 * 128 + x1)].y;

    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

[Differentiable]
float ferrofluid_height(float2 xz, no_diff float2 anchor, no_diff float excitation, no_diff float time_s)
{
    float2 d = xz - anchor;
    float r = sqrt(dot(d, d) + 0.08);
    // Central Rosensweig magnetic crown spikes + traveling outer capillary gravity waves
    float crown = exp(-r * 0.28) * (0.45 + excitation * 1.45);
    float spikes = pow(max(0.0, cos(xz.x * 3.8 + time_s * 1.9) * cos(xz.y * 3.8 - time_s * 1.5)), 2.0);
    float ocean_swell = 0.22 * sin(r * 1.35 - time_s * 2.4) * exp(-r * 0.045)
                      + 0.12 * cos(xz.x * 0.85 - xz.y * 0.75 + time_s * 1.2);
    return crown * spikes + ocean_swell;
}

float3 ferrofluid_normal(float2 xz, float2 anchor, float excitation, float time_s)
{
    DifferentialPair<float2> dx = diffPair(xz, float2(1.0, 0.0));
    DifferentialPair<float2> dz = diffPair(xz, float2(0.0, 1.0));
    float dhdx = fwd_diff(ferrofluid_height)(dx, anchor, excitation, time_s).d;
    float dhdz = fwd_diff(ferrofluid_height)(dz, anchor, excitation, time_s).d;
    return normalize(float3(-dhdx, 1.0, -dhdz));
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    uint cell = vid / 6u;
    uint corner = vid % 6u;
    uint gx = cell % GRID_N;
    uint gz = cell / GRID_N;

    uint ox = (corner == 1u || corner == 2u || corner == 4u) ? 1u : 0u;
    uint oz = (corner == 2u || corner == 4u || corner == 5u) ? 1u : 0u;

    float2 uv = float2(float(gx + ox), float(gz + oz)) / float(GRID_N);
    float2 xz = (uv - 0.5) * OCEAN_SPAN;

    float4 rsb = q16_vec4(u_frame.rsb_anchor_q16);
    float field_w = u_frame.sector_weights.z;
    float excitation = max(rsb.w, 0.25) + u_frame.energy_flux.x * 0.85 + field_w * 0.45;
    float time_s = u_frame.camera_pos.w;

    float tv = sample_rd_v(uv);
    float h = ferrofluid_height(xz, rsb.xz, excitation, time_s) + tv * (0.42 + field_w * 0.65);

    // Elevate ocean floor into foreground centerpiece in Field sector, deeper cathedral floor in Palace
    float base_y = lerp(-2.15, -1.25, field_w);
    float3 world_pos = float3(xz.x, base_y + h, xz.y);

    VertOut o;
    o.world_pos = world_pos;
    o.normal = ferrofluid_normal(xz, rsb.xz, excitation, time_s);
    o.grid_uv = uv;
    o.turing_v = tv;
    o.pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float vis = clamp(u_frame.sector_weights.z + u_frame.sector_weights.x * 0.68, 0.0, 1.0);
    if (vis < 0.02)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float r = length(inp.world_pos.xz);
    float horizon_fade = smoothstep(OCEAN_SPAN * 0.5, OCEAN_SPAN * 0.20, r);
    if (horizon_fade <= 0.002)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float3 n = normalize(inp.normal);
    float3 v = normalize(u_frame.camera_pos.xyz - inp.world_pos);
    float3 refl_dir = reflect(-v, n);

    // True environment reflection of the 2100 Cyber-Nebula dome!
    float3 sky_refl = eval_cyber_nebula(refl_dir, u_frame.camera_pos.w, u_frame.sector_weights, u_frame.energy_flux);

    float fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.5);
    float3 h_vec = normalize(v + normalize(float3(0.35, 0.88, -0.32)));
    float spec = pow(max(dot(n, h_vec), 0.0), 72.0);

    // Sample live 256x256 Physarum pheromone lattice projected onto the ferrofluid membrane
    float2 trail_uv = clamp((inp.world_pos.xz / 30.0) + 0.5, 0.0, 0.999);
    uint tx = uint(trail_uv.x * 256.0);
    uint tz = uint(trail_uv.y * 256.0);
    float pheromone = clamp(float(trail_state[tz * 256u + tx]) / 9000.0, 0.0, 1.6);

    float3 liquid_obsidian = float3(0.015, 0.032, 0.068) + sky_refl * (0.45 + 0.85 * fresnel);
    float3 emerald_rim = float3(0.10, 0.96, 0.72) * fresnel * 1.15;
    float3 gold_spec = float3(1.0, 0.84, 0.46) * spec * 2.8;
    float3 turing_biolum = lerp(float3(0.06, 0.68, 0.96), float3(1.0, 0.78, 0.34), inp.turing_v)
                         * smoothstep(0.08, 0.42, inp.turing_v) * (0.95 + u_frame.sector_weights.z * 0.9);
    float3 mycelium_glow = float3(0.38, 0.92, 1.0) * pheromone * 0.55;

    float3 col = liquid_obsidian + emerald_rim + gold_spec + turing_biolum + mycelium_glow;
    return float4(col * vis, horizon_fade * (0.72 + 0.24 * u_frame.sector_weights.z));
}
