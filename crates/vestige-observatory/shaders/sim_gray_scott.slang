// sim_gray_scott.slang — Live GPU compute Gray-Scott reaction-diffusion (128x128 ping-pong)
// Feed rate `F` driven by RSB retroactive salience backfill; Kill rate `k` driven by FSRS-7 stability;
// Live telemetry impulses inject fresh mitotic Turing-pattern wave seeds across the ocean.

import common;

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<float2> rd_in;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float2> rd_out;

static const uint RD_DIM = 128u;

uint wrap_idx(int x, int y)
{
    uint wx = uint((x + int(RD_DIM)) % int(RD_DIM));
    uint wy = uint((y + int(RD_DIM)) % int(RD_DIM));
    return wy * RD_DIM + wx;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID)
{
    if (gid.x >= RD_DIM || gid.y >= RD_DIM)
    {
        return;
    }

    int x = int(gid.x);
    int y = int(gid.y);
    uint idx = gid.y * RD_DIM + gid.x;

    float2 c = rd_in[idx];
    float2 n = rd_in[wrap_idx(x, y - 1)];
    float2 s = rd_in[wrap_idx(x, y + 1)];
    float2 w = rd_in[wrap_idx(x - 1, y)];
    float2 e = rd_in[wrap_idx(x + 1, y)];
    float2 nw = rd_in[wrap_idx(x - 1, y - 1)];
    float2 ne = rd_in[wrap_idx(x + 1, y - 1)];
    float2 sw = rd_in[wrap_idx(x - 1, y + 1)];
    float2 se = rd_in[wrap_idx(x + 1, y + 1)];

    // 9-point isotropic Laplacian for organic coral/mitosis Turing waves
    float2 lap = (n + s + w + e) * 0.20 + (nw + ne + sw + se) * 0.05 - c;

    float rsb_boost = clamp(q16_to_float(u_frame.rsb_anchor_q16.w), 0.0, 3.0);
    float feed = 0.037 + 0.012 * clamp(rsb_boost * 0.4 + u_frame.energy_flux.z, 0.0, 1.0);
    float kill = 0.060 + 0.003 * sin(u_frame.camera_pos.w * 0.25);

    float u = c.x;
    float v = c.y;
    float uvv = u * v * v;

    // Step 2 sub-iterations worth of reaction rate per frame for crisp lively Turing fronts
    float dt = 0.92;
    float next_u = clamp(u + (0.2097 * lap.x - uvv + feed * (1.0 - u)) * dt, 0.0, 1.0);
    float next_v = clamp(v + (0.1050 * lap.y + uvv - (feed + kill) * v) * dt, 0.0, 1.0);

    // Live telemetry wave injection at moving orbital foci when pulses fire
    float2 uv = (float2(gid.xy) / float(RD_DIM)) * 2.0 - 1.0;
    float time_s = u_frame.camera_pos.w;
    float2 seed_pos = float2(cos(time_s * 0.7), sin(time_s * 0.5)) * 0.45;
    float d_seed = length(uv - seed_pos);
    if (u_frame.energy_flux.x > 0.45 && d_seed < 0.08)
    {
        next_v = max(next_v, 0.48);
    }

    rd_out[idx] = float2(next_u, next_v);
}
