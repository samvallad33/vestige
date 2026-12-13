// sim_physarum_decay.slang — GPU compute 256x256 pheromone trail diffusion & exponential decay
// Prepares `trail_curr` (Atomic<uint> fixed-point pheromone lattice) from `trail_prev`.

import common;

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> trail_prev;

[[vk::binding(2, 0)]]
RWStructuredBuffer<Atomic<uint>> trail_curr;

static const uint TRAIL_DIM = 256u;

uint trail_idx(int x, int y)
{
    uint wx = uint((x + int(TRAIL_DIM)) % int(TRAIL_DIM));
    uint wy = uint((y + int(TRAIL_DIM)) % int(TRAIL_DIM));
    return wy * TRAIL_DIM + wx;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID)
{
    uint idx = gid.x;
    if (idx >= TRAIL_DIM * TRAIL_DIM)
    {
        return;
    }

    int x = int(idx % TRAIL_DIM);
    int y = int(idx / TRAIL_DIM);

    float c = float(trail_prev[idx]);
    float blur = (
        c * 4.0 +
        float(trail_prev[trail_idx(x - 1, y)]) +
        float(trail_prev[trail_idx(x + 1, y)]) +
        float(trail_prev[trail_idx(x, y - 1)]) +
        float(trail_prev[trail_idx(x, y + 1)])
    ) * 0.125;

    float decay = 0.935 + 0.03 * clamp(u_frame.energy_flux.x, 0.0, 1.0);
    uint next_val = uint(clamp(blur * decay, 0.0, 65000.0));
    trail_curr[idx].store(next_val);
}
