// sim_physarum_agents.slang — Live GPU compute 12-species 3D Physarum mycelium swarm (16,384 agents)
// Agents sense the 256x256 pheromone lattice across the full [-15, +15] world volume,
// steer toward active Strata nodes, deflect around Ed25519-sealed crystal walls, and atomically
// deposit species-encoded bioluminescence.

import common;

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
RWStructuredBuffer<GpuPhysarumAgent> agents;

[[vk::binding(2, 0)]]
StructuredBuffer<uint> trail_prev;

[[vk::binding(3, 0)]]
RWStructuredBuffer<Atomic<uint>> trail_curr;

[[vk::binding(4, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

static const uint TRAIL_DIM = 256u;
static const float WORLD_EXTENT = 15.0;

uint world_to_cell(float2 xz)
{
    float2 uv = clamp((xz / (WORLD_EXTENT * 2.0)) + 0.5, 0.0, 0.9999);
    uint gx = uint(uv.x * float(TRAIL_DIM));
    uint gz = uint(uv.y * float(TRAIL_DIM));
    return gz * TRAIL_DIM + gx;
}

float sense_trail(float2 pos, float angle, float dist)
{
    float2 p = pos + float2(cos(angle), sin(angle)) * dist;
    return float(trail_prev[world_to_cell(p)]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uint3 gid : SV_DispatchThreadID)
{
    uint idx = gid.x;
    if (idx >= 16384u)
    {
        return;
    }

    GpuPhysarumAgent ag = agents[idx];
    float3 pos = ag.pos_heading.xyz;
    float heading = ag.pos_heading.w;
    float species = ag.vel_species.w;

    float dt = clamp(u_frame.resolution_dt.z, 0.004, 0.05);
    float time_s = u_frame.camera_pos.w;

    // 3-sensor chemotaxis across full [-15, +15] world floor
    float sensor_angle = 0.42 + 0.02 * species;
    float sensor_dist = 0.85;
    float f_fwd = sense_trail(pos.xz, heading, sensor_dist);
    float f_left = sense_trail(pos.xz, heading + sensor_angle, sensor_dist);
    float f_right = sense_trail(pos.xz, heading - sensor_angle, sensor_dist);

    uint rnd = pcg_hash(idx ^ (u_frame.sector_and_commits.w * 7919u));
    float jitter = (float(rnd & 0xFFFFu) / 65535.0) - 0.5;

    float turn_speed = 2.8;
    if (f_fwd > f_left && f_fwd > f_right)
    {
        heading += jitter * 0.25 * dt;
    }
    else if (f_left > f_right)
    {
        heading += turn_speed * dt;
    }
    else if (f_right > f_left)
    {
        heading -= turn_speed * dt;
    }
    else
    {
        heading += jitter * turn_speed * 1.4 * dt;
    }

    // Gravitate toward species-paired Strata attractor node & deflect around Ed25519-sealed walls
    uint node_count = max(u_frame.telemetry_counts.x, 1u);
    uint target_nid = (uint(species) * 3u + (idx % 5u)) % min(node_count, 64u);
    GpuStrataNode target = u_nodes[target_nid];
    float3 to_node = target.pos_stability.xyz * 2.4 - pos;
    float d_node = length(to_node.xz);

    if (target.flags_ids.y != 0u && d_node < 1.6)
    {
        // Ed25519-sealed reflective obstacle boundary
        heading += 2.4 * dt;
    }
    else if (d_node > 0.8)
    {
        float target_ang = atan2(to_node.z, to_node.x);
        float diff = atan2(sin(target_ang - heading), cos(target_ang - heading));
        heading += diff * 0.55 * dt;
    }

    // Gentle orbital vortex + vertical 3D harmonic undulation
    float speed = (2.1 + 0.14 * species) * (1.0 + u_frame.energy_flux.x * 0.85);
    float vx = cos(heading) * speed;
    float vz = sin(heading) * speed;
    float target_y = 0.85 * sin(pos.x * 0.35 + time_s * 0.8 + species) * cos(pos.z * 0.35 - time_s * 0.6) - 0.55;
    float vy = (target_y - pos.y) * 1.8;

    pos += float3(vx, vy, vz) * dt;

    // Wrap smoothly inside [-WORLD_EXTENT, +WORLD_EXTENT] so filaments fill the entire screen periphery
    if (abs(pos.x) > WORLD_EXTENT)
    {
        pos.x = -sign(pos.x) * (WORLD_EXTENT - 0.2);
    }
    if (abs(pos.z) > WORLD_EXTENT)
    {
        pos.z = -sign(pos.z) * (WORLD_EXTENT - 0.2);
    }

    ag.pos_heading = float4(pos, heading);
    ag.vel_species = float4(vx, vy, vz, species);
    agents[idx] = ag;

    // Atomically deposit quantized pheromone luminescence
    uint cell = world_to_cell(pos.xz);
    uint deposit = uint(340.0 + u_frame.energy_flux.x * 420.0);
    trail_curr[cell].add(deposit);
}
