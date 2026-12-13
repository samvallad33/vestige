// strata_chladni.slang — 24-vertex (8-triangle) 3D octahedral crystal shards per Strata node
// with Slang [Differentiable] fwd_diff Chladni/Gyroid normals, sector-morphing spatial formations,
// and 1-spp decorrelated ReSTIR champagne-gold GI.

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float4 color     : COLOR0;
    float  stability : TEXCOORD2;
    float  salience  : TEXCOORD3;
    float  sealed    : TEXCOORD4;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

[Differentiable]
float chladni_gyroid_potential(float3 p, no_diff float m, no_diff float n, no_diff float phase)
{
    float chladni = cos(m * p.x + phase) * cos(n * p.z) - cos(n * p.x) * cos(m * p.z + phase);
    float gyroid = sin(p.x) * cos(p.y) + sin(p.y) * cos(p.z) + sin(p.z) * cos(p.x);
    return chladni * 0.6 + gyroid * 0.4;
}

float3 analytic_nodal_gradient(float3 p, float m, float n, float phase)
{
    DifferentialPair<float3> dp_x = diffPair(p, float3(1.0, 0.0, 0.0));
    DifferentialPair<float3> dp_y = diffPair(p, float3(0.0, 1.0, 0.0));
    DifferentialPair<float3> dp_z = diffPair(p, float3(0.0, 0.0, 1.0));
    float gx = fwd_diff(chladni_gyroid_potential)(dp_x, m, n, phase).d;
    float gy = fwd_diff(chladni_gyroid_potential)(dp_y, m, n, phase).d;
    float gz = fwd_diff(chladni_gyroid_potential)(dp_z, m, n, phase).d;
    return normalize(float3(gx, gy, gz) + float3(0.0, 1e-4, 0.0));
}

void octahedron_face_vert(uint vid, out float3 local_v, out float3 face_n)
{
    uint face = (vid / 3u) % 8u;
    uint corner = vid % 3u;

    float sx = ((face & 1u) != 0u) ? -1.0 : 1.0;
    float sy = ((face & 2u) != 0u) ? -1.0 : 1.0;
    float sz = ((face & 4u) != 0u) ? -1.0 : 1.0;

    float3 vx = float3(sx, 0.0, 0.0);
    float3 vy = float3(0.0, sy * 1.45, 0.0);
    float3 vz = float3(0.0, 0.0, sz);

    bool flip = ((sx * sy * sz) < 0.0);
    if (corner == 0u)
    {
        local_v = vy;
    }
    else if ((corner == 1u && !flip) || (corner == 2u && flip))
    {
        local_v = vx;
    }
    else
    {
        local_v = vz;
    }
    face_n = normalize(float3(sx, sy * 0.68, sz));
}

public float3 eval_sector_node_center(GpuStrataNode node, uint iid, uint active_sector, float time_s)
{
    float3 base_p = node.pos_stability.xyz * 1.45;
    float fi = float(iid);

    if (active_sector == 1u)
    {
        // Guard: Wide outer perimeter firewall ring so the central Kerr black hole is 100% unobstructed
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
    GpuStrataNode node = u_nodes[iid];
    float stability = max(node.pos_stability.w, 0.2);
    float salience = max(node.vel_salience.w, 0.15);
    float sealed = float(node.flags_ids.y);
    float time_s = u_frame.camera_pos.w;

    float3 local_v;
    float3 face_n;
    octahedron_face_vert(vid, local_v, face_n);

    float spin = time_s * (0.8 + salience * 0.9) + float(iid) * 0.77;
    float cs = cos(spin);
    float ss = sin(spin);
    float3 rot_v = float3(local_v.x * cs - local_v.z * ss, local_v.y, local_v.x * ss + local_v.z * cs);
    float3 rot_n = float3(face_n.x * cs - face_n.z * ss, face_n.y, face_n.x * ss + face_n.z * cs);

    float scale = (0.068 + 0.048 * clamp(stability, 0.2, 2.2)) * (1.0 + u_frame.energy_flux.x * 0.18);
    float3 center = eval_sector_node_center(node, iid, u_frame.sector_and_commits.x, time_s);
    float3 world_pos = center + rot_v * scale;

    float wave_amp = (1.0 - sealed) * 0.035 * sin(world_pos.x * 3.5 + time_s * 3.0) * cos(world_pos.z * 3.5);
    world_pos.y += wave_amp;

    float3 nodal_n = analytic_nodal_gradient(world_pos * 1.4, 3.0, 5.0, node.color_phase.w + time_s * 0.4);

    VertOut o;
    o.world_pos = world_pos;
    o.pos = mul(u_frame.view_proj, float4(world_pos, 1.0));
    o.normal = normalize(lerp(rot_n, nodal_n, 0.38));
    o.color = float4(node.color_phase.rgb, 1.0);
    o.stability = stability;
    o.salience = salience;
    o.sealed = sealed;
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float3 n = normalize(inp.normal);
    float3 v = normalize(u_frame.camera_pos.xyz - inp.world_pos);
    float fresnel = pow(1.0 - max(dot(n, v), 0.0), 2.8);

    float3 rsb_pos = q16_vec4(u_frame.rsb_anchor_q16).xyz;
    float rsb_boost = max(q16_to_float(u_frame.rsb_anchor_q16.w), 0.0) + u_frame.energy_flux.z * 1.2;
    uint seed = pcg_hash(uint(abs(inp.world_pos.x * 1000.0)) ^ uint(abs(inp.world_pos.z * 1000.0)));
    float jitter = float(seed & 0xFFFFu) / 65535.0;

    float3 light_dir = normalize(rsb_pos - inp.world_pos + float3(0.02 * (jitter - 0.5), 0.35, 0.0));
    float dist2 = max(dot(rsb_pos - inp.world_pos, rsb_pos - inp.world_pos), 0.45);
    float ndotl = max(dot(n, light_dir), 0.0);

    float3 champagne_gold = float3(1.10, 0.85, 0.42);
    float3 sealed_violet = float3(0.66, 0.48, 1.30);
    float3 gi = champagne_gold * (ndotl * (0.45 + rsb_boost * 1.2) / dist2);

    float nodal_line = exp(-abs(chladni_gyroid_potential(inp.world_pos * 1.4, 3.0, 5.0, u_frame.camera_pos.w * 0.4)) * 7.5);
    float3 crystal_col = lerp(inp.color.rgb, sealed_violet, inp.sealed * 0.65);
    float3 emissive = crystal_col * (0.48 + 0.95 * nodal_line + 1.35 * fresnel)
                    + champagne_gold * (inp.salience * 0.35 + fresnel * 0.25);

    return float4(emissive + gi, 0.96);
}
