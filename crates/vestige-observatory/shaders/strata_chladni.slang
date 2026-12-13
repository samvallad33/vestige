// strata_chladni.slang — Procedural machined crystalline polyhedra (ZERO spheres, ZERO cubes):
// - node_kind == 1 (Directive / Rule / Antibody): Tall asymmetric forged Amber-Gold (#f59e0b)
//   hexagonal double-bipyramid sentinel (y elongated 1.55x).
// - node_kind == 2 (Live Intercept Target / Block Anomaly): Sharp Crimson-Rose (#f43f5e)
//   oblique tactical prism shard when blocked, or Emerald (#10b981) prism when passed.
// - node_kind == 0 (Verified Strata Memory / Decision / Fact): Precision faceted crystalline
//   octahedron in Ice-Cyan (#38bdf8) / Emerald-Teal (#14b8a6) / Royal-Violet (#a855f7)
//   modulated by real FSRS-7 retention.
// - Subpart 2 (vid 36..42): Rotating 45-degree diamond Vernier locking reticle halo on
//   hovered, selected, sealed, or actively flaring crystals.

import common;

struct VertOut
{
    float4 pos        : SV_Position;
    float3 world_pos  : TEXCOORD0;
    float3 local_pos  : TEXCOORD1;
    float3 normal     : TEXCOORD2;
    float3 bary       : TEXCOORD3;
    float2 halo_uv    : TEXCOORD4;
    float4 base_col   : COLOR0;
    // [retention, birth_flare, hit_energy, is_halo]
    float4 state_a    : TEXCOORD5;
    // [sealed, hovered, selected, stability]
    float4 state_b    : TEXCOORD6;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

float3 hex_girdle_vertex(uint idx, uint node_kind)
{
    uint k = idx % 6u;
    float ang = float(k) * (TAU / 6.0);
    if (node_kind == 1u)
    {
        // Forged asymmetric double-bipyramid sentinel girdle
        float r = ((k & 1u) == 0u) ? 0.94 : 0.74;
        return float3(cos(ang) * r, 0.14, sin(ang) * r);
    }
    if (node_kind == 2u)
    {
        // Sharp oblique tactical prism blade girdle
        float rx = ((k % 3u) == 0u) ? 1.16 : 0.56;
        float rz = ((k % 3u) == 0u) ? 0.54 : 0.86;
        return float3(cos(ang) * rx + 0.06, -0.05, sin(ang) * rz);
    }
    // node_kind == 3: Subagent Passport faceted gem prism
    float rp = 0.88;
    float y_off = ((k & 1u) == 0u) ? 0.18 : -0.18;
    return float3(cos(ang) * rp, y_off, sin(ang) * rp);
}

void build_crystal_triangle(uint tri, uint node_kind, out float3 p0, out float3 p1, out float3 p2, out bool active)
{
    if (node_kind == 0u)
    {
        // Precision 8-face crystalline octahedron (tri 0..7); tri 8..11 collapsed cleanly
        if (tri >= 8u)
        {
            p0 = float3(0.0);
            p1 = float3(0.0);
            p2 = float3(0.0);
            active = false;
            return;
        }
        float sx = ((tri & 1u) != 0u) ? -1.0 : 1.0;
        float sy = ((tri & 2u) != 0u) ? -1.0 : 1.0;
        float sz = ((tri & 4u) != 0u) ? -1.0 : 1.0;

        float3 vy = float3(0.0, sy * 1.24, 0.0);
        float3 vx = float3(sx * 0.94, 0.0, 0.0);
        float3 vz = float3(0.0, 0.0, sz * 0.94);

        p0 = vy;
        if ((sx * sy * sz) > 0.0)
        {
            p1 = vx;
            p2 = vz;
        }
        else
        {
            p1 = vz;
            p2 = vx;
        }
        active = true;
        return;
    }

    // 12-face (6 upper + 6 lower) machined polyhedra for Directives (1), Intercept Shards (2), and Passports (3)
    active = true;
    uint seg = tri % 6u;
    bool is_upper = (tri < 6u);
    float3 g0 = hex_girdle_vertex(seg, node_kind);
    float3 g1 = hex_girdle_vertex(seg + 1u, node_kind);

    if (node_kind == 1u)
    {
        // Tall asymmetric forged Amber-Gold double-bipyramid sentinel (y elongated 1.55x)
        float3 apex = is_upper ? float3(0.0, 1.55, 0.0) : float3(0.0, -1.32, 0.0);
        p0 = apex;
        p1 = is_upper ? g0 : g1;
        p2 = is_upper ? g1 : g0;
    }
    else if (node_kind == 2u)
    {
        // Sharp oblique tactical prism shard
        float3 apex = is_upper ? float3(0.36, 1.38, -0.18) : float3(-0.34, -1.34, 0.18);
        p0 = apex;
        p1 = is_upper ? g0 : g1;
        p2 = is_upper ? g1 : g0;
    }
    else
    {
        // Subagent Passport faceted gem bipyramid
        float3 apex = is_upper ? float3(0.0, 1.28, 0.0) : float3(0.0, -1.28, 0.0);
        p0 = apex;
        p1 = is_upper ? g0 : g1;
        p2 = is_upper ? g1 : g0;
    }
}

float3 select_crystal_palette(uint node_kind, float retention, float verdict_state, float sealed)
{
    if (node_kind == 1u)
    {
        return COL_AMBER_GOLD;
    }
    if (node_kind == 2u)
    {
        // Blocked (verdict >= 1.5) -> Crimson-Rose (#f43f5e); Warn -> Amber (#f59e0b); Pass -> Emerald (#10b981)
        if (verdict_state >= 1.5)
        {
            return COL_CRIMSON_ROSE;
        }
        if (verdict_state >= 0.5)
        {
            return COL_AMBER_GOLD;
        }
        return COL_EMERALD;
    }
    if (node_kind == 3u)
    {
        return (verdict_state >= 1.5) ? COL_CRIMSON_ROSE : lerp(COL_ROYAL_VIOLET, COL_PASSPORT_GOLD, 0.45);
    }

    // node_kind == 0: Verified Strata Memory modulated by real FSRS-7 retention [0..1]
    float r = clamp(retention, 0.0, 1.0);
    float3 low_mid = lerp(COL_ROYAL_VIOLET, COL_EMERALD_TEAL, clamp(r * 1.8, 0.0, 1.0));
    float3 mem_col = lerp(low_mid, COL_ICE_CYAN, smoothstep(0.45, 0.95, r));
    return lerp(mem_col, lerp(mem_col, COL_ROYAL_VIOLET, 0.30), sealed * 0.45);
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    GpuStrataNode node = u_nodes[iid];
    float3 center = node.pos_stability.xyz;
    float stability = max(node.pos_stability.w, 0.15);
    float retention = clamp(node.target_retention.w, 0.0, 1.0);

    uint kind_bits = node.ids_flags.z;
    uint node_kind = kind_bits & 0xFFu;
    float sealed = ((kind_bits & 256u) != 0u) ? 1.0 : 0.0;

    float birth_flare = clamp(node.visual_state.x, 0.0, 1.5);
    float hit_energy  = clamp(node.visual_state.y, 0.0, 1.5);
    float verdict_st  = node.visual_state.z;
    float phase       = node.visual_state.w;

    float is_hovered  = (u_frame.counts.z == (iid + 1u)) ? 1.0 : 0.0;
    float is_selected = (u_frame.counts.w == (iid + 1u)) ? 1.0 : 0.0;
    float time_s      = u_frame.camera_pos.w;

    float3 palette = select_crystal_palette(node_kind, retention, verdict_st, sealed);

    // Crystal physical scale grounded in FSRS-7 stability + subtle tactile emphasis on hover/select
    float stab_log = log2(1.0 + clamp(stability, 0.1, 64.0)) * 0.16;
    float base_scale = (0.115 + min(stab_log, 0.085))
                     * (1.0 + is_hovered * 0.12 + is_selected * 0.18 + birth_flare * 0.22);

    VertOut o;
    o.base_col = float4(palette, 1.0);
    o.state_a  = float4(retention, birth_flare, hit_energy, 0.0);
    o.state_b  = float4(sealed, is_hovered, is_selected, stability);
    o.halo_uv  = float2(0.0);
    o.bary     = float3(0.3333);

    // Subpart 2 (vertices 36..41): Rotating 45-degree Diamond Vernier Reticle Halo
    if (vid >= 36u)
    {
        uint hvid = vid - 36u;
        bool show_halo = (is_hovered > 0.5) || (is_selected > 0.5) || (sealed > 0.5)
                      || (birth_flare > 0.04) || (hit_energy > 0.04);
        if (!show_halo)
        {
            o.world_pos = center;
            o.local_pos = float3(0.0);
            o.normal    = float3(0.0, 1.0, 0.0);
            o.pos       = float4(0.0, 0.0, 2.0, 1.0);
            o.state_a.w = 1.0;
            return o;
        }

        float qx = (hvid == 1u || hvid == 2u || hvid == 4u) ? 1.0 : -1.0;
        float qy = (hvid == 2u || hvid == 4u || hvid == 5u) ? 1.0 : -1.0;

        float3 to_cam = normalize(u_frame.camera_pos.xyz - center + float3(0.0, 1e-5, 0.0));
        float3 up_ref = (abs(to_cam.y) > 0.96) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        float3 right_v = normalize(cross(up_ref, to_cam));
        float3 up_v    = cross(to_cam, right_v);

        float halo_radius = base_scale * (2.35 + is_selected * 0.45 + is_hovered * 0.25);
        float3 wpos = center + (right_v * qx + up_v * qy) * halo_radius + to_cam * (base_scale * 0.35);

        o.world_pos = wpos;
        o.local_pos = float3(qx, qy, 0.0);
        o.normal    = to_cam;
        o.halo_uv   = float2(qx, qy);
        o.state_a.w = 1.0;
        o.pos       = mul(u_frame.view_proj, float4(wpos, 1.0));
        return o;
    }

    // Subpart 1 (vertices 0..35): Faceted Machined Crystalline Polyhedron
    uint tri = vid / 3u;
    uint corner = vid % 3u;
    float3 p0;
    float3 p1;
    float3 p2;
    bool active;
    build_crystal_triangle(tri, node_kind, p0, p1, p2, active);

    if (!active)
    {
        o.world_pos = center;
        o.local_pos = float3(0.0);
        o.normal    = float3(0.0, 1.0, 0.0);
        o.pos       = float4(0.0, 0.0, 2.0, 1.0);
        return o;
    }

    float3 local_v = (corner == 0u) ? p0 : ((corner == 1u) ? p1 : p2);
    o.bary = (corner == 0u) ? float3(1.0, 0.0, 0.0)
           : ((corner == 1u) ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0));

    float3 raw_n = cross(p1 - p0, p2 - p0);
    if (dot(raw_n, p0 + p1 + p2) < 0.0)
    {
        raw_n = -raw_n;
    }
    float3 face_n = normalize(raw_n + float3(0.0, 1e-6, 0.0));

    // Deterministic azimuthal crystal orientation + live crystallization / selection Vernier rotation
    float yaw = phase + birth_flare * 1.9 + (is_selected * 0.35 + is_hovered * 0.15) * time_s;
    float cy = cos(yaw);
    float sy = sin(yaw);

    float3 rot_v = float3(local_v.x * cy - local_v.z * sy, local_v.y, local_v.x * sy + local_v.z * cy);
    float3 rot_n = float3(face_n.x * cy - face_n.z * sy, face_n.y, face_n.x * sy + face_n.z * cy);

    float3 world_pos = center + rot_v * base_scale;

    o.world_pos = world_pos;
    o.local_pos = local_v;
    o.normal    = normalize(rot_n);
    o.pos       = mul(u_frame.view_proj, float4(world_pos, 1.0));
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float retention   = inp.state_a.x;
    float birth_flare = inp.state_a.y;
    float hit_energy  = inp.state_a.z;
    float is_halo     = inp.state_a.w;

    float sealed      = inp.state_b.x;
    float is_hovered  = inp.state_b.y;
    float is_selected = inp.state_b.z;
    float time_s      = u_frame.camera_pos.w;

    // Compute ALL screen-space derivatives at top-level uniform control flow (strict WebGPU compliance!)
    float min_bary = min(inp.bary.x, min(inp.bary.y, inp.bary.z));
    float fw_bary  = max(fwidth(min_bary), 1e-4);

    // Chladni standing-wave harmonics driven by real FSRS-7 retention:
    // cos(n*x)*cos(m*z) - cos(m*x)*cos(n*z)
    float mode_n = 2.0 + floor(retention * 4.0 + 0.5);
    float mode_m = mode_n + 2.0;
    float3 cp = inp.local_pos * 2.35 + float3(0.0, inp.local_pos.y * 0.85, 0.0);
    float chladni = cos(mode_n * (cp.x + cp.y * 0.45)) * cos(mode_m * (cp.z - cp.y * 0.45))
                  - cos(mode_m * (cp.x + cp.y * 0.45)) * cos(mode_n * (cp.z - cp.y * 0.45));
    float fw_chladni = max(fwidth(chladni), 1e-3);

    float2 huv = inp.halo_uv;
    float fw_huv = max(length(fwidth(huv)), 1e-3);

    // Subpart 2: Crisp 45-degree Diamond Vernier Locking Reticle Halo
    if (is_halo > 0.5)
    {
        float rot_a = (is_selected > 0.5 || is_hovered > 0.5) ? (time_s * 0.32) : 0.0;
        float ca = cos(rot_a);
        float sa = sin(rot_a);
        float2 ruv = float2(huv.x * ca - huv.y * sa, huv.x * sa + huv.y * ca);

        // 45-degree diamond metric (|x| + |y|) / sqrt(2)
        float d_dia = (abs(ruv.x) + abs(ruv.y)) * 0.70710678;
        float outer_ring = 1.0 - smoothstep(0.0, fw_huv * 1.4, abs(d_dia - 0.60) - 0.011);

        // Vernier corner brackets & cardinal calibration notches at the 4 diamond vertices
        float axis_min = min(abs(ruv.x), abs(ruv.y));
        float notch_band = (1.0 - smoothstep(0.0, fw_huv * 1.4, axis_min - 0.018))
                         * (1.0 - smoothstep(0.06, 0.13, abs(d_dia - 0.60)));

        // Secondary inner locking diamond when selected
        float inner_ring = is_selected
                         * (1.0 - smoothstep(0.0, fw_huv * 1.4, abs(d_dia - 0.46) - 0.008));

        float mask = clamp(outer_ring * 0.85 + notch_band * 1.15 + inner_ring * 0.85, 0.0, 1.0);
        float intensity = max(max(is_selected * 1.0, is_hovered * 0.85), max(sealed * 0.42, max(birth_flare, hit_energy) * 0.90));
        float alpha = mask * clamp(intensity, 0.0, 1.0);
        if (alpha < 0.02)
        {
            discard;
        }

        float3 reticle_col = inp.base_col.rgb;
        if (is_selected > 0.5)
        {
            reticle_col = lerp(inp.base_col.rgb, float3(1.25, 1.35, 1.45), 0.55);
        }
        else if (is_hovered > 0.5)
        {
            reticle_col = lerp(inp.base_col.rgb, float3(0.95, 1.15, 1.30), 0.45);
        }
        else if (sealed > 0.5)
        {
            reticle_col = lerp(inp.base_col.rgb, COL_PASSPORT_GOLD, 0.40);
        }

        float3 hdr_halo = reticle_col * (0.95 + is_selected * 0.85 + birth_flare * 1.6 + hit_energy * 1.1);
        return float4(hdr_halo, alpha);
    }

    // Subpart 1: Physically-Based Titanium-Glass Crystal Shading + Internal Chladni Harmonics
    float3 n = normalize(inp.normal);
    float3 v = normalize(u_frame.camera_pos.xyz - inp.world_pos);
    float ndotv = max(dot(n, v), 0.0);

    // Schlick Fresnel for high-index doped sapphire / titanium glass (F0 = 0.08)
    float fresnel = schlick_fresnel(ndotv, 0.08);

    // Dual precision architectural studio key & rim lights
    float3 key_dir = normalize(float3(0.48, 0.78, 0.40));
    float3 rim_dir = normalize(float3(-0.62, 0.34, -0.70));
    float3 h_key   = normalize(key_dir + v);
    float3 h_rim   = normalize(rim_dir + v);

    float diff_key = max(dot(n, key_dir), 0.0);
    float diff_rim = max(dot(n, rim_dir), 0.0);
    float spec_key = pow(max(dot(n, h_key), 0.0), 48.0);
    float spec_rim = pow(max(dot(n, h_rim), 0.0), 28.0);

    // Razor-sharp machined chamfer ridge along every crystal facet edge
    float edge_bevel = 1.0 - smoothstep(0.0, fw_bary * 1.45, min_bary - 0.012);

    // Crisp anti-aliased Chladni standing-wave nodal lines inscribed inside the crystal facets
    float chladni_line = 1.0 - smoothstep(0.0, fw_chladni * 1.35 + 0.06, abs(chladni));

    float3 base = inp.base_col.rgb;
    float3 body = base * (0.24 + 0.58 * diff_key + 0.24 * diff_rim);
    float3 spec = float3(0.92, 0.96, 1.04) * (spec_key * 0.95)
                + lerp(base, float3(1.0), 0.5) * (spec_rim * 0.42 + fresnel * 0.95);
    float3 ridge = lerp(base, float3(1.10, 1.18, 1.28), 0.55) * (edge_bevel * (0.48 + sealed * 0.28 + is_hovered * 0.35 + is_selected * 0.55));
    float3 harmonic = lerp(base, float3(1.15, 1.22, 1.32), 0.42) * (chladni_line * (0.42 + 0.45 * retention + 0.55 * hit_energy));

    // Brilliant white-gold crystallization flare on live birth + kinetic hit surge
    float3 white_gold = float3(2.15, 1.72, 1.05);
    float3 live_flare = white_gold * (birth_flare * (0.95 + 0.65 * fresnel))
                      + lerp(base, white_gold, 0.45) * (hit_energy * 0.95)
                      + base * (is_selected * 0.38 + is_hovered * 0.22);

    float3 total = body + spec + ridge + harmonic + live_flare;
    return float4(total, 0.97);
}
