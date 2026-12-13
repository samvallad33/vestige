// environment_sky.slang — Full-viewport 2100 Neural Cathedral Dome:
// Volumetric cyber-nebula, gravitationally lensed 3D starfield, perspective H^3 Poincare
// hyperbolic geodesic floor & canopy grids, outbound radar pulses, and horizon monoliths.

import common;

struct VertOut
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

/// 3D Voronoi/cell starfield along a normalized spherical ray direction.
float3 starfield_layer(float3 rd, float scale, float time_s)
{
    float3 p = rd * scale;
    float3 cell = floor(p);
    float3 f = frac(p) - 0.5;
    float h = hash31(cell);
    if (h < 0.86)
    {
        return float3(0.0);
    }
    float3 jitter = float3(
        hash31(cell + float3(3.1, 0.0, 0.0)) - 0.5,
        hash31(cell + float3(0.0, 5.7, 0.0)) - 0.5,
        hash31(cell + float3(0.0, 0.0, 8.3)) - 0.5
    ) * 0.58;
    float d = length(f - jitter);
    float twinkle = 0.72 + 0.28 * sin(time_s * 3.1 + h * 47.0);
    float core = exp(-d * d * 95.0) * twinkle;
    float3 tint = lerp(float3(0.55, 0.85, 1.0), float3(1.0, 0.82, 0.52), frac(h * 13.7));
    return tint * core * 2.2;
}

/// Evaluate Poincare H^3 hyperbolic geodesic lattice on a horizontal world plane (xz).
float3 hyperbolic_plane_grid(float2 xz, float time_s, float4 sector_w, float4 flux, bool is_canopy)
{
    float r = length(xz);
    float fade = exp(-r * (is_canopy ? 0.055 : 0.045));
    if (fade < 0.003)
    {
        return float3(0.0);
    }

    float angle = atan2(xz.y, xz.x);

    // Log-polar hyperbolic tessellation (Poincare disk / upper-half-space radial + angular geodesics)
    float log_r = log(r + 1.0) * 3.6 - time_s * 0.18;
    float ring_line = exp(-abs(frac(log_r) - 0.5) * 26.0);
    float spoke_line = exp(-abs(frac(angle * (12.0 / TAU)) - 0.5) * 34.0);

    // Secondary intersecting hyperbolic circular arcs
    float2 mod_p = frac(xz * 0.28) - 0.5;
    float sub_grid = exp(-min(abs(mod_p.x), abs(mod_p.y)) * 42.0) * 0.55;

    // Outbound telemetry radar shockwave rings sweeping to the outer screen edges
    float pulse_r = frac(time_s * 0.24) * 28.0;
    float radar_wave = exp(-abs(r - pulse_r) * 1.65) * (0.45 + flux.x * 0.9);
    float shock_r = (1.0 - exp(-time_s * 0.5)) * frac(time_s * 0.55) * 24.0;
    float block_wave = exp(-abs(r - shock_r) * 2.1) * flux.y * 1.8;

    float3 cyan = float3(0.08, 0.78, 0.96);
    float3 violet = float3(0.54, 0.26, 0.98);
    float3 gold = float3(1.0, 0.80, 0.38);
    float3 crimson = float3(1.0, 0.22, 0.40);

    float3 grid_tint = lerp(cyan, violet, is_canopy ? 0.65 : 0.25);
    grid_tint = lerp(grid_tint, gold, sector_w.w * 0.55 + flux.z * 0.35);

    float lines = (ring_line * 0.85 + spoke_line * 0.65 + sub_grid);
    float3 col = grid_tint * lines * (is_canopy ? 0.32 : 0.48);
    col += cyan * radar_wave * 0.55;
    col += crimson * block_wave;
    col += gold * exp(-abs(r - 6.5) * 3.0) * (0.18 + flux.w * 0.65);

    return col * fade;
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    VertOut o;
    float2 pos = float2(float((vid << 1u) & 2u), float(vid & 2u));
    o.ndc = pos * 2.0 - 1.0;
    o.pos = float4(o.ndc, 0.9999, 1.0);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float3 cam = u_frame.camera_pos.xyz;
    float time_s = u_frame.camera_pos.w;
    float3 rd = unproject_ray(inp.ndc, u_frame.inv_view_proj, cam);

    // Gravitational deflection of background cosmos when Guard Kerr singularity is active
    float guard_w = u_frame.sector_weights.y;
    float3 sky_rd = rd;
    float einstein_glow = 0.0;
    if (guard_w > 0.01)
    {
        float3 to_bh = -cam;
        float cam_dist = length(to_bh);
        float3 bh_dir = to_bh / max(cam_dist, 1e-3);
        float cos_a = clamp(dot(rd, bh_dir), -1.0, 1.0);
        float sin_a = sqrt(max(1.0 - cos_a * cos_a, 1e-5));
        float b = cam_dist * sin_a; // impact parameter
        float bend = (1.65 / max(b * b + 0.35, 0.35)) * guard_w;
        float3 perp = normalize(rd - bh_dir * cos_a + float3(1e-5, 0.0, 0.0));
        float3 swirl = cross(float3(0.0, 1.0, 0.0), perp);
        sky_rd = normalize(rd - perp * bend + swirl * (bend * 0.42));
        // Relativistic Einstein ring at critical impact parameter b ~ 2.15
        einstein_glow = exp(-pow((b - 2.15) * 2.4, 2.0)) * guard_w;
    }

    // 1. Volumetric 3D Cyber-Nebula (fills 100% of screen edges with rich atmospheric depth)
    float3 col = eval_cyber_nebula(sky_rd, time_s, u_frame.sector_weights, u_frame.energy_flux);

    // 2. Multi-scale 3D parallax starfield + Einstein ring magnification
    float3 stars = starfield_layer(sky_rd, 26.0, time_s)
                 + starfield_layer(sky_rd, 54.0, time_s * 1.3) * 0.75
                 + starfield_layer(sky_rd, 98.0, time_s * 0.8) * 0.45;
    col += stars * (1.0 + einstein_glow * 2.6);
    col += float3(0.32, 0.78, 1.0) * einstein_glow * 0.42;

    // 3. Perspective H^3 Hyperbolic Geodesic Floor (y = -2.35) & Celestial Dome (y = +5.4)
    if (rd.y < -0.015)
    {
        float t_floor = (-2.35 - cam.y) / rd.y;
        if (t_floor > 0.0 && t_floor < 95.0)
        {
            float3 hit = cam + rd * t_floor;
            col += hyperbolic_plane_grid(hit.xz, time_s, u_frame.sector_weights, u_frame.energy_flux, false);
        }
    }
    else if (rd.y > 0.015)
    {
        float t_ceil = (5.4 - cam.y) / rd.y;
        if (t_ceil > 0.0 && t_ceil < 110.0)
        {
            float3 hit = cam + rd * t_ceil;
            col += hyperbolic_plane_grid(hit.xz * 0.65, -time_s * 0.7, u_frame.sector_weights, u_frame.energy_flux, true);
        }
    }

    // 4. Distant Horizon Data-Citadel Light Pillars (360-degree peripheral vertical beacons)
    float az = atan2(rd.z, rd.x);
    float pillar_idx = floor((az + PI) / TAU * 24.0);
    float pillar_h = hash31(float3(pillar_idx, 1.7, 9.3));
    if (pillar_h > 0.42)
    {
        float pillar_center = (pillar_idx + 0.5) / 24.0 * TAU - PI;
        float d_az = abs(atan2(sin(az - pillar_center), cos(az - pillar_center)));
        float top = 0.08 + pillar_h * 0.28;
        if (rd.y > -0.18 && rd.y < top)
        {
            float beam = exp(-d_az * 190.0) * smoothstep(top, -0.05, rd.y);
            float3 beacon_col = lerp(float3(0.08, 0.75, 0.98), float3(0.95, 0.68, 0.28), frac(pillar_h * 7.1));
            col += beacon_col * beam * (0.35 + 0.25 * sin(time_s * 2.0 + pillar_idx));
        }
    }

    return float4(col, 1.0);
}
