// environment_sky.slang — Precision machined titanium-obsidian architectural astrolabe stage
// (#03060c zenith -> #060d18 horizon) with fwidth-anti-aliased axonometric coordinate datum
// lines on floor y = -1.65, 5 engraved concentric FSRS-7 retention horizon rings
// (r = 1.2, 2.1, 3.0, 3.9, 4.8) with 24-degree Vernier tick marks, and real-event-only
// expanding radial shockwave prism rings originating from focus_impulse_pos.xyz.

import common;

struct VertOut
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

static const float FLOOR_Y = -1.65;
static const float DEG24_RAD = 24.0 * (PI / 180.0); // 15 major Vernier sectors around 360 deg
static const float DEG6_RAD  = 6.0 * (PI / 180.0);  // 60 minor Vernier sub-ticks around 360 deg

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    VertOut o;
    float2 pos = float2(float((vid << 1u) & 2u), float(vid & 2u));
    o.ndc = pos * 2.0 - 1.0;
    o.pos = float4(o.ndc, 0.9999, 1.0);
    return o;
}

float aa_line(float dist_world, float half_width, float fw)
{
    return 1.0 - smoothstep(0.0, max(fw * 1.25, 1e-4), dist_world - half_width);
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float3 cam = u_frame.camera_pos.xyz;
    float3 rd = unproject_ray(inp.ndc, u_frame.inv_view_proj, cam);

    // 1. Machined Titanium-Obsidian Architectural Dome (#03060c zenith -> #060d18 horizon)
    float3 zenith_lin  = srgb_to_linear_exact(float3(3.0 / 255.0, 6.0 / 255.0, 12.0 / 255.0));
    float3 horizon_lin = srgb_to_linear_exact(float3(6.0 / 255.0, 13.0 / 255.0, 24.0 / 255.0));
    float3 nadir_lin   = srgb_to_linear_exact(float3(4.0 / 255.0, 8.0 / 255.0, 16.0 / 255.0));

    float elev = clamp(rd.y, -1.0, 1.0);
    float h_factor = exp(-abs(elev) * 2.6);
    float3 base_sky = lerp((elev >= 0.0) ? zenith_lin : nadir_lin, horizon_lin, h_factor);

    // Subtle overhead precision architectural rim light reflection gradient (static, zero screensaver motion)
    float dome_band = exp(-abs(elev - 0.02) * 14.0);
    base_sky += float3(0.0020, 0.0052, 0.0105) * dome_band;

    // Compute floor plane intersection & derivatives strictly in uniform control flow for WebGPU fwidth compliance!
    float safe_rdy = (rd.y < -1e-4) ? rd.y : -1e-4;
    float raw_t = (FLOOR_Y - cam.y) / safe_rdy;
    float clamped_t = clamp(raw_t, 0.0, 64.0);
    float2 xz = cam.xz + rd.xz * clamped_t;
    float r = length(xz);

    float2 fw_xz = fwidth(xz);
    float fw_r = fwidth(r);
    float fw_world = max(max(fw_xz.x, fw_xz.y), 1e-4);

    float floor_valid = (rd.y < -0.003 && raw_t > 0.0 && raw_t < 60.0) ? 1.0 : 0.0;
    float dist_fade = floor_valid * smoothstep(54.0, 7.0, raw_t) * exp(-r * 0.055);

    // 2. Brushed Titanium-Obsidian Datum Stage Surface at y = -1.65
    float stage_disc = 1.0 - smoothstep(4.85, 7.2, r);
    float3 titanium_plate = float3(0.0022, 0.0046, 0.0088) * stage_disc;

    // Axonometric coordinate datum lines (major 0.90m grid, fine 0.30m sub-datum, cardinal X=0 / Z=0 axes)
    float2 major_cell = abs(frac(xz / 0.90 + 0.5) - 0.5) * 0.90;
    float2 minor_cell = abs(frac(xz / 0.30 + 0.5) - 0.5) * 0.30;

    float major_gx = aa_line(major_cell.x, 0.0025, fw_xz.x);
    float major_gz = aa_line(major_cell.y, 0.0025, fw_xz.y);
    float major_grid = max(major_gx, major_gz);

    float minor_gx = aa_line(minor_cell.x, 0.0012, fw_xz.x);
    float minor_gz = aa_line(minor_cell.y, 0.0012, fw_xz.y);
    float minor_grid = max(minor_gx, minor_gz) * smoothstep(14.0, 4.5, raw_t);

    float axis_x = aa_line(abs(xz.y), 0.0045, fw_xz.y);
    float axis_z = aa_line(abs(xz.x), 0.0045, fw_xz.x);
    float cardinal_axes = max(axis_x, axis_z) * smoothstep(11.0, 4.0, r);

    // Diagonal 45-degree axonometric astrolabe cross-hairs inside r < 5.1
    float diag_a = abs(xz.x - xz.y) * 0.70710678;
    float diag_b = abs(xz.x + xz.y) * 0.70710678;
    float diag_axes = max(aa_line(diag_a, 0.0018, fw_world), aa_line(diag_b, 0.0018, fw_world))
                    * smoothstep(5.4, 4.6, r);

    // 3. Five Engraved Concentric FSRS-7 Retention Horizon Rings (r = 1.2, 2.1, 3.0, 3.9, 4.8) + 24-deg Vernier Ticks
    float angle = atan2(xz.y, xz.x);

    // Seam-free perpendicular world distance to nearest 24-degree major tick ray and 6-degree minor tick ray
    float a24 = round(angle / DEG24_RAD) * DEG24_RAD;
    float2 dir24 = float2(cos(a24), sin(a24));
    float ortho24 = abs(-xz.x * dir24.y + xz.y * dir24.x);
    float tick24_ray = aa_line(ortho24, 0.0040, fw_world);

    float a6 = round(angle / DEG6_RAD) * DEG6_RAD;
    float2 dir6 = float2(cos(a6), sin(a6));
    float ortho6 = abs(-xz.x * dir6.y + xz.y * dir6.x);
    float tick6_ray = aa_line(ortho6, 0.0020, fw_world);

    static const float HORIZONS[5] = { 1.2, 2.1, 3.0, 3.9, 4.8 };
    float rings_accum = 0.0;
    float ticks_accum = 0.0;
    float inner_core_weight = 0.0;

    [unroll]
    for (int i = 0; i < 5; ++i)
    {
        float hr = HORIZONS[i];
        float dr = abs(r - hr);
        float ring_stroke = aa_line(dr, 0.0055, fw_r);
        rings_accum = max(rings_accum, ring_stroke);

        // 24-degree major Vernier tick marks straddling each horizon ring (+-0.085m)
        float in_major_band = 1.0 - smoothstep(0.065, 0.090, dr);
        // 6-degree fine Vernier sub-ticks (+-0.042m)
        float in_minor_band = 1.0 - smoothstep(0.028, 0.044, dr);

        ticks_accum = max(ticks_accum, tick24_ray * in_major_band);
        ticks_accum = max(ticks_accum, tick6_ray * in_minor_band * 0.55);

        if (i == 0)
        {
            inner_core_weight = ring_stroke;
        }
    }

    // Central constitutional spindle anchor reticle (r = 0.34)
    float center_reticle = aa_line(abs(r - 0.34), 0.0040, fw_r)
                         + aa_line(r, 0.014, fw_r) * 0.75;

    float3 slate_datum = float3(0.014, 0.032, 0.058);
    float3 cyan_engraved = float3(0.032, 0.145, 0.275);
    float3 amber_engraved = float3(0.180, 0.095, 0.018);

    float3 stage_col = titanium_plate;
    stage_col += slate_datum * (minor_grid * 0.38 + major_grid * 0.85 + diag_axes * 0.55);
    stage_col += lerp(slate_datum, cyan_engraved, 0.65) * cardinal_axes * 0.95;
    stage_col += cyan_engraved * (rings_accum * 1.10 + ticks_accum * 0.95 + center_reticle * 0.85);
    stage_col += amber_engraved * inner_core_weight * 0.55;

    // 4. Real-Event-Only Expanding Radial Shockwave Prism Rings from focus_impulse_pos.xyz
    // Strictly active ONLY when energy_flux.x > 0.01 || energy_flux.y > 0.01 || energy_flux.w > 0.01!
    float4 flux = u_frame.energy_flux;
    if (flux.x > 0.01 || flux.y > 0.01 || flux.w > 0.01)
    {
        float2 imp_xz = u_frame.focus_impulse_pos.xz;
        float imp_kind = u_frame.focus_impulse_pos.w;
        float imp_dist = length(xz - imp_xz);
        float active_env = clamp(max(max(flux.x, flux.y), flux.w), 0.0, 1.0);

        // Deterministic outward expansion driven directly by the real impulse decay envelope (1.0 -> 0.01)
        float expand_t = 1.0 - active_env;
        float wave_r1 = 0.18 + expand_t * 4.65;
        float wave_r2 = max(0.10, wave_r1 - 0.42);

        float ring1 = exp(-abs(imp_dist - wave_r1) * 14.0) + aa_line(abs(imp_dist - wave_r1), 0.012, fw_world) * 0.85;
        float ring2 = exp(-abs(imp_dist - wave_r2) * 20.0) * 0.55;
        float origin_beacon = exp(-imp_dist * 4.5) * active_env * 0.45;

        float3 shock_col = COL_ICE_CYAN;
        if (flux.y > 0.05 || imp_kind > 1.5 && imp_kind < 2.5)
        {
            shock_col = COL_CRIMSON_ROSE;
        }
        else if (flux.w > 0.05 || imp_kind >= 2.5)
        {
            shock_col = COL_AMBER_GOLD;
        }
        else if (imp_kind > 0.5)
        {
            shock_col = lerp(COL_EMERALD, COL_ICE_CYAN, 0.35);
        }

        float envelope_fade = smoothstep(0.01, 0.12, active_env);
        stage_col += shock_col * (ring1 + ring2 + origin_beacon) * (active_env * envelope_fade * 1.15);
    }

    float3 col = base_sky + stage_col * dist_fade;
    return float4(col, 1.0);
}
