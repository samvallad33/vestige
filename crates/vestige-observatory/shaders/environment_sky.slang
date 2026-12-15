// environment_sky.slang — Bare-Metal Oxide / CAD Architectural Lithography Workplane:
// - Flat deep carbon #090B0E background (zero glowing horizon fog, zero concentric bullseye rings,
//   zero radial Vernier rays)
// - #0D1117 ground workplane at y = 0.0
// - Crisp 1px screen-space anti-aliased rectilinear engineering grid (0.6 world-unit major
//   divisions in #1A222D hairlines)
// - 4 Distinct Vertical Causal Bus Stage Tracks at x = -3.6, -1.2, +1.2, +3.6 separated by
//   crisp dashed/ticked lane dividers at x = -2.4, 0.0, +2.4
// - Raised steel gate threshold spine along x = +1.2 (Column 3 Execution Gate)
// - Decaying perimeter pulse strictly ONLY when a real energy_flux event arrives (0.0 motion idle).

import common;

struct VertOut
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

static const float WORKPLANE_Y = 0.0;
static const float BOARD_HALF_X = 4.80;
static const float BOARD_HALF_Z = 3.12;

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    VertOut o;
    float2 pos = float2(float((vid << 1u) & 2u), float(vid & 2u));
    o.ndc = pos * 2.0 - 1.0;
    o.pos = float4(o.ndc, 0.9999, 1.0);
    return o;
}

// True 1px screen-space anti-aliased hairline from world-space distance and fwidth derivative.
float hairline_1px(float dist_world, float fw)
{
    float px = max(fw, 1e-4);
    return 1.0 - smoothstep(0.0, px * 1.15, dist_world - px * 0.35);
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float3 cam = u_frame.camera_pos.xyz;
    float3 rd = unproject_ray(inp.ndc, u_frame.inv_view_proj, cam);

    // 1. Flat deep carbon #090B0E background (zero glowing fog, zero animated sky)
    float3 bg_col = cad_bg_carbon();

    // Compute y = 0.0 workplane intersection and ALL derivatives in uniform control flow!
    float safe_rdy = (abs(rd.y) > 1e-4) ? rd.y : -1e-4;
    float raw_t = (WORKPLANE_Y - cam.y) / safe_rdy;
    float clamped_t = clamp(raw_t, 0.0, 64.0);
    float2 xz = cam.xz + rd.xz * clamped_t;

    float2 fw_xz = max(fwidth(xz), float2(1e-4, 1e-4));
    float fw_world = max(fw_xz.x, fw_xz.y);

    float hit_plane = (rd.y < -0.002 && raw_t > 0.0 && raw_t < 60.0) ? 1.0 : 0.0;

    // Drafting board rectangular workplane envelope (crisp board deck + clean margin into #090B0E)
    float dx_board = abs(xz.x) - BOARD_HALF_X;
    float dz_board = abs(xz.y) - BOARD_HALF_Z;
    float rect_dist = max(dx_board, dz_board);
    float inside_board = 1.0 - smoothstep(-fw_world, fw_world * 1.5, rect_dist);
    float outer_sheet = 1.0 - smoothstep(0.0, 2.2, max(abs(xz.x) - 5.4, abs(xz.y) - 3.6));

    // Base #0D1117 workplane
    float3 plane_col = lerp(bg_col, cad_workplane(), outer_sheet);

    // 2. 4 Distinct Vertical Causal Bus Stage Tracks along X = -3.6, -1.2, +1.2, +3.6
    static const float TRACK_X[4] = { -3.6, -1.2, 1.2, 3.6 };
    float track_bed = 0.0;
    float track_spine = 0.0;
    [unroll]
    for (int c = 0; c < 4; ++c)
    {
        float d_track = abs(xz.x - TRACK_X[c]);
        float in_lane = (1.0 - smoothstep(0.86, 0.90, d_track)) * inside_board;
        track_bed = max(track_bed, in_lane);

        // Subtle interrupted center-datum ticks along each track spine
        float spine_dash = step(0.55, frac(xz.y / 0.30 + 0.5));
        track_spine = max(track_spine, hairline_1px(d_track, fw_xz.x) * spine_dash * inside_board);
    }

    // Recessed lithography stage track tint
    float3 track_tint = srgb_u8(15.0, 21.0, 28.0);
    plane_col = lerp(plane_col, track_tint, track_bed * 0.65);

    // 3. Crisp 1px Rectilinear Engineering Grid (0.6 world-unit major divisions, #1A222D hairlines)
    float2 major_cell = abs(frac(xz / 0.60 + 0.5) - 0.5) * 0.60;
    float2 sub_cell   = abs(frac(xz / 0.20 + 0.5) - 0.5) * 0.20;

    float gx_major = hairline_1px(major_cell.x, fw_xz.x);
    float gz_major = hairline_1px(major_cell.y, fw_xz.y);
    float grid_major = max(gx_major, gz_major) * outer_sheet;

    float gx_sub = hairline_1px(sub_cell.x, fw_xz.x);
    float gz_sub = hairline_1px(sub_cell.y, fw_xz.y);
    float grid_sub = max(gx_sub, gz_sub) * smoothstep(14.0, 5.0, raw_t) * inside_board;

    float3 grid_col = cad_grid_hairline();
    plane_col = lerp(plane_col, grid_col, clamp(grid_sub * 0.26 + grid_major * 0.88 + track_spine * 0.35, 0.0, 1.0));

    // 4. Crisp Dashed / Ticked Lane Dividers at x = -2.4, x = 0.0, and x = +2.4
    static const float DIVIDER_X[3] = { -2.4, 0.0, 2.4 };
    float divider_mask = 0.0;
    float z_tick_cell = abs(frac(xz.y / 0.60 + 0.5) - 0.5) * 0.60;
    float z_on_tick = hairline_1px(z_tick_cell, fw_xz.y);
    float dash_pattern = smoothstep(0.26, 0.32, frac(xz.y / 0.24 + 0.5));

    [unroll]
    for (int d = 0; d < 3; ++d)
    {
        float dx_div = abs(xz.x - DIVIDER_X[d]);
        float v_dashed = hairline_1px(dx_div, fw_xz.x) * dash_pattern;
        // Precision cross-hair Vernier registration ticks at every 0.6 Z major grid intersection
        float h_tick = z_on_tick * (1.0 - smoothstep(0.055, 0.068, dx_div));
        divider_mask = max(divider_mask, max(v_dashed, h_tick) * inside_board);
    }

    float3 divider_steel = srgb_u8(46.0, 61.0, 82.0);
    plane_col = lerp(plane_col, divider_steel, clamp(divider_mask * 0.92, 0.0, 1.0));

    // 5. Subtle Raised Steel Gate Threshold Line along x = +1.2 (Column 3 Execution Gate)
    float d_gate = abs(xz.x - 1.2);
    float gate_center = hairline_1px(d_gate, fw_xz.x);
    float gate_rails  = hairline_1px(abs(d_gate - 0.042), fw_xz.x) * 0.65;
    float gate_notches = hairline_1px(abs(frac(xz.y / 0.30 + 0.5) - 0.5) * 0.30, fw_xz.y)
                       * (1.0 - smoothstep(0.036, 0.046, d_gate)) * 0.55;
    float gate_threshold = clamp(gate_center + gate_rails + gate_notches, 0.0, 1.0) * inside_board;
    float3 gate_steel = lerp(cad_slab_bevel(), cad_slate_muted(), 0.55);
    plane_col = lerp(plane_col, gate_steel, gate_threshold * 0.85);

    // Crisp 1px outer CAD lithography board perimeter frame
    float perim_dist = abs(rect_dist);
    float perim_line = hairline_1px(perim_dist, fw_world) * step(rect_dist, fw_world * 3.0);
    plane_col = lerp(plane_col, cad_slab_bevel(), perim_line * 0.80);

    // 6. Subtle Decaying Perimeter Pulse strictly ONLY when a real energy_flux event arrives
    // (0.0 motion when idle!)
    float4 flux = u_frame.energy_flux;
    float max_flux = max(max(flux.x, flux.y), max(flux.z, flux.w));
    if (max_flux > 0.004)
    {
        float3 pulse_col = cad_cyan();
        if (flux.y >= flux.x && flux.y > 0.02)
        {
            pulse_col = cad_crimson();
        }
        else if (flux.w > 0.05 && flux.w >= flux.x)
        {
            pulse_col = cad_amber();
        }
        else if (u_frame.focus_impulse_pos.w > 0.5 && u_frame.focus_impulse_pos.w < 1.5)
        {
            pulse_col = cad_emerald();
        }

        float env = clamp(max_flux, 0.0, 1.0);
        // Perimeter border illumination + tight gate-threshold bus response
        float perim_glow = (perim_line + exp(-perim_dist * 18.0) * 0.35 * inside_board) * env;
        float gate_bus_pulse = gate_center * inside_board * clamp(max(flux.x, flux.y), 0.0, 1.0) * 0.65;

        // Localized lithography contact pad ring around focus_impulse_pos.xz
        float2 imp_d = abs(xz - u_frame.focus_impulse_pos.xz);
        float pad_rect = max(imp_d.x - (0.42 + (1.0 - env) * 0.35), imp_d.y - (0.22 + (1.0 - env) * 0.20));
        float pad_trace = hairline_1px(abs(pad_rect), fw_world) * inside_board * env * 0.85;

        plane_col += pulse_col * (perim_glow * 0.95 + gate_bus_pulse + pad_trace) * 1.25;
    }

    float3 out_col = lerp(bg_col, plane_col, hit_plane);
    return float4(out_col, 1.0);
}
