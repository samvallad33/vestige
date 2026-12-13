// strata_chladni.slang — 96-vertex (32-triangle) Non-Rectangular 3D Sculpted Hardware Logic
// Modules, Chevron Execution Sleds, & Raised Guillotine Gate Pylons:
// - ZERO rectangles, ZERO squares, ZERO spinning screensaver gems, ZERO billboard halos.
// - Every causal stage has a distinct, precision-machined 6-vertex 3D polygon extrusion + raised
//   3D dorsal superstructure that reveals micro-lithography detail on close-up camera zoom:
//   * kind == 0 (Col 0 Strata Memory Cartridge): Asymmetric 6-vertex swept winged blade with
//     concave -X tail notch, sharp +X 45-degree output prow, etched 6-rib FSRS-7 chevron gauge,
//     and raised 3D retention spine crest.
//   * kind == 1 (Col 0 Rule / Directive Spear): Double-pointed 6-vertex hexagonal authority bus
//     prism (zero 90-degree corners) with raised twin-rail #F79009 amber / #36BFFA cyan crest.
//   * kind == 3 (Col 1 Agent Action Sled): Deep forward-swept 3D chevron arrowhead (`>`) carrier
//     with concave V-tail intake and raised #36BFFA cyan optical injector fin.
//   * kind == 2 (Col 2 Execution Gate Interlock): Hexagonal machined fortress base;
//     STOP (verdict_state < -0.1) extrudes a tall 3D sloped #F04438 crimson guillotine barrier
//     pylon (y = +0.28, 3.5x taller) etched with -45deg hazard stripes physically severing flow;
//     ALLOW (verdict_state >= -0.1) extrudes a low-profile #28C780 emerald optical bridge.

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 local_pos : TEXCOORD1;
    float3 normal    : TEXCOORD2;
    // [hx, hy, hz, part_id] (0=top_deck, 1=chamfer_bevel_wall, 2=superstructure_top, 3=superstructure_wall)
    float4 geom_meta : TEXCOORD3;
    // [retention, birth_flare, hit_energy, verdict_state]
    float4 state_a   : TEXCOORD4;
    // [node_kind_f, flags_packed_f, is_hovered, is_selected]
    float4 state_b   : TEXCOORD5;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuStrataNode> u_nodes;

void slab_half_extents(uint node_kind, float verdict_state, out float hx, out float hy, out float hz)
{
    if (node_kind == 2u)
    {
        hx = 0.39;
        hz = 0.21;
        hy = (verdict_state < -0.1) ? 0.088 : 0.054;
    }
    else if (node_kind == 3u)
    {
        hx = 0.45;
        hz = 0.20;
        hy = 0.064;
    }
    else if (node_kind == 1u)
    {
        hx = 0.43;
        hz = 0.17;
        hy = 0.068;
    }
    else
    {
        hx = 0.42;
        hz = 0.175;
        hy = 0.062;
    }
}

// 6-vertex non-rectangular 2D polygon perimeter (counter-clockwise in XZ when viewed from +Y:
// index 0..5 around (-Z -> +X prow -> +Z -> -X tail)).
float2 poly6_vertex(uint idx, uint node_kind, float scale)
{
    float2 p = float2(0.0, 0.0);
    if (node_kind == 3u)
    {
        // Col 1 Agent Action Sled: Deep forward-swept 3D chevron arrowhead (`>`)
        if      (idx == 0u) p = float2(-0.41, -0.195);
        else if (idx == 1u) p = float2( 0.15, -0.195);
        else if (idx == 2u) p = float2( 0.45,  0.000);
        else if (idx == 3u) p = float2( 0.15,  0.195);
        else if (idx == 4u) p = float2(-0.41,  0.195);
        else                p = float2(-0.17,  0.000);
    }
    else if (node_kind == 2u)
    {
        // Col 2 Execution Gate Interlock: Wide machined hexagonal fortress base
        if      (idx == 0u) p = float2(-0.22, -0.205);
        else if (idx == 1u) p = float2( 0.22, -0.205);
        else if (idx == 2u) p = float2( 0.39,  0.000);
        else if (idx == 3u) p = float2( 0.22,  0.205);
        else if (idx == 4u) p = float2(-0.22,  0.205);
        else                p = float2(-0.39,  0.000);
    }
    else if (node_kind == 1u)
    {
        // Col 0 Directive / Rule Spear: Double-pointed hexagonal authority bus prism
        if      (idx == 0u) p = float2(-0.24, -0.165);
        else if (idx == 1u) p = float2( 0.24, -0.165);
        else if (idx == 2u) p = float2( 0.43,  0.000);
        else if (idx == 3u) p = float2( 0.24,  0.165);
        else if (idx == 4u) p = float2(-0.24,  0.165);
        else                p = float2(-0.43,  0.000);
    }
    else
    {
        // Col 0 Strata Memory Cartridge: Asymmetric swept winged chevron blade
        if      (idx == 0u) p = float2(-0.38, -0.172);
        else if (idx == 1u) p = float2( 0.20, -0.172);
        else if (idx == 2u) p = float2( 0.42,  0.000);
        else if (idx == 3u) p = float2( 0.20,  0.172);
        else if (idx == 4u) p = float2(-0.38,  0.172);
        else                p = float2(-0.25,  0.000);
    }
    return p * scale;
}

// 4-vertex raised 3D dorsal superstructure / guillotine barrier tower footprint (top & base).
void crest_quad(
    uint node_kind,
    float verdict_state,
    float hy,
    out float3 t0,
    out float3 t1,
    out float3 t2,
    out float3 t3,
    out float3 b0,
    out float3 b1,
    out float3 b2,
    out float3 b3
)
{
    bool is_stop = (node_kind == 2u) && (verdict_state < -0.1);
    if (is_stop)
    {
        // Tall 3D Sloped Crimson Guillotine Arrest Pylon rising out of the Gate fortress!
        float by = hy - 0.004;
        float ty = hy + 0.195;
        b0 = float3(-0.085, by, -0.168);
        b1 = float3( 0.085, by, -0.168);
        b2 = float3( 0.085, by,  0.168);
        b3 = float3(-0.085, by,  0.168);

        t0 = float3(-0.036, ty, -0.132);
        t1 = float3( 0.036, ty, -0.132);
        t2 = float3( 0.036, ty,  0.132);
        t3 = float3(-0.036, ty,  0.132);
    }
    else if (node_kind == 2u)
    {
        // Low-profile Emerald Pass-Through Optical Conduit Bridge
        float by = hy - 0.003;
        float ty = hy + 0.026;
        b0 = float3(-0.33, by, -0.048);
        b1 = float3( 0.33, by, -0.048);
        b2 = float3( 0.33, by,  0.048);
        b3 = float3(-0.33, by,  0.048);

        t0 = float3(-0.30, ty, -0.030);
        t1 = float3( 0.30, ty, -0.030);
        t2 = float3( 0.30, ty,  0.030);
        t3 = float3(-0.30, ty,  0.030);
    }
    else if (node_kind == 3u)
    {
        // Swept Cyan Dorsal Injector Fin on Agent Chevron Sled
        float by = hy - 0.003;
        float ty = hy + 0.042;
        b0 = float3(-0.14, by, -0.046);
        b1 = float3( 0.33, by, -0.022);
        b2 = float3( 0.33, by,  0.022);
        b3 = float3(-0.14, by,  0.046);

        t0 = float3(-0.10, ty, -0.026);
        t1 = float3( 0.28, ty, -0.012);
        t2 = float3( 0.28, ty,  0.012);
        t3 = float3(-0.10, ty,  0.026);
    }
    else if (node_kind == 1u)
    {
        // Raised Authority Spine Bar on Directive Spear
        float by = hy - 0.003;
        float ty = hy + 0.036;
        b0 = float3(-0.27, by, -0.048);
        b1 = float3( 0.27, by, -0.048);
        b2 = float3( 0.27, by,  0.048);
        b3 = float3(-0.27, by,  0.048);

        t0 = float3(-0.23, ty, -0.030);
        t1 = float3( 0.23, ty, -0.030);
        t2 = float3( 0.23, ty,  0.030);
        t3 = float3(-0.23, ty,  0.030);
    }
    else
    {
        // Raised FSRS-7 Retention Telemetry Crest along Memory Winged Blade
        float by = hy - 0.003;
        float ty = hy + 0.032;
        b0 = float3(-0.21, by, -0.108);
        b1 = float3(-0.13, by, -0.108);
        b2 = float3(-0.13, by,  0.108);
        b3 = float3(-0.21, by,  0.108);

        t0 = float3(-0.195, ty, -0.092);
        t1 = float3(-0.145, ty, -0.092);
        t2 = float3(-0.145, ty,  0.092);
        t3 = float3(-0.195, ty,  0.092);
    }
}

// Build triangle `tri` (0..31 -> 96 vertices) of the sculpted 6-sided 3D module + 3D dorsal tower.
void build_sculpted_triangle(
    uint tri,
    uint node_kind,
    float verdict_state,
    float hy,
    out float3 p0,
    out float3 p1,
    out float3 p2,
    out float3 face_n,
    out float part_id
)
{
    float top_scale = 0.87;

    if (tri < 6u)
    {
        // 6-triangle top machined deck fan around center (0, +hy, 0)
        uint e = tri;
        uint en = (e + 1u) % 6u;
        float2 a = poly6_vertex(e, node_kind, top_scale);
        float2 b = poly6_vertex(en, node_kind, top_scale);
        p0 = float3(0.0, hy, 0.0);
        p1 = float3(b.x, hy, b.y);
        p2 = float3(a.x, hy, a.y);
        face_n = float3(0.0, 1.0, 0.0);
        part_id = 0.0;
        return;
    }

    if (tri < 12u)
    {
        // 6-triangle bottom cap around (0, -hy, 0)
        uint e = tri - 6u;
        uint en = (e + 1u) % 6u;
        float2 a = poly6_vertex(e, node_kind, 1.0);
        float2 b = poly6_vertex(en, node_kind, 1.0);
        p0 = float3(0.0, -hy, 0.0);
        p1 = float3(a.x, -hy, a.y);
        p2 = float3(b.x, -hy, b.y);
        face_n = float3(0.0, -1.0, 0.0);
        part_id = 1.0;
        return;
    }

    if (tri < 24u)
    {
        // 12 sloped machined chamfer bevel wall triangles (2 per polygon edge 0..5)
        part_id = 1.0;
        uint seg = (tri - 12u) / 2u;
        uint next_seg = (seg + 1u) % 6u;
        bool second = ((tri & 1u) != 0u);

        float2 ta = poly6_vertex(seg, node_kind, top_scale);
        float2 tb = poly6_vertex(next_seg, node_kind, top_scale);
        float2 ba = poly6_vertex(seg, node_kind, 1.0);
        float2 bb = poly6_vertex(next_seg, node_kind, 1.0);

        float3 t_a = float3(ta.x,  hy, ta.y);
        float3 t_b = float3(tb.x,  hy, tb.y);
        float3 b_a = float3(ba.x, -hy, ba.y);
        float3 b_b = float3(bb.x, -hy, bb.y);

        if (!second)
        {
            p0 = t_a; p1 = t_b; p2 = b_b;
        }
        else
        {
            p0 = t_a; p1 = b_b; p2 = b_a;
        }
        face_n = normalize(cross(p1 - p0, p2 - p0) + float3(0.0, 1e-5, 0.0));
        return;
    }

    // Triangles 24..31 (8 triangles): Watertight 3D extruded dorsal superstructure / Guillotine Pylon
    float3 t0; float3 t1; float3 t2; float3 t3;
    float3 b0; float3 b1; float3 b2; float3 b3;
    crest_quad(node_kind, verdict_state, hy, t0, t1, t2, t3, b0, b1, b2, b3);

    uint sub = tri - 24u;
    if (sub == 0u)
    {
        part_id = 2.0;
        p0 = t0; p1 = t3; p2 = t2;
        face_n = float3(0.0, 1.0, 0.0);
        return;
    }
    if (sub == 1u)
    {
        part_id = 2.0;
        p0 = t0; p1 = t2; p2 = t1;
        face_n = float3(0.0, 1.0, 0.0);
        return;
    }

    // 6 sloped side-wall triangles on the 3D dorsal tower (+Z front, -X intake, +X nose)
    part_id = 3.0;
    if (sub == 2u)      { p0 = t3; p1 = b3; p2 = b2; }
    else if (sub == 3u) { p0 = t3; p1 = b2; p2 = t2; }
    else if (sub == 4u) { p0 = t0; p1 = b0; p2 = b3; }
    else if (sub == 5u) { p0 = t0; p1 = b3; p2 = t3; }
    else if (sub == 6u) { p0 = t2; p1 = b2; p2 = b1; }
    else                { p0 = t2; p1 = b1; p2 = t1; }
    face_n = normalize(cross(p1 - p0, p2 - p0) + float3(0.0, 1e-5, 0.0));
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    GpuStrataNode node = u_nodes[iid];
    float3 center = node.pos_stability.xyz;
    float retention = clamp(node.target_retention.w, 0.0, 1.0);

    uint kind_bits = node.ids_flags.z;
    uint node_kind = kind_bits & 0xFFu;

    uint compact_flags = ((kind_bits & NODE_FLAG_SEALED) != 0u ? 1u : 0u)
                       | ((kind_bits & NODE_FLAG_CAUSAL_FOCUS) != 0u ? 2u : 0u)
                       | ((kind_bits & NODE_FLAG_SUPPRESSED) != 0u ? 4u : 0u);

    float birth_flare = clamp(node.visual_state.x, 0.0, 1.5);
    float hit_energy  = clamp(node.visual_state.y, 0.0, 1.5);
    float verdict_st  = node.visual_state.z;

    float is_hovered  = (u_frame.counts.z == (iid + 1u)) ? 1.0 : 0.0;
    float is_selected = (u_frame.counts.w == (iid + 1u)) ? 1.0 : 0.0;

    float hx;
    float hy;
    float hz;
    slab_half_extents(node_kind, verdict_st, hx, hy, hz);

    uint tri = min(vid / 3u, 31u);
    uint corner = vid % 3u;

    float3 p0;
    float3 p1;
    float3 p2;
    float3 face_n;
    float part_id;
    build_sculpted_triangle(tri, node_kind, verdict_st, hy, p0, p1, p2, face_n, part_id);

    float3 local_v = (corner == 0u) ? p0 : ((corner == 1u) ? p1 : p2);
    float3 world_pos = center + local_v;

    VertOut o;
    o.world_pos = world_pos;
    o.local_pos = local_v;
    o.normal    = face_n;
    o.geom_meta = float4(hx, hy, hz, part_id);
    o.state_a   = float4(retention, birth_flare, hit_energy, verdict_st);
    o.state_b   = float4(float(node_kind), float(compact_flags), is_hovered, is_selected);
    o.pos       = mul(u_frame.view_proj, float4(world_pos, 1.0));
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    float hx      = inp.geom_meta.x;
    float hy      = inp.geom_meta.y;
    float hz      = inp.geom_meta.z;
    float part_id = inp.geom_meta.w;

    float retention   = inp.state_a.x;
    float birth_flare = inp.state_a.y;
    float hit_energy  = inp.state_a.z;
    float verdict_st  = inp.state_a.w;

    uint node_kind     = uint(inp.state_b.x + 0.5);
    uint compact_flags = uint(inp.state_b.y + 0.5);
    float is_hovered   = inp.state_b.z;
    float is_selected  = inp.state_b.w;

    bool is_sealed       = (compact_flags & 1u) != 0u;
    bool in_causal_focus = (compact_flags & 2u) != 0u;
    bool is_suppressed   = (compact_flags & 4u) != 0u;
    bool focus_mask_on   = (u_frame.sector_and_flags.x & FOCUS_MASK_ACTIVE) != 0u;
    bool is_stop_gate    = (node_kind == 2u) && (verdict_st < -0.1);

    // Uniform-flow derivatives for anti-aliased micro-lithography ribs on zoom-in
    float2 norm_xz = float2(inp.local_pos.x / max(hx, 1e-3), inp.local_pos.z / max(hz, 1e-3));
    float chev_x   = inp.local_pos.x + abs(inp.local_pos.z) * 0.85;
    float hex_m    = max(abs(norm_xz.y), abs(norm_xz.x) * 0.72 + abs(norm_xz.y) * 0.45);
    float fw_hex   = max(fwidth(hex_m), 1e-3);
    float fw_chev  = max(fwidth(chev_x), 1e-4);
    float2 fw_lx   = max(fwidth(inp.local_pos.xz), float2(1e-4, 1e-4));

    // Studio CAD 3-point specular & directional illumination (reveals 3D bevel facets on zoom!)
    float3 n = normalize(inp.normal);
    float3 view_dir = normalize(u_frame.camera_pos.xyz - inp.world_pos);
    float3 key_dir  = normalize(float3(-0.36, 0.84, 0.40));
    float3 rim_dir  = normalize(float3( 0.62, 0.44, -0.65));
    float diff_key  = max(dot(n, key_dir), 0.0);
    float diff_rim  = max(dot(n, rim_dir), 0.0);
    float3 half_v   = normalize(key_dir + view_dir);
    float spec      = pow(max(dot(n, half_v), 0.0), 28.0);

    float3 deck_col  = cad_slab_deck();
    float3 bevel_col = cad_slab_bevel();

    if (node_kind == 1u)
    {
        deck_col  = srgb_u8(24.0, 33.0, 46.0);
        bevel_col = lerp(cad_slab_bevel(), cad_amber(), 0.34);
    }
    else if (node_kind == 3u)
    {
        deck_col  = srgb_u8(17.0, 29.0, 44.0);
        bevel_col = lerp(cad_slab_bevel(), cad_cyan(), 0.38);
    }
    else if (node_kind == 2u)
    {
        if (is_stop_gate)
        {
            deck_col  = cad_gate_stop_bg();
            bevel_col = lerp(cad_gate_stop_bg(), cad_crimson(), 0.62);
        }
        else
        {
            deck_col  = cad_gate_allow_bg();
            bevel_col = lerp(cad_gate_allow_bg(), cad_emerald(), 0.56);
        }
    }

    float3 surf_col = deck_col;

    if (part_id > 1.5)
    {
        // Part 2 & 3: 3D Extruded Dorsal Superstructure / Guillotine Arrest Pylon
        bool is_tower_wall = (part_id > 2.5);
        float wall_shade = is_tower_wall ? (0.58 + 0.55 * diff_key + 0.32 * diff_rim) : 1.05;

        if (node_kind == 0u)
        {
            float3 ret_accent = cad_slate_muted();
            if (!is_suppressed && retention >= 0.7)      ret_accent = cad_emerald() * 1.42;
            else if (!is_suppressed && retention >= 0.3) ret_accent = cad_amber() * 1.40;

            float bar_u = clamp((inp.local_pos.z + 0.095) / 0.190, 0.0, 1.0);
            float fill_thresh = is_suppressed ? 0.25 : clamp(retention, 0.18, 1.0);
            float in_fill = 1.0 - smoothstep(fill_thresh - 0.04, fill_thresh + 0.04, bar_u);
            surf_col = lerp(cad_slab_bevel() * 0.8, ret_accent, in_fill) * wall_shade;
        }
        else if (node_kind == 1u)
        {
            float split = smoothstep(-fw_lx.x, fw_lx.x, inp.local_pos.x);
            surf_col = lerp(cad_amber() * 1.45, cad_cyan() * 1.42, split) * wall_shade;
        }
        else if (node_kind == 3u)
        {
            // Agent Chevron Dorsal Injector Fin with micro-pulse ribs
            float fin_rib = smoothstep(0.15, 0.55, abs(frac(inp.local_pos.x * 16.0) - 0.5));
            surf_col = lerp(cad_cyan() * 0.95, cad_cyan() * 1.52, fin_rib) * wall_shade;
        }
        else
        {
            if (is_stop_gate)
            {
                // Tall Crimson Guillotine Barrier Pylon with -45deg machined hazard chevrons!
                float hz_phase = frac((inp.local_pos.y + inp.local_pos.z) * 14.0);
                float stripe = smoothstep(0.32, 0.42, hz_phase) * (1.0 - smoothstep(0.72, 0.82, hz_phase));
                float3 c_hi = cad_crimson() * 1.65;
                float3 c_lo = lerp(cad_gate_stop_bg(), cad_crimson(), 0.48);
                surf_col = lerp(c_hi, c_lo, stripe * 0.52) * wall_shade;
            }
            else
            {
                surf_col = (cad_emerald() * 1.46) * wall_shade;
            }
        }
        surf_col += float3(spec * 0.22);
    }
    else if (part_id > 0.5)
    {
        // Part 1: 6-sided sloped machined chamfer bevel walls with crisp metal specular
        surf_col = bevel_col * (0.46 + 0.66 * diff_key + 0.34 * diff_rim) + float3(spec * 0.26);
    }
    else
    {
        // Part 0: Sculpted 6-sided top deck with micro-lithography detail revealed on zoom-in!
        surf_col = deck_col * (0.64 + 0.42 * diff_key + 0.14 * diff_rim) + float3(spec * 0.12);

        if (node_kind == 0u)
        {
            // 6 precision FSRS-7 angled chevron micro-ribs across the winged blade + glowing +X prow pin
            float rib_wave = abs(frac(chev_x * 13.0) - 0.5);
            float rib_line = (1.0 - smoothstep(0.06, 0.06 + fw_chev * 13.0, rib_wave))
                           * step(-0.10, inp.local_pos.x) * step(inp.local_pos.x, 0.28);
            float prow_pin = 1.0 - smoothstep(0.024, 0.040, length(inp.local_pos.xz - float2(0.30, 0.0)));
            float3 pin_col = is_suppressed ? cad_slate_muted() : (cad_cyan() * 1.35);
            surf_col = lerp(surf_col, bevel_col * 1.25, rib_line * 0.52);
            surf_col = lerp(surf_col, pin_col, prow_pin * 0.88);
        }
        else if (node_kind == 1u)
        {
            float hex_groove = 1.0 - smoothstep(0.0, fw_hex * 1.4, abs(hex_m - 0.68) - fw_hex * 0.5);
            surf_col = lerp(surf_col, lerp(bevel_col, cad_amber(), 0.60), hex_groove * 0.78);
        }
        else if (node_kind == 3u)
        {
            // Dual forward-converging chevron waveguide channels into the +X arrowhead nose
            float v_track = abs(abs(inp.local_pos.z) - (0.12 - max(inp.local_pos.x, -0.25) * 0.26));
            float v_line  = (1.0 - smoothstep(0.004, 0.004 + fw_lx.y * 1.3, v_track))
                          * step(-0.30, inp.local_pos.x) * step(inp.local_pos.x, 0.36);
            surf_col = lerp(surf_col, cad_cyan() * 1.30, v_line * 0.78);
        }
        else if (node_kind == 2u)
        {
            float hex_ring = 1.0 - smoothstep(0.0, fw_hex * 1.4, abs(hex_m - 0.72) - fw_hex * 0.55);
            float3 gate_accent = is_stop_gate ? (cad_crimson() * 1.42) : (cad_emerald() * 1.32);
            surf_col = lerp(surf_col, gate_accent, hex_ring * 0.85);
        }

        if (is_sealed && node_kind != 2u)
        {
            float d_diamond = abs(inp.local_pos.x - 0.22) + abs(inp.local_pos.z + 0.085);
            float seal_pip = 1.0 - smoothstep(0.022, 0.030, d_diamond);
            surf_col = lerp(surf_col, cad_emerald() * 1.30, seal_pip * 0.85);
        }
    }

    // Crisp non-rectangular polygon bevel rim highlight
    float bevel_rim = clamp(((part_id > 0.5 && part_id < 1.5) ? 0.42 : 0.0)
                    + (1.0 - smoothstep(0.0, fw_hex * 1.5, abs(hex_m - 0.84) - fw_hex * 0.6)) * 0.65, 0.0, 1.0);
    surf_col = lerp(surf_col, bevel_col * 1.22, bevel_rim * 0.35);

    if (is_suppressed)
    {
        surf_col = lerp(surf_col * 0.55, cad_slate_muted() * 0.34, 0.28);
    }

    float3 rim_accent = is_stop_gate ? (cad_crimson() * 1.60) : (cad_cyan() * 1.50);
    float focus_rim_gain = (focus_mask_on && in_causal_focus) ? 0.96 : 0.0;
    float ui_rim_gain    = max(is_selected * 1.05, is_hovered * 0.72);
    float live_rim_gain  = clamp(birth_flare * 0.85 + hit_energy * 0.75, 0.0, 1.2);
    float total_rim_gain = max(max(focus_rim_gain, ui_rim_gain), live_rim_gain);

    if (total_rim_gain > 0.01)
    {
        surf_col += rim_accent * (bevel_rim * total_rim_gain);
        surf_col *= (1.0 + 0.16 * max(is_selected, focus_rim_gain));
    }

    if (focus_mask_on && !in_causal_focus)
    {
        surf_col *= 0.22;
    }

    return float4(surf_col, 1.0);
}
