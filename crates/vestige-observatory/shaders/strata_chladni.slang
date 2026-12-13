// strata_chladni.slang — 42-vertex 2.5D Extruded Chamfered Architectural Logic Slabs
// & Interlocking Octagonal Gate Monoliths:
// - ZERO spinning gem rotation, ZERO Chladni standing-wave stripes, ZERO billboard wireframes.
// - Grid-aligned horizontal wafer footprint (~0.72 x 0.12 x 0.34):
//   * kind == 0 (Col 0 Strata Memory Wafer): Matte dark steel deck (#151D28), machined chamfer
//     bevel (#2B3A4E), and etched left-edge FSRS-7 retention bar (#28C780 emerald >= 0.7,
//     #F79009 amber 0.3..0.7, #475467 slate when suppressed/low).
//   * kind == 1 (Col 0 Rule / Directive Bar): Double-chamfered authority bus slab with
//     #F79009 amber / #36BFFA cyan precision top inlay.
//   * kind == 3 (Col 1 Agent Intent Carrier): Sleek chamfered execution carrier slab with
//     #36BFFA cyan runtime header strip.
//   * kind == 2 (Col 2 Operator Gate Monolith): Interlocking octagonal gate block —
//     STOP (verdict_state < -0.1) renders high-contrast #F04438 crimson barrier ridge (#3A1216 body),
//     ALLOW (verdict_state >= -0.1) renders #28C780 emerald pass-through conductor (#10281E body).
// - Focus-cone dimming: when FOCUS_MASK_ACTIVE is set, NODE_FLAG_CAUSAL_FOCUS slabs render at
//   100% brightness with razor-sharp #36BFFA (#F04438 if STOP) perimeter bevel rim; non-focused
//   slabs dim smoothly to 22% (0.22).

import common;

struct VertOut
{
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 local_pos : TEXCOORD1;
    float3 normal    : TEXCOORD2;
    // [hx, hy, hz, part_id] (part_id: 0=top_deck, 1=chamfer_bevel_wall, 2=top_feature_bar)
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

void slab_half_extents(uint node_kind, out float hx, out float hy, out float hz)
{
    hx = 0.36; // 0.72 world-unit width
    hz = 0.17; // 0.34 world-unit depth
    if (node_kind == 2u)
    {
        // Gate Monolith stands proud at the Execution Gate threshold
        hx = 0.35;
        hy = 0.082;
        hz = 0.175;
    }
    else if (node_kind == 1u)
    {
        // Authority Directive Bar
        hy = 0.068;
    }
    else
    {
        // Standard 0.12 height logic wafer / intent carrier
        hy = 0.060;
    }
}

// Build triangle `tri` (0..13 -> 42 vertices) of the watertight 3D chamfer-beveled slab + raised feature bar.
void build_slab_triangle(
    uint tri,
    uint node_kind,
    float verdict_state,
    float hx,
    float hy,
    float hz,
    out float3 p0,
    out float3 p1,
    out float3 p2,
    out float3 face_n,
    out float part_id
)
{
    float bx = 0.034;
    float bz = 0.030;
    if (node_kind == 2u)
    {
        bx = 0.052;
        bz = 0.044;
    }
    else if (node_kind == 1u)
    {
        bx = 0.040;
        bz = 0.034;
    }

    float thx = hx - bx;
    float thz = hz - bz;

    // Top deck corners (y = +hy, inset by machined bevel)
    float3 t00 = float3(-thx, hy, -thz);
    float3 t10 = float3( thx, hy, -thz);
    float3 t11 = float3( thx, hy,  thz);
    float3 t01 = float3(-thx, hy,  thz);

    // Base girdle corners (y = -hy, full CAD footprint)
    float3 b00 = float3(-hx, -hy, -hz);
    float3 b10 = float3( hx, -hy, -hz);
    float3 b11 = float3( hx, -hy,  hz);
    float3 b01 = float3(-hx, -hy,  hz);

    if (tri < 2u)
    {
        // Top horizontal machined deck (+Y)
        part_id = 0.0;
        face_n = float3(0.0, 1.0, 0.0);
        if (tri == 0u)
        {
            p0 = t00; p1 = t01; p2 = t11;
        }
        else
        {
            p0 = t00; p1 = t11; p2 = t10;
        }
        return;
    }

    if (tri < 4u)
    {
        // Bottom face (-Y) for watertightness
        part_id = 1.0;
        face_n = float3(0.0, -1.0, 0.0);
        if (tri == 2u)
        {
            p0 = b00; p1 = b11; p2 = b01;
        }
        else
        {
            p0 = b00; p1 = b10; p2 = b11;
        }
        return;
    }

    if (tri < 12u)
    {
        // 4 sloped machined chamfer bevel walls (+Z front, -Z back, -X left, +X right)
        part_id = 1.0;
        uint side = (tri - 4u) / 2u;
        bool second = ((tri & 1u) != 0u);
        float3 a0;
        float3 a1;
        float3 c1;
        float3 c0;
        if (side == 0u)
        {
            // +Z front bevel
            a0 = t01; a1 = t11; c1 = b11; c0 = b01;
        }
        else if (side == 1u)
        {
            // -Z back bevel
            a0 = t10; a1 = t00; c1 = b00; c0 = b10;
        }
        else if (side == 2u)
        {
            // -X left bevel
            a0 = t00; a1 = t01; c1 = b01; c0 = b00;
        }
        else
        {
            // +X right bevel
            a0 = t11; a1 = t10; c1 = b10; c0 = b11;
        }

        if (!second)
        {
            p0 = a0; p1 = c0; p2 = c1;
        }
        else
        {
            p0 = a0; p1 = c1; p2 = a1;
        }
        face_n = normalize(cross(p1 - p0, p2 - p0) + float3(0.0, 1e-6, 0.0));
        return;
    }

    // Triangles 12..13 (vid 36..41): Raised 3D architectural feature inlay / barrier ridge on top deck
    part_id = 2.0;
    face_n = float3(0.0, 1.0, 0.0);
    float ry = hy + 0.005;
    float x0 = -0.305;
    float x1 = -0.248;
    float z0 = -0.115;
    float z1 =  0.115;

    if (node_kind == 1u)
    {
        // Col 0 Rule / Directive Bar: precision top longitudinal authority inlay
        ry = hy + 0.006;
        x0 = -0.285;
        x1 =  0.285;
        z0 = -0.044;
        z1 =  0.044;
    }
    else if (node_kind == 3u)
    {
        // Col 1 Agent Intent Carrier: sleek #36BFFA cyan runtime header strip
        ry = hy + 0.005;
        x0 = -0.295;
        x1 =  0.295;
        z0 = -0.118;
        z1 = -0.068;
    }
    else if (node_kind == 2u)
    {
        if (verdict_state < -0.1)
        {
            // Col 2 Gate STOP: raised high-contrast crimson transverse barrier ridge blocking X flow
            ry = hy + 0.022;
            x0 = -0.048;
            x1 =  0.048;
            z0 = -0.132;
            z1 =  0.132;
        }
        else
        {
            // Col 2 Gate ALLOW: raised emerald longitudinal pass-through conductor spanning -X to +X
            ry = hy + 0.012;
            x0 = -0.300;
            x1 =  0.300;
            z0 = -0.038;
            z1 =  0.038;
        }
    }

    float3 r00 = float3(x0, ry, z0);
    float3 r10 = float3(x1, ry, z0);
    float3 r11 = float3(x1, ry, z1);
    float3 r01 = float3(x0, ry, z1);

    if (tri == 12u)
    {
        p0 = r00; p1 = r01; p2 = r11;
    }
    else
    {
        p0 = r00; p1 = r11; p2 = r10;
    }
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    GpuStrataNode node = u_nodes[iid];
    float3 center = node.pos_stability.xyz;
    float retention = clamp(node.target_retention.w, 0.0, 1.0);

    uint kind_bits = node.ids_flags.z;
    uint node_kind = kind_bits & 0xFFu;

    // Pack boolean flags into a bitmask float:
    // bit 0 = sealed, bit 1 = causal_focus, bit 2 = suppressed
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
    slab_half_extents(node_kind, hx, hy, hz);

    uint tri = min(vid / 3u, 13u);
    uint corner = vid % 3u;

    float3 p0;
    float3 p1;
    float3 p2;
    float3 face_n;
    float part_id;
    build_slab_triangle(tri, node_kind, verdict_st, hx, hy, hz, p0, p1, p2, face_n, part_id);

    float3 local_v = (corner == 0u) ? p0 : ((corner == 1u) ? p1 : p2);
    // Strictly grid-aligned (ZERO spinning gem rotation!)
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

    // Compute ALL screen-space derivatives in top-level uniform control flow (strict WebGPU compliance!)
    float2 norm_xz = float2(inp.local_pos.x / max(hx, 1e-3), inp.local_pos.z / max(hz, 1e-3));
    float rect_metric = max(abs(norm_xz.x), abs(norm_xz.y));
    float oct_metric  = max(rect_metric, (abs(norm_xz.x) + abs(norm_xz.y)) * 0.76);
    float fw_rect = max(fwidth(rect_metric), 1e-3);
    float fw_oct  = max(fwidth(oct_metric), 1e-3);
    float2 fw_lx  = max(fwidth(inp.local_pos.xz), float2(1e-4, 1e-4));

    // Directional CAD studio key & rim lighting (static architectural illumination)
    float3 n = normalize(inp.normal);
    float3 key_dir = normalize(float3(-0.38, 0.86, 0.34));
    float3 rim_dir = normalize(float3(0.55, 0.42, -0.72));
    float diff_key = max(dot(n, key_dir), 0.0);
    float diff_rim = max(dot(n, rim_dir), 0.0);

    // Base deck & chamfer bevel materials per architectural logic module kind
    float3 deck_col  = cad_slab_deck();  // #151D28
    float3 bevel_col = cad_slab_bevel(); // #2B3A4E

    if (node_kind == 1u)
    {
        deck_col  = srgb_u8(24.0, 33.0, 46.0);
        bevel_col = lerp(cad_slab_bevel(), cad_amber(), 0.25);
    }
    else if (node_kind == 3u)
    {
        deck_col  = srgb_u8(19.0, 29.0, 42.0);
        bevel_col = lerp(cad_slab_bevel(), cad_cyan(), 0.22);
    }
    else if (node_kind == 2u)
    {
        if (is_stop_gate)
        {
            deck_col  = cad_gate_stop_bg();  // #3A1216
            bevel_col = lerp(cad_gate_stop_bg(), cad_crimson(), 0.52);
        }
        else
        {
            deck_col  = cad_gate_allow_bg(); // #10281E
            bevel_col = lerp(cad_gate_allow_bg(), cad_emerald(), 0.48);
        }
    }

    float3 surf_col = deck_col;

    if (part_id > 1.5)
    {
        // Part 2: Raised precision top feature inlay / retention bar / gate barrier ridge
        if (node_kind == 0u)
        {
            // Etched left-edge FSRS-7 retention bar:
            // #28C780 emerald when retention >= 0.7, #F79009 amber when 0.3..0.7, #475467 slate when suppressed/low
            float3 ret_accent = cad_slate_muted();
            if (!is_suppressed && retention >= 0.7)
            {
                ret_accent = cad_emerald() * 1.38;
            }
            else if (!is_suppressed && retention >= 0.3)
            {
                ret_accent = cad_amber() * 1.38;
            }

            // Active fill meter along Z proportional to retention
            float bar_u = clamp((inp.local_pos.z + 0.115) / 0.230, 0.0, 1.0);
            float fill_thresh = is_suppressed ? 0.30 : clamp(retention, 0.18, 1.0);
            float in_fill = 1.0 - smoothstep(fill_thresh - 0.04, fill_thresh + 0.04, bar_u);
            surf_col = lerp(cad_slab_bevel() * 0.75, ret_accent, in_fill);
        }
        else if (node_kind == 1u)
        {
            // Double-chamfered authority bus top inlay: #F79009 amber + #36BFFA cyan split trace
            float split = smoothstep(-fw_lx.x, fw_lx.x, inp.local_pos.x + 0.06);
            surf_col = lerp(cad_amber() * 1.42, cad_cyan() * 1.38, split);
        }
        else if (node_kind == 3u)
        {
            // Agent Intent Carrier: sleek #36BFFA cyan runtime header strip
            surf_col = cad_cyan() * 1.38;
        }
        else
        {
            // Operator Gate Monolith barrier ridge (STOP -> #F04438 crimson, ALLOW -> #28C780 emerald)
            surf_col = is_stop_gate ? (cad_crimson() * 1.52) : (cad_emerald() * 1.44);
        }
    }
    else if (part_id > 0.5)
    {
        // Part 1: Sloped machined chamfer bevel walls
        surf_col = bevel_col * (0.48 + 0.62 * diff_key + 0.28 * diff_rim);
    }
    else
    {
        // Part 0: Top flat architectural deck
        surf_col = deck_col * (0.62 + 0.42 * diff_key + 0.12 * diff_rim);

        if (node_kind == 0u)
        {
            // Subtle etched CAD register hairlines + right-side output bus terminal pad
            float reg_z = 1.0 - smoothstep(0.0, fw_lx.y * 1.2, abs(inp.local_pos.z) - 0.003);
            float out_pad = (1.0 - smoothstep(0.285, 0.295, abs(inp.local_pos.x - 0.295)))
                          * (1.0 - smoothstep(0.025, 0.035, abs(inp.local_pos.z)));
            surf_col = lerp(surf_col, cad_slab_bevel(), reg_z * 0.35 + out_pad * 0.65);
        }
        else if (node_kind == 1u)
        {
            // Double-chamfered inner authority frame groove
            float inner_bevel = 1.0 - smoothstep(0.0, fw_rect * 1.3, abs(rect_metric - 0.74) - fw_rect * 0.5);
            surf_col = lerp(surf_col, lerp(cad_slab_bevel(), cad_amber(), 0.55), inner_bevel * 0.75);
        }
        else if (node_kind == 3u)
        {
            // Runtime bus trace + input/output contact pads
            float trace_line = (1.0 - smoothstep(0.0, fw_lx.y * 1.2, abs(inp.local_pos.z - 0.032) - 0.004))
                             * step(abs(inp.local_pos.x), 0.27);
            surf_col = lerp(surf_col, lerp(cad_slab_bevel(), cad_cyan(), 0.45), trace_line * 0.65);
        }
        else if (node_kind == 2u)
        {
            // Interlocking octagonal gate seal ring etched into the Gate Monolith top deck
            float oct_ring = 1.0 - smoothstep(0.0, fw_oct * 1.35, abs(oct_metric - 0.76) - fw_oct * 0.55);
            float3 gate_accent = is_stop_gate ? (cad_crimson() * 1.35) : (cad_emerald() * 1.28);
            surf_col = lerp(surf_col, gate_accent, oct_ring * 0.82);
        }

        if (is_sealed && node_kind != 2u)
        {
            // Crisp sealed right-corner register mark
            float seal_pip = (1.0 - smoothstep(0.022, 0.028, abs(inp.local_pos.x - 0.275)))
                           * (1.0 - smoothstep(0.022, 0.028, abs(inp.local_pos.z + 0.088)));
            surf_col = lerp(surf_col, cad_emerald() * 1.25, seal_pip * 0.80);
        }
    }

    // Precision perimeter bevel rim along the slab's own chamfered border (ZERO giant billboard wireframes!)
    float rim_metric = (node_kind == 2u) ? oct_metric : rect_metric;
    float fw_rim     = (node_kind == 2u) ? fw_oct : fw_rect;
    float top_edge_rim = (1.0 - smoothstep(0.0, fw_rim * 1.4, abs(rim_metric - 0.89) - fw_rim * 0.65))
                       * ((part_id < 0.5) ? 1.0 : 0.45);
    float bevel_rim = clamp(top_edge_rim + ((part_id > 0.5 && part_id < 1.5) ? 0.28 : 0.0), 0.0, 1.0);

    // Base machined chamfer edge crispness
    surf_col = lerp(surf_col, bevel_col * 1.18, top_edge_rim * 0.55);

    // Suppressed recessed terrace contrast attenuation
    if (is_suppressed)
    {
        surf_col = lerp(surf_col * 0.58, cad_slate_muted() * 0.36, 0.25);
    }

    // Hover, selection, live transient hit/birth, and active WHY causal focus rim illumination
    float3 rim_accent = is_stop_gate ? (cad_crimson() * 1.55) : (cad_cyan() * 1.48);
    float focus_rim_gain = (focus_mask_on && in_causal_focus) ? 0.95 : 0.0;
    float ui_rim_gain    = max(is_selected * 1.0, is_hovered * 0.68);
    float live_rim_gain  = clamp(birth_flare * 0.85 + hit_energy * 0.75, 0.0, 1.2);
    float total_rim_gain = max(max(focus_rim_gain, ui_rim_gain), live_rim_gain);

    if (total_rim_gain > 0.01)
    {
        surf_col += rim_accent * (bevel_rim * total_rim_gain);
        surf_col *= (1.0 + 0.14 * max(is_selected, focus_rim_gain));
    }

    // Focus-Cone Dimming: when FOCUS_MASK_ACTIVE is set, non-focused nodes dim smoothly to 22% (0.22)!
    if (focus_mask_on && !in_causal_focus)
    {
        surf_col *= 0.22;
    }

    return float4(surf_col, 1.0);
}
