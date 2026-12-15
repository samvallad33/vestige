// common.slang — Exact bytemuck-matched 256B ObservatoryUniforms, 64B GpuStrataNode,
// 16B GpuCausalEdge, bit-flag constants, 3D ray unprojection, and Oxide/CAD palette helpers.

module common;

public static const float PI = 3.14159265359;
public static const float TAU = 6.28318530718;

// GpuStrataNode::ids_flags.z bit layout:
//   bits 0..8   : node_kind (0=Memory, 1=Directive, 2=Intercept/Gate, 3=Passport/AgentIntent)
//   bit 8       : NODE_FLAG_SEALED
//   bit 9       : NODE_FLAG_LIVE_BIRTH
//   bit 10      : NODE_FLAG_CAUSAL_FOCUS
//   bit 11      : NODE_FLAG_SUPPRESSED
//   bits 12..16 : explicit 4-column assignment (0..3, 0xF = auto)
public static const uint NODE_FLAG_SEALED       = 1u << 8u;
public static const uint NODE_FLAG_LIVE_BIRTH   = 1u << 9u;
public static const uint NODE_FLAG_CAUSAL_FOCUS = 1u << 10u;
public static const uint NODE_FLAG_SUPPRESSED   = 1u << 11u;

// ObservatoryUniforms::sector_and_flags.x bit 16: active 1-click WHY causal focus mask.
public static const uint FOCUS_MASK_ACTIVE      = 1u << 16u;

public struct ObservatoryUniforms
{
    public float4x4 view_proj;         // 64B
    public float4x4 inv_view_proj;     // 64B
    public float4 camera_pos;          // 16B [x, y, z, time_s]
    public float4 camera_target;       // 16B [tx, ty, tz, dt]
    public float4 viewport;            // 16B [w, h, 1/w, 1/h]
    public uint4 counts;               // 16B [node_count, edge_count, hovered_idx_plus1, selected_idx_plus1]
    public float4 energy_flux;         // 16B [gate_pulse, block_alert, rsb_flash, commit_flash]
    public uint4 sector_and_flags;     // 16B [active_sector_and_focus_bit, pass_count, block_count, commit_count]
    public float4 focus_impulse_pos;   // 16B [ix, iy, iz, kind]
    public float4 sector_weights;      // 16B [palace_w, guard_w, graph_w, trace_w]
};

public struct GpuStrataNode
{
    public float4 pos_stability;       // [x, y, z, stability]
    public float4 target_retention;    // [tx, ty, tz, retention]
    public uint4 ids_flags;            // [uid_lo, uid_hi, kind_and_flags, group_hash]
    public float4 visual_state;        // [birth_flare, hit_energy, verdict_state, phase]
};

public struct GpuCausalEdge
{
    public uint src_idx;
    public uint dst_idx;
    public uint edge_kind;             // 0=Causal/Semantic, 1=Supersedes, 2=Contradicts/Block, 3=PassportFork
    public float weight_and_pulse;     // integer centi-weight + fractional live pulse
};

public float3 unproject_ray(float2 ndc, float4x4 inv_vp, float3 cam_pos)
{
    float4 far_h = mul(inv_vp, float4(ndc.x, ndc.y, 0.85, 1.0));
    float3 far_w = far_h.xyz / max(abs(far_h.w), 1e-5);
    return normalize(far_w - cam_pos);
}

public void unpack_edge_weight_pulse(float wp, out float weight, out float pulse)
{
    if (wp >= 5.0)
    {
        float w_int = floor(wp);
        weight = clamp(w_int * 0.01, 0.10, 2.50);
        pulse = clamp((wp - w_int) / 0.95, 0.0, 1.0);
    }
    else
    {
        weight = clamp(wp, 0.10, 2.50);
        pulse = clamp(wp - 1.0, 0.0, 1.0);
    }
}

public float3 srgb_to_linear_exact(float3 c)
{
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, float3(2.4));
    return float3(
        (c.x <= 0.04045) ? lo.x : hi.x,
        (c.y <= 0.04045) ? lo.y : hi.y,
        (c.z <= 0.04045) ? lo.z : hi.z
    );
}

public float3 srgb_u8(float r, float g, float b)
{
    return srgb_to_linear_exact(float3(r / 255.0, g / 255.0, b / 255.0));
}

public float3 linear_to_srgb_exact(float3 c)
{
    float3 x = max(c, float3(0.0));
    float3 lo = x * 12.92;
    float3 hi = 1.055 * pow(x, float3(1.0 / 2.4)) - 0.055;
    return float3(
        (x.x <= 0.0031308) ? lo.x : hi.x,
        (x.y <= 0.0031308) ? lo.y : hi.y,
        (x.z <= 0.0031308) ? lo.z : hi.z
    );
}

public float schlick_fresnel(float cos_theta, float f0)
{
    float m = clamp(1.0 - cos_theta, 0.0, 1.0);
    float m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// Oxide / CAD Architectural Palette helpers (linear RGB)
public float3 cad_bg_carbon()     { return srgb_u8(9.0, 11.0, 14.0); }    // #090B0E
public float3 cad_workplane()     { return srgb_u8(13.0, 17.0, 23.0); }   // #0D1117
public float3 cad_grid_hairline() { return srgb_u8(26.0, 34.0, 45.0); }   // #1A222D
public float3 cad_slab_deck()     { return srgb_u8(21.0, 29.0, 40.0); }   // #151D28
public float3 cad_slab_bevel()    { return srgb_u8(43.0, 58.0, 78.0); }   // #2B3A4E
public float3 cad_pcb_idle()      { return srgb_u8(40.0, 53.0, 70.0); }   // #283546
public float3 cad_slate_muted()   { return srgb_u8(71.0, 84.0, 103.0); }  // #475467
public float3 cad_cyan()          { return srgb_u8(54.0, 191.0, 250.0); } // #36BFFA
public float3 cad_emerald()       { return srgb_u8(40.0, 199.0, 128.0); } // #28C780
public float3 cad_amber()         { return srgb_u8(247.0, 144.0, 9.0); }  // #F79009
public float3 cad_crimson()       { return srgb_u8(240.0, 68.0, 56.0); }  // #F04438
public float3 cad_gate_stop_bg()  { return srgb_u8(58.0, 18.0, 22.0); }   // #3A1216
public float3 cad_gate_allow_bg() { return srgb_u8(16.0, 40.0, 30.0); }   // #10281E
