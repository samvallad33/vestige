// common.slang — Exact bytemuck-matched 256B ObservatoryUniforms, 64B GpuStrataNode,
// 16B GpuCausalEdge, 3D ray unprojection, and precision optical color helpers.

module common;

public static const float PI = 3.14159265359;
public static const float TAU = 6.28318530718;

// Exact linear-RGB palette converted from mandated architectural sRGB hex colors:
// Ice-Cyan (#38bdf8), Emerald-Teal (#14b8a6), Royal-Violet (#a855f7),
// Amber-Gold (#f59e0b), Crimson-Rose (#f43f5e), Emerald (#10b981), Passport-Gold (#fbbf24).
public static const float3 COL_ICE_CYAN     = float3(0.040, 0.508, 0.940);
public static const float3 COL_EMERALD_TEAL = float3(0.007, 0.480, 0.381);
public static const float3 COL_ROYAL_VIOLET = float3(0.392, 0.091, 0.930);
public static const float3 COL_AMBER_GOLD   = float3(0.913, 0.342, 0.003);
public static const float3 COL_CRIMSON_ROSE = float3(0.905, 0.049, 0.112);
public static const float3 COL_EMERALD      = float3(0.005, 0.485, 0.219);
public static const float3 COL_PASSPORT_GOLD = float3(0.965, 0.521, 0.018);

public struct ObservatoryUniforms
{
    public float4x4 view_proj;         // 64B
    public float4x4 inv_view_proj;     // 64B
    public float4 camera_pos;          // 16B [x, y, z, time_s]
    public float4 camera_target;       // 16B [tx, ty, tz, dt]
    public float4 viewport;            // 16B [w, h, 1/w, 1/h]
    public uint4 counts;               // 16B [node_count, edge_count, hovered_idx_plus1, selected_idx_plus1]
    public float4 energy_flux;         // 16B [gate_pulse, block_alert, rsb_flash, commit_flash]
    public uint4 sector_and_flags;     // 16B [active_sector, pass_count, block_count, commit_count]
    public float4 focus_impulse_pos;   // 16B [ix, iy, iz, kind]
    public float4 sector_weights;      // 16B [palace_w, guard_w, graph_w, trace_w]
};

public struct GpuStrataNode
{
    public float4 pos_stability;       // [x, y, z, stability]
    public float4 target_retention;    // [tx, ty, tz, retention]
    public uint4 ids_flags;            // [uid_lo, uid_hi, kind_and_sealed_bits, runtime_id]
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
