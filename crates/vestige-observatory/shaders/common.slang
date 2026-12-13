// common.slang — Exact bytemuck-matched uniform/storage structs, Q16.16 unpackers,
// 3D ray unprojection, Sellmeier spectral optics, and procedural volumetric nebula math.

module common;

public static const float Q16_INV = 1.0 / 65536.0;
public static const float PI = 3.14159265359;
public static const float TAU = 6.28318530718;

public float q16_to_float(int v)
{
    return float(v) * Q16_INV;
}

public float4 q16_vec4(int4 v)
{
    return float4(v) * Q16_INV;
}

public struct ObservatoryUniforms
{
    public float4x4 view_proj;         // 64 bytes
    public float4x4 inv_view_proj;     // 64 bytes
    public float4 camera_pos;          // 16 bytes (xyz + time_sec)
    public float4 camera_forward;      // 16 bytes (xyz + tan_half_fov)
    public float4 resolution_dt;       // 16 bytes (width, height, dt, aspect)
    public int4 rsb_anchor_q16;        // 16 bytes (Q16.16 query anchor + salience boost)
    public uint4 telemetry_counts;     // 16 bytes (node_count, pass_count, block_count, passport_count)
    public uint4 sector_and_commits;   // 16 bytes (active_sector, commit_count, merkle_seed_lo, frame_index)
    public float4 sector_weights;      // 16 bytes (palace_w, guard_w, field_w, ledger_w)
    public float4 energy_flux;         // 16 bytes (pulse_energy, block_shock, rsb_flash, commit_flash)
};

public struct GpuStrataNode
{
    public float4 pos_stability;       // xyz = 3D position, w = FSRS-7 stability
    public float4 vel_salience;        // xyz = velocity, w = RSB salience
    public uint4 flags_ids;            // x = node_id_lo, y = sealed_ed25519 (0/1), z = verdict (0/1/2), w = runtime_id
    public float4 color_phase;         // rgb = tint, w = Chladni phase
};

public struct GpuOperatorImpulse
{
    public float4 origin_verdict;      // xyz = 3D node pos, w = verdict (0=PASS, 1=WARN, 2=BLOCK)
    public float4 params;              // x = age_sec, y = latency_ms, z = block_reason, w = azimuth_rad
};

public struct GpuPhysarumAgent
{
    public float4 pos_heading;         // xyz = 3D world pos, w = heading_rad
    public float4 vel_species;         // xyz = velocity/pitch, w = species [0..11]
};

public struct PostPassParams
{
    public float4 params;              // [texel_w, texel_h, threshold_or_radius, anamorphic_gain]
};

public uint pcg_hash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public float hash31(float3 p)
{
    float3 q = frac(p * float3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return frac((q.x + q.y) * q.z);
}

public float noise3(float3 x)
{
    float3 i = floor(x);
    float3 f = frac(x);
    float3 u = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + float3(0.0, 0.0, 0.0));
    float n100 = hash31(i + float3(1.0, 0.0, 0.0));
    float n010 = hash31(i + float3(0.0, 1.0, 0.0));
    float n110 = hash31(i + float3(1.0, 1.0, 0.0));
    float n001 = hash31(i + float3(0.0, 0.0, 1.0));
    float n101 = hash31(i + float3(1.0, 0.0, 1.0));
    float n011 = hash31(i + float3(0.0, 1.0, 1.0));
    float n111 = hash31(i + float3(1.0, 1.0, 1.0));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);

    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

public float fbm3(float3 p)
{
    float sum = 0.0;
    float amp = 0.52;
    float3 q = p;
    for (int i = 0; i < 4; ++i)
    {
        sum += amp * noise3(q);
        q = q * 2.03 + float3(1.7, 9.2, 4.1);
        amp *= 0.5;
    }
    return sum;
}

public float3 unproject_ray(float2 ndc, float4x4 inv_vp, float3 cam_pos)
{
    float4 far_h = mul(inv_vp, float4(ndc.x, ndc.y, 0.85, 1.0));
    float3 far_w = far_h.xyz / max(abs(far_h.w), 1e-5);
    return normalize(far_w - cam_pos);
}

public float sellmeier_ior(float lambda_nm)
{
    float l_um = lambda_nm * 0.001;
    float l2 = l_um * l_um;
    float t1 = (1.03961212 * l2) / (l2 - 0.00600069867);
    float t2 = (0.231792344 * l2) / (l2 - 0.0200179144);
    float t3 = (1.01046945 * l2) / (l2 - 103.560653);
    return sqrt(max(1.0 + t1 + t2 + t3, 1.0));
}

public float3 wavelength_to_rgb(float lambda_nm)
{
    float t = clamp((lambda_nm - 390.0) / 310.0, 0.0, 1.0);
    float r = smoothstep(0.38, 0.78, t) + 0.38 * (1.0 - smoothstep(0.0, 0.24, t));
    float g = pow(max(sin(t * PI), 0.0), 1.15) * 0.98;
    float b = 1.0 - smoothstep(0.22, 0.68, t);
    return max(float3(r, g, b), float3(0.0));
}

/// High-contrast 2100 OLED Cyber-Nebula & Aurora Dome (deep sapphire/ultraviolet void with crisp neon filaments).
public float3 eval_cyber_nebula(float3 rd, float time_s, float4 sector_w, float4 flux)
{
    float elev = rd.y;
    float3 base_zenith = float3(0.006, 0.015, 0.048);
    float3 base_horizon = float3(0.018, 0.052, 0.125);
    float3 base_nadir = float3(0.008, 0.016, 0.042);

    float h_band = exp(-abs(elev) * 3.4);
    float3 sky = lerp(elev >= 0.0 ? base_zenith : base_nadir, base_horizon, h_band);

    float3 p = rd * 3.4 + float3(time_s * 0.035, -time_s * 0.02, time_s * 0.028);
    float warp = fbm3(p * 1.4);
    float cloud_a = fbm3(p + float3(warp * 1.6, -warp, warp * 0.8));
    float cloud_b = fbm3(p * 2.1 - float3(time_s * 0.05, warp * 1.3, 0.0));

    float filament = smoothstep(0.46, 0.88, cloud_a) * (0.35 + 0.70 * cloud_b);
    float ribbon = exp(-abs(cloud_a - 0.56) * 16.0);

    float3 cyan_bio = float3(0.05, 0.58, 0.95);
    float3 violet_bio = float3(0.40, 0.14, 0.88);
    float3 gold_bio = float3(1.0, 0.74, 0.30);
    float3 crimson_bio = float3(1.0, 0.16, 0.36);
    float3 emerald_bio = float3(0.06, 0.85, 0.56);

    float3 sector_tint = cyan_bio * (0.42 + 0.52 * sector_w.x)
                       + crimson_bio * (0.32 * sector_w.y + flux.y * 0.55)
                       + emerald_bio * (0.50 * sector_w.z)
                       + gold_bio * (0.48 * sector_w.w + flux.z * 0.45 + flux.w * 0.40);

    sky += violet_bio * filament * 0.15;
    sky += sector_tint * ribbon * (0.18 + flux.x * 0.18);
    sky += gold_bio * pow(max(cloud_b, 0.0), 3.2) * h_band * (0.09 + flux.z * 0.25);

    return sky;
}
