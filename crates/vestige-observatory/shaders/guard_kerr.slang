// guard_kerr.slang — Unlocked 3D near-extremal Kerr black hole (a = 0.999) null-geodesic ray-marcher
// with Planckian Doppler-beaming (g^3), lensed photon ring, and full-viewport 32-wavelength
// (390-700nm) Sellmeier dispersive shockwaves driven by live OperatorPreToolUse impulses.

import common;

struct VertOut
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuOperatorImpulse> u_impulses;

static const float KERR_SPIN_A = 0.999;
static const float RS_HORIZON = 1.0 + sqrt(1.0 - KERR_SPIN_A * KERR_SPIN_A);

/// Planckian blackbody + relativistic Doppler beaming g^3 factor.
float3 planckian_doppler(float temp_k, float doppler_g)
{
    float shifted_t = clamp(temp_k * doppler_g, 1800.0, 26000.0);
    float x = shifted_t / 6500.0;
    float3 col = float3(
        clamp(1.32 / max(x, 0.32), 0.42, 2.4),
        clamp(0.88 + 0.36 * log2(max(x, 0.25)), 0.32, 1.75),
        clamp(0.48 * x * x, 0.16, 2.8)
    );
    float g3 = clamp(doppler_g * doppler_g * doppler_g, 0.14, 4.8);
    return col * g3;
}

[shader("vertex")]
VertOut vs_main(uint vid : SV_VertexID)
{
    VertOut o;
    float2 pos = float2(float((vid << 1u) & 2u), float(vid & 2u));
    o.ndc = pos * 2.0 - 1.0;
    o.pos = float4(o.ndc, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fs_main(VertOut inp) : SV_Target
{
    // Active heavily in Guard (w=1.0), and as a compact central singularity core in Palace (w=0.35)
    float guard_vis = clamp(u_frame.sector_weights.y + u_frame.sector_weights.x * 0.34, 0.0, 1.0);
    if (guard_vis < 0.02)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float3 ro = u_frame.camera_pos.xyz;
    float time_s = u_frame.camera_pos.w;
    float3 rd = unproject_ray(inp.ndc, u_frame.inv_view_proj, ro);

    // Scale singularity size: huge centerpiece in Guard, compact core in Palace
    float world_scale = lerp(2.35, 0.92, u_frame.sector_weights.y);
    float3 pos = ro * world_scale;
    float3 vel = rd;

    float3 accum = float3(0.0);
    float min_r = 1e6;
    bool captured = false;

    [loop]
    for (int step = 0; step < 56; ++step)
    {
        float r2 = dot(pos, pos);
        float r = sqrt(max(r2, 1e-4));
        min_r = min(min_r, r);

        if (r < RS_HORIZON * 0.94)
        {
            captured = true;
            break;
        }
        if (r > 22.0 && step > 10)
        {
            break;
        }

        // Adaptive step size near photon sphere for crisp lensed upper/lower Einstein disk
        float dt_step = clamp(r * 0.085, 0.065, 0.36);

        // Relativistic Kerr frame-dragging omega ~ 2*a*M / r^3 around tilted spin axis
        float inv_r3 = 1.0 / (r2 * r + 0.045);
        float3 spin_axis = normalize(float3(0.12, 1.0, -0.08));
        float3 drag = cross(spin_axis * KERR_SPIN_A, pos) * (2.25 * inv_r3);
        float3 grav = -pos * (1.95 * inv_r3);
        vel = normalize(vel + (grav + drag * 0.72) * dt_step);
        pos += vel * dt_step;

        // Volumetric turbulent accretion disk + spiral magneto-rotational arms
        float disk_plane = dot(pos, spin_axis);
        float disk_dist = abs(disk_plane);
        if (disk_dist < 0.24 && r > RS_HORIZON * 1.22 && r < 6.8)
        {
            float3 radial_p = pos - spin_axis * disk_plane;
            float3 tangent = normalize(cross(spin_axis, radial_p));
            float beta = clamp(sqrt(1.0 / max(r, 1.05)) * 0.68, 0.0, 0.88);
            float cos_theta = dot(tangent, -rd);
            float gamma = rsqrt(max(1.0 - beta * beta, 0.04));
            float doppler_g = 1.0 / (gamma * (1.0 - beta * cos_theta));

            float az = atan2(radial_p.z, radial_p.x);
            float spiral = 0.58 + 0.42 * sin(az * 4.0 - log(max(r, 1.0)) * 7.5 + time_s * 3.4);
            float turb = 0.65 + 0.55 * noise3(radial_p * 2.4 + float3(0.0, time_s * 0.8, 0.0));
            float radial_env = smoothstep(6.8, 1.55, r) * smoothstep(RS_HORIZON * 1.20, RS_HORIZON * 1.65, r);
            float density = exp(-disk_dist * 18.0) * radial_env * spiral * turb;

            accum += planckian_doppler(5600.0, doppler_g) * density * (0.24 * dt_step * 4.2);
        }
    }

    // Razor-sharp prograde photon ring halo grazing r ~ 1.42 * RS_HORIZON
    float photon_ring = exp(-pow((min_r - RS_HORIZON * 1.32) * 7.5, 2.0));
    accum += float3(1.4, 0.98, 0.68) * photon_ring * 1.15;

    // Screen-space & ray-space Operator impulses: full-viewport 32-band Sellmeier shockwaves!
    float aspect = max(u_frame.resolution_dt.w, 0.5);
    float2 screen_p = float2(inp.ndc.x * aspect, inp.ndc.y);
    float radial = length(screen_p);
    float angle = atan2(screen_p.y, screen_p.x);

    for (uint i = 0u; i < 8u; ++i)
    {
        GpuOperatorImpulse imp = u_impulses[i];
        float verdict = imp.origin_verdict.w;
        float age = imp.params.x;
        if (age <= 0.0001 || age > 4.5)
        {
            continue;
        }
        float fade = exp(-age * 0.85);

        if (verdict >= 1.5)
        {
            // BLOCK: Full-viewport expanding 32-wavelength (390-700nm) Sellmeier dispersive caustic wave
            // Sweeps from r = 0.25 all the way past the outer screen corners (r = 2.2)!
            float wave_front = 0.28 + age * 0.95;
            float3 caustic = float3(0.0);
            [loop]
            for (int w = 0; w < 32; ++w)
            {
                float lambda_nm = 390.0 + float(w) * (310.0 / 31.0);
                float ior = sellmeier_ior(lambda_nm);
                float dispersion = (ior - 1.51) * 9.5 * (0.4 + age * 0.6);
                float ring = exp(-pow((radial - (wave_front + dispersion)) * 9.5, 2.0));
                float petals = 0.55 + 0.45 * cos(angle * 5.0 - time_s * 3.8 + dispersion * 12.0 + imp.params.w);
                caustic += wavelength_to_rgb(lambda_nm) * ring * petals * (1.0 / 32.0);
            }
            accum += caustic * fade * 4.2;
        }
        else if (age < 3.2)
        {
            // PASS: Relativistic emerald-cyan geodesic wave & photon slingshot arc
            float pass_front = 0.35 + age * 0.82;
            float arc = exp(-pow((radial - pass_front) * 8.0, 2.0));
            float az_focus = 0.5 + 0.5 * cos(angle - imp.params.w - age * 2.2);
            accum += float3(0.10, 0.92, 0.78) * arc * (0.4 + 0.8 * az_focus) * fade * 1.45;
        }
    }

    // Event horizon silhouette occludes background cosmos while emitting HDR accretion glow
    float alpha = captured ? clamp(guard_vis * 0.96, 0.0, 0.96) : clamp(length(accum) * 0.65 * guard_vis, 0.0, 0.95);
    float3 final_rgb = captured ? accum * 0.22 : accum * guard_vis;
    return float4(final_rgb, alpha);
}
