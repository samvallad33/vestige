// tonemap.slang — Final HDR composite: scene + 4-mip Dual-Kawase bloom + anamorphic streaks
// + radial optical chromatic dispersion + CIE 1931 observer fit + OLED-contrast AgX-ACES curve + IGN dithering.

import common;

struct FullscreenOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ObservatoryUniforms> u_frame;

[[vk::binding(1, 0)]]
Texture2D<float4> hdr_tex;

[[vk::binding(2, 0)]]
Texture2D<float4> bloom_tex;

[[vk::binding(3, 0)]]
SamplerState hdr_sampler;

float3 cie1931_xyz(float lambda_nm)
{
    float t1 = (lambda_nm - 442.0) * ((lambda_nm < 442.0) ? 0.0624 : 0.0374);
    float t2 = (lambda_nm - 599.8) * ((lambda_nm < 599.8) ? 0.0264 : 0.0323);
    float t3 = (lambda_nm - 501.1) * ((lambda_nm < 501.1) ? 0.0490 : 0.0382);
    float x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);

    float y1 = (lambda_nm - 568.8) * ((lambda_nm < 568.8) ? 0.0213 : 0.0247);
    float y2 = (lambda_nm - 530.9) * ((lambda_nm < 530.9) ? 0.0613 : 0.0322);
    float y = 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2);

    float z1 = (lambda_nm - 437.0) * ((lambda_nm < 437.0) ? 0.0845 : 0.0278);
    float z2 = (lambda_nm - 459.0) * ((lambda_nm < 459.0) ? 0.0385 : 0.0725);
    float z = 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2);
    return max(float3(x, y, z), float3(0.0));
}

float3 filmic_hdr_map(float3 x)
{
    float3x3 inset = float3x3(
        0.86, 0.07, 0.07,
        0.06, 0.88, 0.06,
        0.06, 0.07, 0.87
    );
    float3x3 outset = float3x3(
        1.176, -0.088, -0.088,
       -0.075,  1.150, -0.075,
       -0.076, -0.088,  1.164
    );

    float3 v = max(mul(inset, x), float3(0.0));
    float3 num = v * (2.51 * v + 0.03);
    float3 den = v * (2.43 * v + 0.59) + 0.14;
    float3 mapped = clamp(num / den, 0.0, 1.0);
    return clamp(mul(outset, mapped), 0.0, 1.0);
}

[shader("vertex")]
FullscreenOut vs_main(uint vid : SV_VertexID)
{
    FullscreenOut o;
    float2 pos = float2(float((vid << 1u) & 2u), float(vid & 2u));
    o.uv = float2(pos.x, 1.0 - pos.y);
    o.pos = float4(pos * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

[shader("fragment")]
float4 fs_main(FullscreenOut inp) : SV_Target
{
    float2 centered = inp.uv - 0.5;
    float r2 = dot(centered, centered);
    float disp = (0.0020 + u_frame.energy_flux.y * 0.0045) * r2;

    float hdr_r = hdr_tex.Sample(hdr_sampler, clamp(inp.uv + centered * disp, float2(0.001), float2(0.999))).r;
    float hdr_g = hdr_tex.Sample(hdr_sampler, inp.uv).g;
    float hdr_b = hdr_tex.Sample(hdr_sampler, clamp(inp.uv - centered * disp, float2(0.001), float2(0.999))).b;
    float3 hdr = float3(hdr_r, hdr_g, hdr_b);

    float3 bloom = bloom_tex.Sample(hdr_sampler, inp.uv).rgb;
    hdr += bloom * (0.28 + u_frame.energy_flux.x * 0.14);

    float rim_glow = smoothstep(0.24, 0.64, r2);
    float3 visor_rim = lerp(float3(0.008, 0.038, 0.095), float3(0.12, 0.018, 0.055), clamp(u_frame.energy_flux.y, 0.0, 1.0)) * rim_glow;
    hdr += visor_rim;

    float3 ref_white = cie1931_xyz(555.0);
    float exposure = clamp(ref_white.y * 0.56, 0.48, 0.72);
    float3 linear_mapped = pow(max(filmic_hdr_map(hdr * exposure), float3(0.0)), float3(1.16));

    float3 srgb = pow(linear_mapped, float3(1.0 / 2.2));
    float ign = frac(52.9829189 * frac(dot(inp.pos.xy, float2(0.06711056, 0.00583715))));
    srgb += (ign - 0.5) / 255.0;

    return float4(clamp(srgb, 0.0, 1.0), 1.0);
}
