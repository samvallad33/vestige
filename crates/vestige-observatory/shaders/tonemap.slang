// tonemap.slang — Clean precision optical composite:
// Crisp subtle single-ring specular bloom highlight + neutral AgX filmic curve + exact IEC sRGB
// + 1-LSB IGN dithering. ZERO chromatic aberration blur, ZERO radial ghost smear.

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
SamplerState hdr_sampler;

/// Neutral linear-toe AgX filmic curve: preserves exact dark architectural titanium-obsidian
/// values (#03060c -> #060d18) with 1:1 shadow fidelity while smoothly rolling off HDR crystal
/// flares and desaturating intense highlights cleanly via AgX chroma inset/outset matrices.
float3 neutral_agx_filmic(float3 hdr_in)
{
    float3 x = max(hdr_in, float3(0.0));

    // AgX working-space inset (attenuates gamut boundary clipping on bright saturated crystals)
    float3x3 agx_inset = float3x3(
        0.842479062253094,  0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772,  0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104
    );
    float3x3 agx_outset = float3x3(
         1.19687900512017,  -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438,-0.0980434501171241,  1.15107367264116
    );

    float3 v = max(mul(agx_inset, x), float3(0.0));

    // Linear 1:1 response below knee, smooth rational AgX shoulder compression above knee
    float3 mapped = v / (1.0 + v * (0.52 + 0.48 * (v / (1.0 + v))));

    return clamp(mul(agx_outset, mapped), 0.0, 1.0);
}

float3 sample_subtle_specular_highlight(float2 uv, float2 texel)
{
    float2 o1 = float2(texel.x * 1.5, texel.y * 0.5);
    float2 o2 = float2(-texel.x * 0.5, texel.y * 1.5);

    float3 s0 = hdr_tex.Sample(hdr_sampler, clamp(uv + o1, float2(0.0005), float2(0.9995))).rgb;
    float3 s1 = hdr_tex.Sample(hdr_sampler, clamp(uv - o1, float2(0.0005), float2(0.9995))).rgb;
    float3 s2 = hdr_tex.Sample(hdr_sampler, clamp(uv + o2, float2(0.0005), float2(0.9995))).rgb;
    float3 s3 = hdr_tex.Sample(hdr_sampler, clamp(uv - o2, float2(0.0005), float2(0.9995))).rgb;

    float3 avg = (s0 + s1 + s2 + s3) * 0.25;
    float lum = dot(avg, float3(0.2126, 0.7152, 0.0722));
    float spec_excess = max(lum - 0.95, 0.0) / max(lum, 1e-4);
    return avg * spec_excess;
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
    // Exact unshifted center sample (ZERO chromatic aberration, ZERO radial smear)
    float3 hdr = hdr_tex.Sample(hdr_sampler, inp.uv).rgb;

    // Crisp subtle single-ring specular bloom highlight strictly on super-bright HDR glints
    float2 texel = u_frame.viewport.zw;
    hdr += sample_subtle_specular_highlight(inp.uv, texel) * 0.085;

    float3 linear_mapped = neutral_agx_filmic(hdr);
    float3 srgb = linear_to_srgb_exact(linear_mapped);

    // 1-LSB Interleaved Gradient Noise (IGN) dithering to eliminate 8-bit dark gradient banding
    float ign = frac(52.9829189 * frac(dot(inp.pos.xy, float2(0.06711056, 0.00583715))));
    srgb += (ign - 0.5) / 255.0;

    return float4(clamp(srgb, 0.0, 1.0), 1.0);
}
