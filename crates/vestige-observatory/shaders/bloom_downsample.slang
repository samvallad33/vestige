// bloom_downsample.slang — Multi-mip Dual-Kawase / 9-tap HDR bloom downsample
// with soft luminance knee and horizontal anamorphic lens flare stretch on intense impulses.

import common;

struct FullscreenOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<PostPassParams> u_post;

[[vk::binding(1, 0)]]
Texture2D<float4> src_tex;

[[vk::binding(2, 0)]]
SamplerState lin_sampler;

float3 prefilter_hdr(float3 c, float threshold)
{
    if (threshold <= 0.001)
    {
        return c;
    }
    float br = max(c.r, max(c.g, c.b));
    float knee = threshold * 0.5;
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(soft, br - threshold) / max(br, 1e-4);
    return c * clamp(contrib, 0.0, 1.0);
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
    float2 texel = u_post.params.xy;
    float threshold = u_post.params.z;
    float anamorphic = u_post.params.w;

    // Dual-Kawase 5-tap core + 4 outer taps
    float3 c0 = src_tex.Sample(lin_sampler, inp.uv).rgb * 0.36;
    float3 c1 = src_tex.Sample(lin_sampler, inp.uv + float2(-texel.x, -texel.y)).rgb * 0.16;
    float3 c2 = src_tex.Sample(lin_sampler, inp.uv + float2( texel.x, -texel.y)).rgb * 0.16;
    float3 c3 = src_tex.Sample(lin_sampler, inp.uv + float2(-texel.x,  texel.y)).rgb * 0.16;
    float3 c4 = src_tex.Sample(lin_sampler, inp.uv + float2( texel.x,  texel.y)).rgb * 0.16;

    float3 sum = prefilter_hdr(c0 + c1 + c2 + c3 + c4, threshold);

    // Wide horizontal anamorphic cinema flare tap on bright telemetry flashes
    if (anamorphic > 0.01)
    {
        float3 hL1 = prefilter_hdr(src_tex.Sample(lin_sampler, inp.uv + float2(-texel.x * 5.0, 0.0)).rgb, threshold * 1.15);
        float3 hR1 = prefilter_hdr(src_tex.Sample(lin_sampler, inp.uv + float2( texel.x * 5.0, 0.0)).rgb, threshold * 1.15);
        float3 hL2 = prefilter_hdr(src_tex.Sample(lin_sampler, inp.uv + float2(-texel.x * 11.0, 0.0)).rgb, threshold * 1.25);
        float3 hR2 = prefilter_hdr(src_tex.Sample(lin_sampler, inp.uv + float2( texel.x * 11.0, 0.0)).rgb, threshold * 1.25);
        float3 streak = (hL1 + hR1) * 0.28 + (hL2 + hR2) * 0.16;
        sum += streak * float3(0.55, 0.88, 1.25) * anamorphic;
    }

    return float4(min(sum, float3(32.0)), 1.0);
}
