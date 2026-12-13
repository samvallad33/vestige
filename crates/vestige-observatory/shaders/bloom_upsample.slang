// bloom_upsample.slang — 9-tap tent filter progressive HDR bloom mip upsample (additive blend)

import common;

struct FullscreenOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[[vk::binding(0, 0)]]
ConstantBuffer<PostPassParams> u_post;

[[vk::binding(1, 0)]]
Texture2D<float4> low_mip_tex;

[[vk::binding(2, 0)]]
SamplerState lin_sampler;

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
    float2 d = u_post.params.xy * u_post.params.z;

    float3 s = low_mip_tex.Sample(lin_sampler, inp.uv + float2(-d.x, -d.y)).rgb * 1.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2( 0.0, -d.y)).rgb * 2.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2( d.x, -d.y)).rgb * 1.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2(-d.x,  0.0)).rgb * 2.0
             + low_mip_tex.Sample(lin_sampler, inp.uv).rgb * 4.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2( d.x,  0.0)).rgb * 2.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2(-d.x,  d.y)).rgb * 1.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2( 0.0,  d.y)).rgb * 2.0
             + low_mip_tex.Sample(lin_sampler, inp.uv + float2( d.x,  d.y)).rgb * 1.0;

    return float4((s / 16.0) * u_post.params.w, 1.0);
}
