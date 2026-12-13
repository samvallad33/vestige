// persistence.slang — Temporal HDR light-trail accumulation pass
// Preserves crisp foreground geometry while leaving bioluminescent motion trails on fast particles & shockwaves.

struct FullscreenOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[[vk::binding(0, 0)]]
Texture2D<float4> scene_hdr;

[[vk::binding(1, 0)]]
Texture2D<float4> prev_history;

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
    float3 curr = scene_hdr.Sample(lin_sampler, inp.uv).rgb;

    // Slight radial zoom-out advection on decaying history trail for futuristic warp depth
    float2 centered = inp.uv - 0.5;
    float2 hist_uv = clamp(0.5 + centered * 0.9965, float2(0.001), float2(0.999));
    float3 prev = prev_history.Sample(lin_sampler, hist_uv).rgb;

    float prev_luma = dot(prev, float3(0.2126, 0.7152, 0.0722));
    float trail_weight = smoothstep(0.18, 1.25, prev_luma) * 0.74;
    float3 trailed = max(curr, lerp(curr, prev * 0.84, trail_weight));

    return float4(trailed, 1.0);
}
