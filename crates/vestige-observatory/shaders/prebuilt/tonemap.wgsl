// Prebuilt WGSL fallback mirror for `tonemap.slang` + `common.slang`.

struct ObservatoryUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_target: vec4<f32>,
    viewport: vec4<f32>,
    counts: vec4<u32>,
    energy_flux: vec4<f32>,
    sector_and_flags: vec4<u32>,
    focus_impulse_pos: vec4<f32>,
    sector_weights: vec4<f32>,
};

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u_frame: ObservatoryUniforms;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var hdr_sampler: sampler;

fn linear_to_srgb_exact(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn neutral_agx_filmic(hdr_in: vec3<f32>) -> vec3<f32> {
    let x = max(hdr_in, vec3<f32>(0.0));
    let agx_inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let v = max(agx_inset * x, vec3<f32>(0.0));
    let mapped = v / (1.0 + v * (0.52 + 0.48 * (v / (1.0 + v))));
    return clamp(agx_outset * mapped, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_subtle_specular_highlight(uv: vec2<f32>, texel: vec2<f32>) -> vec3<f32> {
    let o1 = vec2<f32>(texel.x * 1.5, texel.y * 0.5);
    let o2 = vec2<f32>(-texel.x * 0.5, texel.y * 1.5);
    let uv_min = vec2<f32>(0.0005, 0.0005);
    let uv_max = vec2<f32>(0.9995, 0.9995);

    let s0 = textureSample(hdr_tex, hdr_sampler, clamp(uv + o1, uv_min, uv_max)).rgb;
    let s1 = textureSample(hdr_tex, hdr_sampler, clamp(uv - o1, uv_min, uv_max)).rgb;
    let s2 = textureSample(hdr_tex, hdr_sampler, clamp(uv + o2, uv_min, uv_max)).rgb;
    let s3 = textureSample(hdr_tex, hdr_sampler, clamp(uv - o2, uv_min, uv_max)).rgb;

    let avg = (s0 + s1 + s2 + s3) * 0.25;
    let lum = dot(avg, vec3<f32>(0.2126, 0.7152, 0.0722));
    let spec_excess = max(lum - 0.95, 0.0) / max(lum, 1e-4);
    return avg * spec_excess;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var o: FullscreenOut;
    let pos = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    o.uv = vec2<f32>(pos.x, 1.0 - pos.y);
    o.pos = vec4<f32>(pos * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs_main(inp: FullscreenOut) -> @location(0) vec4<f32> {
    var hdr = textureSample(hdr_tex, hdr_sampler, inp.uv).rgb;
    let texel = u_frame.viewport.zw;
    hdr += sample_subtle_specular_highlight(inp.uv, texel) * 0.085;
    let linear_mapped = neutral_agx_filmic(hdr);
    var srgb = linear_to_srgb_exact(linear_mapped);
    let ign = fract(52.9829189 * fract(dot(inp.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    srgb += (ign - 0.5) / 255.0;
    return vec4<f32>(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
