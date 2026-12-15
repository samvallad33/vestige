// Prebuilt WGSL fallback mirror for `environment_sky.slang` + `common.slang`.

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

struct VertOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u_frame: ObservatoryUniforms;

const WORKPLANE_Y: f32 = 0.0;
const BOARD_HALF_X: f32 = 4.80;
const BOARD_HALF_Z: f32 = 3.12;

fn unproject_ray(ndc: vec2<f32>, inv_vp: mat4x4<f32>, cam_pos: vec3<f32>) -> vec3<f32> {
    let far_h = inv_vp * vec4<f32>(ndc.x, ndc.y, 0.85, 1.0);
    let far_w = far_h.xyz / max(abs(far_h.w), 1e-5);
    return normalize(far_w - cam_pos);
}

fn srgb_to_linear_exact(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn srgb_u8(r: f32, g: f32, b: f32) -> vec3<f32> {
    return srgb_to_linear_exact(vec3<f32>(r / 255.0, g / 255.0, b / 255.0));
}

fn cad_bg_carbon() -> vec3<f32>     { return srgb_u8(9.0, 11.0, 14.0); }
fn cad_workplane() -> vec3<f32>     { return srgb_u8(13.0, 17.0, 23.0); }
fn cad_grid_hairline() -> vec3<f32> { return srgb_u8(26.0, 34.0, 45.0); }
fn cad_slab_bevel() -> vec3<f32>    { return srgb_u8(43.0, 58.0, 78.0); }
fn cad_slate_muted() -> vec3<f32>   { return srgb_u8(71.0, 84.0, 103.0); }
fn cad_cyan() -> vec3<f32>          { return srgb_u8(54.0, 191.0, 250.0); }
fn cad_emerald() -> vec3<f32>       { return srgb_u8(40.0, 199.0, 128.0); }
fn cad_amber() -> vec3<f32>         { return srgb_u8(247.0, 144.0, 9.0); }
fn cad_crimson() -> vec3<f32>       { return srgb_u8(240.0, 68.0, 56.0); }

fn hairline_1px(dist_world: f32, fw: f32) -> f32 {
    let px = max(fw, 1e-4);
    return 1.0 - smoothstep(0.0, px * 1.15, dist_world - px * 0.35);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertOut {
    var o: VertOut;
    let pos = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    o.ndc = pos * 2.0 - 1.0;
    o.pos = vec4<f32>(o.ndc, 0.9999, 1.0);
    return o;
}

@fragment
fn fs_main(inp: VertOut) -> @location(0) vec4<f32> {
    let cam = u_frame.camera_pos.xyz;
    let rd = unproject_ray(inp.ndc, u_frame.inv_view_proj, cam);
    let bg_col = cad_bg_carbon();

    let safe_rdy = select(-1e-4, rd.y, abs(rd.y) > 1e-4);
    let raw_t = (WORKPLANE_Y - cam.y) / safe_rdy;
    let clamped_t = clamp(raw_t, 0.0, 64.0);
    let xz = cam.xz + rd.xz * clamped_t;

    let fw_xz = max(fwidth(xz), vec2<f32>(1e-4, 1e-4));
    let fw_world = max(fw_xz.x, fw_xz.y);
    let hit_plane = select(0.0, 1.0, rd.y < -0.002 && raw_t > 0.0 && raw_t < 60.0);

    let dx_board = abs(xz.x) - BOARD_HALF_X;
    let dz_board = abs(xz.y) - BOARD_HALF_Z;
    let rect_dist = max(dx_board, dz_board);
    let inside_board = 1.0 - smoothstep(-fw_world, fw_world * 1.5, rect_dist);
    let outer_sheet = 1.0 - smoothstep(0.0, 2.2, max(abs(xz.x) - 5.4, abs(xz.y) - 3.6));

    var plane_col = mix(bg_col, cad_workplane(), outer_sheet);

    let track_x = array<f32, 4>(-3.6, -1.2, 1.2, 3.6);
    var track_bed = 0.0;
    var track_spine = 0.0;
    for (var c: i32 = 0; c < 4; c++) {
        let d_track = abs(xz.x - track_x[c]);
        let in_lane = (1.0 - smoothstep(0.86, 0.90, d_track)) * inside_board;
        track_bed = max(track_bed, in_lane);
        let spine_dash = step(0.55, fract(xz.y / 0.30 + 0.5));
        track_spine = max(track_spine, hairline_1px(d_track, fw_xz.x) * spine_dash * inside_board);
    }

    let track_tint = srgb_u8(15.0, 21.0, 28.0);
    plane_col = mix(plane_col, track_tint, track_bed * 0.65);

    let major_cell = abs(fract(xz / 0.60 + 0.5) - 0.5) * 0.60;
    let sub_cell = abs(fract(xz / 0.20 + 0.5) - 0.5) * 0.20;
    let gx_major = hairline_1px(major_cell.x, fw_xz.x);
    let gz_major = hairline_1px(major_cell.y, fw_xz.y);
    let grid_major = max(gx_major, gz_major) * outer_sheet;
    let gx_sub = hairline_1px(sub_cell.x, fw_xz.x);
    let gz_sub = hairline_1px(sub_cell.y, fw_xz.y);
    let grid_sub = max(gx_sub, gz_sub) * smoothstep(14.0, 5.0, raw_t) * inside_board;

    let grid_col = cad_grid_hairline();
    plane_col = mix(plane_col, grid_col, clamp(grid_sub * 0.26 + grid_major * 0.88 + track_spine * 0.35, 0.0, 1.0));

    let divider_x = array<f32, 3>(-2.4, 0.0, 2.4);
    var divider_mask = 0.0;
    let z_tick_cell = abs(fract(xz.y / 0.60 + 0.5) - 0.5) * 0.60;
    let z_on_tick = hairline_1px(z_tick_cell, fw_xz.y);
    let dash_pattern = smoothstep(0.26, 0.32, fract(xz.y / 0.24 + 0.5));
    for (var d: i32 = 0; d < 3; d++) {
        let dx_div = abs(xz.x - divider_x[d]);
        let v_dashed = hairline_1px(dx_div, fw_xz.x) * dash_pattern;
        let h_tick = z_on_tick * (1.0 - smoothstep(0.055, 0.068, dx_div));
        divider_mask = max(divider_mask, max(v_dashed, h_tick) * inside_board);
    }

    let divider_steel = srgb_u8(46.0, 61.0, 82.0);
    plane_col = mix(plane_col, divider_steel, clamp(divider_mask * 0.92, 0.0, 1.0));

    let d_gate = abs(xz.x - 1.2);
    let gate_center = hairline_1px(d_gate, fw_xz.x);
    let gate_rails = hairline_1px(abs(d_gate - 0.042), fw_xz.x) * 0.65;
    let gate_notches = hairline_1px(abs(fract(xz.y / 0.30 + 0.5) - 0.5) * 0.30, fw_xz.y)
        * (1.0 - smoothstep(0.036, 0.046, d_gate)) * 0.55;
    let gate_threshold = clamp(gate_center + gate_rails + gate_notches, 0.0, 1.0) * inside_board;
    let gate_steel = mix(cad_slab_bevel(), cad_slate_muted(), 0.55);
    plane_col = mix(plane_col, gate_steel, gate_threshold * 0.85);

    let perim_dist = abs(rect_dist);
    let perim_line = hairline_1px(perim_dist, fw_world) * step(rect_dist, fw_world * 3.0);
    plane_col = mix(plane_col, cad_slab_bevel(), perim_line * 0.80);

    let flux = u_frame.energy_flux;
    let max_flux = max(max(flux.x, flux.y), max(flux.z, flux.w));
    if (max_flux > 0.004) {
        var pulse_col = cad_cyan();
        if (flux.y >= flux.x && flux.y > 0.02) {
            pulse_col = cad_crimson();
        } else if (flux.w > 0.05 && flux.w >= flux.x) {
            pulse_col = cad_amber();
        } else if (u_frame.focus_impulse_pos.w > 0.5 && u_frame.focus_impulse_pos.w < 1.5) {
            pulse_col = cad_emerald();
        }
        let env = clamp(max_flux, 0.0, 1.0);
        let perim_glow = (perim_line + exp(-perim_dist * 18.0) * 0.35 * inside_board) * env;
        let gate_bus_pulse = gate_center * inside_board * clamp(max(flux.x, flux.y), 0.0, 1.0) * 0.65;
        let imp_d = abs(xz - u_frame.focus_impulse_pos.xz);
        let pad_rect = max(imp_d.x - (0.42 + (1.0 - env) * 0.35), imp_d.y - (0.22 + (1.0 - env) * 0.20));
        let pad_trace = hairline_1px(abs(pad_rect), fw_world) * inside_board * env * 0.85;
        plane_col += pulse_col * (perim_glow * 0.95 + gate_bus_pulse + pad_trace) * 1.25;
    }

    let out_col = mix(bg_col, plane_col, hit_plane);
    return vec4<f32>(out_col, 1.0);
}
