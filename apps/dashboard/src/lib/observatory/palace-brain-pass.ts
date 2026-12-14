import type { FramePass, ObservatoryEngine } from './engine';
import type { OrganRegion } from './palace-map';

const FLOATS_PER_PARTICLE = 12;
const UNIFORM_FLOATS = 16;
const BURST_MS = 1400;
const REDUCED_BURST_MS = 200;
export const DIVE_END = 0.42;
const DOLLY_ZOOM = 2.4;
const EXPLODE_MS = 800;
const EXPLODE_HANDOVER = 0.42;
const VIEW_TILT = 0.34;
const TAU = Math.PI * 2;
const CORTEX: [number, number] = [0.0, -0.08];

const FORMATION_KIND: Record<string, number> = {
	'/trace': 0,
	'/graph': 1,
	'/field': 2,
	'/ledger': 3,
	'/guard': 4,
	'/causal': 5,
	'/cinema': 6,
	'/system': 7,
	'/healing': 8
};

const DESKTOP_ANCHORS: Record<string, [number, number, number, number]> = {
	'/trace': [0.0, -0.08, 0.12, 0.24],
	'/graph': [-0.7, 0.36, 0.04, 0.14],
	'/field': [0.7, 0.36, -0.04, 0.14],
	'/ledger': [-0.76, -0.16, 0.1, 0.13],
	'/causal': [0.78, -0.16, -0.08, 0.14],
	'/guard': [-0.58, -0.62, 0.18, 0.13],
	'/system': [0.58, -0.62, 0.02, 0.13],
	'/healing': [-0.2, -0.7, -0.02, 0.12],
	'/cinema': [0.2, -0.7, -0.13, 0.12]
};

interface PlacedRegion {
	href: string;
	x: number;
	y: number;
	z: number;
	scale: number;
	kind: number;
	below: number;
	reach: number;
}

const extentCache = new Map<number, { below: number; reach: number }>();
export function formationExtent(kind: number): { below: number; reach: number } {
	const hit = extentCache.get(kind);
	if (hit) return hit;
	const downs: number[] = [];
	const radii: number[] = [];
	for (let id = 1; id <= 1600; id++) {
		const [x, y, z] = formationPoint(kind, id * 7 + 3);
		downs.push(-y * Math.cos(VIEW_TILT) + Math.hypot(x, z) * Math.sin(VIEW_TILT));
		radii.push(Math.hypot(x, y, z));
	}
	const pct = (v: number[]) => v.sort((a, b) => a - b)[Math.floor(v.length * 0.995)];
	const out = { below: Math.max(0.6, pct(downs)) * 1.035, reach: Math.max(0.6, pct(radii)) * 1.035 };
	extentCache.set(kind, out);
	return out;
}

export interface PalaceSwarmScreenPos {
	href: string;
	ndcX: number;
	ndcY: number;
	screenX: number;
	screenY: number;
	depth: number;
	radius: number;
	visible: boolean;
}

const palaceBrainWGSL = /* wgsl */ `
struct Uniforms {
	viewport: vec4<f32>,
	interaction: vec4<f32>,
	portal: vec4<f32>,
	intro: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

const PI = 3.14159265359;
const TAU = 6.28318530718;

fn rot2(p: vec2<f32>, a: f32) -> vec2<f32> {
	let c = cos(a);
	let s = sin(a);
	return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

const ORGAN_DEEP = array<vec3<f32>, 9>(
	vec3<f32>(0.06, 0.24, 0.16), vec3<f32>(0.05, 0.22, 0.15), vec3<f32>(0.10, 0.12, 0.20),
	vec3<f32>(0.30, 0.18, 0.05), vec3<f32>(0.22, 0.06, 0.20), vec3<f32>(0.30, 0.08, 0.03),
	vec3<f32>(0.14, 0.08, 0.32), vec3<f32>(0.05, 0.12, 0.32), vec3<f32>(0.04, 0.26, 0.16)
);
const ORGAN_BRIGHT = array<vec3<f32>, 9>(
	vec3<f32>(0.34, 1.00, 0.62), vec3<f32>(0.55, 0.96, 0.70), vec3<f32>(0.80, 0.86, 0.96),
	vec3<f32>(1.00, 0.76, 0.36), vec3<f32>(0.80, 0.40, 0.98), vec3<f32>(1.00, 0.52, 0.22),
	vec3<f32>(0.74, 0.64, 1.00), vec3<f32>(0.46, 0.72, 1.00), vec3<f32>(0.36, 1.00, 0.66)
);
const ORGAN_SPEED = array<f32, 9>(0.16, 0.32, 0.05, 0.12, 0.45, 0.28, 0.08, 0.22, 0.18);
const ORGAN_PACKETS = array<f32, 9>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 2.0);
const TYPE_RGB = array<vec3<f32>, 6>(
	vec3<f32>(1.00, 0.74, 0.30), vec3<f32>(1.00, 0.42, 0.33), vec3<f32>(0.35, 0.88, 1.00),
	vec3<f32>(0.30, 1.00, 0.68), vec3<f32>(0.72, 0.62, 1.00), vec3<f32>(0.78, 0.84, 0.90)
);

fn organ_color(kind: u32, accent: u32, seed: f32, packet: f32) -> vec3<f32> {
	let k = min(kind, 8u);
	let deep = ORGAN_DEEP[k];
	let bright = ORGAN_BRIGHT[k];
	var base = mix(deep, bright, 0.5 + 0.45 * seed);
	if (accent >= 8u) {
		base = TYPE_RGB[min(accent - 8u, 5u)] * (0.75 + 0.35 * seed);
	} else if (accent == 1u) {
		var hot = select(vec3<f32>(1.0, 0.86, 0.55), vec3<f32>(1.0, 0.3, 0.32), k == 4u || k == 5u);
		if (k == 0u) { hot = vec3<f32>(0.74, 0.44, 1.0); }
		base = mix(bright, hot, select(0.75, 0.85, k == 0u));
	} else if (accent == 2u) {
		base = mix(bright, vec3<f32>(1.0), 0.45);
	} else if (accent == 3u) {
		base = mix(deep, bright, 0.25);
	} else if (accent == 4u) {
		base = mix(bright, vec3<f32>(1.0, 0.72, 0.42), 0.6);
	} else if (accent == 5u) {
		base = mix(bright, vec3<f32>(0.9, 1.0, 0.92), 0.5);
	} else if (accent == 6u) {
		base = mix(bright, vec3<f32>(0.92, 0.97, 1.0), 0.2);
	} else if (accent == 7u) {
		base = mix(deep, bright, 0.22);
	}
	return base * (0.8 + packet * 0.9) + vec3<f32>(1.0, 0.95, 0.85) * packet * 0.25;
}

fn rainbow(x: f32) -> vec3<f32> {
	return 0.5 + 0.5 * cos(TAU * (x + vec3<f32>(0.0, 0.33, 0.67)));
}

struct Boom {
	p: vec2<f32>,
	c: vec3<f32>,
	dir: vec2<f32>,
};

fn explode(sk: u32, s0: f32, s1: f32, s2: f32, ex: f32, t: f32, aspect: f32) -> Boom {
	let e = ex * (1.7 - 0.7 * ex);
	let R = 1.9;
	var a = s0 * TAU;
	var r = e * R * (0.12 + 0.88 * s1);
	var p = vec2<f32>(cos(a), sin(a)) * r;
	var dir = vec2<f32>(cos(a), sin(a));
	let k = min(sk, 8u);
	var c = mix(ORGAN_BRIGHT[k], rainbow(s2 + r * 0.45 + t * 0.4), 0.4);
	switch k {
		case 0u: {
			let bolt = floor(s0 * 16.0);
			a = (bolt + 0.5) / 16.0 * TAU + (s2 - 0.5) * 0.3 * r;
			dir = vec2<f32>(cos(a), sin(a));
			let zig = sin(r * 26.0 + bolt * 3.1) * 0.04 * r;
			p = dir * r + vec2<f32>(-dir.y, dir.x) * zig;
			c = mix(vec3<f32>(0.34, 1.0, 0.62), vec3<f32>(0.74, 0.44, 1.0), fract(s2 * 3.0 + r * 0.7));
			c = mix(c, rainbow(r * 0.5 + t * 0.6 + s2), 0.3);
		}
		case 1u: {
			let ray = floor(s0 * 30.0);
			a = (ray + 0.5) / 30.0 * TAU + (s2 - 0.5) * 0.02;
			dir = vec2<f32>(cos(a), sin(a));
			p = dir * e * R * s1;
			c = mix(vec3<f32>(0.55, 0.98, 0.72), vec3<f32>(1.0, 0.86, 0.48), fract(s2 + s1 * 2.0));
			c = mix(c, rainbow(ray * 0.033 + t * 0.3), 0.3);
		}
		case 2u: {
			r = e * R * sqrt(s1);
			a = s0 * TAU + r * 0.7;
			dir = vec2<f32>(cos(a), sin(a));
			p = dir * r;
			c = TYPE_RGB[min(u32(s2 * 6.0), 5u)] * 1.15;
		}
		case 3u: {
			let row = floor(s1 * 22.0);
			let y = (row / 21.0 * 2.0 - 1.0) * e * 1.05;
			let x = (s0 * 2.0 - 1.0) * e * 2.2 + sin(row * 1.7 + t * 3.0) * 0.02;
			p = vec2<f32>(x, y);
			dir = vec2<f32>(sign(s0 - 0.5), 0.0);
			c = mix(vec3<f32>(1.0, 0.76, 0.36), vec3<f32>(1.0, 0.96, 0.82), step(0.78, s2));
			c = mix(c, rainbow(row * 0.05 + t * 0.3), 0.22);
		}
		case 4u: {
			let ring = floor(s1 * 5.0);
			r = e * R * (0.22 + ring * 0.2) * (0.97 + s2 * 0.06);
			p = dir * r;
			c = mix(vec3<f32>(0.8, 0.4, 0.98), vec3<f32>(1.0, 0.36, 0.62), ring / 4.0);
			if (s2 > 0.8) {
				p = dir * e * R * (0.3 + s1);
				c = vec3<f32>(1.0, 0.28, 0.3);
			}
		}
		case 5u: {
			let crack = floor(s0 * 12.0);
			a = -PI * 0.5 + (crack / 11.0 - 0.5) * PI * 1.6 + (s2 - 0.5) * 0.3 * r;
			dir = vec2<f32>(cos(a), sin(a));
			let zig = sin(r * 22.0 + crack * 2.3) * 0.045 * r;
			p = dir * r + vec2<f32>(-dir.y, dir.x) * zig;
			c = mix(vec3<f32>(1.0, 0.52, 0.22), vec3<f32>(1.0, 0.24, 0.26), s2);
			c = mix(c, vec3<f32>(1.0, 0.92, 0.52), smoothstep(0.75, 1.0, s1));
		}
		case 6u: {
			a = s0 * TAU * 3.0 + e * 5.0;
			r = e * R * s0;
			dir = vec2<f32>(-sin(a), cos(a));
			p = vec2<f32>(cos(a), sin(a)) * r;
			c = rainbow(s0 * 2.0 + t * 0.5) * 1.1;
		}
		case 7u: {
			let band = floor(s1 * 9.0);
			let side = select(-1.0, 1.0, (u32(band) % 2u) == 0u);
			let y = (band / 8.0 * 2.0 - 1.0) * e * 0.95;
			let x = (s0 * 2.0 - 1.0) * e * 2.0 + side * e * 0.4;
			p = vec2<f32>(x, y);
			dir = vec2<f32>(side, 0.0);
			c = mix(vec3<f32>(0.46, 0.72, 1.0), vec3<f32>(0.86, 0.95, 1.0), step(0.5, fract(band * 0.5)));
			c = mix(c, rainbow(0.55 + band * 0.04 + t * 0.2), 0.22);
		}
		default: {
			let arm = select(0.0, PI, s1 < 0.5);
			a = s0 * TAU * 2.5 + arm + e * 4.0;
			r = e * R * s0;
			dir = vec2<f32>(-sin(a), cos(a));
			p = vec2<f32>(cos(a), sin(a)) * r;
			c = select(vec3<f32>(0.36, 1.0, 0.66), vec3<f32>(1.0, 0.72, 0.42), s1 < 0.5);
		}
	}
	p = rot2(p, ex * 0.8);
	dir = rot2(dir, ex * 0.8);
	c = mix(c, rainbow(length(p) * 0.9 - t * 1.4 + s2 * 0.25), 0.35);
	c = mix(c, vec3<f32>(1.0), exp(-ex * 10.0) * 0.65);
	var b: Boom;
	b.p = vec2<f32>(p.x / max(aspect, 0.5) * 1.2, p.y);
	b.c = c;
	b.dir = normalize(vec2<f32>(dir.x / max(aspect, 0.5), dir.y) + vec2<f32>(1e-5, 0.0));
	return b;
}

struct VSOut {
	@builtin(position) position: vec4<f32>,
	@location(0) local: vec2<f32>,
	@location(1) color: vec3<f32>,
	@location(2) energy: f32,
};

const QUAD = array<vec2<f32>, 6>(
	vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
	vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
);

@vertex
fn vs_main(
	@location(0) baked: vec4<f32>,
	@location(1) anchor: vec4<f32>,
	@location(2) color_route: vec4<f32>,
	@builtin(vertex_index) vertex_index: u32,
	@builtin(instance_index) instance_index: u32
) -> VSOut {
	let id = f32(instance_index + 1u);
	let route = color_route.w;
	let aspect = u.viewport.x / max(u.viewport.y, 1.0);
	let t = u.viewport.z;
	let reduced = u.viewport.w > 0.5;
	let seed0 = fract(id * 0.61803398875);
	let seed1 = fract(id * 0.41421356237);
	let seed2 = fract(id * 0.73205080757);

	var local3 = baked.xyz;
	let organ_anchor = anchor.xy;
	let scale = anchor.w;
	var axon = 0.0;

	if (!reduced) {
		let rxz = rot2(local3.xz, t * 0.05);
		local3 = vec3<f32>(rxz.x, local3.y, rxz.y);
		let breath_phase = route * 2.111;
		let breath = sin(t * 0.9 + breath_phase) * 0.6 + sin(t * 1.8 + breath_phase * 1.7) * 0.4;
		local3 *= 1.0 + 0.035 * breath;
		local3 += vec3<f32>(
			cos(t * 2.0 + seed0 * TAU),
			sin(t * 2.0 + seed1 * TAU),
			cos(t * 1.7 + seed2 * TAU)
		) * (0.004 + seed2 * 0.005);
	}

	let tc = cos(${VIEW_TILT});
	let ts = sin(${VIEW_TILT});
	local3 = vec3<f32>(local3.x, local3.y * tc - local3.z * ts, local3.y * ts + local3.z * tc);

	let shape_kind = u32(floor(color_route.z + 0.001));
	let accent = u32(round(fract(color_route.z) * 16.0));
	let flow = color_route.y;
	let kk = min(shape_kind, 8u);
	var packet = 0.0;
	if (!reduced) {
		packet = pow(0.5 + 0.5 * cos(TAU * (flow * ORGAN_PACKETS[kk] - t * ORGAN_SPEED[kk])), 14.0);
	}

	var pos = organ_anchor + vec2<f32>(local3.x / aspect, local3.y) * scale;
	let cortex = vec2<f32>(${CORTEX[0]}, ${CORTEX[1]});

	if (!reduced && route > 0.5 && seed0 < 0.07) {
		let dir = normalize(organ_anchor - cortex + vec2<f32>(0.00001, 0.0));
		let normal = vec2<f32>(-dir.y, dir.x);
		let travel = fract(seed1 - t * 0.06);
		let bow = sin(travel * PI) * 0.03;
		let jitter = (seed2 - 0.5) * 0.006;
		pos = mix(cortex, organ_anchor, travel) + normal * (bow + jitter);
		let pulse = pow(0.5 + 0.5 * sin(travel * TAU * 2.0 + t * 2.6 + seed2 * TAU), 10.0);
		let endsFade = smoothstep(0.0, 0.14, travel) * (1.0 - smoothstep(0.86, 1.0, travel));
		axon = (0.35 + pulse * 1.4) * endsFade + 0.15;
		local3 = vec3<f32>(0.0, 0.0, 0.0);
	}

	let hover_on = u.interaction.x >= 0.0 && u.interaction.y > 0.001;
	let hovered = abs(route - u.interaction.x) < 0.25;
	let focus = select(0.0, u.interaction.y, hovered);
	if (hovered) { pos = mix(pos, organ_anchor + (pos - organ_anchor) * 0.84, focus); }

	let intro = select(smoothstep(0.05, 0.9, u.intro.x), 1.0, reduced);
	if (intro < 0.999) {
		let rel = rot2(pos - cortex, (1.0 - intro) * (2.0 + seed0 * 3.0) * PI);
		pos = mix(cortex + rel * 0.04, pos, intro)
			+ normalize(pos - cortex + vec2<f32>(0.00001, 0.0)) * sin(intro * PI) * 0.075;
	}

	var systole = 0.0;
	var weather = 0.0;
	if (!reduced) {
		let beat = fract(t / 2.4);
		let contraction = exp(-beat * 5.5) * smoothstep(0.0, 0.06, beat);
		let d0 = length(pos - cortex);
		let ring = exp(-pow((d0 - beat * 2.2) / 0.12, 2.0));
		systole = contraction * (ring * 1.4 + select(0.0, 1.2, d0 < 0.18));

		let wp = fract(t / 7.0);
		let inhale = smoothstep(0.0, 0.4, wp) * (1.0 - smoothstep(0.4, 0.55, wp));
		let ignite = smoothstep(0.55, 0.72, wp) * (1.0 - smoothstep(0.72, 1.0, wp));
		let d = length(pos - cortex);
		pos = mix(pos, cortex, inhale * 0.04 * (1.0 - d));
		weather = ignite * exp(-pow((d - fract(t / 7.0 - 0.55) * 2.4) / 0.18, 2.0)) * 1.3 - inhale * 0.25;
	}

	let dolly = u.portal.z > 0.5;
	let selected = abs(route - u.interaction.z) < 0.25;

	var living = 0.55;
	var twinkle = 0.0;
	if (!reduced) {
		living = 0.62 + 0.18 * sin(t * 8.0 + seed2 * TAU);
		twinkle = pow(max(0.0, sin(t * (0.7 + seed1 * 1.9) + seed0 * 40.0)), 60.0) * 2.4;
	}
	var energy = living + axon * 1.3 + focus * 1.7 + systole * 2.2 + weather
		+ sin(intro * PI) * 1.1 + packet * 1.5 * (1.0 - step(0.001, axon)) + twinkle;
	if (hover_on && !hovered) { energy *= 0.30; }
	energy = max(energy, 0.08);

	var dolly_size = 1.0;
	var streak = vec2<f32>(0.0);
	var boom_c = vec3<f32>(0.0);
	var boom_k = 0.0;
	if (dolly) {
		pos = (pos - u.portal.xy) * u.portal.z + u.portal.xy * (1.0 - u.intro.w);
		dolly_size = 1.0 + (u.portal.z - 1.0) * 0.35;
		if (!selected) { energy *= 1.0 - 0.45 * u.intro.w; }
		let ex = u.interaction.w;
		if (ex > 0.0 && !reduced) {
			let sk = u32(max(u.portal.w - 1.0, 0.0) + 0.5);
			let boom = explode(sk, seed0, seed1, seed2, ex, t, aspect);
			let take = smoothstep(0.0, 0.3, ex);
			pos = select(boom.p, mix(pos, boom.p, take), selected);
			if (!selected) { energy *= smoothstep(0.02, 0.16, ex); }
			energy = energy * 0.6 + 1.6 + 2.2 * (1.0 - ex) * (0.6 + 0.4 * seed2);
			boom_c = boom.c;
			boom_k = smoothstep(0.0, 0.2, ex);
			streak = boom.dir * (2.0 + 9.0 * (1.0 - ex));
		}
	}

	let corner = QUAD[vertex_index];
	let pixel = 2.0 / max(min(u.viewport.x, u.viewport.y), 1.0);
	let depth_size = clamp(1.0 + local3.z * 0.12, 0.82, 1.24) * dolly_size;
	let is_axon = step(0.001, axon);
	let organ_size = (1.35 + baked.w * 1.9 + focus * 1.5 + systole * 0.6) * depth_size;
	let size = mix(organ_size, 0.9 + axon * 0.6, is_axon);

	var col = organ_color(kk, select(accent, 2u, axon > 0.001), color_route.x, select(packet, 0.0, axon > 0.001));
	col = mix(col, vec3<f32>(1.00, 0.86, 0.55), clamp((energy - 2.6) * 0.35, 0.0, 0.5));
	col = mix(col, vec3<f32>(1.0), clamp((energy - 3.6) * 0.4, 0.0, 0.5));
	if (boom_k > 0.0) { col = mix(col, boom_c, boom_k); }

	var out: VSOut;
	let sl = length(streak);
	if (sl > 0.0) {
		let d = streak / sl;
		let n = vec2<f32>(-d.y, d.x);
		out.position = vec4<f32>(pos + (corner.x * d * (1.0 + sl) + corner.y * n) * pixel * size, 0.0, 1.0);
	} else {
		out.position = vec4<f32>(pos + corner * pixel * size, 0.0, 1.0);
	}
	out.local = corner;
	out.color = col;
	out.energy = energy;
	return out;
}

@fragment
fn fs_main(input: VSOut) -> @location(0) vec4<f32> {
	let r = clamp(length(input.local) / 0.92, 0.0, 1.0);
	let disc = 1.0 - smoothstep(0.0, 1.0, r);
	if (disc <= 0.001) { discard; }
	let profile = (pow(1.0 - r, 2.6) * 1.35 + (1.0 - r) * 0.5) * disc;
	return vec4<f32>(input.color * profile * (0.28 + input.energy * 0.5), 1.0);
}
`;

function fract(v: number): number {
	return v - Math.floor(v);
}

function smooth01(x: number): number {
	const t = x < 0 ? 0 : x > 1 ? 1 : x;
	return t * t * (3 - 2 * t);
}

function h(x: number): number {
	return fract(Math.sin(x * 12.9898 + 78.233) * 43758.5453);
}

type OrganPoint = [number, number, number, number, number];

function uu(id: number, k: number): number {
	return h(id * (1.371 + k * 0.913) + k * 7.31);
}

function inBall(id: number, k: number, r: number): [number, number, number] {
	const rr = r * Math.cbrt(uu(id, k));
	const a = uu(id, k + 1) * TAU;
	const c = 2 * uu(id, k + 2) - 1;
	const s = Math.sqrt(Math.max(0, 1 - c * c));
	return [rr * s * Math.cos(a), rr * c, rr * s * Math.sin(a)];
}

function brainShell(id: number): [number, number, number, number] {
	const u0 = h(id * 0.7351 + 1.0);
	const u1 = h(id * 1.2971 + 5.0);
	const u2 = h(id * 2.1637 + 9.0);
	const u3 = h(id * 3.5391 + 13.0);
	if (u0 < 0.15) {
		const ct = 2 * u1 - 1;
		const st = Math.sqrt(Math.max(0, 1 - ct * ct));
		const ph = u2 * TAU;
		const r = 0.2 + 0.16 * Math.cbrt(u3);
		return [st * Math.cos(ph) * r, ct * r, st * Math.sin(ph) * r, -1];
	}
	const hemi = u1 < 0.5 ? -1 : 1;
	const cphi = 2 * u2 - 1;
	const phi = Math.acos(Math.max(-1, Math.min(1, cphi)));
	const sphi = Math.sin(phi);
	const gap = 0.2;
	const theta = hemi === 1 ? gap + u3 * (Math.PI - 2 * gap) : Math.PI + gap + u3 * (Math.PI - 2 * gap);
	const fold =
		0.095 * Math.sin(7.0 * theta) * (sphi * sphi) +
		0.075 * Math.cos(9.0 * theta + 2.0 * phi) * sphi +
		0.065 * Math.sin(6.0 * phi) +
		0.05 * Math.sin(11.0 * theta) * Math.sin(4.0 * phi);
	const dMid = Math.min(Math.abs(theta - Math.PI / 2), Math.abs(theta - (3 * Math.PI) / 2));
	const fissure = -0.16 * Math.exp(-(dMid * dMid) / 0.01) * sphi;
	const r = 0.92 + fold + fissure + 0.02 * (h(id * 5.19 + 2.0) - 0.5);
	const x = (sphi * Math.cos(theta) * r + hemi * 0.05 * Math.exp(-(dMid * dMid) / (0.16 * 0.16)) * sphi) * 1.04;
	return [x, cphi * r * 0.9, sphi * Math.sin(theta) * r * 1.06, fold + fissure];
}

function traceBrain(id: number): OrganPoint {
	const pick = uu(id, 7);
	if (pick < 0.1) {
		const k = Math.floor(uu(id, 1) * 90);
		const a = brainShell(Math.floor(h(k * 3.1 + 1) * 1e6) + 7);
		const b = brainShell(Math.floor(h(k * 5.7 + 2) * 1e6) + 11);
		const t = uu(id, 2);
		return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, t, 2];
	}
	const [x, y, z, fold] = brainShell(id);
	return [x, y, z, fract(Math.atan2(z, x) / TAU + y * 0.25), pick < 0.2 ? 1 : fold < -0.04 ? 7 : 0];
}

function ledgerBook(id: number): OrganPoint {
	const PER_SIDE = 5;
	const side = uu(id, 5) < 0.5 ? -1 : 1;
	const k = Math.floor(uu(id, 0) * PER_SIDE);
	const open = (0.32 + k * 0.07) * Math.PI;
	const phi = side < 0 ? Math.PI - open : open;
	const cx = Math.cos(phi);
	const cz = Math.sin(phi);
	const page = (side < 0 ? PER_SIDE - 1 - k : PER_SIDE + k) / (2 * PER_SIDE);
	const pick = uu(id, 1);
	if (pick < 0.06) return [0, -0.72 + uu(id, 2) * 1.44, 0, page, 2];
	if (pick < 0.2) {
		const e = uu(id, 2) * 3;
		const [s0, y] =
			e < 1 ? [0.06 + e, 0.72] : e < 2 ? [0.06 + (e - 1), -0.72] : [1.06, -0.72 + (e - 2) * 1.44];
		return [cx * s0, y, cz * s0, page, 3];
	}
	const line = Math.floor(uu(id, 2) * 10);
	const y = -0.56 + line * (1.12 / 9) + (uu(id, 3) - 0.5) * 0.01;
	const s0 = 0.14 + uu(id, 4) * (0.3 + h(k * 5.1 + line * 2.3 + side) * 0.62);
	return [cx * s0, y, cz * s0, page, 0];
}

function guardGate(id: number): OrganPoint {
	const p = uu(id, 0);
	if (p < 0.36) {
		const th = uu(id, 1) * TAU;
		const ph = uu(id, 2) * TAU;
		const R = 1.0 + 0.05 * Math.cos(ph);
		return [R * Math.cos(th), R * Math.sin(th), 0.05 * Math.sin(ph), th / TAU, 0];
	}
	if (p < 0.52) {
		const rr = 0.96 * Math.sqrt(uu(id, 1));
		const th = uu(id, 2) * TAU;
		return [rr * Math.cos(th), rr * Math.sin(th), (uu(id, 3) - 0.5) * 0.016, 0.5, 3];
	}
	if (p < 0.66) {
		const j = Math.floor(uu(id, 1) * 8);
		const a = h(j * 3.7) * TAU;
		const r = 0.25 + h(j * 5.3) * 0.55;
		const [bx, by] = inBall(id, 2, 0.07);
		return [r * Math.cos(a) + bx, r * Math.sin(a) + by, 0.05 + uu(id, 5) * 0.06, 1, 1];
	}
	const j = Math.floor(uu(id, 1) * 16);
	const a = h(j * 2.9 + 1) * TAU;
	const r = 0.15 + h(j * 4.1 + 2) * 0.7;
	const t = uu(id, 2);
	return [r * Math.cos(a) * (1 + (1 - t) * 0.6), r * Math.sin(a) * (1 + (1 - t) * 0.6), 0.06 + (1 - t) * 1.3, t, 0];
}

function healingHelix(id: number): OrganPoint {
	const p = uu(id, 0);
	const t = uu(id, 1);
	if (p < 0.8) {
		const second = p >= 0.4;
		const th = t * 2.2 * TAU + (second ? Math.PI : 0);
		const r = 0.5 + (uu(id, 2) - 0.5) * 0.035;
		return [Math.cos(th) * r, -1 + t * 2, Math.sin(th) * r, t, second ? 4 : 0];
	}
	const tk = (Math.floor(t * 18) + 0.5) / 18;
	const th = tk * 2.2 * TAU;
	const s = uu(id, 2) * 2 - 1;
	return [Math.cos(th) * 0.5 * s, -1 + tk * 2, Math.sin(th) * 0.5 * s, tk, 5];
}

interface Branch {
	a: [number, number, number];
	b: [number, number, number];
	level: number;
}
let rootTree: Branch[] | null = null;
function causalTree(): Branch[] {
	if (rootTree) return rootTree;
	const out: Branch[] = [];
	const grow = (a: [number, number, number], dir: [number, number, number], len: number, level: number, seed: number) => {
		const b: [number, number, number] = [a[0] + dir[0] * len, a[1] + dir[1] * len, a[2] + dir[2] * len];
		out.push({ a, b, level });
		if (level + 1 >= 5) return;
		for (let k = 0; k < 3; k++) {
			const az = (k / 3) * TAU + h(seed * 7.1 + k) * 1.2;
			const spread = 0.42 + h(seed * 3.3 + k) * 0.3;
			const nd: [number, number, number] = [
				Math.sin(spread) * Math.cos(az) + dir[0] * 0.5,
				-Math.cos(spread),
				Math.sin(spread) * Math.sin(az) + dir[2] * 0.5
			];
			const n = Math.hypot(nd[0], nd[1], nd[2]);
			grow(b, [nd[0] / n, nd[1] / n, nd[2] / n], len * 0.66, level + 1, seed * 3 + k + 1);
		}
	};
	grow([0, 0.98, 0], [0, -1, 0], 0.52, 0, 1);
	rootTree = out;
	return out;
}

function causalRoots(id: number): OrganPoint {
	if (uu(id, 0) < 0.06) {
		const [bx, by, bz] = inBall(id, 1, 0.07);
		return [bx, 0.98 + by, bz, 0, 1];
	}
	const tree = causalTree();
	const br = tree[Math.min(tree.length - 1, Math.floor(uu(id, 1) * tree.length))];
	const t = uu(id, 2);
	const w = (1 - br.level / 5) * 0.012;
	return [
		br.a[0] + (br.b[0] - br.a[0]) * t + (uu(id, 3) - 0.5) * w,
		br.a[1] + (br.b[1] - br.a[1]) * t,
		br.a[2] + (br.b[2] - br.a[2]) * t + (uu(id, 4) - 0.5) * w,
		(br.level + t) / 5,
		0
	];
}

const STRATA = (() => {
	const w = Array.from({ length: 9 }, (_, k) => 0.5 + h(k * 9.7 + 2) * 1.2);
	const sum = w.reduce((a, b) => a + b, 0);
	let y = -0.95;
	return w.map((v) => {
		const y0 = y;
		y += (v / sum) * 1.9;
		return [y0, y - 0.06] as [number, number];
	});
})();

function systemStrata(id: number): OrganPoint {
	const k = Math.floor(uu(id, 0) * STRATA.length);
	const [y0, y1] = STRATA[k];
	const R = 0.62 + (k % 2) * 0.03;
	if (uu(id, 1) < 0.6) {
		const th = uu(id, 2) * TAU;
		const y = y0 + uu(id, 3) * (y1 - y0);
		return [Math.cos(th) * R, y, Math.sin(th) * R, (y + 1) / 2, k % 2 ? 7 : 6];
	}
	const rr = R * Math.sqrt(uu(id, 2));
	const th = uu(id, 3) * TAU;
	return [Math.cos(th) * rr, y1, Math.sin(th) * rr, (y1 + 1) / 2, 7];
}

function witnessLens(id: number): OrganPoint {
	const fy = 0.82;
	if (uu(id, 0) < 0.08) {
		const a = uu(id, 1) * 2 - 1;
		const b = (uu(id, 2) * 2 - 1) * (1 - Math.abs(a));
		const c = (1 - Math.abs(a) - Math.abs(b)) * (uu(id, 3) < 0.5 ? -1 : 1);
		return [a * 0.13, fy + b * 0.16, c * 0.13, 1, 1];
	}
	const j = Math.floor(uu(id, 1) * 26);
	const az = h(j * 7.13 + 1) * TAU;
	const r0 = 0.7 + h(j * 2.3 + 5) * 0.4;
	const oy = -0.95 + h(j * 5.7 + 3) * 0.55;
	const ox = Math.cos(az) * r0;
	const oz = Math.sin(az) * r0;
	if (uu(id, 0) < 0.2) {
		const [bx, by, bz] = inBall(id, 4, 0.05);
		return [ox + bx, oy + by, oz + bz, 0, 2];
	}
	const t = uu(id, 2);
	const bow = Math.sin(t * Math.PI) * 0.18;
	return [ox * (1 - t + bow), oy + (fy - oy) * t, oz * (1 - t + bow), t, 0];
}

function cinemaFilm(id: number): OrganPoint {
	const s = uu(id, 0) * TAU;
	const edge = uu(id, 1) < 0.24;
	const w = edge ? (uu(id, 2) < 0.5 ? -1 : 1) * 0.33 : (uu(id, 2) * 2 - 1) * 0.27;
	const f = fract((s / TAU) * 22);
	const half = s / 2;
	const r = 0.95 + w * Math.cos(half);
	const accent = edge ? (fract(f * 3) < 0.5 ? 2 : 3) : f < 0.06 ? 3 : 0;
	return [r * Math.cos(s), w * Math.sin(half), r * Math.sin(s), s / TAU, accent];
}

const MEM_SHELLS = [
	{ radius: 1.18, cells: 210 },
	{ radius: 0.86, cells: 132 },
	{ radius: 0.54, cells: 72 }
];
const MEM_TOTAL_CELLS = 414;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

function fieldStars(id: number): OrganPoint {
	const gcell = Math.min(MEM_TOTAL_CELLS - 1, Math.floor(h(id * 1.6180339887 + 0.5) * MEM_TOTAL_CELLS));
	let shell = 0;
	let cell = gcell;
	if (cell >= MEM_SHELLS[0].cells) {
		cell -= MEM_SHELLS[0].cells;
		shell = 1;
	}
	if (shell === 1 && cell >= MEM_SHELLS[1].cells) {
		cell -= MEM_SHELLS[1].cells;
		shell = 2;
	}
	const S = MEM_SHELLS[shell];
	const zc = 1 - (2 * cell + 1) / S.cells;
	const rc = Math.sqrt(Math.max(0, 1 - zc * zc));
	const phi = GOLDEN_ANGLE * cell;
	const cluster = 0.05 + 0.012 * (2 - shell);
	const rr = cluster * Math.cbrt(h(id * 4.13 + 1.0));
	const ct = 2 * h(id * 2.31 + 5.0) - 1;
	const st = Math.sqrt(Math.max(0, 1 - ct * ct));
	const pth = h(id * 3.97 + 9.0) * TAU;
	const x = (Math.cos(phi) * rc * S.radius + rr * st * Math.cos(pth)) * 1.06;
	const y = (zc * S.radius + rr * ct) * 1.06;
	const z = (Math.sin(phi) * rc * S.radius + rr * st * Math.sin(pth)) * 1.06;
	const kind = Math.floor(h(gcell * 4.77 + 1.3) * 6);
	return [x, y, z, gcell / MEM_TOTAL_CELLS, 8 + kind];
}

function organPoint(kind: number, id: number): OrganPoint {
	switch (kind) {
		case 0: return traceBrain(id);
		case 1: return witnessLens(id);
		case 2: return fieldStars(id);
		case 3: return ledgerBook(id);
		case 4: return guardGate(id);
		case 5: return causalRoots(id);
		case 6: return cinemaFilm(id);
		case 7: return systemStrata(id);
		default: return healingHelix(id);
	}
}

function formationPoint(kind: number, id: number): [number, number, number] {
	const [x, y, z] = organPoint(kind, id);
	return [x, y, z];
}

function particleCount(reducedMotion: boolean): number {
	const cores = navigator.hardwareConcurrency || 8;
	const small = window.innerWidth < 760;
	const weak = cores <= 4 || (window.devicePixelRatio || 1) > 2.2;
	if (reducedMotion) return small ? 10_000 : 16_000;
	if (weak) return small ? 12_000 : 20_000;
	return small ? 18_000 : cores >= 10 ? 55_000 : 40_000;
}

export class PalaceBrainPass implements FramePass {
	private engine: ObservatoryEngine;
	private pipeline: GPURenderPipeline | null = null;
	private bindGroup: GPUBindGroup | null = null;
	private uniformBuffer: GPUBuffer | null = null;
	private particleBuffer: GPUBuffer | null = null;
	private uniformData = new Float32Array(UNIFORM_FLOATS);
	private placed: PlacedRegion[] = [];
	private count = 0;
	private hoveredIndex = -1;
	private hoverStrength = 0;
	private reducedMotion = false;
	private bornMs: number;
	private burst: { href: string; startMs: number; callbackFired: boolean } | null = null;
	private onFlashPeak: ((href: string) => void) | null = null;
	private watchdog: ReturnType<typeof setTimeout> | null = null;

	constructor(engine: ObservatoryEngine) {
		this.engine = engine;
		this.bornMs = engine.wallNowMs;
	}

	setReducedMotion(reduced: boolean): void {
		this.reducedMotion = reduced;
	}

	setHovered(index: number): void {
		if (this.burst) return;
		this.hoveredIndex = index >= 0 && index < this.placed.length ? index : -1;
	}

	indexOfHref(href: string | null): number {
		return href ? this.placed.findIndex((placed) => placed.href === href) : -1;
	}

	get isBursting(): boolean {
		return this.burst !== null;
	}

	startBurst(href: string, onFlashPeak: (href: string) => void, _at = DIVE_END): boolean {
		if (this.burst) return false;
		const idx = this.indexOfHref(href);
		if (idx < 0) return false;
		this.hoveredIndex = idx;
		this.hoverStrength = 1;
		this.burst = { href, startMs: this.engine.wallNowMs, callbackFired: false };
		this.onFlashPeak = onFlashPeak;
		const duration = this.reducedMotion ? REDUCED_BURST_MS : BURST_MS;
		const due = this.reducedMotion ? DIVE_END * duration : DIVE_END * duration + EXPLODE_MS * EXPLODE_HANDOVER;
		this.watchdog = setTimeout(() => this.fireFlashCallback(), due + 160);
		return true;
	}

	uploadRegions(regions: OrganRegion[]): void {
		const device = this.engine.gpuDevice;
		if (!device || regions.length === 0) return;

		this.placed = regions.map((region, index) => {
			const anchor = DESKTOP_ANCHORS[region.href] ?? [0, 0, index * 0.01, 0.14];
			const kind = FORMATION_KIND[region.href] ?? index % 9;
			const extent = formationExtent(kind);
			return {
				href: region.href,
				x: anchor[0],
				y: anchor[1],
				z: anchor[2],
				scale: anchor[3],
				kind,
				below: extent.below,
				reach: extent.reach
			};
		});

		this.count = particleCount(this.reducedMotion);
		const data = new Float32Array(this.count * FLOATS_PER_PARTICLE);
		for (let i = 0; i < this.count; i++) {
			const id = i + 1;
			const offset = i * FLOATS_PER_PARTICLE;
			const route = this.routeForIndex(i);
			const region = this.placed[route];
			const local = organPoint(region.kind, id);
			data[offset] = local[0];
			data[offset + 1] = local[1];
			data[offset + 2] = local[2];
			data[offset + 3] = h(id * 2.83 + 12);
			data[offset + 4] = region.x;
			data[offset + 5] = region.y;
			data[offset + 6] = region.z;
			data[offset + 7] = region.scale;
			data[offset + 8] = h(id * 1.7 + 5);
			data[offset + 9] = local[3];
			data[offset + 10] = region.kind + local[4] / 16;
			data[offset + 11] = route;
		}

		this.uniformBuffer?.destroy();
		this.particleBuffer?.destroy();
		this.uniformBuffer = device.createBuffer({
			label: 'palace-brain-uniforms',
			size: this.uniformData.byteLength,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
		});
		this.particleBuffer = device.createBuffer({
			label: 'palace-brain-particles',
			size: data.byteLength,
			usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.particleBuffer, 0, data);
		this.createPipeline(device);
	}

	private routeForIndex(i: number): number {
		const n = this.placed.length;
		if (n === 0) return 0;
		const cortexShare = Math.floor((this.count * 2.0) / (1 + n));
		if (i < cortexShare) return 0;
		const perOuter = Math.max(1, Math.floor((this.count - cortexShare) / Math.max(1, n - 1)));
		return Math.min(n - 1, 1 + Math.floor((i - cortexShare) / perOuter));
	}

	private createPipeline(device: GPUDevice): void {
		if (!this.uniformBuffer || !this.particleBuffer) return;
		device.pushErrorScope('validation');
		const module = device.createShaderModule({ label: 'palace-brain-shader', code: palaceBrainWGSL });
		void module.getCompilationInfo().then((info) => {
			const errors = info.messages.filter((m) => m.type === 'error');
			if (errors.length > 0) {
				console.error('[palace-brain] WGSL:', errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
			}
		});
		this.pipeline = device.createRenderPipeline({
			label: 'palace-brain-pipeline',
			layout: 'auto',
			vertex: {
				module,
				entryPoint: 'vs_main',
				buffers: [
					{
						arrayStride: FLOATS_PER_PARTICLE * 4,
						stepMode: 'instance',
						attributes: [
							{ shaderLocation: 0, offset: 0, format: 'float32x4' },
							{ shaderLocation: 1, offset: 16, format: 'float32x4' },
							{ shaderLocation: 2, offset: 32, format: 'float32x4' }
						]
					}
				]
			},
			fragment: {
				module,
				entryPoint: 'fs_main',
				targets: [
					{
						format: this.engine.sceneFormat,
						blend: {
							color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
							alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
						}
					}
				]
			},
			primitive: { topology: 'triangle-list' }
		});
		this.bindGroup = device.createBindGroup({
			label: 'palace-brain-bind',
			layout: this.pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }]
		});
		void device.popErrorScope().then((error) => {
			if (error) console.error('[palace-brain] pipeline validation:', error.message);
		});
	}

	private fireFlashCallback(): void {
		if (!this.burst || this.burst.callbackFired || !this.onFlashPeak) return;
		this.burst.callbackFired = true;
		const href = this.burst.href;
		const callback = this.onFlashPeak;
		this.onFlashPeak = null;
		if (this.watchdog) clearTimeout(this.watchdog);
		this.watchdog = null;
		queueMicrotask(() => callback(href));
	}

	compute(): void {
		const device = this.engine.gpuDevice;
		if (!device || !this.uniformBuffer || this.placed.length === 0) return;
		const now = this.engine.wallNowMs;
		const hoverTarget = this.burst || this.hoveredIndex >= 0 ? 1 : 0;
		this.hoverStrength += (hoverTarget - this.hoverStrength) * (this.reducedMotion ? 1 : 0.16);
		if (this.hoverStrength < 0.001) this.hoverStrength = 0;

		let progress = 0;
		let selectedIndex = -1;
		const portal = this.hoveredIndex >= 0 ? this.placed[this.hoveredIndex] : null;
		let portalX = portal?.x ?? 0;
		let portalY = portal?.y ?? 0;
		let dollyZoom = 0;
		let dollyGlide = 0;
		let burstKind = 0;
		if (this.burst) {
			selectedIndex = this.indexOfHref(this.burst.href);
			const target = selectedIndex >= 0 ? this.placed[selectedIndex] : null;
			const diveMs = (this.reducedMotion ? REDUCED_BURST_MS : BURST_MS) * DIVE_END;
			const elapsed = now - this.burst.startMs;
			const k = Math.min(1, Math.max(0, elapsed / diveMs));
			const ex = this.reducedMotion ? 0 : Math.min(1, Math.max(0, (elapsed - diveMs) / EXPLODE_MS));
			if (this.reducedMotion ? k >= 1 : ex >= EXPLODE_HANDOVER) this.fireFlashCallback();
			dollyGlide = smooth01(k);
			dollyZoom = 1 + (DOLLY_ZOOM - 1) * k * k + ex * 0.6;
			portalX = target?.x ?? 0;
			portalY = target?.y ?? 0;
			progress = ex;
			burstKind = (target?.kind ?? 0) + 1;
		}

		const intro = this.engine.params[11] > 0.5 ? 1 : Math.min(1, (now - this.bornMs) / 1650);
		const u = this.uniformData;
		u[0] = this.engine.params[6] || 1;
		u[1] = this.engine.params[7] || 1;
		u[2] = this.engine.params[10] || 0;
		u[3] = this.reducedMotion ? 1 : 0;
		u[4] = this.burst ? selectedIndex : this.hoveredIndex;
		u[5] = this.hoverStrength;
		u[6] = selectedIndex;
		u[7] = progress;
		u[8] = portalX;
		u[9] = portalY;
		u[10] = dollyZoom;
		u[11] = burstKind;
		u[12] = intro;
		u[13] = this.placed.length;
		u[14] = this.engine.params[5] || 0;
		u[15] = dollyGlide;
		device.queue.writeBuffer(this.uniformBuffer, 0, u);
	}

	render(pass: GPURenderPassEncoder): void {
		if (!this.pipeline || !this.bindGroup || this.count === 0) return;
		pass.setPipeline(this.pipeline);
		pass.setBindGroup(0, this.bindGroup);
		pass.setVertexBuffer(0, this.particleBuffer);
		pass.draw(6, this.count);
	}

	pickAt(ndcX: number, ndcY: number): { index: number; href: string } | null {
		if (this.burst || this.placed.length === 0) return null;
		const aspect = (this.engine.params[6] || 1) / (this.engine.params[7] || 1);
		let best = -1;
		let bestScore = Infinity;
		for (let i = 0; i < this.placed.length; i++) {
			const p = this.placed[i];
			let score = Math.hypot((ndcX - p.x) * aspect, ndcY - p.y) / (p.scale * Math.max(1.35, p.reach * 1.05));
			if (i === this.hoveredIndex) score *= 0.78;
			if (score < 1.1 && score < bestScore) {
				best = i;
				bestScore = score;
			}
		}
		return best < 0 ? null : { index: best, href: this.placed[best].href };
	}

	getScreenPositions(): PalaceSwarmScreenPos[] {
		const aspect = (this.engine.params[6] || 1) / Math.max(1, this.engine.params[7] || 1);
		const sx = Math.max(aspect, 1);
		const sy = 1 / Math.min(aspect, 1);
		return this.placed.map((p) => ({
			href: p.href,
			ndcX: p.x * sx,
			ndcY: p.y * sy,
			screenX: p.x,
			screenY: p.y,
			depth: Math.min(1, Math.max(0, 0.72 + p.z)),
			radius: p.scale * p.below * sy,
			visible: true
		}));
	}

	dispose(): void {
		if (this.watchdog) clearTimeout(this.watchdog);
		this.watchdog = null;
		this.uniformBuffer?.destroy();
		this.particleBuffer?.destroy();
		this.uniformBuffer = null;
		this.particleBuffer = null;
		this.pipeline = null;
		this.bindGroup = null;
		this.placed = [];
		this.count = 0;
		this.burst = null;
		this.onFlashPeak = null;
	}
}
