import"../chunks/gIMPt_x2.js";import{A as e,F as t,I as n,J as r,L as i,M as a,R as o,W as s,X as c,at as l,b as u,f as d,n as f,nt as p,o as m,ot as h,rt as g,s as _,st as v,ut as y}from"../chunks/C30ycVZ-.js";import{t as ee}from"../chunks/C-69ovYG.js";import{i as b,l as x,n as S}from"../chunks/CVDMZMrt.js";import"../chunks/DpVwac2b.js";import{t as te}from"../chunks/qZkPDZDs.js";import{c as C,i as w,r as ne,t as re}from"../chunks/CtNheW5q.js";import{t as ie}from"../chunks/BlolVdVF.js";import{a as ae}from"../chunks/BVqTbojw.js";import{a as oe,c as se,n as ce,o as le}from"../chunks/qWndkIn8.js";import{t as T}from"../chunks/3w5m4ugm.js";var ue=12,de=16,fe=1400,E=200,D=.42,pe=800,O=.42,k=.34,A=Math.PI*2,j=[0,-.08],M={"/trace":0,"/graph":1,"/field":2,"/ledger":3,"/guard":4,"/causal":5,"/cinema":6,"/system":7,"/healing":8},N={"/trace":[0,-.08,.12,.24],"/graph":[-.7,.36,.04,.14],"/field":[.7,.36,-.04,.14],"/ledger":[-.76,-.16,.1,.13],"/causal":[.78,-.16,-.08,.14],"/guard":[-.58,-.62,.18,.13],"/system":[.58,-.62,.02,.13],"/healing":[-.2,-.7,-.02,.12],"/cinema":[.2,-.7,-.13,.12]},P=new Map;function F(e){let t=P.get(e);if(t)return t;let n=[],r=[];for(let t=1;t<=1600;t++){let[i,a,o]=we(e,t*7+3);n.push(-a*Math.cos(k)+Math.hypot(i,o)*Math.sin(k)),r.push(Math.hypot(i,a,o))}let i=e=>e.sort((e,t)=>e-t)[Math.floor(e.length*.995)],a={below:Math.max(.6,i(n))*1.035,reach:Math.max(.6,i(r))*1.035};return P.set(e,a),a}var I=`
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

	let tc = cos(${k});
	let ts = sin(${k});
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
	let cortex = vec2<f32>(${j[0]}, ${j[1]});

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
`;function L(e){return e-Math.floor(e)}function R(e){let t=e<0?0:e>1?1:e;return t*t*(3-2*t)}function z(e){return L(Math.sin(e*12.9898+78.233)*43758.5453)}function B(e,t){return z(e*(1.371+t*.913)+t*7.31)}function V(e,t,n){let r=n*Math.cbrt(B(e,t)),i=B(e,t+1)*A,a=2*B(e,t+2)-1,o=Math.sqrt(Math.max(0,1-a*a));return[r*o*Math.cos(i),r*a,r*o*Math.sin(i)]}function H(e){let t=z(e*.7351+1),n=z(e*1.2971+5),r=z(e*2.1637+9),i=z(e*3.5391+13);if(t<.15){let e=2*n-1,t=Math.sqrt(Math.max(0,1-e*e)),a=r*A,o=.2+.16*Math.cbrt(i);return[t*Math.cos(a)*o,e*o,t*Math.sin(a)*o,-1]}let a=n<.5?-1:1,o=2*r-1,s=Math.acos(Math.max(-1,Math.min(1,o))),c=Math.sin(s),l=.2,u=a===1?l+i*(Math.PI-2*l):Math.PI+l+i*(Math.PI-2*l),d=.095*Math.sin(7*u)*(c*c)+.075*Math.cos(9*u+2*s)*c+.065*Math.sin(6*s)+.05*Math.sin(11*u)*Math.sin(4*s),f=Math.min(Math.abs(u-Math.PI/2),Math.abs(u-3*Math.PI/2)),p=-.16*Math.exp(-(f*f)/.01)*c,m=.92+d+p+.02*(z(e*5.19+2)-.5);return[(c*Math.cos(u)*m+a*.05*Math.exp(-(f*f)/.0256)*c)*1.04,o*m*.9,c*Math.sin(u)*m*1.06,d+p]}function me(e){let t=B(e,7);if(t<.1){let t=Math.floor(B(e,1)*90),n=H(Math.floor(z(t*3.1+1)*1e6)+7),r=H(Math.floor(z(t*5.7+2)*1e6)+11),i=B(e,2);return[n[0]+(r[0]-n[0])*i,n[1]+(r[1]-n[1])*i,n[2]+(r[2]-n[2])*i,i,2]}let[n,r,i,a]=H(e);return[n,r,i,L(Math.atan2(i,n)/A+r*.25),t<.2?1:a<-.04?7:0]}function he(e){let t=B(e,5)<.5?-1:1,n=Math.floor(B(e,0)*5),r=(.32+n*.07)*Math.PI,i=t<0?Math.PI-r:r,a=Math.cos(i),o=Math.sin(i),s=(t<0?4-n:5+n)/10,c=B(e,1);if(c<.06)return[0,-.72+B(e,2)*1.44,0,s,2];if(c<.2){let t=B(e,2)*3,[n,r]=t<1?[.06+t,.72]:t<2?[.06+(t-1),-.72]:[1.06,-.72+(t-2)*1.44];return[a*n,r,o*n,s,3]}let l=Math.floor(B(e,2)*10),u=-.56+1.12/9*l+(B(e,3)-.5)*.01,d=.14+B(e,4)*(.3+z(n*5.1+l*2.3+t)*.62);return[a*d,u,o*d,s,0]}function U(e){let t=B(e,0);if(t<.36){let t=B(e,1)*A,n=B(e,2)*A,r=1+.05*Math.cos(n);return[r*Math.cos(t),r*Math.sin(t),.05*Math.sin(n),t/A,0]}if(t<.52){let t=.96*Math.sqrt(B(e,1)),n=B(e,2)*A;return[t*Math.cos(n),t*Math.sin(n),(B(e,3)-.5)*.016,.5,3]}if(t<.66){let t=Math.floor(B(e,1)*8),n=z(t*3.7)*A,r=.25+z(t*5.3)*.55,[i,a]=V(e,2,.07);return[r*Math.cos(n)+i,r*Math.sin(n)+a,.05+B(e,5)*.06,1,1]}let n=Math.floor(B(e,1)*16),r=z(n*2.9+1)*A,i=.15+z(n*4.1+2)*.7,a=B(e,2);return[i*Math.cos(r)*(1+(1-a)*.6),i*Math.sin(r)*(1+(1-a)*.6),.06+(1-a)*1.3,a,0]}function ge(e){let t=B(e,0),n=B(e,1);if(t<.8){let r=t>=.4,i=n*2.2*A+(r?Math.PI:0),a=.5+(B(e,2)-.5)*.035;return[Math.cos(i)*a,-1+n*2,Math.sin(i)*a,n,r?4:0]}let r=(Math.floor(n*18)+.5)/18,i=r*2.2*A,a=B(e,2)*2-1;return[Math.cos(i)*.5*a,-1+r*2,Math.sin(i)*.5*a,r,5]}var W=null;function _e(){if(W)return W;let e=[],t=(n,r,i,a,o)=>{let s=[n[0]+r[0]*i,n[1]+r[1]*i,n[2]+r[2]*i];if(e.push({a:n,b:s,level:a}),!(a+1>=5))for(let e=0;e<3;e++){let n=e/3*A+z(o*7.1+e)*1.2,c=.42+z(o*3.3+e)*.3,l=[Math.sin(c)*Math.cos(n)+r[0]*.5,-Math.cos(c),Math.sin(c)*Math.sin(n)+r[2]*.5],u=Math.hypot(l[0],l[1],l[2]);t(s,[l[0]/u,l[1]/u,l[2]/u],i*.66,a+1,o*3+e+1)}};return t([0,.98,0],[0,-1,0],.52,0,1),W=e,e}function ve(e){if(B(e,0)<.06){let[t,n,r]=V(e,1,.07);return[t,.98+n,r,0,1]}let t=_e(),n=t[Math.min(t.length-1,Math.floor(B(e,1)*t.length))],r=B(e,2),i=(1-n.level/5)*.012;return[n.a[0]+(n.b[0]-n.a[0])*r+(B(e,3)-.5)*i,n.a[1]+(n.b[1]-n.a[1])*r,n.a[2]+(n.b[2]-n.a[2])*r+(B(e,4)-.5)*i,(n.level+r)/5,0]}var G=(()=>{let e=Array.from({length:9},(e,t)=>.5+z(t*9.7+2)*1.2),t=e.reduce((e,t)=>e+t,0),n=-.95;return e.map(e=>{let r=n;return n+=e/t*1.9,[r,n-.06]})})();function ye(e){let t=Math.floor(B(e,0)*G.length),[n,r]=G[t],i=.62+t%2*.03;if(B(e,1)<.6){let a=B(e,2)*A,o=n+B(e,3)*(r-n);return[Math.cos(a)*i,o,Math.sin(a)*i,(o+1)/2,t%2?7:6]}let a=i*Math.sqrt(B(e,2)),o=B(e,3)*A;return[Math.cos(o)*a,r,Math.sin(o)*a,(r+1)/2,7]}function be(e){let t=.82;if(B(e,0)<.08){let n=B(e,1)*2-1,r=(B(e,2)*2-1)*(1-Math.abs(n)),i=(1-Math.abs(n)-Math.abs(r))*(B(e,3)<.5?-1:1);return[n*.13,t+r*.16,i*.13,1,1]}let n=Math.floor(B(e,1)*26),r=z(n*7.13+1)*A,i=.7+z(n*2.3+5)*.4,a=-.95+z(n*5.7+3)*.55,o=Math.cos(r)*i,s=Math.sin(r)*i;if(B(e,0)<.2){let[t,n,r]=V(e,4,.05);return[o+t,a+n,s+r,0,2]}let c=B(e,2),l=Math.sin(c*Math.PI)*.18;return[o*(1-c+l),a+(t-a)*c,s*(1-c+l),c,0]}function xe(e){let t=B(e,0)*A,n=B(e,1)<.24,r=n?(B(e,2)<.5?-1:1)*.33:(B(e,2)*2-1)*.27,i=L(t/A*22),a=t/2,o=.95+r*Math.cos(a),s=n?L(i*3)<.5?2:3:i<.06?3:0;return[o*Math.cos(t),r*Math.sin(a),o*Math.sin(t),t/A,s]}var K=[{radius:1.18,cells:210},{radius:.86,cells:132},{radius:.54,cells:72}],q=414,J=Math.PI*(3-Math.sqrt(5));function Se(e){let t=Math.min(413,Math.floor(z(e*1.6180339887+.5)*q)),n=0,r=t;r>=K[0].cells&&(r-=K[0].cells,n=1),n===1&&r>=K[1].cells&&(r-=K[1].cells,n=2);let i=K[n],a=1-(2*r+1)/i.cells,o=Math.sqrt(Math.max(0,1-a*a)),s=J*r,c=(.05+.012*(2-n))*Math.cbrt(z(e*4.13+1)),l=2*z(e*2.31+5)-1,u=Math.sqrt(Math.max(0,1-l*l)),d=z(e*3.97+9)*A,f=(Math.cos(s)*o*i.radius+c*u*Math.cos(d))*1.06,p=(a*i.radius+c*l)*1.06,m=(Math.sin(s)*o*i.radius+c*u*Math.sin(d))*1.06,h=Math.floor(z(t*4.77+1.3)*6);return[f,p,m,t/q,8+h]}function Ce(e,t){switch(e){case 0:return me(t);case 1:return be(t);case 2:return Se(t);case 3:return he(t);case 4:return U(t);case 5:return ve(t);case 6:return xe(t);case 7:return ye(t);default:return ge(t)}}function we(e,t){let[n,r,i]=Ce(e,t);return[n,r,i]}function Te(e){let t=navigator.hardwareConcurrency||8,n=window.innerWidth<760,r=t<=4||(window.devicePixelRatio||1)>2.2;return e?n?1e4:16e3:r?n?12e3:2e4:n?18e3:t>=10?55e3:4e4}var Ee=class{engine;pipeline=null;bindGroup=null;uniformBuffer=null;particleBuffer=null;uniformData=new Float32Array(de);placed=[];count=0;hoveredIndex=-1;hoverStrength=0;reducedMotion=!1;bornMs;burst=null;onFlashPeak=null;watchdog=null;constructor(e){this.engine=e,this.bornMs=e.wallNowMs}setReducedMotion(e){this.reducedMotion=e}setHovered(e){this.burst||(this.hoveredIndex=e>=0&&e<this.placed.length?e:-1)}indexOfHref(e){return e?this.placed.findIndex(t=>t.href===e):-1}get isBursting(){return this.burst!==null}startBurst(e,t,n=D){if(this.burst)return!1;let r=this.indexOfHref(e);if(r<0)return!1;this.hoveredIndex=r,this.hoverStrength=1,this.burst={href:e,startMs:this.engine.wallNowMs,callbackFired:!1},this.onFlashPeak=t;let i=this.reducedMotion?E:fe,a=this.reducedMotion?D*i:D*i+pe*O;return this.watchdog=setTimeout(()=>this.fireFlashCallback(),a+160),!0}uploadRegions(e){let t=this.engine.gpuDevice;if(!t||e.length===0)return;this.placed=e.map((e,t)=>{let n=N[e.href]??[0,0,t*.01,.14],r=M[e.href]??t%9,i=F(r);return{href:e.href,x:n[0],y:n[1],z:n[2],scale:n[3],kind:r,below:i.below,reach:i.reach}}),this.count=Te(this.reducedMotion);let n=new Float32Array(this.count*ue);for(let e=0;e<this.count;e++){let t=e+1,r=e*ue,i=this.routeForIndex(e),a=this.placed[i],o=Ce(a.kind,t);n[r]=o[0],n[r+1]=o[1],n[r+2]=o[2],n[r+3]=z(t*2.83+12),n[r+4]=a.x,n[r+5]=a.y,n[r+6]=a.z,n[r+7]=a.scale,n[r+8]=z(t*1.7+5),n[r+9]=o[3],n[r+10]=a.kind+o[4]/16,n[r+11]=i}this.uniformBuffer?.destroy(),this.particleBuffer?.destroy(),this.uniformBuffer=t.createBuffer({label:`palace-brain-uniforms`,size:this.uniformData.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),this.particleBuffer=t.createBuffer({label:`palace-brain-particles`,size:n.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST}),t.queue.writeBuffer(this.particleBuffer,0,n),this.createPipeline(t)}routeForIndex(e){let t=this.placed.length;if(t===0)return 0;let n=Math.floor(this.count*2/(1+t));if(e<n)return 0;let r=Math.max(1,Math.floor((this.count-n)/Math.max(1,t-1)));return Math.min(t-1,1+Math.floor((e-n)/r))}createPipeline(e){if(!this.uniformBuffer||!this.particleBuffer)return;e.pushErrorScope(`validation`);let t=e.createShaderModule({label:`palace-brain-shader`,code:I});t.getCompilationInfo().then(e=>{let t=e.messages.filter(e=>e.type===`error`);t.length>0&&console.error(`[palace-brain] WGSL:`,t.map(e=>`${e.lineNum}:${e.linePos} ${e.message}`).join(`
`))}),this.pipeline=e.createRenderPipeline({label:`palace-brain-pipeline`,layout:`auto`,vertex:{module:t,entryPoint:`vs_main`,buffers:[{arrayStride:48,stepMode:`instance`,attributes:[{shaderLocation:0,offset:0,format:`float32x4`},{shaderLocation:1,offset:16,format:`float32x4`},{shaderLocation:2,offset:32,format:`float32x4`}]}]},fragment:{module:t,entryPoint:`fs_main`,targets:[{format:this.engine.sceneFormat,blend:{color:{srcFactor:`one`,dstFactor:`one`,operation:`add`},alpha:{srcFactor:`one`,dstFactor:`one`,operation:`add`}}}]},primitive:{topology:`triangle-list`}}),this.bindGroup=e.createBindGroup({label:`palace-brain-bind`,layout:this.pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.uniformBuffer}}]}),e.popErrorScope().then(e=>{e&&console.error(`[palace-brain] pipeline validation:`,e.message)})}fireFlashCallback(){if(!this.burst||this.burst.callbackFired||!this.onFlashPeak)return;this.burst.callbackFired=!0;let e=this.burst.href,t=this.onFlashPeak;this.onFlashPeak=null,this.watchdog&&clearTimeout(this.watchdog),this.watchdog=null,queueMicrotask(()=>t(e))}compute(){let e=this.engine.gpuDevice;if(!e||!this.uniformBuffer||this.placed.length===0)return;let t=this.engine.wallNowMs,n=this.burst||this.hoveredIndex>=0?1:0;this.hoverStrength+=(n-this.hoverStrength)*(this.reducedMotion?1:.16),this.hoverStrength<.001&&(this.hoverStrength=0);let r=0,i=-1,a=this.hoveredIndex>=0?this.placed[this.hoveredIndex]:null,o=a?.x??0,s=a?.y??0,c=0,l=0,u=0;if(this.burst){i=this.indexOfHref(this.burst.href);let e=i>=0?this.placed[i]:null,n=(this.reducedMotion?E:fe)*D,a=t-this.burst.startMs,d=Math.min(1,Math.max(0,a/n)),f=this.reducedMotion?0:Math.min(1,Math.max(0,(a-n)/pe));(this.reducedMotion?d>=1:f>=O)&&this.fireFlashCallback(),l=R(d),c=1+1.4*d*d+f*.6,o=e?.x??0,s=e?.y??0,r=f,u=(e?.kind??0)+1}let d=this.engine.params[11]>.5?1:Math.min(1,(t-this.bornMs)/1650),f=this.uniformData;f[0]=this.engine.params[6]||1,f[1]=this.engine.params[7]||1,f[2]=this.engine.params[10]||0,f[3]=+!!this.reducedMotion,f[4]=this.burst?i:this.hoveredIndex,f[5]=this.hoverStrength,f[6]=i,f[7]=r,f[8]=o,f[9]=s,f[10]=c,f[11]=u,f[12]=d,f[13]=this.placed.length,f[14]=this.engine.params[5]||0,f[15]=l,e.queue.writeBuffer(this.uniformBuffer,0,f)}render(e){this.pipeline&&this.bindGroup&&this.count!==0&&(e.setPipeline(this.pipeline),e.setBindGroup(0,this.bindGroup),e.setVertexBuffer(0,this.particleBuffer),e.draw(6,this.count))}pickAt(e,t){if(this.burst||this.placed.length===0)return null;let n=(this.engine.params[6]||1)/(this.engine.params[7]||1),r=-1,i=1/0;for(let a=0;a<this.placed.length;a++){let o=this.placed[a],s=Math.hypot((e-o.x)*n,t-o.y)/(o.scale*Math.max(1.35,o.reach*1.05));a===this.hoveredIndex&&(s*=.78),s<1.1&&s<i&&(r=a,i=s)}return r<0?null:{index:r,href:this.placed[r].href}}getScreenPositions(){let e=(this.engine.params[6]||1)/Math.max(1,this.engine.params[7]||1),t=Math.max(e,1),n=1/Math.min(e,1);return this.placed.map(e=>({href:e.href,ndcX:e.x*t,ndcY:e.y*n,screenX:e.x,screenY:e.y,depth:Math.min(1,Math.max(0,.72+e.z)),radius:e.scale*e.below*n,visible:!0}))}dispose(){this.watchdog&&clearTimeout(this.watchdog),this.watchdog=null,this.uniformBuffer?.destroy(),this.particleBuffer?.destroy(),this.uniformBuffer=null,this.particleBuffer=null,this.pipeline=null,this.bindGroup=null,this.placed=[],this.count=0,this.burst=null,this.onFlashPeak=null}},De={V:{w:.82,strokes:[[[0,1],[.41,0],[.82,1]]]},E:{w:.68,strokes:[[[.68,1],[0,1],[0,0],[.68,0]],[[0,.5],[.54,.5]]]},S:{w:.76,strokes:[[[.74,.84],[.6,.99],[.38,1],[.16,.97],[.03,.84],[.04,.66],[.18,.55],[.4,.5],[.6,.45],[.74,.34],[.76,.17],[.62,.02],[.38,0],[.16,.02],[.02,.16]]]},T:{w:.8,strokes:[[[0,1],[.8,1]],[[.4,1],[.4,0]]]},I:{w:.3,strokes:[[[0,1],[.3,1]],[[.15,1],[.15,0]],[[0,0],[.3,0]]]},G:{w:.8,strokes:[[[.78,.82],[.62,.98],[.4,1],[.18,.97],[.03,.8],[0,.5],[.03,.2],[.18,.03],[.4,0],[.62,.03],[.8,.2],[.8,.46],[.46,.46]]]}},Oe=`VESTIGE`,ke=.24;function Ae(e){return e-Math.floor(e)}function Y(e){return Ae(Math.sin(e*12.9898+78.233)*43758.5453)}function X(e,t){return Y(e*(1.618+t*.731)+t*9.17)}function je(){let e=[],t=[],n=0,r=0;for(let i of Oe){let a=De[i];for(let o of a.strokes)for(let a=0;a<o.length;a++){let s=[o[a][0]+n,o[a][1]];if((a===0||a===o.length-1||i!==`S`&&i!==`G`)&&t.push(s),a===0)continue;let c=[o[a-1][0]+n,o[a-1][1]],l=Math.hypot(s[0]-c[0],s[1]-c[1]);e.push({a:c,b:s,at:r,len:l}),r+=l}n+=a.w+ke}return{segs:e,width:n-ke,total:r,corners:t}}var Me=`
struct U {
	view: vec4f,  // width px, height px, time s, fade
	place: vec4f, // centre x, centre y (NDC), NDC x per logo unit, aspect
	misc: vec4f,  // birth 0..1, word width (units), reduced motion, 0
};
@group(0) @binding(0) var<uniform> u: U;

const QUAD = array<vec2f, 6>(
	vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
	vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
);
const TAU = 6.2831853;

struct VO {
	@builtin(position) pos: vec4f,
	@location(0) local: vec2f,
	@location(1) col: vec3f,
};

@vertex
fn vs(@location(0) a: vec4f, @location(1) b: vec4f, @builtin(vertex_index) vi: u32) -> VO {
	// a: x, y (logo units), flow along the word (0..1), kind (0 fibre, 1 dendrite, 2 synapse, 3 spark)
	// b: direction xy (sparks, fibres' twist), seed, size (px)
	let t = u.view.z;
	let still = u.misc.z > 0.5;
	let kind = u32(a.w + 0.5);
	let seed = b.z;
	var p = a.xy;
	var glow = 1.0;
	if (kind == 0u && !still) {
		// The fibres twist round each other along the stroke, and breathe.
		p += b.xy * 0.018 * sin(t * 1.3 + seed * TAU);
	}
	if (kind == 3u) {
		// A spark flies out from the word along its own ray, and dims as it goes.
		let ph = select(fract(seed * 7.31 + t * (0.05 + seed * 0.07)), seed, still);
		p = a.xy + b.xy * ph * 2.4;
		glow = (1.0 - ph) * (1.0 - ph);
	}
	let unit = u.place.z;
	var ndc = vec2f(u.place.x + (p.x - u.misc.y * 0.5) * unit, u.place.y + (p.y - 0.5) * unit * u.place.w);
	// Born out of the brain below, letter light arriving a little out of step.
	let birth = clamp((u.misc.x - seed * 0.35) / 0.65, 0.0, 1.0);
	let e = birth * birth * (3.0 - 2.0 * birth);
	ndc = mix(vec2f(0.0, -0.06), ndc, e);

	let green = vec3f(0.3, 1.0, 0.58);
	let violet = vec3f(0.7, 0.4, 1.0);
	let wave = 0.5 + 0.5 * sin(p.x * 1.6 - t * 0.7 + seed * 2.0);
	var col = mix(green, violet, wave);
	// Impulses run through the word from left to right.
	let impulse = select(pow(0.5 + 0.5 * cos(TAU * (a.z * 3.0 - t * 0.2)), 18.0), 0.0, still);
	var energy = 0.75 + impulse * 2.2;
	if (kind == 1u) {
		col = mix(green, vec3f(0.3, 0.92, 0.95), 0.45);
		energy = 0.55 + impulse * 1.6;
	} else if (kind == 2u) {
		col = mix(violet, vec3f(1.0), 0.4);
		energy = 1.6 + 1.4 * select(pow(0.5 + 0.5 * sin(t * 2.6 + seed * 31.0), 6.0), 0.5, still);
	} else if (kind == 3u) {
		col = mix(green, violet, step(0.5, fract(seed * 13.0)));
		energy = 1.1 * glow;
	}
	let fade = u.view.w * e;
	let q = QUAD[vi];
	var o: VO;
	o.pos = vec4f(ndc + q * b.w * vec2f(2.0 / max(u.view.x, 1.0), 2.0 / max(u.view.y, 1.0)), 0.0, 1.0);
	o.local = q;
	o.col = col * energy * fade;
	if (fade <= 0.002) { o.pos = vec4f(3.0, 3.0, 0.0, 1.0); }
	return o;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
	let r = clamp(length(i.local), 0.0, 1.0);
	if (r >= 1.0) { discard; }
	let profile = pow(1.0 - r, 2.4) * 1.3 + (1.0 - r) * 0.35;
	return vec4f(i.col * profile, 1.0);
}
`,Ne=class{highRefresh=!0;engine;pipeline=null;bind=null;ubuf=null;vbuf=null;count=0;width=1;uni=new Float32Array(12);place={x:0,y:.76,w:1};bornMs;leftMs=null;reduced=!1;constructor(e,t=!1){this.engine=e,this.reduced=t,this.bornMs=e.wallNowMs,this.build()}setPlace(e,t,n){this.place={x:e,y:t,w:n},this.engine.requestRender()}leave(){this.leftMs===null&&(this.leftMs=this.engine.wallNowMs)}build(){let e=this.engine.gpuDevice;if(!e)return;let{segs:t,width:n,total:r,corners:i}=je();this.width=n;let a=typeof window<`u`&&window.innerWidth<760,o=this.reduced?9e3:a?14e3:26e3,s=new Float32Array(o*8),c=e=>{let n=0,r=t.length-1;for(;n<r;){let i=n+r+1>>1;t[i].at<=e?n=i:r=i-1}let i=t[n],a=Math.min(1,Math.max(0,(e-i.at)/Math.max(i.len,1e-6))),o=(i.b[0]-i.a[0])/Math.max(i.len,1e-6),s=(i.b[1]-i.a[1])/Math.max(i.len,1e-6);return{p:[i.a[0]+(i.b[0]-i.a[0])*a,i.a[1]+(i.b[1]-i.a[1])*a],dir:[o,s],seg:i}};for(let e=0;e<o;e++){let t=e+1,a=X(t,0),o=e*8,l=0,u=0,d=0,f=0,p=0,m=0,h=1.6;if(a<.5){let e=X(t,1)*r,{p:i,dir:a}=c(e),o=Math.floor(X(t,2)*3),s=-a[1],f=a[0],g=.03*Math.sin(e*34+o*2.1)+(X(t,3)-.5)*.012;l=i[0]+s*g,u=i[1]+f*g,d=i[0]/n,p=s,m=f,h=1.3+X(t,4)*1.1}else if(a<.68){let e=Math.floor(X(t,1)*140),{p:i}=c(Y(e*3.17+1)*r),a=Y(e*7.7+2)*Math.PI*2,o=.1+Y(e*1.9+3)*.26,s=X(t,2),p=X(t,3)<.4&&s>.5,m=a+(Y(e*5.3+4)-.5)*1.6,g=p?i[0]+Math.cos(a)*o*.5+Math.cos(m)*o*(s-.5):i[0]+Math.cos(a)*o*s,_=p?i[1]+Math.sin(a)*o*.5+Math.sin(m)*o*(s-.5):i[1]+Math.sin(a)*o*s;l=g+(X(t,4)-.5)*.006,u=_+(X(t,5)-.5)*.006,d=i[0]/n,f=1,h=1.1+(1-s)*.8}else if(a<.75){let e=X(t,1)<.6?i[Math.floor(X(t,2)*i.length)]:c(Y(Math.floor(X(t,2)*40)*2.7)*r).p,a=.035*Math.cbrt(X(t,3)),o=X(t,4)*Math.PI*2;l=e[0]+Math.cos(o)*a,u=e[1]+Math.sin(o)*a,d=e[0]/n,f=2,h=1.8+X(t,5)*1.6}else{let e=X(t,1)*n,r=.2+X(t,2)*.6,i=e-n/2+(X(t,3)-.5)*.8,a=(r-.5)*2.2+(X(t,4)-.5)*.9,o=Math.hypot(i,a)||1;i/=o,a/=o,l=e,u=r,p=i,m=a,d=e/n,f=3,h=1+X(t,5)*1.3}s.set([l,u,d,f,p,m,X(t,9),h],o)}this.count=o,this.vbuf=e.createBuffer({label:`palace-logo-points`,size:s.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST}),e.queue.writeBuffer(this.vbuf,0,s),this.ubuf=e.createBuffer({label:`palace-logo-uniforms`,size:this.uni.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});let l=e.createShaderModule({label:`palace-logo`,code:Me});l.getCompilationInfo().then(e=>{for(let t of e.messages)t.type===`error`&&console.error(`[palace-logo] ${t.lineNum}:${t.linePos} ${t.message}`)}),this.pipeline=e.createRenderPipeline({label:`palace-logo`,layout:`auto`,vertex:{module:l,entryPoint:`vs`,buffers:[{arrayStride:32,stepMode:`instance`,attributes:[{shaderLocation:0,offset:0,format:`float32x4`},{shaderLocation:1,offset:16,format:`float32x4`}]}]},fragment:{module:l,entryPoint:`fs`,targets:[{format:this.engine.sceneFormat,blend:{color:{srcFactor:`one`,dstFactor:`one`,operation:`add`},alpha:{srcFactor:`one`,dstFactor:`one`,operation:`add`}}}]},primitive:{topology:`triangle-list`}}),this.bind=e.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.ubuf}}]})}compute(){let e=this.engine.gpuDevice;if(!e||!this.ubuf)return;let t=this.engine.wallNowMs,n=this.engine.params[6]||1,r=this.engine.params[7]||1,i=this.reduced?1:Math.min(1,(t-this.bornMs)/1900),a=this.leftMs===null?1:Math.max(0,1-(t-this.leftMs)/260),o=n/r;this.uni.set([n,r,this.engine.simSeconds,a,this.place.x,this.place.y,this.place.w/this.width,o,i,this.width,+!!this.reduced,0]),e.queue.writeBuffer(this.ubuf,0,this.uni)}render(e){this.pipeline&&this.bind&&this.vbuf&&this.count!==0&&(e.setPipeline(this.pipeline),e.setBindGroup(0,this.bind),e.setVertexBuffer(0,this.vbuf),e.draw(6,this.count))}dispose(){this.vbuf?.destroy(),this.ubuf?.destroy(),this.vbuf=null,this.ubuf=null}},Z=[{href:`/trace`,label:`TRACE`,family:`memory`,center:!0},{href:`/field`,label:`FIELD`,family:`system`},{href:`/ledger`,label:`LEDGER`,family:`temporal`},{href:`/guard`,label:`GUARD`,family:`immune`},{href:`/healing`,label:`HEALING`,family:`signal`},{href:`/causal`,label:`CAUSAL`,family:`reasoning`},{href:`/system`,label:`SYSTEM`,family:`system`},{href:`/cinema`,label:`CINEMA`,family:`signal`},{href:`/graph`,label:`WITNESS`,family:`reasoning`}];function Pe(e){return Z.find(t=>t.href===e)}var Fe={reasoning:[...C(`#FFFFFF`),1],memory:[...C(`#FFFFFF`),1],immune:[...C(`#FFFFFF`),1],temporal:[...C(`#FFFFFF`),1],signal:[...C(`#FFFFFF`),1],system:[...C(`#FFFFFF`),1]},Ie=[...C(`#FFFFFF`),1],Le=.03,Re=.05,ze=.03,Be=1,Ve=.95,Q=[],$=[];function He(e,t,n){return e+(t-e)*n}function Ue(e){return e<0?0:e>1?1:Number.isFinite(e)?e:0}function We(e,t={}){let n=t.hoveredHref??null,r=t.dimUnhovered??!0,i=t.aspect??1,a=i<.85,o=.7-.06*(a?Ue((.85-i)/(.85-.46)):0),s=0;$.length=0;for(let t=0;t<e.length;t++){let c=e[t];if(c.visible===!1)continue;let l=Pe(c.href);if(!l)continue;let u=Ue(c.depth),d=n!==null&&c.href===n,f=He(ze,Re,u),p=He(Ve,Be,u);l.center&&(f*=1.22),d?(f*=1.28,p=1):r&&n!==null&&(p*=.32);let m=d?1:.8+u*.2,h=1+He(.42,.1,m),g=l.label.length*f*.62,_=c.radius??.14,v=c.ndcX-g/2,y=c.ndcY-_-Le-f*.8;a&&y>o&&(y=o-(y-o));let ee=Math.max(i,1)*.97;v=Math.min(ee-g,Math.max(-ee,v));for(let e=0;e<$.length;e++){let t=$[e],n=v<t.x1&&v+g>t.x0,r=Math.abs(y-t.y)<(f+t.size)*.75;n&&r&&(y=t.y-(f+t.size)*.85)}$.push({x0:v,x1:v+g,y,size:f});let b=l.center?Ie:Fe[l.family],x=[b[0],b[1],b[2],Ue(p)],S=Q[s];S||(S={id:``,kind:`palace-label`,text:``,x:0,y:0,size:0,color:[0,0,0,0],depth:0,weight:.75,revealSpan:1,maxWidthEm:24},Q[s]=S),S.id=`palace-label:`+c.href,S.kind=`palace-label`,S.text=l.label,S.x=v*h,S.y=y*h,S.size=f*h,S.color=x,S.depth=m,S.weight=.95,s++}return Q.length=s,Q}Z.length;var Ge=a(`<div class="palace-host fixed inset-0 bg-[#020307] svelte-1dx67o8" role="application" aria-label="VestigeOS Memory Palace. Nine living cognitive organs. Use the Command palette for keyboard navigation."><!></div>`);function Ke(t,a){v(a,!0);let ue=()=>_(ee,`$page`,de),[de,fe]=m(),E=new Set([`/trace`,`/ledger`,`/guard`,`/healing`,`/causal`,`/system`,`/graph`]),D=[...C(`#F5FFF2`),1],pe=[...C(`#9DFFEB`),1],O={reasoning:w.bridge,memory:w.recall,immune:ne.veto,signal:re.supersession,temporal:re.txShadow,system:w.luciferin},k=g(null),A=null,j=null,M=null,N=null,P=null,F=g(null),I=null,L=!1,R=!1,z=``,B=l(()=>{let e=ue().url.searchParams.get(`frame`);if(e===null)return null;let t=Number(e);return Number.isFinite(t)?Math.floor(t):null});f(()=>{T.set(!1);for(let e of[j,M,N])e&&(A?A.removePass(e):e.dispose());N=null,j=null,M=null,A=null});async function V(e){try{A=e,R=window.matchMedia(`(prefers-reduced-motion: reduce)`).matches;let t=new Ee(e);j=t,t.setReducedMotion(R),e.addPass(t),t.uploadRegions(Z);let n=new Ne(e,R);N=n,me(),e.addPass(n);let r=new ie(e);M=r,await r.init(),e.addPass(r),e.demoClock.reset(),U()}catch(e){console.error(`[palace] Failed to initialize swarm:`,e)}}function H(e){return e.replace(/[—–]/g,`-`).replace(/[‘’]/g,`'`).replace(/[“”]/g,`"`).replace(/…/g,`...`).replace(/[^\x20-\x7E]/g,`?`)}function me(){let e=A?.params[6]||innerWidth,t=A?.params[7]||innerHeight,n=e/Math.max(1,t);N?.setPlace(0,n>=1?.73:.8,n>=1?Math.min(1.05,1.9/n):1.6)}function he(){if(o(F)){let e=Pe(o(F)),t=ae(o(F));if(e){let n=[...C(O[e.family]),1],r=L?`ENTERING ${e.label}`:e.label,i=H(t?.purpose??`ENTER THIS ORGAN`),a=i.length>96?`${i.slice(0,95)}...`:i;return[{id:`palace:focus-label`,kind:`palace-focus`,text:r,x:-(r.length*.6*.034)/2,y:.535,size:.034,color:n,depth:1,weight:1,revealSpan:18},{id:`palace:focus-purpose`,kind:`palace-focus`,text:a,x:-(a.length*.6*.019)/2,y:.48,size:.019,color:D,depth:1,weight:.8,revealSpan:30,maxWidthEm:100}]}}let e=H(`MEMORY PALACE  -  ${Z.length} LIVING ORGANS  -  CLICK ONE TO ENTER`),t=.026;return[{id:`palace:sub`,kind:`palace-hud`,text:e,x:-(e.length*.6*t)/2,y:.53,size:t,color:pe,depth:1,weight:.86,revealSpan:28,maxWidthEm:90}]}function U(){let e=he(),t=j?We(j.getScreenPositions(),{hoveredHref:o(F),dimUnhovered:!!o(F),aspect:(A?.params[6]||0)/Math.max(1,A?.params[7]||1)}):[];M?.setText([...e,...t])}function ge(){let e=`${A?.params[6]??0}x${A?.params[7]??0}`;e!==z&&(z=e,me(),U())}function W(e){if(!o(k))return null;let t=o(k).getBoundingClientRect();return t.width<=0||t.height<=0?null:{x:(e.clientX-t.left)/t.width*2-1,y:-((e.clientY-t.top)/t.height*2-1)}}function _e(e){if(!o(k)||!A)return;let t=o(k).getBoundingClientRect(),n=Math.max(1e-4,t.width/Math.max(1,t.height)),r={x:e.x*Math.max(n,1),y:e.y/Math.min(n,1)},i=P??r,a={x:i.x+(r.x-i.x)*.35,y:i.y+(r.y-i.y)*.35};P=a,A.setCursorPreNdc(a.x,a.y,a.x-i.x,a.y-i.y)}function ve(e){let t=W(e);if(!t||(_e(t),!j||j.isBursting))return;let n=j.pickAt(t.x,t.y),r=n?.href??null;r!==o(F)&&(p(F,r,!0),r&&b(`${x}${r}`).catch(()=>{}),j.setHovered(n?.index??-1),U(),o(k)&&(o(k).style.cursor=r?`pointer`:`crosshair`),T.set(!!r))}function G(){j?.isBursting||(I=null,P=null,p(F,null),j?.setHovered(-1),T.set(!1),A?.setCursorPreNdc(999,999,0,0),U(),o(k)&&(o(k).style.cursor=`crosshair`))}function ye(e){if(e.button!==0||!j||j.isBursting)return;let t=W(e);t&&(I={x:e.clientX,y:e.clientY,href:j.pickAt(t.x,t.y)?.href??null})}function be(){I=null}function xe(e){let t=I;if(I=null,!t||!j||j.isBursting||Math.hypot(e.clientX-t.x,e.clientY-t.y)>9)return;let n=W(e);if(!n)return;let r=j.pickAt(n.x,n.y);r&&r.href===t.href&&(p(F,r.href,!0),j.setHovered(r.index),L=!0,M?.setText([]),N?.leave(),o(k)&&(o(k).style.cursor=`progress`),K(r))}async function K(e){let t=`${x}${e.href}`;b(t).catch(()=>{});let n=o(k)?.querySelector(`canvas`);R||!n||!o(k)||!j?await S(t):j.startBurst(e.href,()=>void q(e,n),.42)||await q(e,n)}async function q(e,t){let n=`${x}${e.href}`;if(!o(k)){await S(n);return}let r=Pe(e.href),i=o(k).getBoundingClientRect(),a={x:0,y:0},s=1.3,c=await ce(t,.5,A);if(E.has(e.href)){let{points:t,count:n}=oe(c,a,s,i.width/Math.max(1,i.height));le({points:t,count:n,createdAt:performance.now(),href:e.href})}se.set({frame:c,focusX:i.left+i.width/2,focusY:i.top+i.height/2,scale:s,color:r?O[r.family]:w.luciferin,startedAt:performance.now(),ready:!1,hold:160,burst:!0}),await S(n)}var J=Ge();u(`1dx67o8`,e=>{s(()=>{r.title=`Memory Palace · VestigeOS`})});var Se=c(J);te(Se,{demo:`recall-path`,seed:`vestige-palace-swarm-v2`,get freezeFrame(){return o(B)},onframe:ge,onready:V}),y(J),d(J,e=>p(k,e),()=>o(k)),n(`pointerdown`,J,ye),n(`pointerup`,J,xe),i(`pointercancel`,J,be),n(`pointermove`,J,ve),i(`pointerleave`,J,G),e(t,J),h(),fe()}t([`pointerdown`,`pointerup`,`pointermove`]);export{Ke as component};