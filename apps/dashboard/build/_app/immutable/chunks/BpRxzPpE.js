import{r as e}from"./BNSKl0Mo.js";import{t}from"./qWndkIn8.js";var n=`
struct EP {
	frame: f32, loop_phase: f32, node_count: f32, edge_count: f32,
	path_count: f32, pulse: f32, viewport_w: f32, viewport_h: f32,
	brightness: f32, demo_id: f32, time: f32, capture_mode: f32,
	live_kind: f32, live_frame: f32, live_energy: f32, projection_days: f32,
};
struct TU {
	u0: vec4f, u1: vec4f, u2: vec4f, u3: vec4f, u4: vec4f, u5: vec4f, u6: vec4f,
	u7: vec4f, u8: vec4f, u9: vec4f, u10: vec4f, u11: vec4f, u12: vec4f, u13: vec4f,
	u14: vec4f, u15: vec4f, u16: vec4f, u17: vec4f, u18: vec4f, u19: vec4f,
};

fn quietIn(r: vec4f, p: vec2f) -> f32 {
	if (r.z <= r.x) { return 0.0; }
	let e = 0.11;
	let ix = smoothstep(r.x - e, r.x + e, p.x) * (1.0 - smoothstep(r.z - e, r.z + e, p.x));
	let iy = smoothstep(r.y - e, r.y + e, p.y) * (1.0 - smoothstep(r.w - e, r.w + e, p.y));
	return ix * iy;
}
fn quietAt(p: vec2f) -> f32 {
	return max(max(quietIn(tu.u14, p), quietIn(tu.u15, p)), max(quietIn(tu.u16, p), quietIn(tu.u17, p)));
}
fn toClip(w: vec2f) -> vec4f {
	let z = max(tu.u13.z, 0.1);
	return vec4f((w.x - tu.u13.x) * z / tu.u0.x, (w.y - tu.u13.y) * z, 0.0, 1.0);
}

struct Mem { a: vec4f, b: vec4f };
struct Edge { a: vec4f, b: vec4f, c: vec4f };
struct P { v: vec4f };
struct S { pv: vec4f, m: vec4f };
struct H { a: vec4f, b: vec4f };

fn h11(n: f32) -> f32 {
	var p = fract(n * 0.1031);
	p *= p + 33.33;
	p *= p + p;
	return fract(p);
}
fn h21(q: vec2f) -> f32 {
	var p3 = fract(vec3f(q.x, q.y, q.x) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}
fn vnoise(p: vec2f) -> f32 {
	let i = floor(p);
	let f = fract(p);
	let u = f * f * (3.0 - 2.0 * f);
	return mix(mix(h21(i), h21(i + vec2f(1.0, 0.0)), u.x), mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn rainbow(x: f32) -> vec3f {
	return 0.5 + 0.5 * cos(6.2831853 * (x + vec3f(0.0, 0.33, 0.67)));
}
fn ease(t: f32) -> f32 {
	let x = clamp(t, 0.0, 1.0);
	return x * x * (3.0 - 2.0 * x);
}

const TRACE = 0u;
const LEDGER = 1u;
const GUARD = 2u;
const HEALING = 3u;
const CAUSAL = 4u;
const SYSTEM = 5u;
const WITNESS = 6u;

fn story() -> u32 { return u32(tu.u9.x + 0.5); }
fn gateY() -> f32 { return tu.u0.w; }
fn heartbeat(t: f32) -> f32 {
	let p = fract(t * 0.85);
	return exp(-p * 10.0) + 0.6 * select(0.0, exp(-(p - 0.2) * 12.0), p > 0.2);
}
fn handAngle(t: f32) -> f32 { return fract(t / 8.0) * 6.2831853; }
fn landAt(x: f32) -> f32 {
	let halfW = max(tu.u2.y, 0.01);
	let xn = clamp((x + halfW) / (2.0 * halfW), 0.0, 1.0);
	let st = story();
	if (st == LEDGER) { return 0.65 + xn * 2.4; }
	if (st == GUARD) { return 0.9; }
	if (st == HEALING) { return 1.4 + xn * 1.7; }
	if (st == CAUSAL) { return 0.7 + (1.0 - xn) * 2.2; }
	if (st == SYSTEM) { return 1.9; }
	if (st == WITNESS) { return 0.7 + (1.0 - abs(xn - 0.5) * 2.0) * 1.6; }
	return 1.3;
}
fn galaxyOwner(poolIndex: u32, perMem: f32) -> u32 {
	return poolIndex / max(1u, u32(perMem + 0.5));
}
`,r=`
struct Isl { c: vec2f, rx: f32, ry: f32, col: vec3f, lit: f32 };
fn island(i: u32) -> Isl {
	let k = min(i, 31u) * 8u;
	var o: Isl;
	o.c = vec2f(density[k], density[k + 1u]);
	o.rx = max(density[k + 2u], 1e-3);
	o.ry = max(density[k + 3u], 1e-3);
	o.col = vec3f(density[k + 4u], density[k + 5u], density[k + 6u]);
	o.lit = density[k + 7u];
	return o;
}
fn islandCount() -> u32 { return u32(tu.u18.x + 0.5); }
fn haloOf(seed: f32) -> u32 {
	let n = max(f32(islandCount()), 1.0);
	return u32(min(floor(h11(seed * 13.7 + 0.31) * n), n - 1.0));
}
`,i=`
fn fbm(p0: vec2f) -> f32 {
	var v = 0.0;
	var a = 0.5;
	var p = p0;
	for (var k = 0; k < 4; k++) {
		v += a * vnoise(p);
		p = p * 2.03 + vec2f(1.7, 9.2);
		a *= 0.5;
	}
	return v;
}
fn h22(p: vec2f) -> vec2f {
	return vec2f(h21(p), h21(p + vec2f(19.19, 7.7)));
}
fn cells(p: vec2f, t: f32) -> vec3f {
	let i = floor(p);
	let f = fract(p);
	var d1 = 8.0;
	var d2 = 8.0;
	var id = 0.0;
	for (var y = -1; y <= 1; y++) {
		for (var x = -1; x <= 1; x++) {
			let g = vec2f(f32(x), f32(y));
			let o = h22(i + g);
			let m = 0.5 + 0.42 * sin(t * 0.5 + 6.2831 * o);
			let r = g + m - f;
			let d = dot(r, r);
			if (d < d1) {
				d2 = d1;
				d1 = d;
				id = h21(i + g);
			} else if (d < d2) {
				d2 = d;
			}
		}
	}
	return vec3f(sqrt(d1), sqrt(d2), id);
}
fn hexes(p: vec2f) -> vec3f {
	let s = vec2f(1.0, 1.7320508);
	let a = p - s * floor(p / s) - s * 0.5;
	let pb = p - s * 0.5;
	let b = pb - s * floor(pb / s) - s * 0.5;
	let gv = select(b, a, dot(a, a) < dot(b, b));
	let q = abs(gv);
	let d = max(dot(q, normalize(s)), q.x);
	return vec3f(0.5 - d, p - gv);
}

fn universe(w: vec2f, ndc: vec2f, t: f32) -> vec3f {
	let st = story();
	let cur = select(vec2f(99.0), tu.u4.xy, tu.u6.w > 0.5);
	let near = exp(-dot(w - cur, w - cur) * 7.0);
	let x0 = tu.u19.z;
	let x1 = tu.u19.w;
	let xn = clamp((w.x - x0) / max(x1 - x0, 0.01), 0.0, 1.0);
	var c = vec3f(0.0);
	if (st == TRACE) {
		let night = vec3f(0.02, 0.03, 0.10);
		let dawn = vec3f(0.22, 0.07, 0.18);
		let noon = vec3f(0.03, 0.16, 0.24);
		let dusk = vec3f(0.24, 0.10, 0.03);
		let k = xn * 4.0;
		var sky = mix(night, dawn, clamp(k, 0.0, 1.0));
		sky = mix(sky, noon, clamp(k - 1.0, 0.0, 1.0));
		sky = mix(sky, dusk, clamp(k - 2.0, 0.0, 1.0));
		sky = mix(sky, night, clamp(k - 3.0, 0.0, 1.0));
		c = sky * (0.55 + 0.45 * ndc.y);
		let n = fbm(vec2f(w.x * 0.9 + t * 0.03, w.y * 2.4 - t * 0.06));
		let band = exp(-pow(w.y - 0.42 - 0.18 * sin(w.x * 1.2 + t * 0.12), 2.0) * 5.0);
		let curtain = smoothstep(0.42, 0.78, n) * band;
		c += mix(vec3f(0.15, 0.95, 0.65), vec3f(0.55, 0.3, 1.0), fbm(w * 0.7 + t * 0.02)) * curtain * (0.32 + near * 0.6);
		let sp = floor(w * 70.0);
		let star = step(0.9965, h21(sp)) * (0.55 + 0.45 * sin(t * 2.4 + h21(sp + 3.1) * 40.0));
		c += vec3f(0.9, 0.95, 1.0) * star * (0.6 + near * 1.6);
	} else if (st == LEDGER) {
		let parch = fbm(w * 1.8 + vec2f(0.0, t * 0.02));
		c = mix(vec3f(0.035, 0.022, 0.008), vec3f(0.11, 0.07, 0.02), parch);
		let dcol = abs(fract(xn * 8.0 + 0.5) - 0.5) * (x1 - x0) / 8.0 / 0.003;
		c += vec3f(0.55, 0.38, 0.12) * exp(-dcol * dcol) * 0.14 * step(x0, w.x) * step(w.x, x1);
		let ink = vec2f(w.x * 14.0, w.y * 14.0 - t * 0.6);
		let mote = step(0.985, h21(floor(ink))) * smoothstep(0.5, 0.0, length(fract(ink) - 0.5));
		c += vec3f(1.0, 0.78, 0.36) * mote * (0.45 + near * 2.0) + vec3f(1.0, 0.7, 0.3) * near * 0.06;
	} else if (st == GUARD) {
		let hx = hexes(w * 9.0);
		let edge = exp(-hx.x * hx.x * 900.0);
		let flick = vnoise(hx.yz * 0.7 + t * 0.4);
		let gate = exp(-abs(w.y - gateY()) * 3.0);
		let touch = exp(-dot(hx.yz / 9.0 - cur, hx.yz / 9.0 - cur) * 22.0);
		c = vec3f(0.05, 0.01, 0.07);
		c += vec3f(0.62, 0.3, 1.0) * edge * (0.06 + 0.12 * flick + 0.35 * gate + 1.2 * touch);
		c += vec3f(0.85, 0.35, 1.0) * (1.0 - smoothstep(0.0, 0.5, hx.x)) * touch * 0.18;
	} else if (st == HEALING) {
		let cl = cells(w * 5.5 + (w - cur) * near * 0.6, t);
		let wall = exp(-pow((cl.y - cl.x) * 9.0, 2.0));
		let breath = 0.75 + 0.25 * sin(t * 1.3 + cl.z * 6.28);
		c = vec3f(0.01, 0.05, 0.035) + vec3f(0.02, 0.09, 0.06) * (1.0 - cl.x);
		c += vec3f(0.25, 1.0, 0.6) * wall * 0.22 * breath * (1.0 + near * 2.5);
		c += vec3f(0.6, 1.0, 0.8) * exp(-cl.x * cl.x * 60.0) * 0.08 * breath;
	} else if (st == CAUSAL) {
		let rock = fbm(w * 2.2);
		let cl = cells(w * 4.0 + vec2f(t * 0.04, 0.0), 0.0);
		let crack = exp(-pow((cl.y - cl.x) * 14.0, 2.0));
		let flow = 0.5 + 0.5 * sin(w.x * 6.0 + t * 1.6 + cl.z * 6.28);
		c = vec3f(0.04, 0.012, 0.008) * (0.6 + rock);
		c += mix(vec3f(1.0, 0.3, 0.08), vec3f(1.0, 0.75, 0.3), flow) * crack * (0.16 + 0.22 * flow + near * 1.2);
		let em = vec2f(w.x * 22.0, w.y * 22.0 - t * 1.4);
		let ember = step(0.992, h21(floor(em))) * smoothstep(0.5, 0.0, length(fract(em) - 0.5));
		c += vec3f(1.0, 0.55, 0.2) * ember * 0.8;
	} else if (st == SYSTEM) {
		let r = length(w - vec2f(0.0, -0.1));
		let beat = fract(t * 0.85);
		let ring = exp(-pow((r - beat * 2.4) / 0.05, 2.0)) * (1.0 - beat);
		let ring2 = exp(-pow((r - fract(beat + 0.5) * 2.4) / 0.04, 2.0)) * (1.0 - fract(beat + 0.5)) * 0.5;
		let strata = fbm(vec2f(w.x * 0.6, w.y * 7.0));
		c = vec3f(0.01, 0.025, 0.07) + vec3f(0.05, 0.1, 0.22) * smoothstep(0.35, 0.75, strata);
		c += vec3f(0.45, 0.72, 1.0) * (ring + ring2) * 0.45;
		c += vec3f(0.6, 0.8, 1.0) * exp(-r * r * 18.0) * (0.12 + 0.2 * heartbeat(t)) + vec3f(0.5, 0.75, 1.0) * near * 0.1;
	} else if (st == WITNESS) {
		let focus = vec2f(0.0, 1.15);
		let d = w - focus;
		let ang = atan2(d.x, -d.y);
		let k = ang * 9.0;
		let ray = exp(-pow((fract(k) - 0.5) / 0.045, 2.0));
		let rid = floor(k);
		let dist = length(d);
		let travel = exp(-pow(fract(dist * 0.6 + t * 0.25 + h21(vec2f(rid, 3.0))) - 0.5, 2.0) * 40.0);
		let tint = rainbow(h21(vec2f(rid, 1.0)) * 0.6 + ang * 0.25 + t * 0.03);
		c = vec3f(0.012, 0.03, 0.022) + tint * 0.02;
		c += tint * ray * (0.05 + 0.3 * travel + 0.45 * near) * smoothstep(2.6, 0.3, dist);
		c += vec3f(0.9, 1.0, 0.85) * exp(-dist * dist * 6.0) * 0.18;
	}
	if (tu.u1.x >= 0.0) {
		let rr = distance(w, tu.u3.xy);
		let q = (rr - tu.u1.y * 1.6) / 0.03;
		c += tu.u11.rgb * exp(-q * q) * exp(-tu.u1.y * 1.4) * 0.5;
	}
	return c;
}
`,a=`
${n}
@group(0) @binding(0) var<uniform> ep: EP;
@group(0) @binding(1) var<uniform> tu: TU;
@group(0) @binding(2) var<storage, read> mems: array<Mem>;
@group(0) @binding(3) var<storage, read> edges: array<Edge>;
@group(0) @binding(4) var<storage, read> ps: array<P>;
@group(0) @binding(5) var<storage, read_write> state: array<S>;
@group(0) @binding(6) var<storage, read> density: array<f32>;
@group(0) @binding(7) var<storage, read> handoff: array<H>;
${r}

fn bez(a: vec2f, b: vec2f, t: f32, bow: f32) -> vec2f {
	let m = (a + b) * 0.5 + vec2f(-(b.y - a.y), b.x - a.x) * bow;
	return mix(mix(a, m, t), mix(m, b, t), t);
}

fn targetOf(kind: u32, owner: u32, seed: f32, u: f32, t: f32) -> vec3f {
	if (kind == 0u) {
		if (islandCount() == 0u) {
			let x = (h11(seed * 3.7 + 0.1) * 2.0 - 1.0) * tu.u2.y + 0.05 * sin(t * 0.1 + seed * 30.0);
			let y = (u * 2.0 - 1.0) * 0.9 + 0.05 * cos(t * 0.08 + seed * 20.0);
			return vec3f(x, y, 2.0);
		}
		let I = island(haloOf(seed));
		let band = h11(seed * 71.3 + 0.17);
		let off = 0.012 + 0.045 * band * band + 0.004 * sin(t * 0.7 + seed * 40.0);
		let dir = select(1.0, -1.0, story() == CAUSAL);
		let a = u * 6.2831853 + t * dir * (0.04 + 0.08 * seed) / (1.0 + band * 2.0);
		return vec3f(I.c + vec2f(sin(a) * (I.rx + off), cos(a) * (I.ry + off)), 9.0);
	}
	if (kind == 1u) {
		let m = mems[min(owner, arrayLength(&mems) - 1u)];
		let flags = u32(m.b.w + 0.5);
		let picked = (flags & 4u) != 0u;
		let hovered = f32(owner) == tu.u2.x;
		if (hovered || picked) {
			let a = seed * 6.2832 + t * (1.6 + seed);
			let rr = m.a.z * (1.45 + 0.6 * u);
			return vec3f(m.a.xy + vec2f(cos(a), sin(a)) * rr, 40.0);
		}
		let a = seed * 6.2832;
		return vec3f(m.a.xy + vec2f(cos(a), sin(a)) * m.a.z * 0.55 * sqrt(u), 46.0);
	}
	let e = edges[owner];
	let causal = e.b.x > 0.5;
	let grow = ease((select(tu.u1.z, tu.u1.w, e.c.w > 0.5) - e.b.z) / 1.1);
	let flow = fract(u + t * select(0.09, 0.26, causal) + seed * 0.13);
	return vec3f(bez(e.a.xy, e.a.zw, flow * grow, e.b.w), 60.0);
}


fn curl(p: vec2f) -> vec2f {
	let e = 0.07;
	let dy = vnoise(p + vec2f(0.0, e)) - vnoise(p - vec2f(0.0, e));
	let dx = vnoise(p + vec2f(e, 0.0)) - vnoise(p - vec2f(e, 0.0));
	return vec2f(dy, -dx) / (2.0 * e);
}

struct Arrive { p: vec2f, v: vec2f, h: f32 };
fn arrive(tg: vec2f, seed: f32, u: f32) -> Arrive {
	let halfW = tu.u2.y;
	let riverY = tu.u0.w;
	let h1 = h11(seed * 917.0 + u * 31.0);
	let h2 = h11(seed * 53.0 + u * 7.0);
	let h3 = h11(seed * 13.0 + u * 91.0);
	var a: Arrive;
	let st = story();
	if (st == LEDGER) {
		a.p = vec2f(-halfW * 1.08 - h1 * 0.12, riverY + (h2 - 0.5) * 0.06);
		a.v = vec2f(0.1 + h3 * 0.3, (h1 - 0.5) * 0.2);
		a.h = 0.9;
		return a;
	}
	if (st == GUARD) {
		a.p = vec2f(tg.x + (h1 - 0.5) * 0.25, 1.1 + h2 * 0.6);
		a.v = vec2f(0.0, -1.2 - h3 * 1.6);
		a.h = 0.35;
		return a;
	}
	if (st == HEALING) {
		let side = select(-1.0, 1.0, h1 > 0.5);
		a.p = tg + vec2f((h3 - 0.5) * 0.08, side * (0.22 + h2 * 0.38));
		a.v = vec2f(0.0, side * 0.15);
		a.h = 0.1;
		return a;
	}
	if (st == CAUSAL) {
		a.p = vec2f(halfW * 1.08 + h1 * 0.12, riverY + (h2 - 0.5) * 0.08);
		a.v = vec2f(-0.1 - h3 * 0.3, (h1 - 0.5) * 0.2);
		a.h = 1.1;
		return a;
	}
	if (st == WITNESS) {
		let mid = (tu.u19.z + tu.u19.w) * 0.5;
		let side = select(-1.0, 1.0, tg.x > mid);
		a.p = vec2f(side * (halfW * 1.1 + h1 * 0.12), tg.y + (h2 - 0.5) * 0.004);
		a.v = vec2f(-side * (0.2 + h3 * 0.4), 0.0);
		a.h = 0.6;
		return a;
	}
	if (st == SYSTEM) {
		a.p = vec2f(tg.x + (h1 - 0.5) * 0.06, -1.1 - h2 * 0.45);
		a.v = vec2f(0.0, 0.3 + h3 * 0.5);
		a.h = 0.2;
		return a;
	}
	let ang = h1 * 6.2832;
	let burst = vec2f(cos(ang), sin(ang));
	let toward = normalize(tg - tu.u3.zw + vec2f(1e-4, 0.0));
	a.p = tu.u3.zw + burst * 0.015 * h11(seed * 3.1 + u);
	a.v = normalize(mix(burst, toward, 0.45)) * (0.5 + 2.9 * pow(h2, 1.6));
	a.h = 1.2;
	return a;
}

fn arriveRelease(tx: f32, seed: f32, age: f32) -> f32 {
	let halfW = max(tu.u2.y, 0.01);
	let xn = clamp((tx + halfW) / (2.0 * halfW), 0.0, 1.0);
	let st = story();
	if (st == LEDGER) { return ease((age - 0.1 - xn * 2.4 - seed * 0.15) / 0.45); }
	if (st == GUARD) { return ease((age - 0.05 - seed * 0.35) / 0.6); }
	if (st == HEALING) { return ease((age - 0.5 - xn * 1.7 - seed * 0.2) / 0.8); }
	if (st == CAUSAL) { return ease((age - 0.1 - (1.0 - xn) * 2.2 - seed * 0.15) / 0.5); }
	if (st == SYSTEM) { return ease((age - 0.15 - seed * 1.4) / 1.2); }
	if (st == WITNESS) { return ease((age - 0.15 - (1.0 - abs(xn - 0.5) * 2.0) * 1.6 - seed * 0.15) / 0.5); }
	return ease((age - 0.2 - seed * 0.55) / 0.9);
}

@compute @workgroup_size(256)
fn cs(@builtin(global_invocation_id) gid: vec3u) {
	let i = gid.x;
	if (i >= arrayLength(&ps)) { return; }
	let st = ps[i].v;
	let kind = u32(st.x + 0.5);
	let owner = select(u32(st.y + 0.5), galaxyOwner(u32(st.y + 0.5), tu.u7.z), kind == 1u);
	let seed = st.z;
	let u = st.w;
	let t = ep.time;
	let dt = tu.u2.w;

	var s = state[i];
	var pos = s.pv.xy;
	var vel = s.pv.zw;
	var heat = s.m.z;

	var live = true;
	var isWalk = false;
	if (kind == 1u) {
		live = f32(owner) < tu.u0.y;
		let flags = u32(mems[min(owner, arrayLength(&mems) - 1u)].b.w + 0.5);
		live = live && flags != 0u;
		isWalk = (flags & 2u) != 0u;
	} else if (kind == 2u) {
		live = f32(owner) < tu.u0.z;
		isWalk = edges[owner].c.w < 0.5;
	}
	let tg = targetOf(kind, owner, seed, u, t);

	let mode = u32(tu.u9.y + 0.5);
	let nHand = u32(tu.u9.w + 0.5);
	if (s.m.x != tu.u6.x) {
		s.m.x = tu.u6.x;
		if (mode == 1u && nHand > 0u) {
			let j = (i * 7919u + 13u) % nHand;
			let hp = handoff[j];
			pos = hp.a.xy + vec2f(h11(seed * 31.0 + u) - 0.5, h11(seed * 17.0 + u * 3.0) - 0.5) * 0.004;
			let r0 = length(pos) + 1e-4;
			let out0 = pos / r0;
			let sp = 0.9 + 2.6 * h11(seed * 53.0 + u * 7.0);
			vel = out0 * sp + vec2f(-out0.y, out0.x) * (0.4 + 1.2 * h11(seed * 91.0 + u));
			heat = 0.8 + 0.9 * h11(seed * 13.0 + u * 5.0);
			s.m.w = f32(j) + 1.0;
		} else if (mode != 2u) {
			let a = arrive(tg.xy, seed, u);
			pos = a.p;
			vel = a.v;
			heat = a.h;
			s.m.w = 0.0;
		}
	}
	let holding = tu.u9.z > 0.5 && s.m.w > 0.5;
	if (s.m.y != tu.u6.y) {
		s.m.y = tu.u6.y;
		if (isWalk) {
			let a = h11(seed * 413.0 + u * 17.0) * 6.2832;
			let toward = normalize(tg.xy - tu.u3.xy + vec2f(0.0, 1e-4));
			let sp = 0.6 + 2.2 * h11(seed * 29.0 + u * 5.0);
			pos = tu.u3.xy + vec2f(cos(a), sin(a)) * 0.01;
			vel = normalize(mix(vec2f(cos(a), sin(a)), toward, 0.6)) * sp;
			heat = 1.4;
		}
	}

	if (holding && dt > 0.0) {
		let r = length(pos) + 1e-4;
		let o = pos / r;
		vel = vel * exp(-dt * 1.1) + (o * 0.3 + vec2f(-o.y, o.x) * (0.8 + 0.8 * seed)) * dt;
		pos += vel * dt;
		heat = heat * exp(-dt * 0.7);
	}
	if (live && !holding && dt > 0.0 && ep.capture_mode < 0.5) {
		let relAge = select(tu.u1.w, tu.u1.z, isWalk);
		let release = select(arriveRelease(tg.x, seed, relAge), ease((relAge - 0.2 - seed * 0.55) / 0.9), isWalk);
		let y0 = pos.y;
		let k = tg.z * release;
		let c = 2.0 * sqrt(max(k, 1e-4)) * 0.72 + 0.45;
		var acc = (tg.xy - pos) * k - vel * c;

		let amp = select(0.0, min(heat, 1.0) * 0.8, release < 0.98);
		if (amp > 0.01) { acc += curl(pos * 2.4 + vec2f(t * 0.06, -t * 0.045)) * amp; }

		if (tu.u1.x >= 0.0) {
			let age = tu.u1.y;
			let q = (length(pos - tu.u3.xy) - (0.04 + age * 1.25)) / 0.06;
			heat += exp(-q * q) * exp(-age * 1.5) * dt * 9.0;
		}
		let vAge = tu.u5.x;
		if (vAge >= 0.0 && kind == 0u) {
			let q = (length(pos - tu.u3.xy) - fract(vAge / 1.15) * 0.7) / 0.04;
			heat += exp(-q * q) * dt * 8.0;
		}
		let sAge = tu.u5.y;
		if (sAge >= 0.0) {
			let q = (length(pos - tu.u3.xy) - (0.02 + sAge * 0.75)) / 0.035;
			heat += exp(-q * q) * exp(-sAge * 2.0) * dt * 10.0;
		}
		if (tu.u6.w > 0.5 && kind == 0u) {
			let d = pos - tu.u4.xy;
			let r2 = dot(d, d);
			let f = exp(-r2 / 0.005) * 0.3;
			acc += (tu.u4.zw * 1.6 + d * inverseSqrt(r2 + 1e-5) * 0.5) * f * 4.0;
			heat += f * dt * 0.5 * min(tu.u8.z, 2.5);
		}
		if (story() == LEDGER && kind == 0u && islandCount() > 0u) {
			let I = island(haloOf(seed));
			let d = pos - I.c;
			let behind = fract((handAngle(t) - atan2(d.x, d.y)) / 6.2831853);
			heat += exp(-behind * 40.0) * dt * 4.0;
		}

		heat *= exp(-dt * 1.25);
		vel += acc * dt;
		let spd = length(vel);
		if (spd > 5.0) { vel *= 5.0 / spd; }
		pos += vel * dt;

		if (story() == GUARD && kind != 2u && y0 > gateY() && pos.y <= gateY()) {
			heat += 0.9;
		}
	}
	state[i] = S(vec4f(pos, vel), vec4f(s.m.x, s.m.y, clamp(heat, 0.0, 3.0), s.m.w));
}
`,o=`
${n}
@group(0) @binding(0) var<uniform> ep: EP;
@group(0) @binding(1) var<uniform> tu: TU;
@group(0) @binding(2) var<storage, read> mems: array<Mem>;
@group(0) @binding(3) var<storage, read> edges: array<Edge>;
@group(0) @binding(4) var<storage, read> ps: array<P>;
@group(0) @binding(5) var<storage, read> state: array<S>;
@group(0) @binding(6) var<storage, read> density: array<f32>;
@group(0) @binding(7) var<storage, read> handoff: array<H>;
${r}

const QUAD = array<vec2f, 6>(
	vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
	vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
);

struct VO {
	@builtin(position) clip: vec4f,
	@location(0) uv: vec2f,
	@location(1) col: vec3f,
};

fn hidden() -> VO {
	var o: VO;
	o.clip = vec4f(3.0, 3.0, 0.0, 1.0);
	return o;
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
	let st = ps[ii].v;
	let kind = u32(st.x + 0.5);
	let owner = select(u32(st.y + 0.5), galaxyOwner(u32(st.y + 0.5), tu.u7.z), kind == 1u);
	let seed = st.z;
	let u = st.w;
	let s = state[ii];
	let pos = s.pv.xy;
	let vel = s.pv.zw;
	let heat = s.m.z;
	let focus = tu.u6.z > 0.5;
	var col = vec3f(0.0);
	var alpha = 0.0;
	var size = 0.0;

	let handIdx = s.m.w;
	var handCol = vec3f(0.0);
	var handMix = 0.0;
	if (handIdx > 0.5) {
		let hp = handoff[u32(handIdx - 1.0)];
		handCol = mix(hp.b.rgb * (0.9 + 1.4 * hp.a.z), rainbow(length(pos) * 0.8 - ep.time * 1.3 + seed * 0.3) * 1.6, 0.4);
		handMix = select(1.0 - ease(tu.u1.w / 1.6), 1.0, tu.u9.z > 0.5);
		let gone = (kind == 1u && f32(owner) >= tu.u0.y) || (kind == 2u && f32(owner) >= tu.u0.z);
		if (tu.u9.z > 0.5 || (gone && handMix > 0.0)) {
			let q = QUAD[vi];
			let sz = 0.0034;
			let hs = length(vel);
			let hd = select(vec2f(1.0, 0.0), vel / max(hs, 1e-5), hs > 1e-4);
			let hst = 1.0 + min(hs * 0.04 / sz, 9.0);
			var o: VO;
			o.clip = toClip(pos + hd * q.x * sz * hst + vec2f(-hd.y, hd.x) * q.y * sz);
			o.uv = q;
			o.col = (handCol * 2.4 + tu.u12.rgb * min(hs * 0.9, 1.6)) * select(handMix, 1.0, tu.u9.z > 0.5) / pow(hst, 0.3);
			if (handMix <= 0.003 && tu.u9.z < 0.5) { return hidden(); }
			return o;
		}
	}

	if (kind == 0u) {
		var hue = tu.u11.rgb;
		var lit = 0.0;
		if (islandCount() > 0u) {
			let I = island(haloOf(seed));
			hue = mix(I.col, tu.u11.rgb, 0.35);
			lit = I.lit;
		}
		col = mix(tu.u10.rgb, hue, 0.55 + 0.45 * u);
		alpha = (0.11 + 0.16 * lit) * select(1.0, 0.55, focus);
		if (story() == SYSTEM) { alpha *= 0.8 + 0.5 * heartbeat(ep.time); }
		size = 0.0021;
	} else if (kind == 1u) {
		if (f32(owner) >= tu.u0.y) { return hidden(); }
		let m = mems[owner];
		let flags = u32(m.b.w + 0.5);
		if (flags == 0u) { return hidden(); }
		let picked = (flags & 4u) != 0u;
		let isWalk = (flags & 2u) != 0u;
		let hovered = f32(owner) == tu.u2.x;
		let isCause = (flags & 8u) != 0u;
		var bright = 0.4 + 0.6 * m.a.w;
		if (focus && !picked && !isWalk && !isCause) { bright *= 0.4; }
		if (isCause) { bright *= 1.2 + 1.2 * ease(tu.u1.z / 0.8) * exp(-max(tu.u1.z - 0.8, 0.0) * 0.6) + 0.35; }
		if (hovered) { bright *= 1.8; }
		if (tu.u6.w > 0.5) {
			let dc = m.a.xy - tu.u4.xy;
			bright *= 1.0 + 0.3 * exp(-dot(dc, dc) / 0.008);
		}
		if (picked) { bright *= 1.5 + 2.2 * exp(-tu.u1.y * 1.3); }
		if ((flags & 16u) != 0u && !picked) { bright *= 0.42 + 0.22 * sin(ep.time * 1.3 + f32(owner)); }
		let share = clamp(sqrt(tu.u7.w / max(tu.u7.z, 1.0)), 0.3, 1.6);
		col = m.b.rgb * bright * share;
		let landed = select(tu.u1.w - landAt(m.a.x), tu.u1.z - 1.2, isWalk);
		let rest = 1.0 - ease((landed - 0.1) / 0.6);
		alpha = select(rest, 0.85, hovered || picked) * select(1.0, ease(tu.u1.z / 0.5), isWalk);
		size = select(0.0026, 0.0022, hovered || picked);
	} else {
		if (f32(owner) >= tu.u0.z) { return hidden(); }
		let e = edges[owner];
		let causal = e.b.x > 0.5;
		let grow = ease((select(tu.u1.z, tu.u1.w, e.c.w > 0.5) - e.b.z) / 1.1);
		let flow = fract(u + ep.time * select(0.09, 0.26, causal) + seed * 0.13);
		let head = smoothstep(0.6, 1.0, flow);
		let tint = e.c.rgb;
		col = select(tint * 0.4, mix(tint, mix(tint, vec3f(1.0), 0.65), head) * 1.1, causal);
		alpha = grow * select(0.5, 1.0, causal) * (0.35 + 0.65 * e.b.y);
		size = select(0.0021, 0.0033, causal);
	}

	col += tu.u12.rgb * clamp(heat, 0.0, 1.6) * 1.5;
	if (handMix > 0.0) {
		col = mix(col, handCol, handMix);
		alpha = max(alpha, handMix);
	}

	let spd = length(vel);
	let dir = select(vec2f(1.0, 0.0), vel / max(spd, 1e-5), spd > 1e-4);
	let stretch = 1.0 + min(spd * 0.04 / size, 11.0);
	let q = QUAD[vi];
	let w = pos + dir * q.x * size * stretch + vec2f(-dir.y, dir.x) * q.y * size;

	var o: VO;
	o.clip = toClip(w);
	if (alpha <= 0.003) { return hidden(); }
	o.uv = q;
	let qz = quietAt(o.clip.xy);
	o.col = col * alpha / sqrt(stretch) * mix(1.0, select(0.32, 0.14, kind == 0u), qz);
	return o;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
	let rn = clamp(length(i.uv) / 0.94, 0.0, 1.0);
	let disc = 1.0 - smoothstep(0.0, 1.0, rn);
	let inv = 1.0 - rn;
	return vec4f(i.col * (inv * inv * inv + inv * 0.4) * disc, 1.0);
}
`,s=`
${n}
@group(0) @binding(0) var<uniform> ep: EP;
@group(0) @binding(1) var<uniform> tu: TU;
@group(0) @binding(2) var<storage, read> density: array<f32>;
${r}
${i}

struct VO { @builtin(position) clip: vec4f };
const TRI = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(3.0, 1.0), vec2f(-1.0, 1.0));

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VO {
	var o: VO;
	o.clip = vec4f(TRI[vi], 0.0, 1.0);
	return o;
}

fn sdHex(p0: vec2f, r: f32) -> f32 {
	let k = vec3f(-0.866025404, 0.5, 0.577350269);
	var p = abs(p0.yx);
	p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
	p -= vec2f(clamp(p.x, -k.z * r, k.z * r), r);
	return length(p) * sign(p.y);
}

fn islandsOver(base: vec3f, w: vec2f, t: f32, px: f32) -> vec3f {
	var c = base;
	let n = islandCount();
	let st = story();
	let opened = tu.u18.z > 0.5;
	let marks = tu.u18.w;
	for (var k = 0u; k < min(n, 24u); k++) {
		let I = island(k);
		let rad = min(I.rx, I.ry);
		let rel = w - I.c;
		let q = rel / vec2f(I.rx, I.ry);
		let rq = length(q);
		let ang = atan2(q.x, q.y);
		var d = (rq - 1.0) * rad;
		if (d > rad * 0.9 + 0.12) { continue; }
		if (st == GUARD && !opened) {
			d = sdHex(rel, rad * 0.98);
		} else if (st == HEALING) {
			d -= rad * 0.03 * sin(ang * 7.0 + t * 1.1 + f32(k) * 1.7) * select(1.0, 0.35, opened);
		}
		let lit = I.lit;
		let inside = 1.0 - smoothstep(-px * 1.5, px * 1.5, d);
		var rimK = 0.55 + 0.85 * lit;
		if (st == CAUSAL) { rimK *= 0.55 + 1.0 * vnoise(vec2f(ang * 2.5 + f32(k) * 7.0, t * 1.4)); }
		if (st == SYSTEM) { rimK *= 0.75 + 0.9 * heartbeat(t + f32(k) * 0.13); }
		c = mix(c, c * 0.38 + I.col * (0.03 + 0.035 * lit), inside);
		let rim = exp(-pow(d / (px * 2.0), 2.0));
		let outGlow = exp(-max(d, 0.0) / (0.02 + 0.12 * rad)) * (1.0 - inside);
		let inGlow = exp(-max(-d, 0.0) / (0.02 + 0.1 * rad)) * inside;
		c += I.col * (rim * rimK + outGlow * (0.1 + 0.18 * lit) + inGlow * (0.06 + 0.06 * lit));
		if (st == TRACE) {
			c += I.col * exp(-max(d, 0.0) / (0.07 * rad + 0.01)) * (1.0 - inside) * (0.05 + 0.035 * sin(t * 1.3 + f32(k)));
		} else if (st == WITNESS) {
			let d2 = d + rad * 0.09;
			c += I.col * exp(-pow(d2 / (px * 1.6), 2.0)) * 0.24;
		} else if (st == SYSTEM) {
			let b = fract(t * 0.85 + f32(k) * 0.13);
			let dr = (d - b * rad * 0.5) / (px * 2.5);
			c += I.col * exp(-dr * dr) * (1.0 - b) * 0.5 * (1.0 - inside);
		}
		if (marks > 0.5) {
			let hk = round(ang / 6.2831853 * marks);
			let ha = hk / marks * 6.2831853;
			let hp = I.c + vec2f(sin(ha), cos(ha)) * (rad - 0.62 * tu.u19.x);
			let big = marks > 12.0 && (i32(hk) % 6) == 0;
			let dotR = px * select(1.8, 3.2, big);
			c += I.col * smoothstep(dotR + px, dotR - px, distance(w, hp)) * select(0.5, 1.0, big);
			let behind = fract((handAngle(t) - ang) / 6.2831853);
			c += I.col * exp(-behind * 14.0) * inside * 0.12;
		}
	}
	return c;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
	let A = tu.u0.x;
	let res = vec2f(max(ep.viewport_w, 1.0), max(ep.viewport_h, 1.0));
	let ndc = vec2f(i.clip.x / res.x * 2.0 - 1.0, 1.0 - i.clip.y / res.y * 2.0);
	let zoom = max(tu.u13.z, 0.1);
	let w = vec2f(ndc.x * A, ndc.y) / zoom + tu.u13.xy;
	let t = ep.time;
	let px = 2.0 / res.y / zoom;
	var c = islandsOver(universe(w, ndc, t), w, t, px);

	let vAge = tu.u5.x;
	if (vAge >= 0.0) {
		let rel = w - tu.u3.xy;
		let ring = exp(-pow((length(rel) - tu.u19.x * 2.3) / (px * 2.0), 2.0));
		let head = fract((fract(vAge * 0.9) * 6.2831853 - atan2(rel.x, rel.y)) / 6.2831853);
		c += vec3f(1.0, 0.72, 0.36) * ring * (0.25 + 1.4 * exp(-head * 6.0));
	}

	if (tu.u6.w > 0.5) {
		let dc = distance(w, tu.u4.xy);
		c += tu.u11.rgb * exp(-dc * dc * 90.0) * 0.02;
	}

	let sAge = tu.u5.y;
	if (sAge >= 0.0) {
		let q = (distance(w, tu.u3.xy) - (0.02 + sAge * 0.75)) / 0.01;
		let tint = select(vec3f(1.0, 0.35, 0.3), vec3f(1.0, 0.85, 0.45), tu.u5.z > 0.5);
		c += tint * exp(-q * q) * exp(-sAge * 1.8) * 0.5;
	}
	c *= mix(1.0, 0.3, quietAt(ndc));
	return vec4f(c, 1.0);
}
`,c=`
${n}
@group(0) @binding(0) var<uniform> ep: EP;
@group(0) @binding(1) var<uniform> tu: TU;
@group(0) @binding(2) var<storage, read> mems: array<Mem>;

const QUAD = array<vec2f, 6>(
	vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
	vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
);

struct VO {
	@builtin(position) clip: vec4f,
	@location(0) p: vec2f,
	@location(1) @interpolate(flat) info: vec4f,
	@location(2) @interpolate(flat) col: vec4f,
	@location(3) @interpolate(flat) st: vec4f,
};

fn hidden() -> VO {
	var o: VO;
	o.clip = vec4f(3.0, 3.0, 0.0, 1.0);
	return o;
}

fn sdHexagon(q: vec2f, r: f32) -> f32 {
	let k = vec3f(-0.866025404, 0.5, 0.577350269);
	var p = abs(q);
	p -= 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
	p -= vec2f(clamp(p.x, -k.z * r, k.z * r), r);
	return length(p) * sign(p.y);
}
fn sdRoundedX(q: vec2f, w: f32, r: f32) -> f32 {
	let p = abs(q);
	return length(p - min(p.x + p.y, w) * 0.5) - r;
}
fn sdTriangle(p0: vec2f, r: f32) -> f32 {
	let k = 1.7320508;
	var p = vec2f(abs(p0.x) - r, p0.y + r / k);
	if (p.x + k * p.y > 0.0) { p = vec2f(p.x - k * p.y, -k * p.x - p.y) / 2.0; }
	p.x -= clamp(p.x, -2.0 * r, 0.0);
	return -length(p) * sign(p.y);
}
fn shapeDist(p: vec2f, r: f32, shape: u32) -> f32 {
	switch shape {
		case 1u: { return (abs(p.x) + abs(p.y) - r * 1.25) * 0.7071; }
		case 2u: { return sdRoundedX(p, r * 1.7, r * 0.34); }
		case 3u: { return sdTriangle(p + vec2f(0.0, r * 0.12), r * 1.12) - r * 0.12; }
		case 4u: { return sdHexagon(p, r * 0.9); }
		case 5u: {
			let q = abs(p) - vec2f(r * 0.7);
			return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r * 0.2;
		}
		case 6u: { return abs(length(p) - r * 0.78) - r * 0.24; }
		default: { return length(p) - r; }
	}
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
	if (f32(ii) >= tu.u0.y) { return hidden(); }
	let m = mems[ii];
	let flags = u32(m.b.w + 0.5);
	if ((flags & 3u) == 0u) { return hidden(); }
	let shape = (flags >> 8u) & 15u;
	let isWalk = (flags & 2u) != 0u;
	let picked = (flags & 4u) != 0u;
	let hovered = f32(ii) == tu.u2.x;
	let dpr = max(tu.u19.y, 1.0);
	let zoom = max(tu.u13.z, 0.1);
	let rpx = m.a.z * zoom * ep.viewport_h * 0.5;
	let hv = select(0.0, ease(tu.u2.z / 0.18), hovered);
	let pk = select(0.0, 1.0, picked);
	let r = rpx * (1.0 + 0.35 * max(hv, pk * 0.85));
	let pad = 22.0 * dpr;
	let half = vec2f(r + pad, r + pad);
	let c = toClip(m.a.xy);
	let q = QUAD[vi];
	var o: VO;
	o.clip = vec4f(c.xy + q * half * 2.0 / vec2f(max(ep.viewport_w, 1.0), max(ep.viewport_h, 1.0)), 0.0, 1.0);
	o.p = q * half;
	o.info = vec4f(r, f32(shape), hv, pk);
	o.col = vec4f(m.b.rgb, m.a.w);
	let appear = select(ease((tu.u1.w - landAt(m.a.x) + 0.2) / 0.4), ease((tu.u1.z - 0.9) / 0.4), isWalk);
	let press = select(0.0, exp(-tu.u1.y * 6.0) * step(0.0, tu.u1.y), picked);
	let others = (tu.u2.x >= 0.0 || tu.u6.z > 0.5) && !hovered && !picked;
	let dim = select(1.0, 0.55, others) * mix(1.0, 0.07, quietAt(c.xy));
	o.st = vec4f(appear, dpr, press, dim);
	if (appear <= 0.002) { return hidden(); }
	return o;
}

@fragment
fn fs(i: VO) -> @location(0) vec4f {
	let r = i.info.x;
	let shape = u32(i.info.y + 0.5);
	let hv = i.info.z;
	let pk = i.info.w;
	let dpr = i.st.y;
	let press = i.st.z;
	let d = shapeDist(i.p / (1.0 - 0.12 * press), r, shape);
	let fill = clamp(0.5 - d, 0.0, 1.0);
	let inner = clamp(0.5 - (d + 1.3 * dpr), 0.0, 1.0);
	let tc = i.col.rgb;
	let ret = clamp(i.col.a, 0.0, 1.0);
	let body = tc * (0.55 + 0.45 * ret);
	let rn = clamp(length(i.p) / max(r * 1.2, 1.0), 0.0, 1.0);
	let heart = mix(mix(body, vec3f(1.0), 0.45) * 1.1, body * 0.8, rn * rn);
	var rgb = mix(body * 0.35, heart, inner) * fill;
	let edge = exp(-pow((d + 1.6 * dpr) / (1.1 * dpr), 2.0)) * fill;
	rgb += mix(tc, vec3f(1.0), 0.5) * edge * 0.45;
	var a = fill;
	let ring = clamp(0.5 - (abs(d - 3.5 * dpr) - 0.5 * dpr), 0.0, 1.0) * (1.0 - fill);
	rgb += vec3f(0.82, 0.95, 0.95) * ring * 0.16;
	a = max(a, ring * 0.16);
	let lit = max(hv, pk);
	let hring = clamp(0.5 - (abs(d - 5.5 * dpr) - 1.0 * dpr), 0.0, 1.0) * lit;
	rgb += mix(tc, vec3f(1.0), 0.45) * hring;
	a = max(a, hring);
	rgb += tc * exp(-max(d, 0.0) / (6.0 * dpr)) * (1.0 - fill) * (0.3 + 0.45 * lit);
	let rip = abs(d - (4.0 + 26.0 * (1.0 - press)) * dpr) - 1.0 * dpr;
	rgb += vec3f(1.0, 0.95, 0.85) * clamp(0.5 - rip, 0.0, 1.0) * press * 0.8;
	let k = i.st.x * i.st.w;
	return vec4f(rgb * k, a * k);
}
`,l=1200,u=256,d=48e3,f=36e3,p=64,m=100384,h=1100,g=160,_=64,v=256,ee=1,te=2,ne=4,re=8,ie=16,ae=12;function oe(e){return e<1?{y:-.02,halfH:.4}:{y:-.24,halfH:.58}}var y={color:{srcFactor:`one`,dstFactor:`one`,operation:`add`},alpha:{srcFactor:`one`,dstFactor:`one`,operation:`add`}};function se(e){switch(e){case`decision`:return[1,.74,.3];case`correction`:return[1,.42,.33];case`fact`:return[.35,.88,1];case`event`:return[.3,1,.68];case`pattern`:return[.72,.62,1];case`note`:return[.78,.84,.9];case`stop`:return[1,.26,.32];case`permit`:return[.32,1,.62];case`intention`:return[1,.94,.78];case`pass`:return[.22,.52,.58];case`shadow`:return[1,.64,.24];default:return[.4,.9,.86]}}function ce(e){switch(e){case`derived_from`:return[1,.78,.36];case`evidence_of`:return[1,.62,.26];case`closes`:case`closed_by`:return[.36,1,.7];case`supersedes`:case`corrects`:return[1,.5,.4];case`contradicts`:return[1,.28,.36];default:return[.46,.78,.82]}}var le=new Map([`decision`,`correction`,`fact`,`event`,`pattern`,`note`,`intention`,`stop`,`permit`,`pass`,`shadow`].map((e,t)=>[e,t])),ue=12,de=24,fe=.029,pe=.018,me=.038,he=2.5,ge=Math.PI*(3-Math.sqrt(5)),_e=.1,ve={fact:0,decision:1,correction:2,stop:2,event:3,pass:3,pattern:4,note:5,shadow:5,intention:6,permit:6};function b(e){let t=0x811c9dc5;for(let n=0;n<e.length;n++)t^=e.charCodeAt(n),t=Math.imul(t,16777619);return(t>>>0)%1e5/1e5}var x=864e5;function ye(e){let t=new Date(e);return t.setHours(0,0,0,0),(e-t.getTime())/x}function be(e){let t=new Date(e),n=(t.getDay()+6)%7;return t.setHours(0,0,0,0),(e-(t.getTime()-n*x))/(7*x)}var xe={trace:0,ledger:1,guard:2,healing:3,causal:4,system:5,witness:6},Se={trace:[[.05,.3,.36],[.22,.95,.9],[1,.76,.42]],ledger:[[.32,.2,.06],[1,.78,.38],[1,.86,.55]],guard:[[.22,.05,.16],[.78,.36,.95],[1,.55,.75]],healing:[[.04,.26,.17],[.36,1,.66],[.75,1,.85]],causal:[[.3,.08,.04],[1,.52,.22],[1,.62,.3]],system:[[.06,.14,.34],[.45,.72,1],[.7,.85,1]],witness:[[.04,.2,.15],[.5,.95,.72],[1,.84,.5]]},S=4;function Ce(n){let r=n.gpuDevice,i=n.paramsBuffer;if(!r||!i)throw Error(`Trace: engine is not running`);let x=new Float32Array(80),Ce=new Float32Array(l*8),we=new Float32Array(u*ae),Te=new Float32Array(v),C=new Float32Array(m*4),w=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,T=r.createBuffer({label:`trace-tu`,size:x.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),Ee=r.createBuffer({label:`trace-mems`,size:Ce.byteLength,usage:w}),De=r.createBuffer({label:`trace-edges`,size:we.byteLength,usage:w}),E=r.createBuffer({label:`trace-islands`,size:Te.byteLength,usage:w}),D=r.createBuffer({label:`trace-handoff`,size:t*8*4,usage:w}),Oe=r.createBuffer({label:`trace-particles`,size:C.byteLength,usage:w}),ke=r.createBuffer({label:`trace-state`,size:m*32,usage:GPUBufferUsage.STORAGE});{let e=0,t=(t,n,r,i)=>{C.set([t,n,r,i],e*4),e++};for(let e=0;e<d;e++)t(0,0,b(`r${e}`),b(`ru${e}`));for(let e=0;e<f;e++)t(1,e,b(`m${e}`),b(`mu${e}`));for(let e=0;e<u;e++)for(let n=0;n<p;n++)t(2,e,b(`e${e}:${n}`),n/p);r.queue.writeBuffer(Oe,0,C)}let Ae=n.sceneFormat,O={compute:r.createShaderModule({label:`trace-compute`,code:a}),particles:r.createShaderModule({label:`trace-particles`,code:o}),backdrop:r.createShaderModule({label:`trace-backdrop`,code:s}),markers:r.createShaderModule({label:`trace-markers`,code:c})};for(let[e,t]of Object.entries(O))t.getCompilationInfo().then(t=>{for(let n of t.messages)n.type===`error`&&console.error(`[trace:${e}] ${n.lineNum}:${n.linePos} ${n.message}`)});let je=(e,t)=>r.createBindGroupLayout({entries:[0,1,2,3,4,5,6,7].map(n=>({binding:n,visibility:e,buffer:{type:n<2?`uniform`:n===5?t:`read-only-storage`}}))}),Me=je(GPUShaderStage.COMPUTE,`storage`),Ne=je(GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,`read-only-storage`),Pe=r.createComputePipeline({label:`trace-sim`,layout:r.createPipelineLayout({bindGroupLayouts:[Me]}),compute:{module:O.compute,entryPoint:`cs`}}),Fe=r.createRenderPipeline({label:`trace-particles`,layout:r.createPipelineLayout({bindGroupLayouts:[Ne]}),vertex:{module:O.particles,entryPoint:`vs`},fragment:{module:O.particles,entryPoint:`fs`,targets:[{format:Ae,blend:y}]},primitive:{topology:`triangle-list`}}),Ie=r.createRenderPipeline({label:`trace-markers`,layout:`auto`,vertex:{module:O.markers,entryPoint:`vs`},fragment:{module:O.markers,entryPoint:`fs`,targets:[{format:Ae,blend:{color:{srcFactor:`one`,dstFactor:`one-minus-src-alpha`,operation:`add`},alpha:{srcFactor:`one`,dstFactor:`one-minus-src-alpha`,operation:`add`}}}]},primitive:{topology:`triangle-list`}}),Le=r.createRenderPipeline({label:`trace-backdrop`,layout:`auto`,vertex:{module:O.backdrop,entryPoint:`vs`},fragment:{module:O.backdrop,entryPoint:`fs`,targets:[{format:Ae,blend:y}]},primitive:{topology:`triangle-list`}}),Re=[i,T,Ee,De,Oe,ke,E,D],ze=e=>r.createBindGroup({layout:e,entries:Re.map((e,t)=>({binding:t,resource:{buffer:e}}))}),Be=ze(Me),Ve=ze(Ne),He=r.createBindGroup({layout:Le.getBindGroupLayout(0),entries:[i,T,E].map((e,t)=>({binding:t,resource:{buffer:e}}))}),Ue=r.createBindGroup({layout:Ie.getBindGroupLayout(0),entries:[i,T,Ee].map((e,t)=>({binding:t,resource:{buffer:e}}))}),k=()=>n.simSeconds,We=[],A=null,Ge=[],j=[],M=-1,N=1,P=`time`,Ke=`trace`,F=`none`,qe=0,Je=0,I=0,Ye=!1,L=null,Xe=null,Ze=-1e9,Qe=-1e9,$e=-1e9,et=-1e9,R=-1,z=-1,tt=1,nt=0,rt=0,it={x:-.6,y:.8},B=null,V={x:0,y:0},at=0,ot=-1,st=1,H={x:0,y:0,z:1},ct=1.65,lt=g,U=[],ut=new Map,dt=new Map,W=[],ft=[],G=[],pt=0,K=null,q=null,J=0,Y=1,X=[],mt=null,ht=!1,gt=[],Z=0,_t=0,Q=!0;function $(){let e=n.canvasElement;return e.width>0&&e.height>0?e.width/e.height:16/9}function vt(e,t,n,r,i){let a=[];for(let o=0;o<e;o++){let s=e===1?0:r*Math.sqrt((o+.5)/e),c=o*ge+i;a.push({x:t+s*Math.cos(c),y:n+s*Math.sin(c)})}return a}function yt(e,t,n,r,i){let a=[],o=i*.866,s=Math.floor(r/o);for(let c=-s;c<=s;c++){let s=Math.abs(c)%2?i/2:0,l=Math.ceil(n/i)+1;for(let u=-l;u<=l;u++){let l=e+u*i+s+(b(`hx${u}:${c}`)-.5)*.18*i,d=t+c*o+(b(`hy${u}:${c}`)-.5)*.18*i,f=Math.hypot((l-e)/n,(d-t)/r);f<=1&&a.push({x:l,y:d,d:f,a:Math.atan2(d-t,l-e)})}}return a.sort((e,t)=>e.d-t.d||e.a-t.a)}function bt(e,t){let n=he*t,r=[];for(let i=e-t*1.7;i>=n*.55;i-=n){let e=Math.floor(2*Math.PI*i/n);if(e<4)break;r.push({rr:i,slots:e})}return r.length||r.push({rr:0,slots:1}),r}function xt(e,t,n,r,i,a=!1){let o=t.map(()=>new Set),s=[],c=(e,i,a)=>{o[i].add(a);let c=a/t[i].slots*2*Math.PI;s.push({i:e,x:n+t[i].rr*Math.sin(c),y:r+t[i].rr*Math.cos(c)})};for(let n of e){let e=i(n),r=!1;for(let i=0;i<t.length&&!r;i++){let a=t[i].slots,s=Math.round(e*a)%a;for(let e of[0,1,-1,2,-2]){let t=((s+e)%a+a)%a;if(!o[i].has(t)){c(n,i,t),r=!0;break}}}for(let i=0;i<t.length&&!r&&!a;i++){let a=t[i].slots,s=Math.round(e*a)%a;for(let e=0;e<a&&!r;e++)for(let t of[1,-1]){let l=((s+t*e)%a+a)%a;if(!o[i].has(l)){c(n,i,l),r=!0;break}}}}return s}function St(e,t){return e.length<=t?e:t<=1?[e[e.length-1]]:Array.from({length:t},(n,r)=>e[Math.round(r*(e.length-1)/(t-1))])}function Ct(){let t=$();_t=t;let{y:i,halfH:a}=oe(t);U=[],ut.clear(),dt.clear(),Ce.fill(0),we.fill(0),Te.fill(0);let o=We.slice(0,h),s=o.map(e=>Date.parse(e.createdAt));{let e=i+a,r=i-a,o=Math.max(1,n.canvasElement.clientWidth||n.canvasElement.width),s=pt>0?pt/o*2-1:-.86,c=Math.max(-.92,s),l=.94;for(let t of j)t.y1>r&&t.y0<e&&t.y1-t.y0>.5&&t.x0>0&&(l=Math.min(l,t.x0-.05));l-c<.6&&(l=.94),M=c*t,N=l*t}let c=e=>e.laneLabel??e.type,d=new Map,p=new Map;for(let e of o){let t=c(e),n=p.get(t);if(n||(n=new Set,p.set(t,n)),n.add(e.type),d.has(t))continue;let r=le.get(e.type)??-1;d.set(t,e.lane===void 0?10+(r>=0?r:20):-e.lane)}W=[...d.entries()].sort((e,t)=>e[1]-t[1]).map(([e])=>e).slice(0,ue);let m=new Map(W.map((e,t)=>[e,t])),g=Math.max(1,W.length),v=i+a*.9,y=i-a*.9;{let e=M/t,n=N/t,r=v,a=y;for(let t of j)Math.min(t.x1,n)-Math.max(t.x0,e)<.5*(n-e)||((t.y0+t.y1)/2>i?r=Math.min(r,t.y0-.06):a=Math.max(a,t.y1+.06));r-a>.22&&(v=r,y=a)}ft=W.map(e=>{let t=p.get(e);return t&&t.size===1?se([...t][0]):[.5,.82,.84]}),G=W.map(()=>0);for(let e of o){let t=m.get(c(e));t!==void 0&&G[t]++}let de=[...o.keys()].sort((e,t)=>(s[e]||0)-(s[t]||0)),ge=new Map;for(let e of de){let t=c(o[e]),n=ge.get(t);n||(n=[],ge.set(t,n)),n.push(e)}let x=e=>ge.get(e)??[];ht=P===`day`||P===`week`;let xe=e=>Number.isFinite(s[e])?P===`week`?be(s[e]):ye(s[e]):b(o[e].id);X=[],q=null,gt=[];let Se=K===null?void 0:m.get(K),S=(e,t,n,r,i)=>U.push({id:o[e].id,x:t,y:n,size:r,kind:`answer`,depth:0,lane:i}),C=L?o.findIndex(e=>e.id===L):-1,w=(e,t)=>C>=0&&e.length&&!e.includes(C)&&t.includes(C)?[...e.slice(0,-1),C]:e;if(Se!==void 0&&K!==null){let e=x(K),n=e.length,r=v-(t<1?.27:.13),i=(M+N)/2,a=(r+y)/2,o=(N-M)/2,c=(r-y)/2,l=ft[Se];if(ht&&t>=1){let t=Math.min(o,c),r=Math.min(fe*1.05,Math.max(pe,.08*t)),u=bt(t,r),d=Math.max(1,u.reduce((e,t)=>e+t.slots,0));Y=Math.max(1,Math.ceil(n/d)),J=Math.min(J,Y-1);let f=n-J*d,p=w(e.slice(Math.max(0,f-d),f),e).sort((e,t)=>(s[e]||0)-(s[t]||0)),m=p.map(e=>s[e]).filter(Number.isFinite),h=m.length?Math.min(...m):0,g=(m.length?Math.max(...m):0)-h,_=.94,v=new Map(p.map((e,t)=>[e,t])),ee=e=>{let t=s[e];return!Number.isFinite(t)||g<=0?(v.get(e)??-1)/Math.max(1,p.length)*_:(t-h)/g*_};for(let e of xt(p,u,i,a,ee))S(e.i,e.x,e.y,r,K);X.push({key:K,x:i,y:a,rx:t,ry:t,cell:2*t,color:l,count:n,shown:p.length});let te=t+r*1.4,ne=g<1296e5;for(let e of[0,.25,.5,.75]){let t=e*2*Math.PI,n=new Date(h+e/_*g),r=g<=0?``:ne?n.toLocaleTimeString([],{hour:`numeric`,minute:`2-digit`}):n.toLocaleDateString([],{month:`short`,day:`numeric`});r&&!gt.some(e=>e.label===r)&&gt.push({x:i+te*Math.sin(t),y:a+te*Math.cos(t),label:r})}}else{let r=Math.min(me,Math.max(t<1?.026:pe,.09*Math.min(o,c))),s=yt(i,a,o-r*1.5,c-r*1.5,he*r),u=Math.max(1,s.length);Y=Math.max(1,Math.ceil(n/u)),J=Math.min(J,Y-1);let d=w([...e].reverse().slice(J*u,J*u+u),e);d.forEach((e,t)=>S(e,s[t].x,s[t].y,r,K)),X.push({key:K,x:i,y:a,rx:o,ry:c,cell:2*o,color:l,count:n,shown:d.length})}let u=e.map(e=>s[e]).filter(Number.isFinite);q={key:K,count:n,color:l,from:u.length?Math.min(...u):0,to:u.length?Math.max(...u):0,top:v,x:i,page:J,pages:Y,shown:X[0].shown}}else{J=0,Y=1;let e=N-M,n=v-y,r=t<1?.12:_e,i=t<1?.2:.3,a={rows:g,cols:1,R:0};for(let t=1;t<=g;t++){let o=Math.ceil(g/t);if(e/o<i&&t<g)continue;let s=Math.min(e/o*.5*.86,(n/t-r)*.5*.9);s>a.R&&(a={rows:t,cols:o,R:s})}let o=Math.max(.035,Math.min(a.R,t<1?.3:.42)),s=e/a.cols,c=Math.min(n/a.rows,2*o/.9+r),l=(v+y)/2+c*a.rows/2,u=Math.max(1,...G);W.forEach((t,n)=>{let i=Math.floor(n/a.cols),d=Math.min(a.cols,W.length-i*a.cols),f=n%a.cols,p=M+(e-d*s)/2+(f+.5)*s,m=l-i*c-(c-r)/2,h=o*(.76+.24*Math.sqrt(G[n]/u)),g=Math.min(fe,Math.max(pe,h*.24)),_=x(t),v=0;if(ht){let e=bt(h,g),n=e.reduce((e,t)=>e+t.slots,0),r=xt(w(St(_,n),_),e,p,m,xe,!0);for(let e of r)S(e.i,e.x,e.y,g,t);v=r.length}else{let e=he*g,n=h-g*1.6,r=Math.max(1,Math.floor(Math.PI*n*n/(e*e)*.86)),i=w([..._].reverse().slice(0,r),_);vt(i.length,p,m,n,b(t)*6.283).forEach((e,n)=>S(i[n],e.x,e.y,g,t)),v=i.length}X.push({key:t,x:p,y:m,rx:h,ry:h,cell:s,color:ft[n],count:G[n],shown:v})})}wt();let T=new Map(U.map(e=>[e.id,e])),E=L?T.get(L):void 0,D=new Map,Oe=new Set;if(A&&E){for(let e of A.nodes)e.id!==E.id&&Oe.add(e.id);let n=A.nodes.filter(e=>e.id!==E.id&&!T.has(e.id)).slice(0,Math.min(_,l-U.length)),r=new Map;for(let e of n){let t=Math.max(1,e.depth);r.set(t,[...r.get(t)??[],e]),D.set(e.id,ce(e.path[e.path.length-1]?.link_type??`touched`))}let i=[...r.keys()].sort((e,t)=>e-t),a=he*fe,o=Math.max(E.size*3.2,.11),s=-.96*t,c=.96*t;for(let e of i){let t=r.get(e),n=0;for(;n<t.length;){let r=Math.max(6,Math.floor(2*Math.PI*o/a)),i=t.slice(n,n+r),l=2*Math.PI/r;i.forEach((t,n)=>{let r=Math.PI/2+(n-(i.length-1)/2)*l,a=Math.min(c,Math.max(s,E.x+o*Math.cos(r))),u=Math.min(.94,Math.max(-.94,E.y+o*Math.sin(r))),d={id:t.id,x:a,y:u,size:fe,kind:`walk`,depth:e};U.push(d),T.set(t.id,d)}),n+=r,o+=a}o+=a*.35}let d=new Map(A.nodes.map(e=>[e.id,e.depth])),f=e=>e===E.id?0:d.get(e)??99,p=new Set;Z=0;for(let t of A.nodes)for(let n of t.path){let t=`${n.source_id}|${n.link_type}|${n.target_id}`;if(p.has(t)||Z>=u)continue;p.add(t);let r=T.get(n.source_id),i=T.get(n.target_id);if(!r||!i)continue;let[a,o]=f(r.id)>=f(i.id)?[r,i]:[i,r],s=e(n.link_type);we.set([a.x,a.y,o.x,o.y,+!!s,s?1:.5,.15+Math.max(0,f(a.id)-1)*.3,.14,...ce(n.link_type),0],Z*ae),Z++}}else Z=0;Ge.forEach((e,t)=>{if(Z>=u)return;let n=T.get(e.source),r=T.get(e.target);if(!n||!r||n.kind!==`answer`||r.kind!==`answer`||n.id===r.id)return;let[i,a]=n.x<=r.x?[n,r]:[r,n];we.set([i.x,i.y,a.x,a.y,1,1,1.5+t*.02,i.lane===a.lane?.3:.18,...ce(e.type),1],Z*ae),Z++}),lt=Math.max(1,Math.floor(f/(o.length+_)));for(let e=0;e<U.length;e++){let t=U[e];ut.set(t.id,t),dt.set(t.id,e)}let ke=new Map(We.map(e=>[e.id,e]));U.slice(0,l).forEach((e,t)=>{let n=ke.get(e.id),[r,i,a]=n?se(n.type):D.get(e.id)??[1,.8,.45],o=n?Math.min(1,Math.max(0,n.retention)):.85,s=ve[n?.type??``]??0,c=(e.kind===`answer`?ee:te)|(n?.future?ie:0)|(e.id===L?ne:0)|(e.kind===`answer`&&Oe.has(e.id)?re:0)|s<<8;Ce.set([e.x,e.y,e.size,o,r,i,a,c],t*8)}),r.queue.writeBuffer(Ee,0,Ce),r.queue.writeBuffer(De,0,we),Q=!1}function wt(){Te.fill(0),X.slice(0,de).forEach((e,t)=>{Te.set([e.x,e.y,e.rx,e.ry,e.color[0],e.color[1],e.color[2],+(e.key===mt&&!q)],t*8)}),r.queue.writeBuffer(E,0,Te)}function Tt(){let e=$();(Q||Math.abs(e-_t)>.001)&&Ct();let t=n.simSeconds,i=ot<0?0:Math.min(.25,Math.max(0,t-ot));ot=t,st=Math.min(8,Math.max(1,Math.ceil(i/(1/30))));let a=i/st,o=k(),s=L?dt.get(L)??-1:-1,c=Xe?dt.get(Xe)??-1:-1,u=s>=0?U[s]:null,d=u?(()=>{let[t,n]=e<1?[0,.18]:[-.3,.02];return{x:u.x-t*e/ct,y:u.y-n/ct,z:ct}})():{x:0,y:0,z:1},p=1-Math.exp(-i*3.2);H.x+=(d.x-H.x)*p,H.y+=(d.y-H.y)*p,H.z+=(d.z-H.z)*p,performance.now()-at>60&&(V={x:V.x*.85,y:V.y*.85});let m=oe(e);x.set([e,Math.min(l,U.length),Z,m.y],0),x.set([s,o-Qe,o-$e,o-Ze],4),x.set([c,.9*e,o-et,a],8),x.set([u?.x??0,u?.y??0,it.x*e,it.y],12),x.set([(B?.x??0)*e/H.z+H.x,(B?.y??0)/H.z+H.y,V.x/H.z,V.y/H.z],16),x.set([R>=0?o-R:-1,z>=0?o-z:-1,tt,m.halfH],20),x.set([nt,rt,+(s>=0),+!!B],24),x.set([-99,f,lt,g],28);let h=c>=0?U[c]:null;x.set([h?.x??0,h?.y??0,Math.hypot(V.x,V.y),0],32);let[_,v,ee]=Se[Ke],te=F===`holding`&&(I===0||o<I);F===`holding`&&I>0&&o>=I&&(F=`released`),x.set([xe[Ke],Je,+!!te,qe],36);let ne=n.canvasElement,re=ne.clientWidth>0?ne.width/ne.clientWidth:1;x.set([Math.min(X.length,de),+!!ht,+!!q,ht?P===`week`?7:24:0],72),x.set([fe,re,M,N],76);for(let e=0;e<S;e++){let t=j[e];x.set(t?[t.x0,t.y0,t.x1,t.y1]:[0,0,0,0],56+e*4)}x.set([..._,0],40),x.set([...v,0],44),x.set([...ee,0],48),x.set([H.x,H.y,H.z,0],52),r.queue.writeBuffer(T,0,x)}return{setAnswer(e,t,r){We=e,L=null,A=null,R=-1,z=-1,r&&(it=r),Ze=k(),nt++,F===`pending`?(Je=1,F=`holding`,I=e.length?k()+.15:0):F===`holding`?(Je=2,I=k()+.15):Ye?(Je=2,e.length&&(Ye=!1)):Je=0,Q=!0,n.requestRender()},continueNext(){Ye=!0},beginHandoff(e,n){let i=Math.min(t,n);r.queue.writeBuffer(D,0,e.subarray(0,i*8)),qe=i,F=`pending`},setSelected(e){e!==L&&(L=e,A=null,R=-1,z=-1,Qe=k(),Q=!0)},setWalk(e){A=e,$e=k(),rt++,Q=!0},setLinks(e){Ge=e,Q=!0},setNow(){Q=!0},setStory(e){Ke=e},setAxis(e){e!==P&&(P=e,Q=!0)},setHover(e){e!==Xe&&(Xe=e,et=k())},setVerify(e){e===`idle`?(R=-1,z=-1):e===`running`?(R=k(),z=-1):(R=-1,z=k(),tt=+(e===`ok`))},setCursor(e){let t=performance.now();if(e&&B){let n=Math.max(.008,(t-at)/1e3),r=$(),i=(e.x-B.x)*r/n,a=(e.y-B.y)/n;V={x:V.x*.5+i*.5,y:V.y*.5+a*.5}}else V={x:0,y:0};B=e,at=t},pickAt(e,t){let r=e*$()/H.z+H.x,i=t/H.z+H.y,a=n.canvasElement,o=2/Math.max(1,a.clientHeight||a.height)/H.z,s=null,c=1/0;for(let e of U){let t=Math.hypot(r-e.x,i-e.y);t<Math.max(e.size*1.25,16*o)+(e.id===Xe?10:0)*o&&t<c&&(s=e,c=t)}return s},ndcOf(e){let t=ut.get(e);return t?{x:(t.x-H.x)*H.z/$(),y:(t.y-H.y)*H.z}:null},setFocusLane(e){e!==K&&(K=e,J=0,Q=!0,n.requestRender())},setPage(e){let t=Math.max(0,Math.floor(e));t!==J&&(J=t,Q=!0,n.requestRender())},setHoverLane(e){e!==mt&&(mt=e,wt())},zoom:()=>q?{...q,top:(q.top-H.y)*H.z,x:(q.x-H.x)*H.z/$()}:null,laneAt(e,t){if(q||!X.length)return null;let n=e*$()/H.z+H.x,r=t/H.z+H.y;for(let e of X)if(Math.hypot((n-e.x)/e.rx,(r-e.y)/e.ry)<=1.12)return e.key;return null},lanes(){if(q)return[];let e=$();return X.map(t=>({label:t.key,x:(t.x-H.x)*H.z/e,y:(t.y-H.y)*H.z,r:t.ry*H.z,w:t.cell*H.z/e,count:t.count,shown:t.shown,color:t.color}))},setInset(e){Math.abs(e-pt)<1||(pt=e,Q=!0)},setQuiet(e){let t=e.slice(0,S);t.length===j.length&&t.every((e,t)=>Math.abs(e.x0-j[t].x0)+Math.abs(e.y0-j[t].y0)+Math.abs(e.x1-j[t].x1)+Math.abs(e.y1-j[t].y1)<.01)||(j=t,Q=!0)},timeTicks(){let e=$(),t=-.86;return!q||!gt.length?{ticks:[],floorY:t}:{ticks:gt.map(t=>({x:(t.x-H.x)*H.z/e,y:(t.y-H.y)*H.z,label:t.label})),floorY:t}},highRefresh:!0,compute(e){Tt();let t=e.beginComputePass({label:`trace-sim`});t.setPipeline(Pe),t.setBindGroup(0,Be);for(let e=0;e<st;e++)t.dispatchWorkgroups(Math.ceil(m/256));t.end()},render(e){e.setPipeline(Le),e.setBindGroup(0,He),e.draw(3),e.setPipeline(Fe),e.setBindGroup(0,Ve),e.draw(6,m);let t=Math.min(l,U.length);t>0&&(e.setPipeline(Ie),e.setBindGroup(0,Ue),e.draw(6,t))},dispose(){for(let e of[T,Ee,De,E,D,Oe,ke])e.destroy()}}}export{ce as n,se as r,Ce as t};