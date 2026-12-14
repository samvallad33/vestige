import{t as e}from"../chunks/CDgd5tys.js";import"../chunks/gIMPt_x2.js";import{$ as t,A as n,E as r,F as i,G as a,I as o,M as s,O as c,R as l,T as u,X as d,Z as f,_ as p,a as m,at as h,et as g,g as _,h as v,j as y,k as b,lt as x,m as S,n as C,nt as w,ot as T,pt as E,r as D,rt as O,st as k,tt as A,ut as j,v as M,w as N,y as P}from"../chunks/C30ycVZ-.js";import{n as F}from"../chunks/aDImSZPl.js";import{n as I,r as L,t as R}from"../chunks/hprZn-qa.js";import{t as ee}from"../chunks/LFT8jJ6w.js";import{t as te}from"../chunks/CyjFx0ig.js";import{o as z}from"../chunks/CtNheW5q.js";import{t as B}from"../chunks/xQUVof-l.js";var V=E({load:()=>H}),H=({url:t})=>e(`/duplicates`,t);function U(e){return e>=.92?`near-identical`:e>=.8?`strong`:`weak`}function W(e){let t=U(e);return t===`near-identical`?`var(--color-decay)`:t===`strong`?`var(--color-warning)`:`#fde047`}function ne(e){let t=U(e);return t===`near-identical`?`Near-identical`:t===`strong`?`Strong match`:`Weak match`}function re(e){return e>.7?`#10b981`:e>.4?`#f59e0b`:`#ef4444`}function ie(e){if(!e||e.length===0)return null;let t=e[0],n=Number.isFinite(t.retention)?t.retention:-1/0;for(let r=1;r<e.length;r++){let i=e[r],a=Number.isFinite(i.retention)?i.retention:-1/0;a>n&&(t=i,n=a)}return t}function G(e){return e.map(e=>e.id).slice().sort().join(`|`)}function ae(e,t=80){if(!e)return``;let n=e.trim().replace(/\s+/g,` `);return n.length<=t?n:n.slice(0,t)+`…`}function oe(e){if(!e||typeof e!=`string`)return``;let t=new Date(e);return Number.isNaN(t.getTime())?``:t.toLocaleDateString(void 0,{year:`numeric`,month:`short`,day:`numeric`})}function se(e,t=4){return Array.isArray(e)?e.slice(0,t):[]}function ce(e){let t=e.diff?.invalidatedIds?.length??Math.max(0,e.memberIds.length-1),n=typeof e.confidence==`number`?e.confidence:Number.parseFloat(e.confidence),r=Number.isFinite(n)?`${Math.round(n*100)}%`:`unknown`,i=t===1?`memory`:`memories`;return`Keeps ${e.survivorId.slice(0,8)}, folds ${t} ${i} into it. Matcher: ${e.classification} at ${r}. Reversible with dedup undo.`}var le=s(`<span class="flex-shrink-0 rounded-full border border-warning/50 bg-warning/10 px-3 py-1 text-xs font-medium text-warning">REVIEW REQUIRED · NOT SAFE TO MERGE</span>`),ue=s(`<span> </span>`),de=s(`<span class="rounded bg-recall/15 px-1.5 py-0.5 text-[10px] font-medium text-recall">WINNER</span>`),fe=s(`<span class="rounded bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-muted"> </span>`),pe=s(`<div class="text-[11px] text-muted"> </div>`),me=s(`<div><span class="mt-1.5 h-2 w-2 flex-shrink-0 rounded-full"></span> <div class="flex-1 min-w-0 space-y-1.5"><div class="flex flex-wrap items-center gap-1.5"><span class="text-xs text-dim"> </span> <!> <!></div> <p> </p> <!></div> <div class="flex flex-shrink-0 flex-col items-end gap-1"><div class="h-1.5 w-12 overflow-hidden rounded-full bg-deep"><div class="h-full rounded-full"></div></div> <span class="text-[11px] text-muted"> </span></div></div>`),he=s(`<div class="rounded-xl border border-warning/20 bg-warning/5 p-3 text-xs text-dim"> </div>`),ge=s(`<div class="rounded-xl border border-synapse/25 bg-synapse/5 p-3 text-xs"><div class="font-mono text-[11px] uppercase tracking-[0.18em] text-synapse-glow">Merge preview · nothing written yet</div> <div class="mt-1 text-text"> </div> <div class="mt-1 text-muted"> </div> <div class="mt-2 max-h-24 overflow-hidden text-muted"> </div> <div class="mt-3 flex flex-wrap items-center gap-2"><button type="button" class="rounded-lg bg-synapse/25 px-3 py-1.5 text-xs font-medium text-synapse-glow transition hover:bg-synapse/35 disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60"> </button> <button type="button" class="rounded-lg bg-white/[0.04] px-3 py-1.5 text-xs text-dim transition hover:bg-white/[0.08] hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60">Cancel</button></div></div>`),_e=s(`<div class="rounded-xl border border-consolidated/25 bg-consolidated/5 p-3 text-xs text-text"> <span class="font-mono"> </span>.</div>`),ve=s(`<div class="rounded-xl border border-decay/25 bg-decay/5 p-3 text-xs text-decay" role="alert"> </div>`),ye=s(`<div class="glass-panel rounded-2xl p-5 space-y-4 transition-all duration-300 hover:border-synapse/20"><div class="flex items-start justify-between gap-4"><div class="flex-1 min-w-0 space-y-1.5"><div class="flex items-center gap-3"><span class="text-sm font-semibold"> </span> <span class="text-xs text-dim"> </span> <span class="text-xs text-muted"> </span></div> <div class="h-2 w-full overflow-hidden rounded-full bg-deep/60" role="progressbar" aria-label="Cosine similarity" aria-valuemin="0" aria-valuemax="100"><div class="h-full rounded-full transition-all duration-500"></div></div></div> <!></div> <div class="space-y-2"><!> <!></div> <!> <!> <!> <div class="flex flex-wrap items-center gap-2 pt-1"><button type="button"> </button> <button type="button" class="rounded-lg bg-dream/20 px-3 py-1.5 text-xs font-medium text-dream-glow transition hover:bg-dream/30 focus:outline-none focus-visible:ring-2 focus-visible:ring-dream-glow/60"> </button> <button type="button" aria-label="Dismiss cluster for this session" class="ml-auto rounded-lg bg-white/[0.04] px-3 py-1.5 text-xs text-dim transition hover:bg-white/[0.08] hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60">Dismiss cluster</button></div></div>`);function be(e,i){k(i,!0);let s=m(i,`oversized`,3,!1),v=O(null),S=O(!1),C=O(!1),E=O(null),D=O(null),A=h(()=>!s()&&!!i.onPlan&&!!i.onApply&&!l(D));async function P(){if(i.onPlan&&!l(S)){w(S,!0),w(E,null);try{w(v,await i.onPlan(i.memories.map(e=>e.id)),!0)}catch(e){w(E,e instanceof Error?e.message:`Could not plan the merge`,!0)}finally{w(S,!1)}}}async function I(){if(i.onApply&&l(v)&&!l(C)){w(C,!0),w(E,null);try{w(D,await i.onApply(l(v).planId),!0),i.onMerged?.(l(D))}catch(e){w(E,e instanceof Error?e.message:`Could not apply the merge`,!0)}finally{w(C,!1)}}}let L=O(!1),R=h(()=>ie(i.memories)),ee=h(()=>{if(i.memories.length<=12)return i.memories;let e=i.memories.filter(e=>e.id!==l(R)?.id);return l(R)?[l(R),...e.slice(0,11)]:e.slice(0,12)}),te=h(()=>i.memories.length-l(ee).length);var z=y(),B=f(z),V=e=>{var f=ye(),m=d(f),y=d(m),T=d(y),O=d(T),k=t(O),z=g(O,2),B=t(z,!0),V=g(z,2),H=t(V);j(T);var U=g(T,2),ie=t(U);j(y);var G=g(y,2),be=e=>{var t=le();n(e,t)},K=e=>{var r=ue(),o=t(r);a(()=>{M(r,1,`flex-shrink-0 rounded-full border px-3 py-1 text-xs font-medium ${i.suggestedAction===`merge`?`border-recall/40 bg-recall/10 text-recall`:`border-dream-glow/40 bg-dream/10 text-dream-glow`}`),b(o,`Classification: ${i.suggestedAction===`merge`?`merge candidate`:`review`}`)}),n(e,r)};c(G,e=>{s()?e(be):e(K,-1)}),j(m);var q=g(m,2),J=d(q);N(J,17,()=>l(ee),e=>e.id,(e,r)=>{var i=me(),o=d(i),s=g(o,2),f=d(s),m=d(f),v=t(m,!0),y=g(m,2),x=e=>{var t=de();n(e,t)};c(y,e=>{l(r).id===l(R).id&&e(x)});var S=g(y,2);N(S,17,()=>se(l(r).tags,4),u,(e,r)=>{var i=fe(),o=t(i,!0);a(()=>b(o,l(r))),n(e,i)}),j(f);var C=g(f,2),w=t(C,!0),T=g(C,2),E=e=>{var i=pe(),o=t(i,!0);a(e=>b(o,e),[()=>oe(l(r).createdAt)]),n(e,i)},D=h(()=>oe(l(r).createdAt));c(T,e=>{l(D)&&e(E)}),j(s);var O=g(s,2),k=d(O),A=t(k),P=g(k,2),I=t(P);j(O),j(i),a((e,t,n)=>{M(i,1,`group flex items-start gap-3 rounded-xl border border-synapse/5 bg-white/[0.02] p-3 transition-all duration-200 hover:border-synapse/20 hover:bg-white/[0.04] ${l(r).id===l(R).id?`ring-1 ring-recall/30`:``}`),p(o,`background: ${(F[l(r).nodeType]||`#8B95A5`)??``}`),_(o,`title`,l(r).nodeType),b(v,l(r).nodeType),M(C,1,`text-sm text-text leading-relaxed ${l(L)?`whitespace-pre-wrap`:``}`),b(w,e),p(A,`width: ${l(r).retention*100}%; background: ${t??``}`),b(I,`${n??``}%`)},[()=>l(L)?l(r).content:ae(l(r).content),()=>re(l(r).retention),()=>(l(r).retention*100).toFixed(0)]),n(e,i)});var Y=g(J,2),xe=e=>{var r=he(),i=t(r);a(()=>b(i,`+${l(te)??``} linked candidates — oversized similarity component. Members
					chain through pairwise similarity; distant members may be unrelated. Raise
					the threshold to split it.`)),n(e,r)};c(Y,e=>{l(te)>0&&e(xe)}),j(q);var Se=g(q,2),Ce=e=>{var r=ge(),i=g(d(r),2),s=t(i,!0),c=g(i,2),u=t(c,!0),f=g(c,2),p=t(f),m=g(f,2),h=d(m),_=t(h,!0),y=g(h,2);j(m),j(r),a((e,t)=>{b(s,e),b(u,l(v).explanation),b(p,`Result: ${t??``}`),h.disabled=l(C),b(_,l(C)?`Applying…`:`Apply merge`),y.disabled=l(C)},[()=>ce(l(v)),()=>ae(l(v).diff.resultContent,240)]),o(`click`,h,I),o(`click`,y,()=>w(v,null)),n(e,r)};c(Se,e=>{l(v)&&!l(D)&&e(Ce)});var we=g(Se,2),Te=e=>{var r=_e(),i=d(r),o=g(i),s=t(o,!0);x(),j(r),a(e=>{b(i,`Merged into ${e??``}. Reversible: run dedup undo with
				operation id `),b(s,l(D).operationId)},[()=>l(D).survivorId.slice(0,8)]),n(e,r)};c(we,e=>{l(D)&&e(Te)});var Ee=g(we,2),De=e=>{var r=ve(),i=t(r,!0);a(()=>b(i,l(E))),n(e,r)};c(Ee,e=>{l(E)&&e(De)});var X=g(Ee,2),Z=d(X),Oe=t(Z,!0),Q=g(Z,2),ke=t(Q,!0),$=g(Q,2);j(X),j(f),a((e,t,n,a,o,c,u)=>{p(O,`color: ${e??``}`),b(k,`${t??``}%`),b(B,n),b(H,`· ${i.memories.length??``} memories`),_(U,`aria-valuenow`,a),p(ie,`width: ${o??``}%; background: ${c??``}; box-shadow: 0 0 12px ${u??``}66`),Z.disabled=!l(A)||l(S)||!!l(v),_(Z,`aria-disabled`,!l(A)),_(Z,`aria-label`,s()?`Merge is not safe for an oversized component`:`Preview a reversible merge`),M(Z,1,r(l(A)?`rounded-lg bg-synapse/20 px-3 py-1.5 text-xs font-medium text-synapse-glow transition hover:bg-synapse/30 disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60`:`cursor-not-allowed rounded-lg bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-muted/60`)),_(Z,`title`,s()?`Oversized similarity component: members chain through pairwise similarity, so a merge could fold unrelated memories together`:`Preview first; nothing is written until you apply`),b(Oe,s()?`Merge unsafe here`:l(S)?`Planning…`:`Preview merge`),_(Q,`aria-expanded`,l(L)),b(ke,l(L)?`Collapse`:`Review`)},[()=>W(i.similarity),()=>(i.similarity*100).toFixed(1),()=>ne(i.similarity),()=>Math.round(i.similarity*100),()=>(i.similarity*100).toFixed(1),()=>W(i.similarity),()=>W(i.similarity)]),o(`click`,Z,P),o(`click`,Q,()=>w(L,!l(L))),o(`click`,$,function(...e){i.onDismiss?.apply(this,e)}),n(e,f)};c(B,e=>{i.memories.length>0&&l(R)&&e(V)}),n(e,z),T()}i([`click`]);var K=`rgba16float`,q=512,J=512,Y=16,xe=16,Se=`
const QUAD = array<vec2f, 6>(
	vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
	vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
);
`,Ce=`
struct Params {
	frame: f32, loop_phase: f32, node_count: f32, edge_count: f32,
	path_count: f32, pulse: f32, viewport_w: f32, viewport_h: f32,
	brightness: f32, demo_id: f32, time: f32, capture_mode: f32,
	live_kind: f32, live_frame: f32, live_energy: f32, projection_days: f32,
};

struct FieldOpts {
	intensity_wx_wy_hw: vec4f,
	hh_floor_soft_pad: vec4f,
};

struct FusionCell {
	pos_retention: vec4f,
	cluster_meta: vec4f,
	visual_meta: vec4f,
	ids: vec4f,
};

struct FusionNeck {
	a: vec4f,
	b: vec4f,
	signals: vec4f,
	ids: vec4f,
};

${Se}

fn well_factor(opts: FieldOpts, ndc: vec2f) -> f32 {
	let hw = opts.intensity_wx_wy_hw.w;
	if (hw <= 0.0) { return 1.0; }
	let center = opts.intensity_wx_wy_hw.yz;
	let hh = opts.hh_floor_soft_pad.x;
	let floor_v = opts.hh_floor_soft_pad.y;
	let soft = max(0.02, opts.hh_floor_soft_pad.z);
	let d = abs(ndc - center) - vec2f(hw, hh);
	let sd = length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0);
	return mix(floor_v, 1.0, smoothstep(-soft, 0.0, sd));
}
`,we=`
${Ce}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<FusionCell>;
@group(0) @binding(2) var<storage, read> necks: array<FusionNeck>;
@group(0) @binding(5) var<uniform> opts: FieldOpts;

struct VSOut {
	@builtin(position) clip: vec4f,
	@location(0) uv: vec2f,
	@location(1) @interpolate(flat) misc: vec4f,
	@location(2) @interpolate(flat) home: vec2f,
};

fn similarity_neck(similarity: f32) -> f32 {
	return smoothstep(0.78, 0.98, similarity);
}

fn field_dim(ndc: vec2f) -> f32 {
	return clamp(opts.intensity_wx_wy_hw.x, 0.0, 1.0) * well_factor(opts, ndc);
}

@vertex
fn vs_splat(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
	var out: VSOut;
	let corner = QUAD[vi];
	let cell_count = u32(params.node_count);
	if (ii < cell_count) {
		let c = cells[ii];
		let radius = c.visual_meta.z * (1.0 + 0.045 * sin(params.time * 2.0 + c.cluster_meta.w * 6.28318));
		out.clip = vec4f(c.pos_retention.xy + corner * radius, 0.0, 1.0);
		out.uv = corner;
		out.misc = vec4f(c.pos_retention.z, c.cluster_meta.x, c.visual_meta.x, c.visual_meta.y);
		out.home = c.pos_retention.xy;
	} else {
		let n = necks[ii - cell_count];
		let a = n.a.xy;
		let b = n.b.xy;
		let center = (a + b) * 0.5;
		let dir = normalize(b - a + vec2f(0.0001, 0.0001));
		let normal = vec2f(-dir.y, dir.x);
		let fused = similarity_neck(n.signals.x);
		let thickness = 0.035 + fused * 0.085 + n.signals.z * 0.025;
		out.clip = vec4f(center + dir * corner.x * distance(a, b) * 0.5 + normal * corner.y * thickness, 0.0, 1.0);
		out.uv = vec2f(corner.x, corner.y / max(0.001, thickness));
		out.misc = vec4f(n.signals.x, fused, n.signals.z, n.signals.w);
		out.home = center;
	}
	return out;
}

@fragment
fn fs_splat(frag: VSOut) -> @location(0) vec4f {
	let d = length(frag.uv);
	if (abs(frag.uv.y) <= 1.0 && d > 1.0) { discard; }
	let retention = clamp(frag.misc.x, 0.0, 1.0);
	let similarity = clamp(frag.misc.y, 0.0, 1.0);
	let mismatch = clamp(frag.misc.z, 0.0, 1.0);
	let cell_body = exp(-d * d * 3.15) * (0.38 + retention * 0.62) * (0.5 + similarity * 0.58);
	let cell_rim = smoothstep(0.24, 0.02, abs(d - (0.58 + retention * 0.16))) * (0.2 + similarity * 0.55);
	let neck_body = exp(-frag.uv.y * frag.uv.y * 4.0) * smoothstep(1.05, 0.82, abs(frag.uv.x)) * (0.35 + similarity * 0.9);
	let density = max(cell_body + cell_rim, neck_body * (0.4 + similarity));
	return vec4f(density, density * (0.35 + retention * 0.65), mismatch * (0.18 + frag.misc.w * 0.12), 1.0);
}

@vertex
fn vs_cell(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
	var out: VSOut;
	let c = cells[ii];
	let corner = QUAD[vi];
	let winner = c.pos_retention.w;
	out.clip = vec4f(c.pos_retention.xy + corner * c.visual_meta.z * (0.46 + winner * 0.18), 0.0, 1.0);
	out.uv = corner;
	out.misc = vec4f(c.pos_retention.z, c.cluster_meta.x, c.visual_meta.x, winner);
	out.home = c.pos_retention.xy;
	return out;
}

@fragment
fn fs_cell(frag: VSOut) -> @location(0) vec4f {
	let d = length(frag.uv);
	if (d > 1.0) { discard; }
	let retention = clamp(frag.misc.x, 0.0, 1.0);
	let similarity = clamp(frag.misc.y, 0.0, 1.0);
	let mismatch = clamp(frag.misc.z, 0.0, 1.0);
	let core = mix(vec3f(0.54, 0.29, 0.09), mix(vec3f(0.16, 0.95, 0.66), vec3f(0.91, 1.0, 0.72), retention), retention);
	let rim = smoothstep(0.98, 0.72, d) * (1.0 - smoothstep(0.72, 0.22, d));
	let body = exp(-d * d * 3.2) * (0.20 + retention * 0.44 + frag.misc.w * 0.16);
	let mismatch_ring = smoothstep(0.16, 0.0, abs(d - 0.80)) * mismatch;
	let color = core * body + vec3f(0.96, 0.945, 0.815) * rim * (0.16 + similarity * 0.52) + vec3f(1.0, 0.69, 0.08) * mismatch_ring * 0.34;
	return vec4f(color * field_dim(frag.home), 1.0);
}

@vertex
fn vs_neck(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
	var out: VSOut;
	let n = necks[ii];
	let a = n.a.xy;
	let b = n.b.xy;
	let t = f32(vi / 2u) / 31.0;
	let side = f32(vi % 2u) * 2.0 - 1.0;
	let dir = normalize(b - a + vec2f(0.0001, 0.0001));
	let normal = vec2f(-dir.y, dir.x);
	let midpoint = (a + b) * 0.5;
	let fused = similarity_neck(n.signals.x);
	let threshold_pull = clamp(n.signals.x - n.signals.y + 0.22, 0.0, 1.0);
	let pos = mix(a, b, t) + normal * sin(t * 3.14159) * (0.030 + n.signals.z * 0.050) * (1.0 - fused * 0.35);
	let thickness = 0.005 + fused * 0.025 + threshold_pull * 0.010;
	out.clip = vec4f(pos + normal * side * thickness, 0.0, 1.0);
	out.uv = vec2f(t, side);
	out.misc = vec4f(n.signals.x, n.signals.y, n.signals.z, distance(pos, midpoint));
	out.home = midpoint;
	return out;
}

@fragment
fn fs_neck(frag: VSOut) -> @location(0) vec4f {
	let similarity = clamp(frag.misc.x, 0.0, 1.0);
	let threshold = clamp(frag.misc.y, 0.0, 1.0);
	let mismatch = clamp(frag.misc.z, 0.0, 1.0);
	let pulse = 0.55 + 0.45 * sin(36.0 * frag.uv.x - 8.0 * frag.misc.w);
	let pull = smoothstep(-0.08, 0.20, similarity - threshold);
	let color = mix(vec3f(0.10, 0.82, 0.92), vec3f(0.91, 1.0, 0.72), pull) + vec3f(1.0, 0.69, 0.08) * mismatch * pulse * 0.34;
	return vec4f(color * (0.14 + similarity * 0.55 + mismatch * 0.18) * field_dim(frag.home), 1.0);
}
`,Te=`
struct VSOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VSOut {
	var out: VSOut;
	let p = QUAD[vi];
	out.clip = vec4f(p, 0.0, 1.0);
	out.uv = p * 0.5 + vec2f(0.5);
	return out;
}
`,Ee=`
${Ce}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(3) var field_sampler: sampler;
@group(0) @binding(4) var field_tex: texture_2d<f32>;
@group(0) @binding(5) var<uniform> opts: FieldOpts;
${Te}

@fragment
fn fs_membrane(frag: VSOut) -> @location(0) vec4f {
	let f = textureSample(field_tex, field_sampler, frag.uv);
	let density = clamp(f.r, 0.0, 5.0);
	let retention = clamp(f.g, 0.0, 5.0);
	let mismatch = clamp(f.b, 0.0, 3.0);
	let membrane = smoothstep(0.13, 0.88, density) * (1.0 - smoothstep(1.9, 3.8, density));
	var color = vec3f(0.008, 0.012, 0.018) * (0.18 + density * 0.055);
	color += vec3f(0.10, 0.82, 0.92) * density * 0.055 + vec3f(0.66, 1.0, 0.37) * retention * 0.080;
	color += vec3f(0.96, 0.945, 0.815) * membrane * 0.22 + vec3f(1.0, 0.69, 0.08) * mismatch * (0.20 + 0.08 * params.pulse);
	let vignette = smoothstep(0.96, 0.18, distance(frag.uv, vec2f(0.5)));
	let dim = clamp(opts.intensity_wx_wy_hw.x, 0.0, 1.0) * well_factor(opts, frag.uv * 2.0 - vec2f(1.0));
	return vec4f(color * (0.35 + 0.65 * vignette) * params.brightness * dim, 1.0);
}
`,De=`
${Se}
struct BlurDir { dir: vec2f, _pad: vec2f };
@group(0) @binding(0) var blur_sampler: sampler;
@group(0) @binding(1) var blur_src: texture_2d<f32>;
@group(0) @binding(2) var<uniform> blur_dir: BlurDir;
${Te}

@fragment
fn fs_blur(frag: VSOut) -> @location(0) vec4f {
	let stepv = blur_dir.dir / max(vec2f(textureDimensions(blur_src, 0)), vec2f(1.0));
	return textureSampleLevel(blur_src, blur_sampler, frag.uv - stepv * 2.0, 0.0) * 0.06136
		+ textureSampleLevel(blur_src, blur_sampler, frag.uv - stepv, 0.0) * 0.24477
		+ textureSampleLevel(blur_src, blur_sampler, frag.uv, 0.0) * 0.38774
		+ textureSampleLevel(blur_src, blur_sampler, frag.uv + stepv, 0.0) * 0.24477
		+ textureSampleLevel(blur_src, blur_sampler, frag.uv + stepv * 2.0, 0.0) * 0.06136;
}
`,X={color:{srcFactor:`one`,dstFactor:`one`,operation:`add`},alpha:{srcFactor:`one`,dstFactor:`one`,operation:`add`}},Z=class{engine;scene=null;resources=null;sampler=null;splatBindLayout=null;blurBindLayout=null;membraneBindLayout=null;splatPipeline=null;blurPipeline=null;membranePipeline=null;cellPipeline=null;neckPipeline=null;cellCount=0;neckCount=0;cellGeometry=[];neckGeometry=[];intensity=.22;well={x:0,y:0,hw:-1,hh:0,floor:.1,soft:.22};constructor(e,t){this.engine=e,this.uploadScene(t)}setIntensity(e){this.intensity=Math.min(1,Math.max(0,Number.isFinite(e)?e:.22));let t=this.engine.gpuDevice;t&&this.writeOpts(t)}setReadingWell(e){let t=(e,t=0)=>Number.isFinite(e)?e:t;this.well={x:t(e.x),y:t(e.y),hw:t(e.hw,-1),hh:t(e.hh),floor:Math.min(1,Math.max(0,t(e.floor??.1,.1))),soft:Math.max(.02,t(e.soft??.22,.22))};let n=this.engine.gpuDevice;n&&this.writeOpts(n)}writeOpts(e){this.resources&&e.queue.writeBuffer(this.resources.optsBuffer,0,new Float32Array([this.intensity,this.well.x,this.well.y,this.well.hw,this.well.hh,this.well.floor,this.well.soft,0]))}uploadScene(e){this.scene=e,this.buildGeometry();let t=this.engine.gpuDevice;t&&(this.ensurePipelines(t),this.ensureResources(t),this.uploadBuffers(t))}ensurePipelines(e){if(this.splatPipeline||!this.engine.paramsBuffer)return;let t=Q(e,`duplicates-fusion-splat-wgsl`,we),n=Q(e,`duplicates-fusion-blur-wgsl`,De),r=Q(e,`duplicates-fusion-membrane-wgsl`,Ee);this.splatBindLayout=e.createBindGroupLayout({label:`duplicates-fusion-splat-bind-layout`,entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:`uniform`}},{binding:1,visibility:GPUShaderStage.VERTEX,buffer:{type:`read-only-storage`}},{binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:`read-only-storage`}},{binding:5,visibility:GPUShaderStage.FRAGMENT,buffer:{type:`uniform`}}]}),this.blurBindLayout=e.createBindGroupLayout({label:`duplicates-fusion-blur-bind-layout`,entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,sampler:{type:`filtering`}},{binding:1,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:`float`}},{binding:2,visibility:GPUShaderStage.FRAGMENT,buffer:{type:`uniform`}}]}),this.membraneBindLayout=e.createBindGroupLayout({label:`duplicates-fusion-membrane-bind-layout`,entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:`uniform`}},{binding:3,visibility:GPUShaderStage.FRAGMENT,sampler:{type:`filtering`}},{binding:4,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:`float`}},{binding:5,visibility:GPUShaderStage.FRAGMENT,buffer:{type:`uniform`}}]});let i=e.createPipelineLayout({bindGroupLayouts:[this.splatBindLayout]}),a=e.createPipelineLayout({bindGroupLayouts:[this.blurBindLayout]}),o=e.createPipelineLayout({bindGroupLayouts:[this.membraneBindLayout]});this.sampler=e.createSampler({magFilter:`linear`,minFilter:`linear`});let s=(t,n,r,i,a,o,s,c=`triangle-list`)=>e.createRenderPipeline({label:t,layout:n,vertex:{module:r,entryPoint:i},fragment:{module:r,entryPoint:a,targets:[{format:o,...s?{blend:s}:{}}]},primitive:{topology:c}});this.splatPipeline=s(`duplicates-field-additive-splat`,i,t,`vs_splat`,`fs_splat`,K,X),this.blurPipeline=s(`duplicates-field-blur-render-pass`,a,n,`vs_fullscreen`,`fs_blur`,K),this.membranePipeline=s(`duplicates-synaptic-fusion-membrane`,o,r,`vs_fullscreen`,`fs_membrane`,this.engine.sceneFormat,X),this.cellPipeline=s(`duplicates-memory-nuclei`,i,t,`vs_cell`,`fs_cell`,this.engine.sceneFormat,X),this.neckPipeline=s(`duplicates-mismatch-filaments`,i,t,`vs_neck`,`fs_neck`,this.engine.sceneFormat,X,`triangle-strip`)}ensureResources(e){if(!this.splatBindLayout||!this.blurBindLayout||!this.membraneBindLayout||!this.engine.paramsBuffer||!this.sampler)return;let t=Math.max(16,Math.floor((this.engine.params[6]||1280)/2)),n=Math.max(16,Math.floor((this.engine.params[7]||720)/2)),r=!this.resources||this.resources.fieldSize[0]!==t||this.resources.fieldSize[1]!==n,{cellBuffer:i,neckBuffer:a,blurHBuffer:o,blurVBuffer:s,optsBuffer:c}=this.resources??{};if(i||=e.createBuffer({label:`duplicates-cells`,size:q*Y*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),a||=e.createBuffer({label:`duplicates-necks`,size:J*xe*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),o||(o=e.createBuffer({label:`duplicates-blur-h-dir`,size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),e.queue.writeBuffer(o,0,new Float32Array([1,0,0,0]))),s||(s=e.createBuffer({label:`duplicates-blur-v-dir`,size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),e.queue.writeBuffer(s,0,new Float32Array([0,1,0,0]))),c||=e.createBuffer({label:`duplicates-field-opts`,size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),!r&&this.resources){this.resources.optsBuffer=c,this.writeOpts(e);return}this.resources?.fieldA.destroy(),this.resources?.fieldB.destroy();let l=GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING,u=e.createTexture({label:`duplicates-field-a-rgba16float`,size:[t,n],format:K,usage:l}),d=e.createTexture({label:`duplicates-field-b-rgba16float`,size:[t,n],format:K,usage:l}),f=u.createView(),p=d.createView(),m=e.createBindGroup({layout:this.splatBindLayout,entries:[{binding:0,resource:{buffer:this.engine.paramsBuffer}},{binding:1,resource:{buffer:i}},{binding:2,resource:{buffer:a}},{binding:5,resource:{buffer:c}}]}),h=(t,n)=>e.createBindGroup({layout:this.blurBindLayout,entries:[{binding:0,resource:this.sampler},{binding:1,resource:t},{binding:2,resource:{buffer:n}}]}),g=e.createBindGroup({layout:this.membraneBindLayout,entries:[{binding:0,resource:{buffer:this.engine.paramsBuffer}},{binding:3,resource:this.sampler},{binding:4,resource:f},{binding:5,resource:{buffer:c}}]});this.resources={cellBuffer:i,neckBuffer:a,blurHBuffer:o,blurVBuffer:s,optsBuffer:c,splatBindGroup:m,blurHBindGroup:h(f,o),blurVBindGroup:h(p,s),membraneBindGroup:g,fieldA:u,fieldB:d,fieldAView:f,fieldBView:p,fieldSize:[t,n]},this.writeOpts(e)}buildGeometry(){let e=this.scene?.clusters??[],t=Math.max(1,e.length),n=[],r=[],i=Array(e.length).fill(0),a=q;for(let t=0;t<e.length&&a>0;t++)i[t]=1,--a;for(let t=0;t<e.length&&a>0;t++)i[t]===1&&e[t].memories.length>=2&&(i[t]=2,--a);let o=!0;for(;a>0&&o;){o=!1;for(let t=0;t<e.length&&a>0;t++)i[t]>0&&i[t]<Math.min(e[t].memories.length,12)&&(i[t]+=1,--a,o=!0)}for(let a=0;a<e.length;a++){let o=e[a];if(i[a]===0)continue;let s=a/t*Math.PI*2-Math.PI/2,c=.18+.58*Math.sqrt((a+.5)/t),l=Math.cos(s)*c*.86,u=Math.sin(s)*c,d=Math.max(.04,.25-Math.max(0,o.similarity-o.threshold)*.55),f=o.memories.find(e=>e.id===o.winnerId)??o.memories[0],p=[f,...o.memories.filter(e=>e.id!==f.id)].slice(0,i[a]),m=Math.max(1,p.length),h=new Map;for(let e=0;e<p.length&&n.length<q;e++){let t=p[e],r=s+e/m*Math.PI*2+(m%2?0:Math.PI/m),i=t.id===o.winnerId,a=i?d*.18:d+e%3*.025,c=Math.min(1,(t.mismatchTokens?.length??0)/8),f=.085+Math.min(.045,z(t.retention)*2.1)+(i?.012:0),g={cluster:o,memoryId:t.id,x:l+Math.cos(r)*a,y:u+Math.sin(r)*a,retention:Math.max(0,Math.min(1,t.retention||0)),winner:i,mismatch:c,radius:f,memberSlot:e,memberCount:m};h.set(t.id,g),n.push(g)}let g=h.get(f.id);if(g)for(let e of o.memories){if(r.length>=J||e.id===f.id)continue;let t=h.get(e.id);t&&r.push({cluster:o,ax:g.x,ay:g.y,bx:t.x,by:t.y,winnerRetention:g.retention,candidateRetention:t.retention,winnerRadius:g.radius,candidateRadius:t.radius,mismatch:Math.max(t.mismatch,Math.min(1,o.mismatchTokens.length/12))})}}this.cellGeometry=n,this.neckGeometry=r}uploadBuffers(e){if(!this.resources)return;let t=new Float32Array(q*Y),n=new Float32Array(J*xe);this.cellCount=Math.min(q,this.cellGeometry.length),this.neckCount=Math.min(J,this.neckGeometry.length);for(let e=0;e<this.cellCount;e++){let n=this.cellGeometry[e];t.set([n.x,n.y,n.retention,+!!n.winner,n.cluster.similarity,n.cluster.threshold,n.memberSlot,n.cluster.index,n.mismatch,+(n.cluster.suggestedAction===`merge`),n.radius,n.memberCount,e,n.cluster.index,0,0],e*Y)}for(let e=0;e<this.neckCount;e++){let t=this.neckGeometry[e];n.set([t.ax,t.ay,t.winnerRetention,t.winnerRadius,t.bx,t.by,t.candidateRetention,t.candidateRadius,t.cluster.similarity,t.cluster.threshold,t.mismatch,+(t.cluster.suggestedAction===`merge`),e,t.cluster.index,0,0],e*xe)}this.engine.params[2]=this.cellCount,this.engine.params[3]=this.neckCount,this.engine.params[4]=this.neckCount,e.queue.writeBuffer(this.resources.cellBuffer,0,t),e.queue.writeBuffer(this.resources.neckBuffer,0,n)}compute(e){let t=this.engine.gpuDevice;if(!t||!this.resources||!this.splatPipeline||!this.blurPipeline)return;this.ensureResources(t);let n=this.resources,r=(t,n,r,i)=>{let a=e.beginRenderPass({colorAttachments:[{view:t,clearValue:{r:0,g:0,b:0,a:0},loadOp:`clear`,storeOp:`store`}]});a.setPipeline(n),a.setBindGroup(0,r),i>0&&a.draw(6,i),a.end()};r(n.fieldAView,this.splatPipeline,n.splatBindGroup,this.cellCount+this.neckCount),r(n.fieldBView,this.blurPipeline,n.blurHBindGroup,1),r(n.fieldAView,this.blurPipeline,n.blurVBindGroup,1)}render(e){this.resources&&this.membranePipeline&&this.cellPipeline&&this.neckPipeline&&(e.setPipeline(this.membranePipeline),e.setBindGroup(0,this.resources.membraneBindGroup),e.draw(6,1),this.neckCount>0&&(e.setPipeline(this.neckPipeline),e.setBindGroup(0,this.resources.splatBindGroup),e.draw(64,this.neckCount)),this.cellCount>0&&(e.setPipeline(this.cellPipeline),e.setBindGroup(0,this.resources.splatBindGroup),e.draw(6,this.cellCount)))}pickAt(e,t){for(let n=0;n<this.neckGeometry.length;n++){let r=this.neckGeometry[n],i=Oe(e,t,r.ax,r.ay,r.bx,r.by),a=(r.ax+r.bx)*.5,o=(r.ay+r.by)*.5,s=.055+Math.max(0,r.cluster.similarity-r.cluster.threshold)*.45;if(i<=s||Math.hypot(e-a,t-o)<=s)return{id:r.cluster.id,kind:`duplicate-neck`,index:n,payload:r.cluster}}for(let n=0;n<this.cellGeometry.length;n++){let r=this.cellGeometry[n];if(Math.hypot(e-r.x,t-r.y)<=r.radius*.8)return{id:r.memoryId,kind:`duplicate-memory`,index:n,payload:r.cluster}}return null}dispose(){if(this.resources){for(let e of[this.resources.cellBuffer,this.resources.neckBuffer,this.resources.blurHBuffer,this.resources.blurVBuffer,this.resources.optsBuffer,this.resources.fieldA,this.resources.fieldB])e.destroy();this.resources=null}}};function Oe(e,t,n,r,i,a){let o=i-n,s=a-r,c=o*(e-n)+s*(t-r);if(c<=0)return Math.hypot(e-n,t-r);let l=o*o+s*s;if(l<=c)return Math.hypot(e-i,t-a);let u=c/l;return Math.hypot(e-(n+u*o),t-(r+u*s))}function Q(e,t,n){e.pushErrorScope(`validation`);let r=e.createShaderModule({label:t,code:n});return r.getCompilationInfo().then(e=>{for(let n of e.messages)console.error(`[observatory] ${t} WGSL ${n.type} ${n.lineNum}:${n.linePos} ${n.message}`)}),e.popErrorScope().then(e=>{e&&console.error(`[observatory] ${t} shader module validation: ${e.message}`)}),r}function ke(e,t){let n=new Z(e,t);return n.setIntensity(.22),n.setReadingWell({x:0,y:0,hw:.6,hh:.85,floor:.08,soft:.25}),[n]}function $(e){return Math.max(0,Math.min(1,Number.isFinite(e)?e:0))}function Ae(e,t,n){return n?{kind:e,id:t,scalar:n}:{kind:e,id:t||`${e}:unknown`}}function je(e,t){return{kind:`scalar`,id:`duplicates.${e}`,scalar:{name:e,value:t}}}function Me(e,t=84){let n=(e||``).trim().replace(/\s+/g,` `);return n.length<=t?n:`${n.slice(0,t)}…`}function Ne(e){return(e||``).toLowerCase().replace(/[^a-z0-9_\s-]/g,` `).split(/\s+/).filter(e=>e.length>=4).slice(0,80)}function Pe(e){let t=e.map(e=>new Set(Ne(e.content)));if(e.length<2)return{clusterMismatch:[],tokenSets:t};let n=new Map;for(let e of t)for(let t of e)n.set(t,(n.get(t)??0)+1);return{clusterMismatch:Array.from(n.entries()).filter(([,t])=>t>0&&t<e.length).sort((e,t)=>t[1]-e[1]||e[0].localeCompare(t[0])).slice(0,12).map(([e])=>e),tokenSets:t}}function Fe(e,t,n){let r=Array.isArray(e.memories)?e.memories.filter(e=>e.id):[];if(r.length<2)return null;let i=G(r),a=ie(r),{clusterMismatch:o,tokenSets:s}=Pe(r);return{id:i,index:t,similarity:$(e.similarity),threshold:$(n),suggestedAction:e.suggestedAction===`merge`?`merge`:`review`,winnerId:a?.id??r[0].id,memories:r.map((e,t)=>({...e,index:t,preview:Me(e.content),winner:e.id===(a?.id??r[0].id),mismatchTokens:o.filter(e=>s[t].has(e)).slice(0,8)})),mismatchTokens:o,source:Ae(`pair`,i)}}function Ie(e){let t=$(e.threshold??.8),n=(Array.isArray(e.clusters)?e.clusters:[]).map((e,n)=>Fe(e,n,t)).filter(e=>e!==null),r=0,i=[],a=new Map;for(let e of n)for(let t of e.memories){if(a.has(t.id))continue;let n=r++;a.set(t.id,n),i.push({source:Ae(`memory`,t.id),index:n,label:t.preview||t.id.slice(0,8),retention:$(t.retention),trust:$(e.similarity),lastAccessed:t.createdAt,tags:[t.nodeType,...t.tags,t.winner?`winner`:`candidate`].filter(Boolean),type:t.nodeType||`memory`})}let o=[];for(let e of n){let t=a.get(e.winnerId);if(t!=null)for(let n of e.memories){let r=a.get(n.id);r!=null&&r!==t&&o.push({source:Ae(`pair`,`${e.id}:${e.winnerId}:${n.id}`),sourceIndex:t,targetIndex:r,weight:Math.max(.05,e.similarity),kind:e.suggestedAction===`merge`?`fusion-candidate`:`review-candidate`})}}let s=n.map((e,n)=>({source:Ae(`event`,`duplicates.cluster.${e.id}`),type:e.suggestedAction===`merge`?`DuplicateMergeCandidate`:`DuplicateReviewCandidate`,targetIndex:-1,frame:20+n*14,energy:Math.max(.1,e.similarity-t+.1)})),c=Number.isFinite(e.total)?e.total:n.length,l=i.length,u=n.reduce((e,t)=>Math.max(e,t.similarity),0),d=n.filter(e=>e.suggestedAction===`merge`).length,f=n.length-d;return{organ:`duplicates`,nodes:i,edges:o,events:s,receipts:[],scalars:{threshold:je(`threshold`,t).scalar?.value??t,clusterCount:n.length,memoryCount:l,maxSimilarity:u,mergeCandidates:d,reviewCandidates:f,total:c},alive:n.length>0,threshold:t,total:c,clusters:n,raw:e}}var Le=()=>typeof window<`u`&&window.matchMedia?.(`(prefers-reduced-motion: reduce)`).matches;function Re(e){if(Le())return{};let t=0;function n(n){let r=e.getBoundingClientRect();cancelAnimationFrame(t),t=requestAnimationFrame(()=>{e.style.setProperty(`--spot-x`,`${n.clientX-r.left}px`),e.style.setProperty(`--spot-y`,`${n.clientY-r.top}px`),e.style.setProperty(`--spot-o`,`1`)})}function r(){e.style.setProperty(`--spot-o`,`0`)}return e.addEventListener(`pointermove`,n),e.addEventListener(`pointerleave`,r),{destroy(){e.removeEventListener(`pointermove`,n),e.removeEventListener(`pointerleave`,r),cancelAnimationFrame(t)}}}var ze=s(`<span class="ping-host flex h-2 w-2 items-center justify-center text-synapse-glow" aria-hidden="true"><span class="breathe h-2 w-2 rounded-full bg-synapse-glow"></span></span>`),Be=s(`<!> <span class="text-xs text-dim"> </span>`,1),Ve=s(`<label class="flex w-full flex-col gap-2 text-xs text-dim"><span class="flex items-baseline justify-between gap-3"><span class="whitespace-nowrap">Similarity threshold</span> <span class="font-mono text-sm text-bright"> </span></span> <input type="range" min="0.70" max="0.95" step="0.01" class="w-full accent-synapse" aria-label="Similarity threshold"/></label>`),He=s(`<label class="flex flex-1 min-w-64 items-center gap-3 text-xs text-dim"><span class="whitespace-nowrap">Similarity threshold</span> <input type="range" min="0.70" max="0.95" step="0.01" class="flex-1 accent-synapse" aria-label="Similarity threshold"/> <span class="w-14 text-right font-mono text-sm text-bright"> </span></label>`),Ue=s(`<span class="breathe h-2 w-2 rounded-full bg-synapse-glow text-synapse-glow"></span> <span>Detecting…</span>`,1),We=s(`<span class="h-2 w-2 rounded-full bg-decay"></span> <span class="text-decay">Error</span>`,1),Ge=s(`<!> `,1),Ke=s(`<span class="breathe h-2 w-2 rounded-full bg-synapse-glow text-synapse-glow"></span> <span class="tabular-nums"><!> · <!> memories implicated</span>`,1),qe=s(`<div class="flex items-center gap-2 rounded-full border border-synapse/20 bg-synapse/10 px-3 py-1.5 text-xs text-text" role="status" aria-live="polite"><!></div> <button type="button" class="rounded-lg bg-white/[0.04] px-3 py-1.5 text-xs text-dim transition hover:bg-white/[0.08] hover:text-text disabled:opacity-40 focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60">Rerun</button>`,1),Je=s(`<div class="glass-panel pointer-events-auto rounded-2xl border border-synapse/25 bg-black/30 p-4"><div class="flex flex-wrap items-center justify-between gap-3"><div><div class="font-mono text-[11px] uppercase tracking-[0.18em] text-synapse-glow">Synaptic neck selected</div> <div class="mt-1 text-sm text-bright"> </div> <div class="mt-1 max-w-2xl text-xs text-muted"> </div></div> <button type="button" class="rounded-lg bg-white/[0.04] px-3 py-1.5 text-xs text-dim transition hover:bg-white/[0.08] hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60">Clear field focus</button></div></div>`),Ye=s(`<div class="glass-panel pointer-events-auto flex flex-col items-center gap-3 rounded-2xl p-10 text-center"><div class="text-sm text-decay">Couldn't detect duplicates</div> <div class="max-w-md text-xs text-muted"> </div> <button type="button" class="mt-2 rounded-lg bg-synapse/20 px-4 py-2 text-xs font-medium text-synapse-glow transition hover:bg-synapse/30 focus:outline-none focus-visible:ring-2 focus-visible:ring-synapse/60">Retry</button></div>`),Xe=s(`<div class="glass-subtle shimmer h-40 rounded-2xl"></div>`),Ze=s(`<div class="pointer-events-auto space-y-3"></div>`),Qe=s(`<div class="glass-panel pointer-events-auto enter flex flex-col items-center gap-3 rounded-2xl p-12 text-center"><div class="flex h-14 w-14 items-center justify-center rounded-2xl border border-recall/25 bg-recall/10 text-recall"><!></div> <div class="text-sm font-medium text-bright">No duplicates found — your memory is clean.</div> <div class="max-w-sm text-xs text-muted"> </div></div>`),$e=s(`<div class="glass-subtle rounded-xl border border-warning/30 bg-warning/5 px-4 py-2 text-xs text-dim"> </div>`),et=s(`<div class="spotlight-surface lift rounded-2xl"><div class="relative z-[1]"><!></div></div>`),tt=s(`<div class="pointer-events-auto space-y-4"><!> <!></div>`),nt=s(`<!> <div class="relative z-10 mx-auto max-h-dvh max-w-5xl space-y-6 overflow-y-auto overscroll-contain p-6 pb-28 pointer-events-none"><!> <div class="glass-panel pointer-events-auto flex flex-wrap items-center gap-5 rounded-2xl p-4"><!> <!></div> <!> <!></div>`,1);function rt(e,r){k(r,!0);let i=O(.8),s=O(A([])),p=O(0),m=O(A(new Set)),_=O(!0),y=O(null),E=O(null),M,F=O(!1);D(()=>{let e=()=>{w(F,window.innerWidth/Math.max(1,window.innerHeight)<.85)};return e(),window.addEventListener(`resize`,e),()=>window.removeEventListener(`resize`,e)});async function z(){w(_,!0),w(y,null),w(E,null);try{let e=await B.duplicates(l(i));w(s,e.clusters,!0),w(p,e.total??e.clusters.length,!0);let t=new Set(l(s).map(e=>G(e.memories))),n=new Set;for(let e of l(m))t.has(e)&&n.add(e);w(m,n,!0)}catch(e){w(y,e instanceof Error?e.message:`Failed to detect duplicates`,!0),w(s,[],!0)}finally{w(_,!1)}}function V(){clearTimeout(M),M=setTimeout(z,250)}function H(e){let t=new Set(l(m));t.add(e),w(m,t,!0),l(E)&&G(l(E).memories)===e&&w(E,null)}function U(e){H(e),z()}let W=h(()=>l(s).map(e=>({c:e,key:G(e.memories)})).filter(({key:e})=>!l(m).has(e))),ne=h(()=>l(s).reduce((e,t)=>e+t.memories.length,0)),re=h(()=>l(W).length>50),ie=h(()=>l(re)?l(W).slice(0,50):l(W)),ae=h(()=>Ie({threshold:l(i),total:l(W).length,clusters:l(W).map(({c:e})=>e)}));function oe(e){(e.kind===`duplicate-neck`||e.kind===`duplicate-memory`)&&w(E,e.payload,!0)}D(()=>z()),C(()=>clearTimeout(M));var se=nt(),ce=f(se);{let e=h(()=>`synaptic-fusion:${l(i)}:${l(W).length}:${l(ne)}`),t=h(()=>`NO DUPLICATES ABOVE ${(l(i)*100).toFixed(0)}% SIMILARITY`);te(ce,{organ:`duplicates`,get seed(){return l(e)},get scene(){return l(ae)},get passes(){return ke},get loading(){return l(_)},get error(){return l(y)},get emptyLabel(){return l(t)},onpick:oe})}var le=g(ce,2),ue=d(le);L(ue,{icon:`duplicates`,title:`Memory Hygiene: Duplicate Detection`,subtitle:`Exact duplicates: identical content hash or identical declared source, found by the log, never by resemblance. Nothing merges on a Strata log; retire an old version with memory edit. Dismissed clusters are hidden for this session only.`,accent:`synapse`,children:(e,r)=>{var i=Be(),o=f(i),s=e=>{var t=ze();n(e,t)};c(o,e=>{l(y)||e(s)});var u=g(o,2),d=t(u,!0);a(()=>b(d,l(y)?`Offline`:l(_)?`Refreshing`:`Live`)),n(e,i)},$$slots:{default:!0}});var de=g(ue,2),fe=d(de),pe=e=>{var r=Ve(),s=d(r),c=g(d(s),2),u=t(c);j(s);var f=g(s,2);v(f),j(r),a(e=>b(u,`${e??``}%`),[()=>(l(i)*100).toFixed(0)]),o(`input`,f,V),S(f,()=>l(i),e=>w(i,e)),n(e,r)},me=e=>{var r=He(),s=g(d(r),2);v(s);var c=g(s,2),u=t(c);j(r),a(e=>b(u,`${e??``}%`),[()=>(l(i)*100).toFixed(0)]),o(`input`,s,V),S(s,()=>l(i),e=>w(i,e)),n(e,r)};c(fe,e=>{l(F)?e(pe):e(me,-1)});var he=g(fe,2),ge=e=>{var t=qe(),r=f(t),i=d(r),s=e=>{var t=Ue();x(2),n(e,t)},u=e=>{var t=We();x(2),n(e,t)},m=e=>{var t=Ke(),r=g(f(t),2),i=d(r),o=e=>{var t=Ge(),r=f(t);I(r,{get value(){return l(W).length}});var i=g(r);a(()=>b(i,` visible of ${l(p)??``} clusters`)),n(e,t)},s=e=>{var t=Ge(),r=f(t);I(r,{get value(){return l(W).length}});var i=g(r);a(()=>b(i,` ${l(W).length===1?`cluster`:`clusters`}`)),n(e,t)};c(i,e=>{l(W).length<l(p)?e(o):e(s,-1)});var u=g(i,2);I(u,{get value(){return l(ne)}}),x(),j(r),n(e,t)};c(i,e=>{l(_)?e(s):l(y)?e(u,1):e(m,-1)}),j(r);var h=g(r,2);a(()=>h.disabled=l(_)),o(`click`,h,z),n(e,t)};c(he,e=>{l(y)&&l(F)||e(ge)}),j(de);var _e=g(de,2),ve=e=>{var r=Je(),i=d(r),s=d(i),c=g(d(s),2),u=t(c),f=g(c,2),p=t(f);j(s);var m=g(s,2);j(i),j(r),a((e,t,n)=>{b(u,`${l(E).memories.length??``} memories · ${e??``}% similar · winner ${t??``}`),b(p,`Real pair key: ${l(E).id??``}. Mismatch filaments: ${n??``}.`)},[()=>(l(E).similarity*100).toFixed(1),()=>l(E).winnerId.slice(0,8),()=>l(E).mismatchTokens.length?l(E).mismatchTokens.join(`, `):`none exposed`]),o(`click`,m,()=>w(E,null)),n(e,r)};c(_e,e=>{l(E)&&e(ve)});var ye=g(_e,2),K=e=>{var r=Ye(),i=g(d(r),2),s=t(i,!0),c=g(i,2);j(r),a(()=>b(s,l(y))),o(`click`,c,z),n(e,r)},q=e=>{var t=Ze();N(t,20,()=>[,,,],u,(e,t)=>{var r=Xe();n(e,r)}),j(t),n(e,t)},J=e=>{var r=Qe(),o=d(r),s=d(o);ee(s,{name:`sparkle`,size:26,draw:!0}),j(o);var c=g(o,4),u=t(c);j(r),a(e=>b(u,`Nothing clusters above ${e??``}% similarity. Lower the threshold to
				surface looser matches.`),[()=>(l(i)*100).toFixed(0)]),n(e,r)},Y=e=>{var r=tt(),i=d(r),o=e=>{var r=$e(),i=t(r);a(()=>b(i,`Showing first 50 of ${l(W).length??``} clusters. Raise the
					threshold to narrow results.`)),n(e,r)};c(i,e=>{l(re)&&e(o)});var s=g(i,2);N(s,19,()=>l(ie),({c:e,key:t})=>t,(e,t,r)=>{let i=()=>l(t).c,a=()=>l(t).key;var o=et(),s=d(o),c=d(s);{let e=h(()=>i().memories.length>12);be(c,{get similarity(){return i().similarity},get memories(){return i().memories},get suggestedAction(){return i().suggestedAction},get oversized(){return l(e)},onDismiss:()=>H(a()),onPlan:e=>B.duplicatesPlan(e),onApply:e=>B.duplicatesApply(e),onMerged:()=>U(a())})}j(s),j(o),P(o,(e,t)=>R?.(e,t),()=>({delay:Math.min(l(r)*40,400),y:14})),P(o,e=>Re?.(e)),n(e,o)}),j(r),n(e,r)};c(ye,e=>{l(y)?e(K):l(_)?e(q,1):l(W).length===0?e(J,2):e(Y,-1)}),j(le),n(e,se),T()}i([`input`,`click`]);export{rt as component,V as universal};