import type { FramePass, ObservatoryEngine } from '$lib/observatory/engine';
import { TRACE_BACKDROP_WGSL, TRACE_COMPUTE_WGSL, TRACE_MARKERS_WGSL, TRACE_PARTICLES_WGSL } from './trace-wgsl';
import { isCausalEdge, type TraceLink, type TraceMemory, type WalkResult } from './trace-data';
import { HANDOFF_STRIDE, MAX_HANDOFF } from './handoff';

const MAX_MEMS = 1200;
const MAX_EDGES = 256;
const RIVER = 48_000;
const MEM_POOL = 36_000;
const PER_EDGE = 64;
const TOTAL = RIVER + MEM_POOL + MAX_EDGES * PER_EDGE;
const MAX_ANSWER = 1100;
const BASE_PER_MEM = 160;
const SKY_RESERVE = 64;
const BINS = 256;
const FLAG_ANSWER = 1;
const FLAG_WALK = 2;
const FLAG_PICKED = 4;
const FLAG_CAUSE = 8;
const FLAG_FUTURE = 16;
const EDGE_STRIDE = 12;

function riverFor(aspect: number): { y: number; halfH: number } {
	return aspect < 1 ? { y: -0.02, halfH: 0.4 } : { y: -0.24, halfH: 0.58 };
}

const ADDITIVE: GPUBlendState = {
	color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
	alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
};

export function typeColor(type: string): [number, number, number] {
	switch (type) {
		case 'decision': return [1.0, 0.74, 0.3];
		case 'correction': return [1.0, 0.42, 0.33];
		case 'fact': return [0.35, 0.88, 1.0];
		case 'event': return [0.3, 1.0, 0.68];
		case 'pattern': return [0.72, 0.62, 1.0];
		case 'note': return [0.78, 0.84, 0.9];
		case 'stop': return [1.0, 0.26, 0.32];
		case 'permit': return [0.32, 1.0, 0.62];
		case 'intention': return [1.0, 0.94, 0.78];
		case 'pass': return [0.22, 0.52, 0.58];
		case 'shadow': return [1.0, 0.64, 0.24];
		default: return [0.4, 0.9, 0.86];
	}
}

export function edgeColor(linkType: string): [number, number, number] {
	switch (linkType) {
		case 'derived_from': return [1.0, 0.78, 0.36];
		case 'evidence_of': return [1.0, 0.62, 0.26];
		case 'closes':
		case 'closed_by': return [0.36, 1.0, 0.7];
		case 'supersedes':
		case 'corrects': return [1.0, 0.5, 0.4];
		case 'contradicts': return [1.0, 0.28, 0.36];
		default: return [0.46, 0.78, 0.82];
	}
}

const TYPE_ORDER = ['decision', 'correction', 'fact', 'event', 'pattern', 'note', 'intention', 'stop', 'permit', 'pass', 'shadow'];
const TYPE_INDEX = new Map(TYPE_ORDER.map((t, i) => [t, i]));
const MAX_ISLANDS = 12;
const ISLAND_SLOTS = 24;
const ORB = 0.029;
const ORB_MIN = 0.018;
const ZOOM_ORB = 0.038;
const ORB_GAP = 2.5;
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const LABEL_H = 0.1;
const SHAPE: Record<string, number> = {
	fact: 0,
	decision: 1,
	correction: 2,
	stop: 2,
	event: 3,
	pass: 3,
	pattern: 4,
	note: 5,
	shadow: 5,
	intention: 6,
	permit: 6
};

function hash01(s: string): number {
	let h = 2166136261;
	for (let i = 0; i < s.length; i++) {
		h ^= s.charCodeAt(i);
		h = Math.imul(h, 16777619);
	}
	return ((h >>> 0) % 100000) / 100000;
}

export interface PlacedMemory {
	id: string;
	x: number;
	y: number;
	size: number;
	kind: 'answer' | 'walk';
	depth: number;
	lane?: string;
}

export interface RowZoom {
	key: string;
	count: number;
	color: [number, number, number];
	from: number;
	to: number;
	top: number;
	x: number;
	page: number;
	pages: number;
	shown: number;
}

export type Axis = 'time' | 'order' | 'day' | 'week';
const DAY_MS = 86_400_000;
function inDay(ms: number): number {
	const d = new Date(ms);
	d.setHours(0, 0, 0, 0);
	return (ms - d.getTime()) / DAY_MS;
}
function inWeek(ms: number): number {
	const d = new Date(ms);
	const back = (d.getDay() + 6) % 7;
	d.setHours(0, 0, 0, 0);
	return (ms - (d.getTime() - back * DAY_MS)) / (7 * DAY_MS);
}

export interface Lane {
	label: string;
	x: number;
	y: number;
	r: number;
	w: number;
	count: number;
	shown: number;
	color: [number, number, number];
}

export interface TimeTick {
	x: number;
	y: number;
	label: string;
}

interface Island {
	key: string;
	x: number;
	y: number;
	rx: number;
	ry: number;
	cell: number;
	color: [number, number, number];
	count: number;
	shown: number;
}

export type VerifyState = 'idle' | 'running' | 'ok' | 'fail';
export type Story = 'trace' | 'ledger' | 'guard' | 'healing' | 'causal' | 'system' | 'witness';
const STORY_ID: Record<Story, number> = { trace: 0, ledger: 1, guard: 2, healing: 3, causal: 4, system: 5, witness: 6 };
const STORY_PALETTE: Record<Story, [number, number, number][]> = {
	trace: [[0.05, 0.3, 0.36], [0.22, 0.95, 0.9], [1.0, 0.76, 0.42]],
	ledger: [[0.32, 0.2, 0.06], [1.0, 0.78, 0.38], [1.0, 0.86, 0.55]],
	guard: [[0.22, 0.05, 0.16], [0.78, 0.36, 0.95], [1.0, 0.55, 0.75]],
	healing: [[0.04, 0.26, 0.17], [0.36, 1.0, 0.66], [0.75, 1.0, 0.85]],
	causal: [[0.3, 0.08, 0.04], [1.0, 0.52, 0.22], [1.0, 0.62, 0.3]],
	system: [[0.06, 0.14, 0.34], [0.45, 0.72, 1.0], [0.7, 0.85, 1.0]],
	witness: [[0.04, 0.2, 0.15], [0.5, 0.95, 0.72], [1.0, 0.84, 0.5]]
};

export interface QuietRect {
	x0: number;
	y0: number;
	x1: number;
	y1: number;
}
const MAX_QUIET = 4;

export interface TracePass extends FramePass {
	setAnswer(mems: TraceMemory[], range: { start: number; end: number } | null, origin?: { x: number; y: number }): void;
	setSelected(id: string | null): void;
	setWalk(walk: WalkResult | null): void;
	setLinks(links: TraceLink[]): void;
	setNow(ms: number | null): void;
	setAxis(axis: Axis): void;
	setStory(story: Story): void;
	beginHandoff(points: Float32Array<ArrayBuffer>, count: number): void;
	continueNext(): void;
	setHover(id: string | null): void;
	setVerify(state: VerifyState): void;
	setCursor(ndc: { x: number; y: number } | null): void;
	pickAt(ndcX: number, ndcY: number): PlacedMemory | null;
	ndcOf(id: string): { x: number; y: number } | null;
	timeTicks(): { ticks: TimeTick[]; floorY: number };
	lanes(): Lane[];
	setInset(px: number): void;
	setFocusLane(key: string | null): void;
	setPage(page: number): void;
	setHoverLane(key: string | null): void;
	zoom(): RowZoom | null;
	laneAt(ndcX: number, ndcY: number): string | null;
	setQuiet(rects: QuietRect[]): void;
	dispose(): void;
}

export function createTracePass(engine: ObservatoryEngine): TracePass {
	const device = engine.gpuDevice;
	const params = engine.paramsBuffer;
	if (!device || !params) throw new Error('Trace: engine is not running');

	const tuArr = new Float32Array(56 + MAX_QUIET * 4 + 8);
	const memArr = new Float32Array(MAX_MEMS * 8);
	const edgeArr = new Float32Array(MAX_EDGES * EDGE_STRIDE);
	const densArr = new Float32Array(BINS);
	const partArr = new Float32Array(TOTAL * 4);

	const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
	const tuBuf = device.createBuffer({ label: 'trace-tu', size: tuArr.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	const memBuf = device.createBuffer({ label: 'trace-mems', size: memArr.byteLength, usage });
	const edgeBuf = device.createBuffer({ label: 'trace-edges', size: edgeArr.byteLength, usage });
	const densBuf = device.createBuffer({ label: 'trace-islands', size: densArr.byteLength, usage });
	const handBuf = device.createBuffer({ label: 'trace-handoff', size: MAX_HANDOFF * HANDOFF_STRIDE * 4, usage });
	const partBuf = device.createBuffer({ label: 'trace-particles', size: partArr.byteLength, usage });
	const stateBuf = device.createBuffer({ label: 'trace-state', size: TOTAL * 32, usage: GPUBufferUsage.STORAGE });

	{
		let i = 0;
		const put = (kind: number, owner: number, seed: number, u: number) => {
			partArr.set([kind, owner, seed, u], i * 4);
			i++;
		};
		for (let k = 0; k < RIVER; k++) put(0, 0, hash01(`r${k}`), hash01(`ru${k}`));
		for (let k = 0; k < MEM_POOL; k++) put(1, k, hash01(`m${k}`), hash01(`mu${k}`));
		for (let e = 0; e < MAX_EDGES; e++) for (let k = 0; k < PER_EDGE; k++) put(2, e, hash01(`e${e}:${k}`), k / PER_EDGE);
		device.queue.writeBuffer(partBuf, 0, partArr);
	}

	const fmt = engine.sceneFormat;
	const modules = {
		compute: device.createShaderModule({ label: 'trace-compute', code: TRACE_COMPUTE_WGSL }),
		particles: device.createShaderModule({ label: 'trace-particles', code: TRACE_PARTICLES_WGSL }),
		backdrop: device.createShaderModule({ label: 'trace-backdrop', code: TRACE_BACKDROP_WGSL }),
		markers: device.createShaderModule({ label: 'trace-markers', code: TRACE_MARKERS_WGSL })
	};
	for (const [name, m] of Object.entries(modules)) {
		void m.getCompilationInfo().then((info) => {
			for (const msg of info.messages) {
				if (msg.type === 'error') console.error(`[trace:${name}] ${msg.lineNum}:${msg.linePos} ${msg.message}`);
			}
		});
	}
	const fieldLayout = (visibility: number, stateType: GPUBufferBindingType) =>
		device.createBindGroupLayout({
			entries: [0, 1, 2, 3, 4, 5, 6, 7].map((binding) => ({
				binding,
				visibility,
				buffer: { type: binding < 2 ? 'uniform' : binding === 5 ? stateType : 'read-only-storage' }
			}))
		});
	const simLayout = fieldLayout(GPUShaderStage.COMPUTE, 'storage');
	const partLayout = fieldLayout(GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, 'read-only-storage');
	const simPipe = device.createComputePipeline({
		label: 'trace-sim',
		layout: device.createPipelineLayout({ bindGroupLayouts: [simLayout] }),
		compute: { module: modules.compute, entryPoint: 'cs' }
	});
	const partPipe = device.createRenderPipeline({
		label: 'trace-particles',
		layout: device.createPipelineLayout({ bindGroupLayouts: [partLayout] }),
		vertex: { module: modules.particles, entryPoint: 'vs' },
		fragment: { module: modules.particles, entryPoint: 'fs', targets: [{ format: fmt, blend: ADDITIVE }] },
		primitive: { topology: 'triangle-list' }
	});
	const markPipe = device.createRenderPipeline({
		label: 'trace-markers',
		layout: 'auto',
		vertex: { module: modules.markers, entryPoint: 'vs' },
		fragment: {
			module: modules.markers,
			entryPoint: 'fs',
			targets: [
				{
					format: fmt,
					blend: {
						color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
						alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
					}
				}
			]
		},
		primitive: { topology: 'triangle-list' }
	});
	const backPipe = device.createRenderPipeline({
		label: 'trace-backdrop',
		layout: 'auto',
		vertex: { module: modules.backdrop, entryPoint: 'vs' },
		fragment: { module: modules.backdrop, entryPoint: 'fs', targets: [{ format: fmt, blend: ADDITIVE }] },
		primitive: { topology: 'triangle-list' }
	});
	const sharedBuffers = [params, tuBuf, memBuf, edgeBuf, partBuf, stateBuf, densBuf, handBuf];
	const shared = (layout: GPUBindGroupLayout) =>
		device.createBindGroup({
			layout,
			entries: sharedBuffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
		});
	const simBG = shared(simLayout);
	const partBG = shared(partLayout);
	const backBG = device.createBindGroup({
		layout: backPipe.getBindGroupLayout(0),
		entries: [params, tuBuf, densBuf].map((buffer, binding) => ({ binding, resource: { buffer } }))
	});
	const markBG = device.createBindGroup({
		layout: markPipe.getBindGroupLayout(0),
		entries: [params, tuBuf, memBuf].map((buffer, binding) => ({ binding, resource: { buffer } }))
	});

	const now = () => engine.simSeconds;
	let answer: TraceMemory[] = [];
	let walk: WalkResult | null = null;
	let links: TraceLink[] = [];
	let quiet: QuietRect[] = [];
	let spanX0 = -1;
	let spanX1 = 1;
	let axis: Axis = 'time';
	let story: Story = 'trace';
	let handoffState: 'none' | 'pending' | 'holding' | 'released' = 'none';
	let handoffCount = 0;
	let handoffMode = 0;
	let holdUntil = 0;
	let continuing = false;
	let selectedId: string | null = null;
	let hoverId: string | null = null;
	let answerAt = -1e9;
	let igniteAt = -1e9;
	let walkAt = -1e9;
	let hoverAt = -1e9;
	let verifyAt = -1;
	let sealedAt = -1;
	let sealOk = 1;
	let answerGen = 0;
	let walkGen = 0;
	let origin = { x: -0.6, y: 0.8 };
	let cursor: { x: number; y: number } | null = null;
	let cursorVel = { x: 0, y: 0 };
	let cursorAt = 0;
	let lastTotal = -1;
	let substeps = 1;
	const cam = { x: 0, y: 0, z: 1 };
	const ZOOM_IN = 1.65;
	let perMem = BASE_PER_MEM;
	let placedList: PlacedMemory[] = [];
	const placedById = new Map<string, PlacedMemory>();
	const placedIndexById = new Map<string, number>();
	let laneKeys: string[] = [];
	let laneColors: [number, number, number][] = [];
	let laneCounts: number[] = [];
	let insetPx = 0;
	let focusLane: string | null = null;
	let zoomed: RowZoom | null = null;
	let page = 0;
	let pages = 1;
	let islands: Island[] = [];
	let hoverLane: string | null = null;
	let dialMode = false;
	let dialTicks: TimeTick[] = [];
	let edgeCount = 0;
	let lastAspect = 0;
	let dirty = true;

	function aspectNow(): number {
		const c = engine.canvasElement;
		return c.width > 0 && c.height > 0 ? c.width / c.height : 16 / 9;
	}

	function sunflower(n: number, cx: number, cy: number, r: number, turn: number): { x: number; y: number }[] {
		const out: { x: number; y: number }[] = [];
		for (let k = 0; k < n; k++) {
			const rho = n === 1 ? 0 : r * Math.sqrt((k + 0.5) / n);
			const a = k * GOLDEN + turn;
			out.push({ x: cx + rho * Math.cos(a), y: cy + rho * Math.sin(a) });
		}
		return out;
	}

	function honeycomb(cx: number, cy: number, ex: number, ey: number, gap: number): { x: number; y: number }[] {
		const seats: { x: number; y: number; d: number; a: number }[] = [];
		const rowH = gap * 0.866;
		const rows = Math.floor(ey / rowH);
		for (let j = -rows; j <= rows; j++) {
			const off = Math.abs(j) % 2 ? gap / 2 : 0;
			const cols = Math.ceil(ex / gap) + 1;
			for (let i = -cols; i <= cols; i++) {
				const x = cx + i * gap + off + (hash01(`hx${i}:${j}`) - 0.5) * 0.18 * gap;
				const y = cy + j * rowH + (hash01(`hy${i}:${j}`) - 0.5) * 0.18 * gap;
				const d = Math.hypot((x - cx) / ex, (y - cy) / ey);
				if (d <= 1) seats.push({ x, y, d, a: Math.atan2(y - cy, x - cx) });
			}
		}
		return seats.sort((p, q) => p.d - q.d || p.a - q.a);
	}

	function dialRings(R: number, orb: number): { rr: number; slots: number }[] {
		const gap = ORB_GAP * orb;
		const rings: { rr: number; slots: number }[] = [];
		for (let rr = R - orb * 1.7; rr >= gap * 0.55; rr -= gap) {
			const slots = Math.floor((2 * Math.PI * rr) / gap);
			if (slots < 4) break;
			rings.push({ rr, slots });
		}
		if (!rings.length) rings.push({ rr: 0, slots: 1 });
		return rings;
	}

	function onDial(
		chosen: number[],
		rings: { rr: number; slots: number }[],
		cx: number,
		cy: number,
		frac: (i: number) => number,
		strict = false
	): { i: number; x: number; y: number }[] {
		const taken = rings.map(() => new Set<number>());
		const out: { i: number; x: number; y: number }[] = [];
		const seat = (i: number, j: number, slot: number) => {
			taken[j].add(slot);
			const a = (slot / rings[j].slots) * 2 * Math.PI;
			out.push({ i, x: cx + rings[j].rr * Math.sin(a), y: cy + rings[j].rr * Math.cos(a) });
		};
		for (const i of chosen) {
			const f = frac(i);
			let done = false;
			for (let j = 0; j < rings.length && !done; j++) {
				const n = rings[j].slots;
				const ideal = Math.round(f * n) % n;
				for (const d of [0, 1, -1, 2, -2]) {
					const slot = (((ideal + d) % n) + n) % n;
					if (!taken[j].has(slot)) {
						seat(i, j, slot);
						done = true;
						break;
					}
				}
			}
			for (let j = 0; j < rings.length && !done && !strict; j++) {
				const n = rings[j].slots;
				const ideal = Math.round(f * n) % n;
				for (let d = 0; d < n && !done; d++) {
					for (const sgn of [1, -1]) {
						const slot = (((ideal + sgn * d) % n) + n) % n;
						if (!taken[j].has(slot)) {
							seat(i, j, slot);
							done = true;
							break;
						}
					}
				}
			}
		}
		return out;
	}

	function evenly<T>(list: T[], k: number): T[] {
		if (list.length <= k) return list;
		if (k <= 1) return [list[list.length - 1]];
		return Array.from({ length: k }, (_, j) => list[Math.round((j * (list.length - 1)) / (k - 1))]);
	}

	function layout() {
		const A = aspectNow();
		lastAspect = A;
		const { y: RIVER_Y, halfH: RIVER_HALF_H } = riverFor(A);
		placedList = [];
		placedById.clear();
		placedIndexById.clear();
		memArr.fill(0);
		edgeArr.fill(0);
		densArr.fill(0);

		const shown = answer.slice(0, MAX_ANSWER);
		const times = shown.map((m) => Date.parse(m.createdAt));
		{
			const bandTop = RIVER_Y + RIVER_HALF_H;
			const bandBottom = RIVER_Y - RIVER_HALF_H;
			const cssW = Math.max(1, engine.canvasElement.clientWidth || engine.canvasElement.width);
			const inset = insetPx > 0 ? (insetPx / cssW) * 2 - 1 : -0.86;
			let x0 = Math.max(-0.92, inset);
			let x1 = 0.94;
			for (const q of quiet) {
				if (q.y1 > bandBottom && q.y0 < bandTop && q.y1 - q.y0 > 0.5 && q.x0 > 0) x1 = Math.min(x1, q.x0 - 0.05);
			}
			if (x1 - x0 < 0.6) x1 = 0.94;
			spanX0 = x0 * A;
			spanX1 = x1 * A;
		}

		const keyOf = (m: TraceMemory) => m.laneLabel ?? m.type;
		const laneSort = new Map<string, number>();
		const laneKindSets = new Map<string, Set<string>>();
		for (const m of shown) {
			const k = keyOf(m);
			let kindSet = laneKindSets.get(k);
			if (!kindSet) {
				kindSet = new Set();
				laneKindSets.set(k, kindSet);
			}
			kindSet.add(m.type);
			if (laneSort.has(k)) continue;
			const ti = TYPE_INDEX.get(m.type) ?? -1;
			laneSort.set(k, m.lane !== undefined ? -m.lane : 10 + (ti >= 0 ? ti : 20));
		}
		laneKeys = [...laneSort.entries()]
			.sort((a, b) => a[1] - b[1])
			.map(([k]) => k)
			.slice(0, MAX_ISLANDS);
		const laneIndex = new Map(laneKeys.map((k, i) => [k, i]));
		const n = Math.max(1, laneKeys.length);
		let bandTop = RIVER_Y + RIVER_HALF_H * 0.9;
		let bandBottom = RIVER_Y - RIVER_HALF_H * 0.9;
		{
			const sx0 = spanX0 / A;
			const sx1 = spanX1 / A;
			let top = bandTop;
			let bottom = bandBottom;
			for (const q of quiet) {
				const across = Math.min(q.x1, sx1) - Math.max(q.x0, sx0);
				if (across < 0.5 * (sx1 - sx0)) continue;
				if ((q.y0 + q.y1) / 2 > RIVER_Y) top = Math.min(top, q.y0 - 0.06);
				else bottom = Math.max(bottom, q.y1 + 0.06);
			}
			if (top - bottom > 0.22) {
				bandTop = top;
				bandBottom = bottom;
			}
		}
		laneColors = laneKeys.map((k) => {
			const kinds = laneKindSets.get(k);
			return kinds && kinds.size === 1 ? typeColor([...kinds][0]) : [0.5, 0.82, 0.84];
		});
		laneCounts = laneKeys.map(() => 0);
		for (const m of shown) {
			const li = laneIndex.get(keyOf(m));
			if (li !== undefined) laneCounts[li]++;
		}
		const byTime = [...shown.keys()].sort((a, b) => (times[a] || 0) - (times[b] || 0));
		const laneGroups = new Map<string, number[]>();
		for (const i of byTime) {
			const k = keyOf(shown[i]);
			let grp = laneGroups.get(k);
			if (!grp) {
				grp = [];
				laneGroups.set(k, grp);
			}
			grp.push(i);
		}
		const membersOf = (key: string) => laneGroups.get(key) ?? [];
		dialMode = axis === 'day' || axis === 'week';
		const fracOf = (i: number) =>
			!Number.isFinite(times[i]) ? hash01(shown[i].id) : axis === 'week' ? inWeek(times[i]) : inDay(times[i]);
		islands = [];
		zoomed = null;
		dialTicks = [];
		const zi = focusLane !== null ? laneIndex.get(focusLane) : undefined;
		const place = (i: number, x: number, y: number, size: number, lane: string) =>
			placedList.push({ id: shown[i].id, x, y, size, kind: 'answer', depth: 0, lane });
		const picked = selectedId ? shown.findIndex((m) => m.id === selectedId) : -1;
		const keepPicked = (chosen: number[], members: number[]) =>
			picked >= 0 && chosen.length && !chosen.includes(picked) && members.includes(picked) ? [...chosen.slice(0, -1), picked] : chosen;

		if (zi !== undefined && focusLane !== null) {
			const members = membersOf(focusLane);
			const nM = members.length;
			const top = bandTop - (A < 1 ? 0.27 : 0.13);
			const cx = (spanX0 + spanX1) / 2;
			const cy = (top + bandBottom) / 2;
			const rx = (spanX1 - spanX0) / 2;
			const ry = (top - bandBottom) / 2;
			const color = laneColors[zi];
			if (dialMode && A >= 1) {
				const R = Math.min(rx, ry);
				const orb = Math.min(ORB * 1.05, Math.max(ORB_MIN, 0.08 * R));
				const rings = dialRings(R, orb);
				const cap = Math.max(1, rings.reduce((t, r) => t + r.slots, 0));
				pages = Math.max(1, Math.ceil(nM / cap));
				page = Math.min(page, pages - 1);
				const end = nM - page * cap;
				const chunk = keepPicked(members.slice(Math.max(0, end - cap), end), members).sort((a, b) => (times[a] || 0) - (times[b] || 0));
				const known = chunk.map((i) => times[i]).filter(Number.isFinite);
				const from = known.length ? Math.min(...known) : 0;
				const to = known.length ? Math.max(...known) : 0;
				const span = to - from;
				const SWEEP = 0.94;
				const chunkPos = new Map(chunk.map((idx, pos) => [idx, pos]));
				const winFrac = (i: number) => {
					const t = times[i];
					if (!Number.isFinite(t) || span <= 0) return ((chunkPos.get(i) ?? -1) / Math.max(1, chunk.length)) * SWEEP;
					return ((t - from) / span) * SWEEP;
				};
				for (const pl of onDial(chunk, rings, cx, cy, winFrac)) place(pl.i, pl.x, pl.y, orb, focusLane);
				islands.push({ key: focusLane, x: cx, y: cy, rx: R, ry: R, cell: 2 * R, color, count: nM, shown: chunk.length });
				const labelR = R + orb * 1.4;
				const oneDay = span < 36 * 3_600_000;
				for (const f of [0, 0.25, 0.5, 0.75]) {
					const a = f * 2 * Math.PI;
					const at = new Date(from + (f / SWEEP) * span);
					const label =
						span <= 0
							? ''
							: oneDay
								? at.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
								: at.toLocaleDateString([], { month: 'short', day: 'numeric' });
					if (label && !dialTicks.some((tk) => tk.label === label)) {
						dialTicks.push({ x: cx + labelR * Math.sin(a), y: cy + labelR * Math.cos(a), label });
					}
				}
			} else {
				const orb = Math.min(ZOOM_ORB, Math.max(A < 1 ? 0.026 : ORB_MIN, 0.09 * Math.min(rx, ry)));
				const seats = honeycomb(cx, cy, rx - orb * 1.5, ry - orb * 1.5, ORB_GAP * orb);
				const cap = Math.max(1, seats.length);
				pages = Math.max(1, Math.ceil(nM / cap));
				page = Math.min(page, pages - 1);
				const chunk = keepPicked([...members].reverse().slice(page * cap, page * cap + cap), members);
				chunk.forEach((i, k) => place(i, seats[k].x, seats[k].y, orb, focusLane!));
				islands.push({ key: focusLane, x: cx, y: cy, rx, ry, cell: 2 * rx, color, count: nM, shown: chunk.length });
			}
			const ts = members.map((i) => times[i]).filter(Number.isFinite);
			zoomed = {
				key: focusLane,
				count: nM,
				color,
				from: ts.length ? Math.min(...ts) : 0,
				to: ts.length ? Math.max(...ts) : 0,
				top: bandTop,
				x: cx,
				page,
				pages,
				shown: islands[0].shown
			};
		} else {
			page = 0;
			pages = 1;
			const W = spanX1 - spanX0;
			const H = bandTop - bandBottom;
			const labelH = A < 1 ? 0.12 : LABEL_H;
			const minCell = A < 1 ? 0.2 : 0.3;
			let grid = { rows: n, cols: 1, R: 0 };
			for (let rows = 1; rows <= n; rows++) {
				const cols = Math.ceil(n / rows);
				if (W / cols < minCell && rows < n) continue;
				const R = Math.min((W / cols) * 0.5 * 0.86, (H / rows - labelH) * 0.5 * 0.9);
				if (R > grid.R) grid = { rows, cols, R };
			}
			const Rmax = Math.max(0.035, Math.min(grid.R, A < 1 ? 0.3 : 0.42));
			const cw = W / grid.cols;
			const rowH = Math.min(H / grid.rows, (2 * Rmax) / 0.9 + labelH);
			const gridTop = (bandTop + bandBottom) / 2 + (rowH * grid.rows) / 2;
			const maxCount = Math.max(1, ...laneCounts);
			laneKeys.forEach((key, li) => {
				const row = Math.floor(li / grid.cols);
				const inRow = Math.min(grid.cols, laneKeys.length - row * grid.cols);
				const col = li % grid.cols;
				const x = spanX0 + (W - inRow * cw) / 2 + (col + 0.5) * cw;
				const y = gridTop - row * rowH - (rowH - labelH) / 2;
				const r = Rmax * (0.76 + 0.24 * Math.sqrt(laneCounts[li] / maxCount));
				const orb = Math.min(ORB, Math.max(ORB_MIN, r * 0.24));
				const members = membersOf(key);
				let count = 0;
				if (dialMode) {
					const rings = dialRings(r, orb);
					const cap = rings.reduce((t, q) => t + q.slots, 0);
					const seated = onDial(keepPicked(evenly(members, cap), members), rings, x, y, fracOf, true);
					for (const pl of seated) place(pl.i, pl.x, pl.y, orb, key);
					count = seated.length;
				} else {
					const gap = ORB_GAP * orb;
					const inner = r - orb * 1.6;
					const cap = Math.max(1, Math.floor(((Math.PI * inner * inner) / (gap * gap)) * 0.86));
					const chosen = keepPicked([...members].reverse().slice(0, cap), members);
					sunflower(chosen.length, x, y, inner, hash01(key) * 6.283).forEach((pt, k) => place(chosen[k], pt.x, pt.y, orb, key));
					count = chosen.length;
				}
				islands.push({ key, x, y, rx: r, ry: r, cell: cw, color: laneColors[li], count: laneCounts[li], shown: count });
			});
		}
		writeIslands();

		const byId = new Map(placedList.map((p) => [p.id, p]));
		const origin0 = selectedId ? byId.get(selectedId) : undefined;
		const walkColor = new Map<string, [number, number, number]>();
		const causeIds = new Set<string>();
		if (walk && origin0) {
			for (const n of walk.nodes) if (n.id !== origin0.id) causeIds.add(n.id);
			const nodes = walk.nodes
				.filter((n) => n.id !== origin0.id && !byId.has(n.id))
				.slice(0, Math.min(SKY_RESERVE, MAX_MEMS - placedList.length));
			const byDepth = new Map<number, typeof nodes>();
			for (const n of nodes) {
				const d = Math.max(1, n.depth);
				byDepth.set(d, [...(byDepth.get(d) ?? []), n]);
				walkColor.set(n.id, edgeColor(n.path[n.path.length - 1]?.link_type ?? 'touched'));
			}
			const depths = [...byDepth.keys()].sort((x, y) => x - y);
			const gap = ORB_GAP * ORB;
			let ringR = Math.max(origin0.size * 3.2, 0.11);
			const xLo = -0.96 * A;
			const xHi = 0.96 * A;
			for (const d of depths) {
				const list = byDepth.get(d)!;
				let i = 0;
				while (i < list.length) {
					const cap = Math.max(6, Math.floor((2 * Math.PI * ringR) / gap));
					const take = list.slice(i, i + cap);
					const step = (2 * Math.PI) / cap;
					take.forEach((node, k) => {
						const a = Math.PI / 2 + (k - (take.length - 1) / 2) * step;
						const x = Math.min(xHi, Math.max(xLo, origin0.x + ringR * Math.cos(a)));
						const y = Math.min(0.94, Math.max(-0.94, origin0.y + ringR * Math.sin(a)));
						const p: PlacedMemory = { id: node.id, x, y, size: ORB, kind: 'walk', depth: d };
						placedList.push(p);
						byId.set(node.id, p);
					});
					i += cap;
					ringR += gap;
				}
				ringR += gap * 0.35;
			}
			const walkDepth = new Map(walk.nodes.map((n) => [n.id, n.depth]));
			const depthOf = (id: string) => (id === origin0.id ? 0 : (walkDepth.get(id) ?? 99));
			const seen = new Set<string>();
			edgeCount = 0;
			for (const n of walk.nodes) {
				for (const e of n.path) {
					const k = `${e.source_id}|${e.link_type}|${e.target_id}`;
					if (seen.has(k) || edgeCount >= MAX_EDGES) continue;
					seen.add(k);
					const a = byId.get(e.source_id);
					const b = byId.get(e.target_id);
					if (!a || !b) continue;
					const [from, to] = depthOf(a.id) >= depthOf(b.id) ? [a, b] : [b, a];
					const causal = isCausalEdge(e.link_type);
					edgeArr.set(
						[from.x, from.y, to.x, to.y, causal ? 1 : 0, causal ? 1 : 0.5, 0.15 + Math.max(0, depthOf(from.id) - 1) * 0.3, 0.14, ...edgeColor(e.link_type), 0],
						edgeCount * EDGE_STRIDE
					);
					edgeCount++;
				}
			}
		} else {
			edgeCount = 0;
		}

		links.forEach((l, i) => {
			if (edgeCount >= MAX_EDGES) return;
			const a = byId.get(l.source);
			const b = byId.get(l.target);
			if (!a || !b || a.kind !== 'answer' || b.kind !== 'answer' || a.id === b.id) return;
			const [from, to] = a.x <= b.x ? [a, b] : [b, a];
			edgeArr.set(
				[from.x, from.y, to.x, to.y, 1, 1, 1.5 + i * 0.02, from.lane === to.lane ? 0.3 : 0.18, ...edgeColor(l.type), 1],
				edgeCount * EDGE_STRIDE
			);
			edgeCount++;
		});

		perMem = Math.max(1, Math.floor(MEM_POOL / (shown.length + SKY_RESERVE)));
		for (let i = 0; i < placedList.length; i++) {
			const p = placedList[i];
			placedById.set(p.id, p);
			placedIndexById.set(p.id, i);
		}
		const memById = new Map(answer.map((m) => [m.id, m]));
		placedList.slice(0, MAX_MEMS).forEach((p, i) => {
			const mem = memById.get(p.id);
			const [r, g, b] = mem ? typeColor(mem.type) : (walkColor.get(p.id) ?? [1.0, 0.8, 0.45]);
			const retention = mem ? Math.min(1, Math.max(0, mem.retention)) : 0.85;
			const shape = SHAPE[mem?.type ?? ''] ?? 0;
			const flags =
				(p.kind === 'answer' ? FLAG_ANSWER : FLAG_WALK) |
				(mem?.future ? FLAG_FUTURE : 0) |
				(p.id === selectedId ? FLAG_PICKED : 0) |
				(p.kind === 'answer' && causeIds.has(p.id) ? FLAG_CAUSE : 0) |
				(shape << 8);
			memArr.set([p.x, p.y, p.size, retention, r, g, b, flags], i * 8);
		});
		device!.queue.writeBuffer(memBuf, 0, memArr);
		device!.queue.writeBuffer(edgeBuf, 0, edgeArr);
		dirty = false;
	}

	function writeIslands() {
		densArr.fill(0);
		islands.slice(0, ISLAND_SLOTS).forEach((I, k) => {
			densArr.set([I.x, I.y, I.rx, I.ry, I.color[0], I.color[1], I.color[2], I.key === hoverLane && !zoomed ? 1 : 0], k * 8);
		});
		device!.queue.writeBuffer(densBuf, 0, densArr);
	}

	function writeUniforms() {
		const A = aspectNow();
		if (dirty || Math.abs(A - lastAspect) > 1e-3) layout();
		const total = engine.simSeconds;
		const elapsed = lastTotal < 0 ? 0 : Math.min(0.25, Math.max(0, total - lastTotal));
		lastTotal = total;
		substeps = Math.min(8, Math.max(1, Math.ceil(elapsed / (1 / 30))));
		const dt = elapsed / substeps;
		const t = now();
		const sel = selectedId ? (placedIndexById.get(selectedId) ?? -1) : -1;
		const hov = hoverId ? (placedIndexById.get(hoverId) ?? -1) : -1;
		const sp = sel >= 0 ? placedList[sel] : null;
		const target = sp
			? (() => {
					const [nx, ny] = A < 1 ? [0, 0.18] : [-0.3, 0.02];
					return { x: sp.x - (nx * A) / ZOOM_IN, y: sp.y - ny / ZOOM_IN, z: ZOOM_IN };
				})()
			: { x: 0, y: 0, z: 1 };
		const ease = 1 - Math.exp(-elapsed * 3.2);
		cam.x += (target.x - cam.x) * ease;
		cam.y += (target.y - cam.y) * ease;
		cam.z += (target.z - cam.z) * ease;
		if (performance.now() - cursorAt > 60) {
			cursorVel = { x: cursorVel.x * 0.85, y: cursorVel.y * 0.85 };
		}
		const river = riverFor(A);
		tuArr.set([A, Math.min(MAX_MEMS, placedList.length), edgeCount, river.y], 0);
		tuArr.set([sel, t - igniteAt, t - walkAt, t - answerAt], 4);
		tuArr.set([hov, 0.9 * A, t - hoverAt, dt], 8);
		tuArr.set([sp?.x ?? 0, sp?.y ?? 0, origin.x * A, origin.y], 12);
		tuArr.set([((cursor?.x ?? 0) * A) / cam.z + cam.x, (cursor?.y ?? 0) / cam.z + cam.y, cursorVel.x / cam.z, cursorVel.y / cam.z], 16);
		tuArr.set([verifyAt >= 0 ? t - verifyAt : -1, sealedAt >= 0 ? t - sealedAt : -1, sealOk, river.halfH], 20);
		tuArr.set([answerGen, walkGen, sel >= 0 ? 1 : 0, cursor ? 1 : 0], 24);
		tuArr.set([-99, MEM_POOL, perMem, BASE_PER_MEM], 28);
		const hp = hov >= 0 ? placedList[hov] : null;
		tuArr.set([hp?.x ?? 0, hp?.y ?? 0, Math.hypot(cursorVel.x, cursorVel.y), 0], 32);
		const [deep, bright, hot] = STORY_PALETTE[story];
		const holding = handoffState === 'holding' && (holdUntil === 0 || t < holdUntil);
		if (handoffState === 'holding' && holdUntil > 0 && t >= holdUntil) handoffState = 'released';
		tuArr.set([STORY_ID[story], handoffMode, holding ? 1 : 0, handoffCount], 36);
		const cnv = engine.canvasElement;
		const dpr = cnv.clientWidth > 0 ? cnv.width / cnv.clientWidth : 1;
		tuArr.set([Math.min(islands.length, ISLAND_SLOTS), dialMode ? 1 : 0, zoomed ? 1 : 0, dialMode ? (axis === 'week' ? 7 : 24) : 0], 72);
		tuArr.set([ORB, dpr, spanX0, spanX1], 76);
		for (let k = 0; k < MAX_QUIET; k++) {
			const q = quiet[k];
			tuArr.set(q ? [q.x0, q.y0, q.x1, q.y1] : [0, 0, 0, 0], 56 + k * 4);
		}
		tuArr.set([...deep, 0], 40);
		tuArr.set([...bright, 0], 44);
		tuArr.set([...hot, 0], 48);
		tuArr.set([cam.x, cam.y, cam.z, 0], 52);
		device!.queue.writeBuffer(tuBuf, 0, tuArr);
	}

	return {
		setAnswer(mems, _r, o) {
			answer = mems;
			selectedId = null;
			walk = null;
			verifyAt = -1;
			sealedAt = -1;
			if (o) origin = o;
			answerAt = now();
			answerGen++;
			if (handoffState === 'pending') {
				handoffMode = 1;
				handoffState = 'holding';
				holdUntil = mems.length ? now() + 0.15 : 0;
			} else if (handoffState === 'holding') {
				handoffMode = 2;
				holdUntil = now() + 0.15;
			} else if (continuing) {
				handoffMode = 2;
				if (mems.length) continuing = false;
			} else {
				handoffMode = 0;
			}
			dirty = true;
			engine.requestRender();
		},
		continueNext() {
			continuing = true;
		},
		beginHandoff(points, count) {
			const n = Math.min(MAX_HANDOFF, count);
			device!.queue.writeBuffer(handBuf, 0, points.subarray(0, n * HANDOFF_STRIDE));
			handoffCount = n;
			handoffState = 'pending';
		},
		setSelected(id) {
			if (id === selectedId) return;
			selectedId = id;
			walk = null;
			verifyAt = -1;
			sealedAt = -1;
			igniteAt = now();
			dirty = true;
		},
		setWalk(w) {
			walk = w;
			walkAt = now();
			walkGen++;
			dirty = true;
		},
		setLinks(l) {
			links = l;
			dirty = true;
		},
		setNow() {
			dirty = true;
		},
		setStory(st) {
			story = st;
		},
		setAxis(a) {
			if (a === axis) return;
			axis = a;
			dirty = true;
		},
		setHover(id) {
			if (id === hoverId) return;
			hoverId = id;
			hoverAt = now();
		},
		setVerify(state) {
			if (state === 'idle') {
				verifyAt = -1;
				sealedAt = -1;
			} else if (state === 'running') {
				verifyAt = now();
				sealedAt = -1;
			} else {
				verifyAt = -1;
				sealedAt = now();
				sealOk = state === 'ok' ? 1 : 0;
			}
		},
		setCursor(c) {
			const at = performance.now();
			if (c && cursor) {
				const dtc = Math.max(0.008, (at - cursorAt) / 1000);
				const A = aspectNow();
				const vx = ((c.x - cursor.x) * A) / dtc;
				const vy = (c.y - cursor.y) / dtc;
				cursorVel = { x: cursorVel.x * 0.5 + vx * 0.5, y: cursorVel.y * 0.5 + vy * 0.5 };
			} else {
				cursorVel = { x: 0, y: 0 };
			}
			cursor = c;
			cursorAt = at;
		},
		pickAt(ndcX, ndcY) {
			const A = aspectNow();
			const wx = (ndcX * A) / cam.z + cam.x;
			const wy = ndcY / cam.z + cam.y;
			const cnv = engine.canvasElement;
			const pxWorld = 2 / Math.max(1, cnv.clientHeight || cnv.height) / cam.z;
			let best: PlacedMemory | null = null;
			let bestD = Infinity;
			for (const p of placedList) {
				const d = Math.hypot(wx - p.x, wy - p.y);
				const reach = Math.max(p.size * 1.25, 16 * pxWorld) + (p.id === hoverId ? 10 : 0) * pxWorld;
				if (d < reach && d < bestD) {
					best = p;
					bestD = d;
				}
			}
			return best;
		},
		ndcOf(id) {
			const p = placedById.get(id);
			return p ? { x: ((p.x - cam.x) * cam.z) / aspectNow(), y: (p.y - cam.y) * cam.z } : null;
		},
		setFocusLane(key) {
			if (key === focusLane) return;
			focusLane = key;
			page = 0;
			dirty = true;
			engine.requestRender();
		},
		setPage(p) {
			const next = Math.max(0, Math.floor(p));
			if (next === page) return;
			page = next;
			dirty = true;
			engine.requestRender();
		},
		setHoverLane(key) {
			if (key === hoverLane) return;
			hoverLane = key;
			writeIslands();
		},
		zoom: () =>
			zoomed ? { ...zoomed, top: (zoomed.top - cam.y) * cam.z, x: ((zoomed.x - cam.x) * cam.z) / aspectNow() } : null,
		laneAt(ndcX, ndcY) {
			if (zoomed || !islands.length) return null;
			const A = aspectNow();
			const wx = (ndcX * A) / cam.z + cam.x;
			const wy = ndcY / cam.z + cam.y;
			for (const I of islands) {
				if (Math.hypot((wx - I.x) / I.rx, (wy - I.y) / I.ry) <= 1.12) return I.key;
			}
			return null;
		},
		lanes() {
			if (zoomed) return [];
			const A = aspectNow();
			return islands.map((I) => ({
				label: I.key,
				x: ((I.x - cam.x) * cam.z) / A,
				y: (I.y - cam.y) * cam.z,
				r: I.ry * cam.z,
				w: (I.cell * cam.z) / A,
				count: I.count,
				shown: I.shown,
				color: I.color
			}));
		},
		setInset(px) {
			if (Math.abs(px - insetPx) < 1) return;
			insetPx = px;
			dirty = true;
		},
		setQuiet(rects) {
			const next = rects.slice(0, MAX_QUIET);
			const same =
				next.length === quiet.length &&
				next.every((r, i) => Math.abs(r.x0 - quiet[i].x0) + Math.abs(r.y0 - quiet[i].y0) + Math.abs(r.x1 - quiet[i].x1) + Math.abs(r.y1 - quiet[i].y1) < 0.01);
			if (same) return;
			quiet = next;
			dirty = true;
		},
		timeTicks() {
			const A = aspectNow();
			const floorY = -0.86;
			if (!zoomed || !dialTicks.length) return { ticks: [], floorY };
			return {
				ticks: dialTicks.map((tk) => ({ x: ((tk.x - cam.x) * cam.z) / A, y: (tk.y - cam.y) * cam.z, label: tk.label })),
				floorY
			};
		},
		highRefresh: true,
		compute(encoder: GPUCommandEncoder) {
			writeUniforms();
			const cp = encoder.beginComputePass({ label: 'trace-sim' });
			cp.setPipeline(simPipe);
			cp.setBindGroup(0, simBG);
			for (let k = 0; k < substeps; k++) cp.dispatchWorkgroups(Math.ceil(TOTAL / 256));
			cp.end();
		},
		render(pass: GPURenderPassEncoder) {
			pass.setPipeline(backPipe);
			pass.setBindGroup(0, backBG);
			pass.draw(3);
			pass.setPipeline(partPipe);
			pass.setBindGroup(0, partBG);
			pass.draw(6, TOTAL);
			const count = Math.min(MAX_MEMS, placedList.length);
			if (count > 0) {
				pass.setPipeline(markPipe);
				pass.setBindGroup(0, markBG);
				pass.draw(6, count);
			}
		},
		dispose() {
			for (const b of [tuBuf, memBuf, edgeBuf, densBuf, handBuf, partBuf, stateBuf]) b.destroy();
		}
	};
}
