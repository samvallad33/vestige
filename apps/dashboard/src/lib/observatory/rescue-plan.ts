import type { GraphResponse } from '$types';
import { DemoClock } from './demo-clock';
import { buildNodeStateArray } from './graph-upload';
import { FLOATS_PER_NODE, PATH_KIND, type ObservatoryGraph } from './types';
import type { PathStepMeta } from './path-builder';

export const RESCUE_K = 4;
export const DETONATE_FRAME = 90;
export const LOOKALIKE_BASE = 138;
export const LOOKALIKE_INTERVAL = 28;
export const WAVE_START = 260;
export const WAVE_ARRIVAL_CAP = 514;
export const ARC_FRAME = 560;
export const VERDICT_START = 600;
export const VERDICT_END = 660;
export const UNREACHED = 0xffff;
export const MAX_WAVE_STEPS = 48;
export const LOOP_FRAMES = 720;

export const EDGE_TYPE_RANK: Record<string, number> = {
	causal: 0,
	temporal: 1,
	shared_concepts: 2,
	complementary: 3,
	semantic: 4
};

export interface RescueShaderConsts {
	hopSlot: number;
	causeDepth: number;
}

export interface RescueVerdictCopy {
	headline: 'candidate cause found';
	causeLabel: string;
	failureLabel: string;
	causeDate: string;
	hops: number;
	k: number;
	receipt: string;
}

export interface ReceiptBackfillEvidence {
	failureId: string;
	pathIds?: string[];
	candidates: Array<{
		memoryId: string;
		sharedEntities: string[];
		ageDays: number;
		similarityRank: number | null;
		promoted: boolean;
	}>;
}

export interface RescuePlan {
	viable: boolean;
	failureIndex: number;
	causeIndex: number;
	lookalikeIndices: number[];
	hopDepths: Uint16Array;
	causeDepth: number;
	hopSlot: number;
	waveData: Uint32Array;
	pathData: Uint32Array<ArrayBuffer>;
	pathMetas: PathStepMeta[];
	spineBeats: PathStepMeta[];
	verdict: RescueVerdictCopy;
	consts: RescueShaderConsts;
}

export function layoutPositions(graph: ObservatoryGraph, seed: string): Float32Array {
	const layoutClock = new DemoClock({ seed });
	return buildNodeStateArray(graph, layoutClock.state.rng).data;
}

function nodeDegrees(graph: ObservatoryGraph): Uint32Array {
	const degree = new Uint32Array(graph.nodes.length);
	for (const e of graph.edges) {
		degree[e.sourceIndex]++;
		degree[e.targetIndex]++;
	}
	return degree;
}

export function pickFailureIndex(graph: ObservatoryGraph, positions: Float32Array): number {
	const n = graph.nodes.length;
	if (n === 0) return -1;
	const degree = nodeDegrees(graph);

	const score = (i: number): number => {
		const tags = new Set(graph.nodes[i].tags.map((t) => t.toLowerCase()));
		let s = (tags.has('failure') || tags.has('guardrail') ? 3 : 0) + (tags.has('confusion') || tags.has('weak-spot') ? 2 : 0);
		s += Math.min(degree[i], 8) / 8;
		const base = i * FLOATS_PER_NODE;
		if (Math.hypot(positions[base], positions[base + 1], positions[base + 2]) >= 54) s += 0.5;
		return s;
	};

	const tiers: Array<(i: number) => boolean> = [
		(i) => i !== graph.centerIndex && !graph.nodes[i].suppressed && degree[i] >= 2,
		(i) => i !== graph.centerIndex && !graph.nodes[i].suppressed,
		(i) => i !== graph.centerIndex,
		() => true
	];
	for (const accept of tiers) {
		let best = -1;
		let bestScore = -Infinity;
		for (let i = 0; i < n; i++) {
			if (!accept(i)) continue;
			const s = score(i);
			if (s > bestScore) {
				bestScore = s;
				best = i;
			}
		}
		if (best >= 0) return best;
	}
	return -1;
}

export function bfsFromFailure(
	graph: ObservatoryGraph,
	failureIndex: number
): { depths: Uint16Array; parents: Int32Array } {
	const n = graph.nodes.length;
	const depths = new Uint16Array(n).fill(UNREACHED);
	const parents = new Int32Array(n).fill(-1);
	if (failureIndex < 0 || failureIndex >= n) return { depths, parents };

	const adj: Array<Array<{ nbr: number; rank: number }>> = Array.from({ length: n }, () => []);
	for (const e of graph.edges) {
		const rank = EDGE_TYPE_RANK[e.type] ?? 5;
		adj[e.sourceIndex].push({ nbr: e.targetIndex, rank });
		adj[e.targetIndex].push({ nbr: e.sourceIndex, rank });
	}
	for (const list of adj) list.sort((a, b) => a.rank - b.rank || a.nbr - b.nbr);

	depths[failureIndex] = 0;
	const queue = [failureIndex];
	for (let qi = 0; qi < queue.length; qi++) {
		const u = queue[qi];
		for (const { nbr } of adj[u]) {
			if (depths[nbr] === UNREACHED) {
				depths[nbr] = depths[u] + 1;
				queue.push(nbr);
			}
		}
	}

	for (let v = 0; v < n; v++) {
		if (depths[v] === UNREACHED || depths[v] === 0) continue;
		for (const { nbr } of adj[v]) {
			if (depths[nbr] === depths[v] - 1) {
				parents[v] = nbr;
				break;
			}
		}
	}
	return { depths, parents };
}

export function pickCauseIndex(
	response: GraphResponse,
	graph: ObservatoryGraph,
	depths: Uint16Array,
	failureIndex: number
): { index: number; depth: number } {
	const createdById = new Map<string, string>();
	for (const nd of response.nodes) createdById.set(nd.id, nd.createdAt);

	for (const minDepth of [3, 2, 1]) {
		const cand: number[] = [];
		for (let i = 0; i < graph.nodes.length; i++) {
			if (i !== graph.centerIndex && i !== failureIndex && depths[i] !== UNREACHED && depths[i] >= minDepth) {
				cand.push(i);
			}
		}
		if (cand.length === 0) continue;

		const lowRet = cand.filter((i) => graph.nodes[i].retention <= 0.45);
		const pool = lowRet.length > 0 ? lowRet : cand;

		const times = new Map<number, number>();
		let minT = Infinity;
		let maxT = -Infinity;
		for (const i of pool) {
			const raw = createdById.get(graph.nodes[i].id);
			const t = raw ? Date.parse(raw) : NaN;
			if (Number.isFinite(t)) {
				times.set(i, t);
				if (t < minT) minT = t;
				if (t > maxT) maxT = t;
			}
		}
		const ageRank = (i: number): number => {
			const t = times.get(i);
			return t === undefined ? 0 : maxT === minT ? 1 : (maxT - t) / (maxT - minT);
		};
		const score = (i: number): number =>
			2 * (1 - graph.nodes[i].retention) + (0.5 * Math.min(depths[i], 6)) / 6 + 0.5 * ageRank(i);

		pool.sort((a, b) => score(b) - score(a) || depths[b] - depths[a] || a - b);
		return { index: pool[0], depth: depths[pool[0]] };
	}
	return { index: -1, depth: 0 };
}

export function pickLookalikes(
	positions: Float32Array,
	nodeCount: number,
	failureIndex: number,
	causeIndex: number,
	centerIndex: number
): number[] {
	const fb = failureIndex * FLOATS_PER_NODE;
	const fx = positions[fb];
	const fy = positions[fb + 1];
	const fz = positions[fb + 2];
	const cand: Array<{ i: number; d2: number }> = [];
	for (let i = 0; i < nodeCount; i++) {
		if (i === failureIndex || i === causeIndex || i === centerIndex) continue;
		const b = i * FLOATS_PER_NODE;
		const dx = positions[b] - fx;
		const dy = positions[b + 1] - fy;
		const dz = positions[b + 2] - fz;
		cand.push({ i, d2: dx * dx + dy * dy + dz * dz });
	}
	cand.sort((a, b) => a.d2 - b.d2 || a.i - b.i);
	return cand.slice(0, RESCUE_K).map((c) => c.i);
}

export function hopSlotFor(causeDepth: number): number {
	return Math.min(84, Math.max(14, Math.floor(252 / Math.max(1, causeDepth))));
}

export function waveArrivalFrame(depth: number, hopSlot: number): number {
	return Math.min(WAVE_START + hopSlot * depth, WAVE_ARRIVAL_CAP);
}

export function lookalikeFrame(k: number): number {
	return LOOKALIKE_BASE + LOOKALIKE_INTERVAL * k;
}

export function truncateLabel(label: string): string {
	return label.length > 64 ? label.slice(0, 64) + '…' : label;
}

function smooth(a: number, b: number, f: number): number {
	const t = Math.min(1, Math.max(0, (f - a) / (b - a)));
	return t * t * (3 - 2 * t);
}

function env(f: number, a0: number, a1: number, r0: number, r1: number): number {
	return smooth(a0, a1, f) * (1 - smooth(r0, r1, f));
}

/** Authoritative CPU mirror of rescue_choreo in shaders/rescue.wgsl.ts (seam-zero at 0 and 719). */
export function rescueEnvelopes(
	frame: number,
	packed: number,
	c: RescueShaderConsts
): { x: number; y: number; z: number; w: number } {
	const depth = packed & 0xffff;
	const isFailure = (packed & 0x10000) !== 0;
	const isCause = (packed & 0x20000) !== 0;
	const isLook = (packed & 0x40000) !== 0;
	const lookK = (packed >>> 19) & 0x7;
	const loopPhase = frame / LOOP_FRAMES;

	let x = 0;
	let y = 0;
	let z = 0;
	let w = 0;

	if (isFailure) {
		w += env(frame, 90, 96, 120, 168) + 0.35 * env(frame, 100, 130, 600, 656) + 0.35 * env(frame, 552, 562, 580, 640);
		x += 0.4 * env(frame, 556, 566, 620, 668);
	}
	if (!isFailure && depth >= 1 && depth <= 12) {
		w += 0.75 * Math.exp(-0.3 * depth) * env(frame, 92 + 3 * depth, 96 + 3 * depth, 96 + 3 * depth, 122 + 3 * depth);
	}
	if (isLook) {
		const fk = lookalikeFrame(lookK);
		y += env(frame, fk - 6, fk, fk + 10, fk + 26) + 0.15 * smooth(fk + 10, fk + 26, frame) * (1 - smooth(600, 656, frame));
	}
	if (!isFailure && depth >= 1 && depth <= c.causeDepth) {
		const wd = waveArrivalFrame(depth, c.hopSlot);
		const flicker = 0.75 + 0.25 * Math.sin(2 * Math.PI * 24 * loopPhase + 1.7 * depth);
		z += env(frame, wd - 10, wd, wd + 28, wd + 64) * flicker + 0.08 * smooth(wd + 28, wd + 64, frame) * (1 - smooth(580, 640, frame));
	}
	if (isCause) {
		x += env(frame, 520, 546, 640, 700);
	}
	return { x, y, z, w };
}

const UINTS_PER_STEP = 4;

function emptyPlan(nodeCount: number): RescuePlan {
	return {
		viable: false,
		failureIndex: -1,
		causeIndex: -1,
		lookalikeIndices: [],
		hopDepths: new Uint16Array(nodeCount).fill(UNREACHED),
		causeDepth: 0,
		hopSlot: hopSlotFor(3),
		waveData: new Uint32Array(nodeCount).fill(UNREACHED),
		pathData: new Uint32Array(4),
		pathMetas: [],
		spineBeats: [],
		verdict: { headline: 'candidate cause found', causeLabel: '', failureLabel: '', causeDate: '', hops: 0, k: 0, receipt: '' },
		consts: { hopSlot: hopSlotFor(3), causeDepth: 3 }
	};
}

export function buildRescuePlan(
	response: GraphResponse,
	graph: ObservatoryGraph,
	seed: string,
	evidence?: ReceiptBackfillEvidence
): RescuePlan {
	if (evidence) return buildReceiptRescuePlan(response, graph, evidence);
	const n = graph.nodes.length;
	if (n === 0) return emptyPlan(0);

	const positions = layoutPositions(graph, seed);
	const failureIndex = pickFailureIndex(graph, positions);
	if (failureIndex < 0) return emptyPlan(n);

	const { depths, parents } = bfsFromFailure(graph, failureIndex);
	const cause = pickCauseIndex(response, graph, depths, failureIndex);
	if (cause.index < 0) {
		const plan = emptyPlan(n);
		plan.failureIndex = failureIndex;
		plan.hopDepths = depths;
		return plan;
	}

	const causeIndex = cause.index;
	const causeDepth = Math.max(1, cause.depth);
	const hopSlot = hopSlotFor(causeDepth);
	const W = (d: number) => waveArrivalFrame(d, hopSlot);
	const lookalikeIndices = pickLookalikes(positions, n, failureIndex, causeIndex, graph.centerIndex);
	const K = lookalikeIndices.length;

	const waveData = new Uint32Array(n);
	for (let i = 0; i < n; i++) {
		waveData[i] = (depths[i] & 0xffff) | (i === failureIndex ? 1 << 16 : 0) | (i === causeIndex ? 1 << 17 : 0);
	}
	lookalikeIndices.forEach((li, k) => {
		waveData[li] |= (1 << 18) | (k << 19);
	});

	const steps: Array<{ src: number; dst: number; bf: number; kind: number; beatKind: string }> = [];
	lookalikeIndices.forEach((li, k) => {
		steps.push({ src: failureIndex, dst: li, bf: lookalikeFrame(k), kind: PATH_KIND.probe, beatKind: 'probe' });
	});

	const chainNodes: number[] = [];
	for (let v = causeIndex; v !== failureIndex && v >= 0 && parents[v] >= 0; v = parents[v]) {
		chainNodes.push(v);
	}
	const chainSet = new Set(chainNodes);
	const rest: number[] = [];
	for (let v = 0; v < n; v++) {
		const d = depths[v];
		if (v !== failureIndex && !chainSet.has(v) && d !== UNREACHED && d >= 1 && d <= causeDepth && parents[v] >= 0) {
			rest.push(v);
		}
	}
	rest.sort((a, b) => depths[a] - depths[b] || a - b);
	const waveNodes = [...chainNodes.slice().reverse(), ...rest].slice(0, MAX_WAVE_STEPS);
	waveNodes.sort((a, b) => depths[a] - depths[b] || a - b);
	for (const v of waveNodes) {
		steps.push({ src: parents[v], dst: v, bf: W(depths[v]), kind: PATH_KIND.backwardCause, beatKind: 'wave' });
	}
	steps.push({ src: causeIndex, dst: failureIndex, bf: ARC_FRAME, kind: PATH_KIND.backwardCause, beatKind: 'arc' });

	const pathData = new Uint32Array(Math.max(1, steps.length) * UINTS_PER_STEP);
	const pathMetas: PathStepMeta[] = steps.map((s, i) => {
		pathData[i * UINTS_PER_STEP] = s.src;
		pathData[i * UINTS_PER_STEP + 1] = s.dst;
		pathData[i * UINTS_PER_STEP + 2] = s.bf;
		pathData[i * UINTS_PER_STEP + 3] = s.kind;
		return {
			sourceIndex: s.src,
			targetIndex: s.dst,
			beatFrame: s.bf,
			kind: s.kind,
			beatKind: s.beatKind,
			nodeId: graph.nodes[s.dst].id,
			label: truncateLabel(graph.nodes[s.dst].label)
		};
	});

	const failureLabel = truncateLabel(graph.nodes[failureIndex].label);
	const causeLabel = truncateLabel(graph.nodes[causeIndex].label);
	const spineBeats: PathStepMeta[] = [];
	const spine = (beatFrame: number, kind: number, label: string, nodeId: string) => {
		spineBeats.push({ sourceIndex: failureIndex, targetIndex: failureIndex, beatFrame, kind, beatKind: 'rescue', nodeId, label });
	};
	spine(DETONATE_FRAME, 1, `failure: ${failureLabel}`, graph.nodes[failureIndex].id);
	lookalikeIndices.forEach((li, k) => {
		spine(lookalikeFrame(k), 0, `lookalike ✗ · ${truncateLabel(graph.nodes[li].label)}`, graph.nodes[li].id);
	});
	spine(W(1), 1, 'reaching backward through time', 'rescue-wave-start');
	if (causeDepth >= 2 && W(causeDepth) !== W(1)) {
		spine(W(causeDepth), 1, `scrubbing past · ${causeDepth} hops`, 'rescue-wave-deep');
	}
	spine(ARC_FRAME, 1, `causal arc · ${causeLabel}`, graph.nodes[causeIndex].id);
	spine(VERDICT_START, 1, 'candidate cause found', 'rescue-verdict');

	const createdAt = response.nodes.find((nd) => nd.id === graph.nodes[causeIndex].id)?.createdAt ?? '';
	const causeDate = createdAt ? createdAt.slice(0, 10) : '';
	return {
		viable: true,
		failureIndex,
		causeIndex,
		lookalikeIndices,
		hopDepths: depths,
		causeDepth,
		hopSlot,
		waveData,
		pathData,
		pathMetas,
		spineBeats,
		verdict: {
			headline: 'candidate cause found',
			causeLabel,
			failureLabel,
			causeDate,
			hops: causeDepth,
			k: K,
			receipt: `${causeDepth} hops back · ${causeDate} · heuristic, no receipt · vector search: 0 for ${K}`
		},
		consts: { hopSlot, causeDepth }
	};
}

export function buildReceiptRescuePlan(
	response: GraphResponse,
	graph: ObservatoryGraph,
	evidence: ReceiptBackfillEvidence
): RescuePlan {
	const n = graph.nodes.length;
	const failureIndex = graph.indexById.get(evidence.failureId) ?? -1;
	const pathIds = evidence.pathIds ?? [];
	if (
		failureIndex < 0 ||
		pathIds.length < 2 ||
		pathIds[pathIds.length - 1] !== evidence.failureId ||
		new Set(pathIds).size !== pathIds.length
	) return emptyPlan(n);
	const pathIndices = pathIds.map((id) => graph.indexById.get(id));
	if (pathIndices.some((index) => index === undefined)) return emptyPlan(n);
	const indexedPath = pathIndices as number[];
	const causeIndex = indexedPath[0];
	if (causeIndex === failureIndex) return emptyPlan(n);
	const cause = evidence.candidates.find((candidate) => candidate.memoryId === pathIds[0]);
	if (!cause) return emptyPlan(n);

	const hopDepths = new Uint16Array(n).fill(UNREACHED);
	hopDepths[failureIndex] = 0;
	indexedPath.forEach((index, i) => {
		hopDepths[index] = indexedPath.length - 1 - i;
	});
	const waveData = new Uint32Array(n);
	waveData[failureIndex] = 1 << 16;
	indexedPath.slice(0, -1).forEach((index) => {
		waveData[index] = hopDepths[index];
	});
	waveData[causeIndex] |= 1 << 17;
	const causeDepth = indexedPath.length - 1;
	const hopSlot = hopSlotFor(causeDepth);
	const causeLabel = truncateLabel(graph.nodes[causeIndex].label);
	const failureLabel = truncateLabel(graph.nodes[failureIndex].label);
	const causeDate = response.nodes.find((node) => node.id === cause.memoryId)?.createdAt?.slice(0, 10) ?? '';
	const pathData = new Uint32Array((indexedPath.length - 1) * UINTS_PER_STEP);
	const pathMetas: PathStepMeta[] = indexedPath.slice(0, -1).map((sourceIndex, i) => {
		const targetIndex = indexedPath[i + 1];
		const beatFrame = WAVE_START + i * hopSlot;
		pathData[i * UINTS_PER_STEP] = sourceIndex;
		pathData[i * UINTS_PER_STEP + 1] = targetIndex;
		pathData[i * UINTS_PER_STEP + 2] = beatFrame;
		pathData[i * UINTS_PER_STEP + 3] = PATH_KIND.backwardCause;
		return {
			sourceIndex,
			targetIndex,
			beatFrame,
			kind: PATH_KIND.backwardCause,
			beatKind: 'receipt-path',
			nodeId: pathIds[i + 1],
			label: `recorded path · ${truncateLabel(graph.nodes[targetIndex].label)}`
		};
	});
	const join = cause.sharedEntities.length ? cause.sharedEntities.join(', ') : 'recorded entity';
	const rank = cause.similarityRank === null ? 'rank unavailable' : `embedding rank #${cause.similarityRank}`;
	const spineBeats: PathStepMeta[] = [
		{ sourceIndex: failureIndex, targetIndex: failureIndex, beatFrame: DETONATE_FRAME, kind: 1, beatKind: 'receipt-failure', nodeId: evidence.failureId, label: `recorded failure · ${failureLabel}` },
		{ sourceIndex: failureIndex, targetIndex: failureIndex, beatFrame: WAVE_START, kind: 1, beatKind: 'receipt-join', nodeId: 'receipt-join', label: `shared entity · ${join}` },
		{ sourceIndex: causeIndex, targetIndex: failureIndex, beatFrame: WAVE_START + (causeDepth - 1) * hopSlot, kind: PATH_KIND.backwardCause, beatKind: 'receipt-candidate', nodeId: cause.memoryId, label: `candidate · ${causeLabel}` },
		{ sourceIndex: causeIndex, targetIndex: causeIndex, beatFrame: VERDICT_START, kind: 1, beatKind: 'receipt-verdict', nodeId: 'receipt-verdict', label: 'candidate cause found' }
	];
	return {
		viable: true,
		failureIndex,
		causeIndex,
		lookalikeIndices: [],
		hopDepths,
		causeDepth,
		hopSlot,
		waveData,
		pathData,
		pathMetas,
		spineBeats,
		verdict: {
			headline: 'candidate cause found',
			causeLabel,
			failureLabel,
			causeDate,
			hops: causeDepth,
			k: 0,
			receipt: `${cause.ageDays.toFixed(1)}d back · ${join} · ${rank}`
		},
		consts: { hopSlot, causeDepth }
	};
}
