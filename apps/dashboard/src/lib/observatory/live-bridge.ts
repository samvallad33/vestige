import type { ObservatoryEngine } from './engine';
import type { NodeRenderer } from './node-renderer';
import type { GraphResponse, VestigeEvent } from '$types';
import { LIVE_KIND, PARAM_IDX, PATH_KIND, type ObservatoryGraph, type ObservatoryEdge } from './types';
import { liveRetrievability, retrievabilityAt, MS_PER_DAY } from './fsrs';
import { FirewallRenderer } from './firewall-renderer';
import { buildLiveFirewallPlan, emptyFirewallPlan } from './firewall-plan';
import { buildRecallPath } from './path-builder';

interface DecodedEvent {
	kind: number;
	startFrame: number;
	targetId: string;
	relatedIds: string[];
	exactPath?: string[];
	pairs: [string, string][];
	scalar: number;
}

const LIVE_DURATION: Record<number, number> = {
	[LIVE_KIND.firewall]: 620,
	[LIVE_KIND.dreamStorm]: 360,
	[LIVE_KIND.causalRecall]: 260,
	[LIVE_KIND.birth]: 180
};

export interface LiveBridgeDeps {
	engine: ObservatoryEngine;
	renderer: NodeRenderer;
	graph: ObservatoryGraph;
	response: GraphResponse;
	seed: string;
	projectionDays?: () => number;
	chronoOffsetDays?: () => number;
	onApply?: (info: { simFrame: number; activeKind: number; eventsSeen: number }) => void;
	onFirewall?: (info: { intruderLabel: string; startFrame: number }) => void;
}

export class LiveBridge {
	private engine: ObservatoryEngine;
	private renderer: NodeRenderer;
	private graph: ObservatoryGraph;
	private response: GraphResponse;
	private seed: string;
	private projectionDays: () => number;
	private chronoOffsetDays: () => number;
	private onApply?: LiveBridgeDeps['onApply'];
	private onFirewall?: LiveBridgeDeps['onFirewall'];
	private firewall: FirewallRenderer | null = null;
	private liveEdges: ObservatoryEdge[] = [];
	private liveEdgeKeys = new Set<string>();
	private edgesDirty = false;
	private indexById: Map<string, number>;
	private active: DecodedEvent | null = null;
	private dreamOpen = false;
	private retention: Float32Array;
	private hasLiveDecay = false;
	private eventsSeen = 0;
	private lastDecayFrame = -1000;
	private lastAppliedMs = 0;
	private seeded = false;
	private lastProj = -1;
	private lastChrono = 0;

	constructor(deps: LiveBridgeDeps) {
		this.engine = deps.engine;
		this.renderer = deps.renderer;
		this.graph = deps.graph;
		this.response = deps.response;
		this.seed = deps.seed;
		this.projectionDays = deps.projectionDays ?? (() => 0);
		this.chronoOffsetDays = deps.chronoOffsetDays ?? (() => 0);
		this.onApply = deps.onApply;
		this.onFirewall = deps.onFirewall;
		this.indexById = deps.graph.indexById;

		const n = deps.graph.nodes.length;
		this.retention = new Float32Array(n);
		for (let i = 0; i < n; i++) {
			const node = deps.graph.nodes[i];
			this.retention[i] = node.retention;
			if (node.stability !== undefined && node.lastAccessed) this.hasLiveDecay = true;
		}

		this.liveEdges = deps.graph.edges.slice();
		for (const e of this.liveEdges) this.liveEdgeKeys.add(edgeKey(e.sourceIndex, e.targetIndex));

		const p = this.engine.params;
		p[PARAM_IDX.liveKind] = LIVE_KIND.none;
		p[PARAM_IDX.liveFrame] = 0;
		p[PARAM_IDX.liveEnergy] = 0;
		p[PARAM_IDX.projectionDays] = 0;
	}

	get liveDecayAvailable(): boolean {
		return this.hasLiveDecay;
	}

	seedWatermark(events: VestigeEvent[]): void {
		let maxMs = 0;
		for (const ev of events) {
			const ts = evTimestampMs(ev);
			if (ts > maxMs) maxMs = ts;
		}
		this.lastAppliedMs = maxMs;
		this.seeded = true;
	}

	get hasActiveEvent(): boolean {
		return this.active !== null;
	}

	replayRecall(targetId: string, pathIds: string[], simFrame: number): boolean {
		if (this.active !== null) return false;
		const targetIndex = this.indexById.get(targetId);
		if (targetIndex === undefined || (this.retention[targetIndex] ?? 0) < 0.0005) return false;
		const related = pathIds.filter((id) => id !== targetId && this.indexById.has(id));
		this.arm({ kind: LIVE_KIND.causalRecall, startFrame: simFrame, targetId, relatedIds: related, pairs: [], scalar: related.length });
		return true;
	}

	ingest(events: VestigeEvent[]): void {
		if (events.length === 0) return;
		if (!this.seeded) {
			this.seedWatermark(events);
			return;
		}
		let maxMs = this.lastAppliedMs;
		for (let i = events.length - 1; i >= 0; i--) {
			const ev = events[i];
			const ts = evTimestampMs(ev);
			if (ts > this.lastAppliedMs) {
				this.decodeAndArm(ev, this.engine.totalFrames);
				if (ts > maxMs) maxMs = ts;
			}
		}
		this.lastAppliedMs = maxMs;
	}

	private decodeAndArm(ev: VestigeEvent, simFrame: number): void {
		const data = (ev.data ?? {}) as Record<string, unknown>;
		switch (ev.type) {
			case 'MemorySuppressed': {
				const id = str(data.id);
				if (!id || !this.indexById.has(id)) return;
				this.arm({
					kind: LIVE_KIND.firewall,
					startFrame: simFrame,
					targetId: id,
					relatedIds: this.neighborsOf(id),
					pairs: [],
					scalar: num(data.estimated_cascade)
				});
				break;
			}
			case 'DeepReferenceCompleted': {
				const livePairs = decodePairs(data.contradiction_pairs).filter(([a, b]) => this.indexById.has(a) && this.indexById.has(b));
				if (livePairs.length > 0) {
					const target = livePairs[0][0];
					this.arm({
						kind: LIVE_KIND.firewall,
						startFrame: simFrame,
						targetId: target,
						relatedIds: livePairs.flatMap((p) => p).filter((x) => x !== target),
						pairs: livePairs,
						scalar: livePairs.length
					});
					return;
				}
				const primary = str(data.primary_id);
				const supporting = strArr(data.supporting_ids).filter((x) => this.indexById.has(x));
				if (primary && this.indexById.has(primary)) {
					this.arm({
						kind: LIVE_KIND.causalRecall,
						startFrame: simFrame,
						targetId: primary,
						relatedIds: supporting,
						pairs: [],
						scalar: num(data.confidence)
					});
				}
				break;
			}
			case 'BackfillFired':
			case 'CausalReceipt': {
				const path = strArr(data.path_ids ?? data.causal_path);
				const target = str(data.failure_id ?? data.target_id ?? data.effect_id) || path.at(-1) || path[0];
				if (target && this.indexById.has(target)) {
					this.arm({
						kind: LIVE_KIND.causalRecall,
						startFrame: simFrame,
						targetId: target,
						relatedIds: path.filter((x) => x !== target),
						exactPath: path,
						pairs: [],
						scalar: path.length
					});
				}
				break;
			}
			case 'DreamStarted': {
				this.dreamOpen = true;
				this.arm({ kind: LIVE_KIND.dreamStorm, startFrame: simFrame, targetId: '', relatedIds: [], pairs: [], scalar: num(data.memory_count) });
				break;
			}
			case 'DreamCompleted': {
				this.dreamOpen = false;
				const found = num(data.connections_found);
				if (this.active && this.active.kind === LIVE_KIND.dreamStorm) {
					this.active.scalar = Math.max(this.active.scalar, found);
				} else {
					this.arm({ kind: LIVE_KIND.dreamStorm, startFrame: simFrame, targetId: '', relatedIds: [], pairs: [], scalar: found });
				}
				break;
			}
			case 'ConnectionDiscovered': {
				const s = this.indexById.get(str(data.source_id));
				const t = this.indexById.get(str(data.target_id));
				if (s === undefined || t === undefined || s === t) break;
				const key = edgeKey(s, t);
				if (this.liveEdgeKeys.has(key)) break;
				this.liveEdgeKeys.add(key);
				this.liveEdges.push({
					sourceIndex: s,
					targetIndex: t,
					weight: num(data.weight) || 0.5,
					type: str(data.connection_type) || 'semantic'
				});
				this.edgesDirty = true;
				if (this.dreamOpen && this.active?.kind === LIVE_KIND.dreamStorm) this.active.scalar += 1;
				break;
			}
			default:
				break;
		}
	}

	private arm(ev: DecodedEvent): void {
		this.active = ev;
		this.eventsSeen++;

		if (ev.kind === LIVE_KIND.firewall) {
			const intruderIndex = this.indexById.get(ev.targetId);
			if (intruderIndex === undefined) return;
			const plan = buildLiveFirewallPlan(this.graph, this.seed, intruderIndex);
			if (!plan.viable) return;
			if (!this.firewall) {
				this.firewall = new FirewallRenderer({
					engine: this.engine,
					nodeRenderer: this.renderer,
					plan: emptyFirewallPlan(this.graph.nodes.length)
				});
			}
			this.firewall.rearm(plan);
			this.onFirewall?.({ intruderLabel: plan.verdict.intruderLabel, startFrame: ev.startFrame });
		}

		if (ev.kind === LIVE_KIND.causalRecall && this.indexById.has(ev.targetId)) {
			if (ev.exactPath && ev.exactPath.length > 1) {
				const ids = ev.exactPath;
				if (ids.some((id) => !this.indexById.has(id))) return;
				const data = new Uint32Array(Math.max(1, ids.length - 1) * 4);
				const steps = [];
				for (let i = 0; i < ids.length - 1; i++) {
					const sourceIndex = this.indexById.get(ids[i])!;
					const targetIndex = this.indexById.get(ids[i + 1])!;
					const beatFrame = ev.startFrame + 24 + i * 42;
					data[i * 4] = sourceIndex;
					data[i * 4 + 1] = targetIndex;
					data[i * 4 + 2] = beatFrame;
					data[i * 4 + 3] = PATH_KIND.backwardCause;
					steps.push({
						sourceIndex,
						targetIndex,
						beatFrame,
						kind: PATH_KIND.backwardCause,
						beatKind: 'receipt-path',
						nodeId: ids[i + 1],
						label: 'receipt-backed candidate path'
					});
				}
				this.renderer.setPathSteps(data, steps);
				return;
			}
			const built = buildRecallPath(this.response, this.graph, 8, { preferCausal: true, centerId: ev.targetId });
			if (built.steps.length > 0) this.renderer.setPathSteps(built.data, built.steps);
		}
	}

	private neighborsOf(id: string): string[] {
		const idx = this.indexById.get(id);
		if (idx === undefined) return [];
		const out: string[] = [];
		for (const e of this.graph.edges) {
			if (e.sourceIndex === idx) out.push(this.graph.nodes[e.targetIndex].id);
			else if (e.targetIndex === idx) out.push(this.graph.nodes[e.sourceIndex].id);
			if (out.length >= 12) break;
		}
		return out;
	}

	drain(simFrame: number): void {
		const p = this.engine.params;
		if (this.edgesDirty) {
			this.renderer.setEdges(this.liveEdges);
			this.edgesDirty = false;
		}

		const proj = this.projectionDays();
		const chrono = this.chronoOffsetDays();
		p[PARAM_IDX.projectionDays] = Math.max(0, proj);
		const decayActive = this.hasLiveDecay || chrono !== 0 || this.lastChrono !== 0;
		if (decayActive && (simFrame - this.lastDecayFrame >= 6 || proj !== this.lastProj || chrono !== this.lastChrono)) {
			this.recomputeDecay(proj, chrono);
			this.lastDecayFrame = simFrame;
			this.lastProj = proj;
			this.lastChrono = chrono;
		}

		if (this.active) {
			const dur = LIVE_DURATION[this.active.kind] ?? 300;
			const elapsed = simFrame - this.active.startFrame;
			if (elapsed > dur + 140) {
				this.active = null;
				p[PARAM_IDX.liveKind] = LIVE_KIND.none;
				p[PARAM_IDX.liveEnergy] = 0;
			} else {
				p[PARAM_IDX.liveKind] = this.active.kind;
				p[PARAM_IDX.liveFrame] = Math.max(0, elapsed);
				p[PARAM_IDX.liveEnergy] = this.energyEnvelope(this.active, elapsed);
			}
		} else {
			p[PARAM_IDX.liveKind] = LIVE_KIND.none;
			p[PARAM_IDX.liveEnergy] = 0;
		}

		this.onApply?.({ simFrame, activeKind: p[PARAM_IDX.liveKind], eventsSeen: this.eventsSeen });
	}

	debugState(): { activeKind: number; liveEnergy: number; liveFrame: number; edgeCount: number; eventsSeen: number } {
		const p = this.engine.params;
		return {
			activeKind: p[PARAM_IDX.liveKind],
			liveEnergy: p[PARAM_IDX.liveEnergy],
			liveFrame: p[PARAM_IDX.liveFrame],
			edgeCount: this.liveEdges.length,
			eventsSeen: this.eventsSeen
		};
	}

	private energyEnvelope(ev: DecodedEvent, elapsed: number): number {
		if (elapsed < 0) return 0;
		const dur = LIVE_DURATION[ev.kind] ?? 300;
		if (ev.kind === LIVE_KIND.dreamStorm) {
			const ramp = Math.min(1, elapsed / 45);
			const ease = 1 - Math.max(0, (elapsed - (dur - 90)) / 90);
			return Math.max(0, ramp * Math.min(1, ease) * Math.min(1.4, 0.7 + ev.scalar * 0.02));
		}
		const attack = Math.min(1, elapsed / 24);
		const release = 1 - Math.max(0, (elapsed - dur) / 140);
		return Math.max(0, attack * Math.min(1, release));
	}

	private recomputeDecay(projectionDays: number, chronoOffsetDays = 0): void {
		const nowMs = this.engine.wallNowMs;
		const nodes = this.graph.nodes;
		if (chronoOffsetDays !== 0) {
			const evalMs = nowMs + (chronoOffsetDays + Math.max(0, projectionDays)) * MS_PER_DAY;
			for (let i = 0; i < nodes.length; i++) {
				const n = nodes[i];
				this.retention[i] =
					n.stability !== undefined || n.createdAt
						? retrievabilityAt(n.stability, n.lastAccessed, n.createdAt, evalMs)
						: Math.max(0.001, n.retention);
			}
		} else {
			for (let i = 0; i < nodes.length; i++) {
				const n = nodes[i];
				this.retention[i] =
					n.stability !== undefined && n.lastAccessed
						? liveRetrievability(n.stability, n.lastAccessed, nowMs, projectionDays)
						: Math.max(0.001, n.retention);
			}
		}
		this.renderer.uploadLiveRetention(this.retention);
	}

	refreshDecay(): void {
		const chrono = this.chronoOffsetDays();
		if (this.hasLiveDecay || chrono !== 0 || this.lastChrono !== 0) {
			this.recomputeDecay(this.projectionDays(), chrono);
			this.lastChrono = chrono;
		}
	}
}

function edgeKey(a: number, b: number): string {
	return a < b ? `${a}-${b}` : `${b}-${a}`;
}

function evTimestampMs(ev: VestigeEvent): number {
	const raw = (ev.data as { timestamp?: unknown } | undefined)?.timestamp;
	if (typeof raw !== 'string') return 0;
	const t = Date.parse(raw);
	return Number.isFinite(t) ? t : 0;
}

function str(v: unknown): string {
	return typeof v === 'string' ? v : '';
}
function num(v: unknown): number {
	return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}
function strArr(v: unknown): string[] {
	return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}
function decodePairs(v: unknown): [string, string][] {
	if (!Array.isArray(v)) return [];
	const out: [string, string][] = [];
	for (const pair of v) {
		if (Array.isArray(pair) && pair.length >= 2 && typeof pair[0] === 'string' && typeof pair[1] === 'string') {
			out.push([pair[0], pair[1]]);
		}
	}
	return out;
}
