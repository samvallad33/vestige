/**
 * Live WASM + Dual-Plane Telemetry Host Bridge connecting:
 *  - `vestige-observatory` (`wgpu` + `CubeCL` + 5 data-bound Slang->WGSL shaders WASM)
 *  - `vestige-audio` (`#![no_std]` zero-alloc `AudioWorklet` WASM over SharedArrayBuffer)
 *  - `GET /api/observatory/bootstrap` (`Strata` causal graph, head hashes, precedent stops)
 *  - `/ws` binary 256-byte `TelemetryFrame` + JSON `VestigeEvent` streams
 *
 * Strictly zero synthetic startup seeds, zero fake hashes, zero simulated bursts.
 */

import { base } from '$app/paths';
import {
	fetchObservatoryBootstrap,
	isNonZeroHexDigest,
	type GovernanceMode,
	type ObservatoryBootstrapResponse,
	type OperatorChainStatus,
	type OperatorStopItem,
	type StrataBootstrapEdge,
	type StrataBootstrapNode,
	type StrataHeadSummary
} from '$lib/api/vestige-client';
import { ReceiptReplayBuffer, TELEMETRY_FRAME_BYTES } from '$lib/observatory/receipt-replay';

export interface ObservatoryWasmModule {
	default?: (
		input?: { module_or_path: RequestInfo | URL } | RequestInfo | URL
	) => Promise<unknown>;
	mount_observatory(canvas: HTMLCanvasElement): Promise<void>;
	mount_observatory_offscreen?(width: number, height: number): Promise<void>;
	push_telemetry_frame(bytes: Uint8Array): boolean;
	clear_strata_graph(): void;
	upsert_strata_node(
		uidLo: number,
		uidHi: number,
		stability: number,
		retention: number,
		nodeKind: number,
		sealed: number,
		isLiveBirth: boolean
	): number;
	set_strata_edges(flatQuads: Uint32Array): void;
	solve_strata_layout(iterations: number): void;
	pick_node_at_ndc(ndcX: number, ndcY: number): number;
	project_node_to_ndc(idx: number): Float32Array;
	node_uid_lo(idx: number): number;
	node_uid_hi(idx: number): number;
	set_hovered_node(idx: number): void;
	set_selected_node(idx: number): void;
	focus_on_node(idx: number): void;
	set_active_sector?(sectorId: number): void;
	set_camera_orbit?(yaw: number, pitch: number, distance: number): void;
	reset_camera?(): void;
	step_and_render(dtSec: number, width: number, height: number): void;
	step_and_render_offscreen?(dtSec: number, width: number, height: number): Promise<Uint8Array>;
	drain_audio_triggers(outFloats: Float32Array): number;
	events_dropped_count(): bigint;
}

export type TelemetryTone = 'cyan' | 'emerald' | 'amber' | 'rose' | 'violet';

export interface DecodedTelemetrySummary {
	uid: string;
	seq: number;
	timestampMs: number;
	kind: number;
	kindName: string;
	badge: string;
	tone: TelemetryTone;
	runtime: string;
	sessionKey: string;
	tool: string;
	target: string;
	ruleId: string;
	owaspAsi: string;
	receiptDigest: string;
	detail: string;
	stdoutSlice?: string;
	latencyUs?: number;
	relatedNodeId?: string;
}

export interface LiveAgentSession {
	key: string;
	runtime: string;
	sessionHex: string;
	passCount: number;
	blockCount: number;
	lastTool: string;
	lastTarget: string;
	lastLatencyUs: number;
	lastSeenMs: number;
}

export interface LivePassportBranch {
	branchId: string;
	parentBranchId: string;
	status: 'FORK' | 'JOIN' | 'QUARANTINE';
	label: string;
	updatedAtMs: number;
}

export interface ProjectedDiegeticCallout {
	key: string;
	nodeId: string;
	gpuIdx: number;
	tx: number;
	ty: number;
	side: 1 | -1;
	offsetY: number;
	eyebrow: string;
	primary: string;
	ageLabel: string;
	mode: 'commit' | 'block' | 'lock';
}

export interface ObservatoryStatus {
	connected: boolean;
	daemonVersion: string;
	daemonUptimeSecs: number;
	wasmReady: boolean;
	audioReady: boolean;
	sharedArrayBuffer: boolean;
	eventsDropped: number;
	frameCount: number;
	lastKind: string;
	pulseTone: TelemetryTone;
	pulseEnergy: number;
	railFlash: 'none' | 'block' | 'commit' | 'rsb';
	rsbCount: number;
	passCount: number;
	warnCount: number;
	blockCount: number;
	commitCount: number;
	passportCount: number;
	lastLatencyUs: number;
	p50LatencyUs: number;
	p99LatencyUs: number;
	latencyHistory: number[];
	lastRuntime: string;
	lastTool: string;
	lastMerkleTip: string;
	lastPtySlice: string;
	totalMemories: number;
	suppressedCount: number;
	strata: StrataHeadSummary;
	governanceMode: GovernanceMode;
	pendingPrCount: number;
	operatorChain: OperatorChainStatus | null;
	nodes: StrataBootstrapNode[];
	edges: StrataBootstrapEdge[];
	hoveredNodeId: string | null;
	selectedNodeId: string | null;
	callouts: ProjectedDiegeticCallout[];
	activeSessions: LiveAgentSession[];
	activePassports: LivePassportBranch[];
	recentEvents: DecodedTelemetrySummary[];
}

export interface ObservatoryHostCallbacks {
	onStatus?: (status: ObservatoryStatus) => void;
	onNodeSelected?: (node: StrataBootstrapNode | null) => void;
}

export const RUNTIME_NAMES: readonly string[] = [
	'Unknown',
	'Claude Code',
	'Codex',
	'Antigravity',
	'Cursor',
	'Windsurf',
	'Gemini CLI',
	'Cline',
	'GitHub Copilot',
	'Roo Code',
	'Kilo Code',
	'Continue',
	'Zed',
	'Amp',
	'Kiro',
	'Amazon Q',
	'Goose',
	'Crush',
	'Aider',
	'OpenCode',
	'Junie',
	'Trae',
	'Devin',
	'Factory Droid',
	'MCP Client'
];

const PASSPORT_KINDS: Array<'FORK' | 'JOIN' | 'QUARANTINE'> = ['FORK', 'JOIN', 'QUARANTINE'];
const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

let cachedWasmModPromise: Promise<ObservatoryWasmModule> | null = null;
let cachedSwapchainStatus: 'unknown' | 'surface' | 'offscreen' | 'none' = 'unknown';
let globalOffscreenBusy = false;
let sharedBlitCanvas: HTMLCanvasElement | null = null;
let sharedBlitCtx: CanvasRenderingContext2D | null = null;

async function detectWebGpuMode(): Promise<'surface' | 'offscreen' | 'none'> {
	if (cachedSwapchainStatus !== 'unknown') return cachedSwapchainStatus;
	if (typeof navigator === 'undefined' || !navigator.gpu) {
		cachedSwapchainStatus = 'none';
		return 'none';
	}
	try {
		const adapter = await navigator.gpu.requestAdapter();
		if (!adapter) {
			cachedSwapchainStatus = 'none';
			return 'none';
		}
		const info = (
			adapter as GPUAdapter & {
				info?: {
					vendor?: string;
					architecture?: string;
					description?: string;
					isFallbackAdapter?: boolean;
				};
			}
		).info;
		const sig = `${info?.vendor ?? ''} ${info?.architecture ?? ''} ${info?.description ?? ''}`.toLowerCase();
		if (
			info?.isFallbackAdapter === true ||
			sig.includes('llvmpipe') ||
			sig.includes('lavapipe') ||
			sig.includes('swiftshader') ||
			sig.includes('mesa') ||
			navigator.webdriver === true
		) {
			cachedSwapchainStatus = 'offscreen';
			return 'offscreen';
		}
		cachedSwapchainStatus = 'surface';
		return 'surface';
	} catch {
		cachedSwapchainStatus = 'none';
		return 'none';
	}
}

async function loadObservatoryWasm(): Promise<ObservatoryWasmModule> {
	if (!cachedWasmModPromise) {
		cachedWasmModPromise = (async () => {
			const modUrl = `${base}/wasm/vestige_observatory.js`;
			const mod = (await import(/* @vite-ignore */ modUrl)) as ObservatoryWasmModule;
			if (mod.default) {
				await mod.default({ module_or_path: `${base}/wasm/vestige_observatory_bg.wasm` });
			}
			return mod;
		})();
	}
	return cachedWasmModPromise;
}

export function modeToSectorId(mode: string): number {
	const m = mode.trim().toLowerCase();
	if (m === 'guard') return 1;
	if (m === 'graph' || m === 'explore' || m === 'patterns' || m === 'duplicates') return 2;
	if (
		m === 'field' ||
		m === 'activation' ||
		m === 'importance' ||
		m === 'dreams' ||
		m === 'schedule'
	) {
		return 3;
	}
	if (m === 'trace' || m === 'causal' || m === 'reasoning' || m === 'contradictions') return 4;
	if (m === 'ledger' || m === 'blackbox' || m === 'timeline' || m === 'memory-prs') return 5;
	if (
		m === 'memories' ||
		m === 'memory' ||
		m === 'feed' ||
		m === 'healing' ||
		m === 'intentions' ||
		m === 'stats' ||
		m === 'system' ||
		m === 'settings'
	) {
		return 6;
	}
	return 0;
}

export function hexSlice(bytes: Uint8Array, offset: number, count: number): string {
	let out = '';
	const end = Math.min(bytes.length, offset + count);
	for (let i = offset; i < end; i++) {
		out += bytes[i].toString(16).padStart(2, '0');
	}
	return out;
}

export function decodeUtf8Field(bytes: Uint8Array, offset: number, maxLen: number): string {
	const end = Math.min(bytes.length, offset + maxLen);
	let stop = offset;
	while (stop < end && bytes[stop] !== 0) {
		stop += 1;
	}
	if (stop <= offset) return '';
	return utf8Decoder.decode(bytes.subarray(offset, stop)).trim();
}

export function decodePreToolUseFrame(bytes: Uint8Array): {
	seq: number;
	timestampMs: number;
	runtimeId: number;
	runtimeName: string;
	verdict: number;
	blockReason: number;
	latencyUs: number;
	toolLabel: string;
	sessionHashHex: string;
	ruleId: string;
	owaspAsi: string;
	receiptDigest: string;
	targetPreview: string;
	targetResourceLo: number;
	targetResourceHi: number;
} | null {
	if (bytes.byteLength !== TELEMETRY_FRAME_BYTES || bytes[5] !== 2) return null;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const seq = Number(view.getBigUint64(8, true));
	const tsUs = Number(view.getBigUint64(16, true));
	const timestampMs = tsUs > 0 ? Math.floor(tsUs / 1000) : Date.now();
	const runtimeId = bytes[24];
	const verdict = bytes[25];
	const blockReason = bytes[26];
	const labelLen = Math.min(32, bytes[27]);
	const latencyUs = view.getUint32(28, true);
	const targetResourceLo = view.getUint32(40, true);
	const targetResourceHi = view.getUint32(44, true);
	const toolLabel = decodeUtf8Field(bytes, 48, labelLen) || 'Tool';
	const sessionBig = view.getBigUint64(80, true);
	const sessionHashHex = sessionBig === 0n ? '' : sessionBig.toString(16).padStart(16, '0');
	const targetPreviewLen = Math.min(96, bytes[152]);
	const ruleIdLen = Math.min(24, bytes[153]);
	const owaspAsiLen = Math.min(8, bytes[154]);
	const ruleId = ruleIdLen > 0 ? decodeUtf8Field(bytes, 88, ruleIdLen) : '';
	const owaspAsi = owaspAsiLen > 0 ? decodeUtf8Field(bytes, 112, owaspAsiLen) : '';
	const rawReceiptHex = hexSlice(bytes, 120, 32);
	const receiptDigest = isNonZeroHexDigest(rawReceiptHex) ? rawReceiptHex : '';
	const targetPreview =
		targetPreviewLen > 0 ? decodeUtf8Field(bytes, 160, targetPreviewLen) : '';

	return {
		seq,
		timestampMs,
		runtimeId,
		runtimeName: RUNTIME_NAMES[runtimeId] ?? 'Unknown',
		verdict,
		blockReason,
		latencyUs,
		toolLabel,
		sessionHashHex,
		ruleId,
		owaspAsi,
		receiptDigest,
		targetPreview,
		targetResourceLo,
		targetResourceHi
	};
}

function nodeKindFromType(nodeType: string): number {
	const t = nodeType.toLowerCase();
	if (t.includes('rule') || t.includes('directive') || t.includes('policy') || t.includes('antibody')) {
		return 1;
	}
	return 0;
}

function edgeKindFromType(edgeType: string): number {
	const t = edgeType.toLowerCase();
	if (t.includes('super') || t.includes('replace')) return 1;
	if (t.includes('contra') || t.includes('conflict') || t.includes('block')) return 2;
	if (t.includes('passport') || t.includes('fork')) return 3;
	return 0;
}

function formatAgeSeconds(timestampMs: number, nowMs: number): string {
	const sec = Math.max(0, Math.floor((nowMs - timestampMs) / 1000));
	if (sec < 60) return `00:${String(sec).padStart(2, '0')}s AGO`;
	const min = Math.floor(sec / 60);
	const rem = sec % 60;
	if (min < 60) return `${String(min).padStart(2, '0')}m:${String(rem).padStart(2, '0')}s AGO`;
	const hr = Math.floor(min / 60);
	return `${hr}h AGO`;
}

function percentile(values: number[], q: number): number {
	if (values.length === 0) return 0;
	const sorted = [...values].sort((a, b) => a - b);
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * q)));
	return sorted[idx];
}

export class ObservatoryHost {
	readonly replay = new ReceiptReplayBuffer(2048);
	private wasm: ObservatoryWasmModule | null = null;
	private useOffscreenWgpu = false;

	private ws: WebSocket | null = null;
	private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
	private rafId: number | null = null;
	private destroyed = false;
	private lastTs = 0;
	private hudTickAccum = 0;
	private canvas: HTMLCanvasElement | null = null;
	private ctx2d: CanvasRenderingContext2D | null = null;
	private audioCtx: AudioContext | null = null;
	private workletNode: AudioWorkletNode | null = null;
	private sabCtrl: Int32Array | null = null;
	private sabData: Float32Array | null = null;
	private readonly triggerScratch = new Float32Array(32);

	private mode = 'Palace';
	private connected = false;
	private daemonVersion = '';
	private daemonUptimeSecs = 0;
	private wasmReady = false;
	private audioReady = false;
	private eventsDropped = 0;
	private lastKind = 'IDLE';
	private pausedForScrub = false;
	private pulseEnergy = 0;
	private pulseTone: TelemetryTone = 'cyan';
	private railFlash: 'none' | 'block' | 'commit' | 'rsb' = 'none';
	private railFlashTimer = 0;
	private orbitYaw = 0;
	private orbitPitch = 0.35;
	private orbitDistance = 6.2;

	private rsbCount = 0;
	private passCount = 0;
	private warnCount = 0;
	private blockCount = 0;
	private commitCount = 0;
	private passportCount = 0;
	private lastLatencyUs = 0;
	private latencyHistory: number[] = [];
	private lastRuntime = '';
	private lastTool = '';
	private lastMerkleTip = '';
	private lastPtySlice = '';

	private totalMemories = 0;
	private suppressedCount = 0;
	private strata: StrataHeadSummary = {
		isStrata: false,
		headSeq: 0,
		headFrameHash: '',
		prevSegmentHash: '',
		meshDigest: '',
		clockMs: 0,
		checkpointCount: 0,
		proofHeader: null
	};
	private governanceMode: GovernanceMode = 'risk_gated';
	private pendingPrCount = 0;
	private operatorChain: OperatorChainStatus | null = null;

	private nodes: StrataBootstrapNode[] = [];
	private edges: StrataBootstrapEdge[] = [];
	private knownNodeIds = new Set<string>();
	private idToGpuIdx = new Map<string, number>();
	private gpuIdxToNode = new Map<number, StrataBootstrapNode>();
	private uidKeyToNode = new Map<string, { idx: number; node: StrataBootstrapNode }>();

	private hoveredGpuIdx = -1;
	private selectedGpuIdx = -1;
	private hoveredNodeId: string | null = null;
	private selectedNodeId: string | null = null;
	private liveHighlightPins = new Map<
		number,
		{ mode: 'commit' | 'block' | 'lock'; label: string; timestampMs: number }
	>();
	private callouts: ProjectedDiegeticCallout[] = [];

	private sessionMap = new Map<string, LiveAgentSession>();
	private passportMap = new Map<string, LivePassportBranch>();
	private recentEvents: DecodedTelemetrySummary[] = [];
	private seenDigests = new Set<string>();
	private bootstrapInFlight = false;

	private callbacks: ObservatoryHostCallbacks;

	constructor(callbacks: ObservatoryHostCallbacks = {}) {
		this.callbacks = callbacks;
	}

	setMode(mode: string): void {
		this.mode = mode;
		this.wasm?.set_active_sector?.(modeToSectorId(mode));
	}

	setCameraOrbit(yaw: number, pitch: number, distance: number): void {
		this.orbitYaw = yaw;
		this.orbitPitch = Math.max(-1.15, Math.min(1.15, pitch));
		this.orbitDistance = Math.max(2.0, Math.min(14.0, distance));
		this.wasm?.set_camera_orbit?.(this.orbitYaw, this.orbitPitch, this.orbitDistance);
		this.updateProjectedCallouts();
	}

	resetCamera(): void {
		this.orbitYaw = 0;
		this.orbitPitch = 0.35;
		this.orbitDistance = 6.2;
		this.wasm?.reset_camera?.();
		this.updateProjectedCallouts();
	}

	private clientToNdc(clientX: number, clientY: number): { ndcX: number; ndcY: number } | null {
		if (!this.canvas) return null;
		const rect = this.canvas.getBoundingClientRect();
		if (rect.width <= 1 || rect.height <= 1) return null;
		const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
		const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
		return { ndcX, ndcY };
	}

	hoverAtClient(clientX: number, clientY: number): StrataBootstrapNode | null {
		if (!this.wasm) return null;
		const ndc = this.clientToNdc(clientX, clientY);
		if (!ndc) return null;
		const idx = this.wasm.pick_node_at_ndc(ndc.ndcX, ndc.ndcY);
		if (idx !== this.hoveredGpuIdx) {
			this.hoveredGpuIdx = idx;
			this.wasm.set_hovered_node(idx);
			const hit = idx >= 0 ? (this.gpuIdxToNode.get(idx) ?? null) : null;
			this.hoveredNodeId = hit?.id ?? null;
			this.updateProjectedCallouts();
			this.notify();
		}
		return idx >= 0 ? (this.gpuIdxToNode.get(idx) ?? null) : null;
	}

	selectAtClient(clientX: number, clientY: number): StrataBootstrapNode | null {
		if (!this.wasm) return null;
		const ndc = this.clientToNdc(clientX, clientY);
		if (!ndc) return null;
		const idx = this.wasm.pick_node_at_ndc(ndc.ndcX, ndc.ndcY);
		if (idx >= 0) {
			return this.selectNodeByGpuIdx(idx);
		}
		return null;
	}

	selectNodeById(memoryId: string | null): StrataBootstrapNode | null {
		if (!memoryId) {
			this.selectedGpuIdx = -1;
			this.selectedNodeId = null;
			this.wasm?.set_selected_node(-1);
			this.updateProjectedCallouts();
			this.callbacks.onNodeSelected?.(null);
			this.notify();
			return null;
		}
		const idx = this.idToGpuIdx.get(memoryId);
		if (idx === undefined) return null;
		return this.selectNodeByGpuIdx(idx);
	}

	private selectNodeByGpuIdx(idx: number): StrataBootstrapNode | null {
		this.selectedGpuIdx = idx;
		const node = this.gpuIdxToNode.get(idx) ?? null;
		this.selectedNodeId = node?.id ?? null;
		if (this.wasm) {
			this.wasm.set_selected_node(idx);
			this.wasm.focus_on_node(idx);
		}
		this.updateProjectedCallouts();
		this.callbacks.onNodeSelected?.(node);
		this.notify();
		return node;
	}

	setGovernanceModeLocal(mode: GovernanceMode): void {
		this.governanceMode = mode;
		this.notify();
	}

	async syncBootstrap(animateNewNodes = false): Promise<void> {
		if (this.bootstrapInFlight || this.destroyed) return;
		this.bootstrapInFlight = true;
		try {
			const data: ObservatoryBootstrapResponse = await fetchObservatoryBootstrap();
			if (this.destroyed) return;

			this.totalMemories = data.totalMemories;
			this.strata = {
				isStrata: data.strata?.isStrata ?? data.isStrata,
				headSeq: data.strata?.headSeq ?? data.headSeq,
				headFrameHash: isNonZeroHexDigest(data.headFrameHash) ? data.headFrameHash : '',
				prevSegmentHash: isNonZeroHexDigest(data.prevSegmentHash) ? data.prevSegmentHash : '',
				meshDigest: isNonZeroHexDigest(data.meshDigest) ? data.meshDigest : '',
				clockMs: data.strata?.clockMs ?? data.clockMs,
				checkpointCount: data.strata?.checkpointCount ?? data.checkpointCount,
				proofHeader: data.strata?.proofHeader ?? data.proofHeader
			};
			if (this.strata.headFrameHash) {
				this.lastMerkleTip = this.strata.headFrameHash;
			}
			this.governanceMode = data.governance?.mode ?? data.mode ?? 'risk_gated';
			this.pendingPrCount = data.governance?.pendingCount ?? data.pendingCount ?? 0;
			this.operatorChain = data.operator?.chain ?? null;

			this.nodes = data.nodes ?? [];
			this.edges = data.edges ?? [];
			this.uploadGraphToWasm(animateNewNodes);
			this.hydrateHistoricalStops(data.stops ?? []);
			this.updateProjectedCallouts();
			this.notify();
		} catch {
			// Offline or daemon unreachable; UI stays in honest zero/offline state
		} finally {
			this.bootstrapInFlight = false;
		}
	}

	private uploadGraphToWasm(animateNewNodes: boolean): void {
		const hadPreviousLoad = this.knownNodeIds.size > 0;
		this.idToGpuIdx.clear();
		this.gpuIdxToNode.clear();
		this.uidKeyToNode.clear();

		if (!this.wasm) {
			for (const n of this.nodes) {
				this.knownNodeIds.add(n.id);
			}
			return;
		}

		if (this.nodes.length === 0) {
			this.wasm.clear_strata_graph();
			this.knownNodeIds.clear();
			return;
		}

		const nowMs = Date.now();
		for (const n of this.nodes) {
			const isBirth = animateNewNodes && hadPreviousLoad && !this.knownNodeIds.has(n.id);
			const idx = this.wasm.upsert_strata_node(
				n.uidLo >>> 0,
				n.uidHi >>> 0,
				Math.max(0.1, n.storageStrength || 1.0),
				Math.max(0.05, Math.min(1.0, n.retention || 0.5)),
				nodeKindFromType(n.nodeType),
				n.sealed ? 1 : 0,
				isBirth
			);
			this.knownNodeIds.add(n.id);
			if (idx >= 0) {
				this.idToGpuIdx.set(n.id, idx);
				this.gpuIdxToNode.set(idx, n);
				this.uidKeyToNode.set(`${n.uidHi >>> 0}:${n.uidLo >>> 0}`, { idx, node: n });
				if (isBirth) {
					this.liveHighlightPins.set(idx, {
						mode: 'commit',
						label: `SAVED // ${n.label.slice(0, 34)}`,
						timestampMs: nowMs
					});
					this.triggerRailFlash('commit');
				}
			}
		}

		const validEdgeQuads: number[] = [];
		for (const e of this.edges) {
			const srcIdx = this.idToGpuIdx.get(e.source);
			const dstIdx = this.idToGpuIdx.get(e.target);
			if (srcIdx === undefined || dstIdx === undefined) continue;
			const wQ16 = Math.max(1024, Math.round((e.weight || 0.5) * 65536));
			validEdgeQuads.push(srcIdx, dstIdx, edgeKindFromType(e.edgeType), wQ16);
		}
		this.wasm.set_strata_edges(new Uint32Array(validEdgeQuads));
		this.wasm.solve_strata_layout(32);

		if (this.selectedNodeId) {
			const nextSel = this.idToGpuIdx.get(this.selectedNodeId);
			if (nextSel !== undefined) {
				this.selectedGpuIdx = nextSel;
				this.wasm.set_selected_node(nextSel);
			}
		}
	}

	private hydrateHistoricalStops(stops: OperatorStopItem[]): void {
		for (let i = stops.length - 1; i >= 0; i--) {
			const s = stops[i];
			const digest = s.digest ?? '';
			if (digest && this.seenDigests.has(digest)) continue;
			if (digest) this.seenDigests.add(digest);

			const isStop = s.decision?.toUpperCase() === 'STOP' || s.decision?.toUpperCase() === 'BLOCK';
			const tsMs = s.ts_utc ? Date.parse(s.ts_utc) || Date.now() : Date.now();
			const runtimeLabel = s.source ? s.source : 'Agent';
			const tool = s.tool || 'Gate';
			const target = s.action_preview || s.detail || '';
			const ruleId = s.rule || '';

			const summary: DecodedTelemetrySummary = {
				uid: digest || `hist-${i}-${tsMs}`,
				seq: 0,
				timestampMs: tsMs,
				kind: 2,
				kindName: 'OperatorPreToolUse',
				badge: isStop ? 'BLOCK' : 'PASS',
				tone: isStop ? 'rose' : 'emerald',
				runtime: runtimeLabel,
				sessionKey: s.session ?? '',
				tool,
				target,
				ruleId,
				owaspAsi: '',
				receiptDigest: digest,
				detail: `${tool}${target ? ` :: ${target}` : ''}${ruleId ? ` [${ruleId}]` : ''}`
			};
			this.recentEvents = [summary, ...this.recentEvents].slice(0, 256);
		}
	}

	private triggerRailFlash(kind: 'block' | 'commit' | 'rsb'): void {
		this.railFlash = kind;
		this.railFlashTimer = 0.28;
	}

	private updateProjectedCallouts(): void {
		if (!this.wasm || !this.canvas) {
			this.callouts = [];
			return;
		}
		const cw = this.canvas.clientWidth;
		const ch = this.canvas.clientHeight;
		if (cw <= 2 || ch <= 2) {
			this.callouts = [];
			return;
		}

		const nowMs = Date.now();
		for (const [idx, pin] of this.liveHighlightPins.entries()) {
			if (nowMs - pin.timestampMs > 9500) {
				this.liveHighlightPins.delete(idx);
			}
		}

		const candidateIndices: Array<{
			idx: number;
			mode: 'commit' | 'block' | 'lock';
			overridePrimary?: string;
			tsMs: number;
		}> = [];

		if (this.selectedGpuIdx >= 0) {
			candidateIndices.push({
				idx: this.selectedGpuIdx,
				mode: 'lock',
				tsMs: nowMs
			});
		}
		if (this.hoveredGpuIdx >= 0 && this.hoveredGpuIdx !== this.selectedGpuIdx) {
			candidateIndices.push({
				idx: this.hoveredGpuIdx,
				mode: 'lock',
				tsMs: nowMs
			});
		}
		for (const [idx, pin] of this.liveHighlightPins.entries()) {
			if (candidateIndices.length >= 3) break;
			if (candidateIndices.some((c) => c.idx === idx)) continue;
			candidateIndices.push({
				idx,
				mode: pin.mode,
				overridePrimary: pin.label,
				tsMs: pin.timestampMs
			});
		}

		const nextCallouts: ProjectedDiegeticCallout[] = [];
		candidateIndices.forEach((cand, slot) => {
			if (!this.wasm) return;
			const proj = this.wasm.project_node_to_ndc(cand.idx);
			if (!proj || proj.length < 4 || proj[3] < 0.5) return;
			const tx = (proj[0] * 0.5 + 0.5) * cw;
			const ty = (0.5 - proj[1] * 0.5) * ch;
			if (tx < 24 || tx > cw - 24 || ty < 24 || ty > ch - 24) return;

			const node = this.gpuIdxToNode.get(cand.idx);
			const side: 1 | -1 = tx > cw * 0.58 ? -1 : 1;
			const offsetY = slot === 1 ? 54 : -56;
			const shortId = node ? node.id.slice(0, 14) : `NODE-${cand.idx}`;
			const retentionPct = node ? `${Math.round(node.retention * 100)}% FSRS` : 'LIVE GATE';
			const createdMs = node ? Date.parse(node.createdAt) || cand.tsMs : cand.tsMs;

			nextCallouts.push({
				key: `${cand.idx}-${cand.mode}`,
				nodeId: node?.id ?? '',
				gpuIdx: cand.idx,
				tx: Math.round(tx),
				ty: Math.round(ty),
				side,
				offsetY,
				eyebrow: `STRATA // ${shortId} · ${retentionPct}`,
				primary: cand.overridePrimary ?? (node ? node.label.slice(0, 38) : 'Intercept Prism'),
				ageLabel: formatAgeSeconds(createdMs, nowMs),
				mode: cand.mode
			});
		});

		this.callouts = nextCallouts;
	}

	private notify(): void {
		const activeSessions = [...this.sessionMap.values()].sort(
			(a, b) => b.lastSeenMs - a.lastSeenMs
		);
		const activePassports = [...this.passportMap.values()].sort(
			(a, b) => b.updatedAtMs - a.updatedAtMs
		);

		this.callbacks.onStatus?.({
			connected: this.connected,
			daemonVersion: this.daemonVersion,
			daemonUptimeSecs: this.daemonUptimeSecs,
			wasmReady: this.wasmReady,
			audioReady: this.audioReady,
			sharedArrayBuffer:
				typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated === true,
			eventsDropped: this.eventsDropped,
			frameCount: this.replay.length,
			lastKind: this.lastKind,
			pulseTone: this.pulseTone,
			pulseEnergy: this.pulseEnergy,
			railFlash: this.railFlash,
			rsbCount: this.rsbCount,
			passCount: this.passCount,
			warnCount: this.warnCount,
			blockCount: this.blockCount,
			commitCount: this.commitCount,
			passportCount: this.passportCount,
			lastLatencyUs: this.lastLatencyUs,
			p50LatencyUs: percentile(this.latencyHistory, 0.5),
			p99LatencyUs: percentile(this.latencyHistory, 0.99),
			latencyHistory: this.latencyHistory,
			lastRuntime: this.lastRuntime,
			lastTool: this.lastTool,
			lastMerkleTip: this.lastMerkleTip,
			lastPtySlice: this.lastPtySlice,
			totalMemories: this.totalMemories,
			suppressedCount: this.suppressedCount,
			strata: this.strata,
			governanceMode: this.governanceMode,
			pendingPrCount: this.pendingPrCount,
			operatorChain: this.operatorChain,
			nodes: this.nodes,
			edges: this.edges,
			hoveredNodeId: this.hoveredNodeId,
			selectedNodeId: this.selectedNodeId,
			callouts: this.callouts,
			activeSessions,
			activePassports,
			recentEvents: this.recentEvents
		});
	}

	async mount(canvas: HTMLCanvasElement, mode = 'Palace', wsUrl?: string): Promise<void> {
		this.canvas = canvas;
		this.mode = mode;
		const dpr = Math.min(window.devicePixelRatio || 1, 2);
		const w = Math.max(2, Math.floor((canvas.clientWidth || window.innerWidth) * dpr));
		const h = Math.max(2, Math.floor((canvas.clientHeight || window.innerHeight) * dpr));
		canvas.width = w;
		canvas.height = h;

		const gpuMode = await detectWebGpuMode();
		if (this.destroyed) return;

		if (gpuMode === 'surface') {
			try {
				const mod = await loadObservatoryWasm();
				await mod.mount_observatory(canvas);
				mod.set_active_sector?.(modeToSectorId(mode));
				this.wasm = mod;
				this.useOffscreenWgpu = false;
				this.wasmReady = true;
			} catch {
				this.wasmReady = false;
				this.ctx2d = canvas.getContext('2d');
			}
		} else if (gpuMode === 'offscreen') {
			try {
				const mod = await loadObservatoryWasm();
				if (!mod.mount_observatory_offscreen || !mod.step_and_render_offscreen) {
					throw new Error('offscreen entrypoints missing');
				}
				const rw = Math.max(64, Math.min(960, Math.floor(w * 0.72)));
				const rh = Math.max(64, Math.min(600, Math.floor(h * 0.72)));
				await mod.mount_observatory_offscreen(rw, rh);
				mod.set_active_sector?.(modeToSectorId(mode));
				this.ctx2d = canvas.getContext('2d');
				if (!sharedBlitCanvas) {
					sharedBlitCanvas = document.createElement('canvas');
					sharedBlitCanvas.width = rw;
					sharedBlitCanvas.height = rh;
					sharedBlitCtx = sharedBlitCanvas.getContext('2d');
				} else if (this.ctx2d) {
					this.ctx2d.drawImage(sharedBlitCanvas, 0, 0, w, h);
				}
				this.wasm = mod;
				this.useOffscreenWgpu = true;
				this.wasmReady = true;
			} catch {
				this.wasmReady = false;
				this.ctx2d = canvas.getContext('2d');
			}
		} else {
			this.wasmReady = false;
			this.ctx2d = canvas.getContext('2d');
		}

		if (this.destroyed) return;
		void this.syncBootstrap(false);
		this.connectSocket(wsUrl);
		this.startLoop();
		this.notify();
	}

	async enableAudio(): Promise<boolean> {
		if (this.audioReady || typeof window === 'undefined') return this.audioReady;
		try {
			const ctx = new AudioContext({ sampleRate: 48_000 });
			await ctx.audioWorklet.addModule(`${base}/wasm/vestige-audio-worklet.js`);
			const resp = await fetch(`${base}/wasm/vestige_audio.wasm`);
			const wasmBytes = await resp.arrayBuffer();

			let sabControl: SharedArrayBuffer | undefined;
			let sabPayload: SharedArrayBuffer | undefined;
			if (typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated) {
				sabControl = new SharedArrayBuffer(8);
				sabPayload = new SharedArrayBuffer(64 * 6 * 4);
				this.sabCtrl = new Int32Array(sabControl);
				this.sabData = new Float32Array(sabPayload);
			}

			const node = new AudioWorkletNode(ctx, 'vestige-audio-worklet', {
				numberOfOutputs: 1,
				outputChannelCount: [2],
				processorOptions: { wasmBytes, sabControl, sabPayload }
			});
			node.connect(ctx.destination);
			await ctx.resume();
			this.audioCtx = ctx;
			this.workletNode = node;
			this.audioReady = true;
			this.notify();
			return true;
		} catch {
			return false;
		}
	}

	private pushAudioTrigger(
		voiceKind: number,
		azimuth: number,
		elevation: number,
		paramA: number
	): void {
		if (!this.audioReady) return;
		if (this.sabCtrl && this.sabData) {
			const cap = 64;
			const head = Atomics.load(this.sabCtrl, 0);
			const next = (head + 1) % cap;
			if (next !== Atomics.load(this.sabCtrl, 1)) {
				const off = head * 6;
				this.sabData[off] = voiceKind;
				this.sabData[off + 1] = azimuth;
				this.sabData[off + 2] = elevation;
				this.sabData[off + 3] = 1.0;
				this.sabData[off + 4] = paramA;
				this.sabData[off + 5] = head % 8;
				Atomics.store(this.sabCtrl, 0, next);
			}
		} else if (this.workletNode) {
			this.workletNode.port.postMessage({
				type: 'trigger',
				voiceKind,
				azimuth,
				elevation,
				distance: 1.0,
				paramA,
				paramB: 0
			});
		}
	}

	private pushLatencySample(us: number): void {
		if (us <= 0) return;
		this.latencyHistory = [...this.latencyHistory.slice(-31), us];
	}

	private recordAgentSession(
		runtimeName: string,
		sessionHex: string,
		tool: string,
		target: string,
		latencyUs: number,
		isBlock: boolean,
		timestampMs: number
	): string {
		const key = `${runtimeName}::${sessionHex || 'local'}`;
		const prev = this.sessionMap.get(key);
		this.sessionMap.set(key, {
			key,
			runtime: runtimeName,
			sessionHex: sessionHex ? sessionHex.slice(0, 8) : 'DIRECT',
			passCount: (prev?.passCount ?? 0) + (isBlock ? 0 : 1),
			blockCount: (prev?.blockCount ?? 0) + (isBlock ? 1 : 0),
			lastTool: tool,
			lastTarget: target,
			lastLatencyUs: latencyUs > 0 ? latencyUs : (prev?.lastLatencyUs ?? 0),
			lastSeenMs: timestampMs
		});
		return key;
	}

	ingestFrameBytes(bytes: Uint8Array, recordInReplay = true): void {
		const rec = recordInReplay ? this.replay.push(bytes) : null;
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		const kind = bytes[5];
		const seq = Number(view.getBigUint64(8, true));
		const tsUs = Number(view.getBigUint64(16, true));
		const timestampMs = tsUs > 0 ? Math.floor(tsUs / 1000) : Date.now();
		const kindName = rec?.kindName ?? `Kind(${kind})`;
		this.lastKind = kindName;

		if (!this.pausedForScrub && this.wasm) {
			this.wasm.push_telemetry_frame(bytes);
		}

		let entry: DecodedTelemetrySummary | null = null;

		if (kind === 1) {
			const candidates = view.getUint32(40, true);
			const winners = Math.min(4, view.getUint32(44, true));
			const rsbQ16 = view.getInt32(96, true);
			this.rsbCount += 1;
			this.pulseEnergy = 0.92;
			this.pulseTone = 'cyan';
			this.triggerRailFlash('rsb');

			let matchedNodeId: string | undefined;
			for (let i = 0; i < winners; i++) {
				const lo = view.getUint32(48 + i * 8, true);
				const hi = view.getUint32(52 + i * 8, true);
				const found = this.uidKeyToNode.get(`${hi >>> 0}:${lo >>> 0}`);
				if (found) {
					if (!matchedNodeId) matchedNodeId = found.node.id;
					this.liveHighlightPins.set(found.idx, {
						mode: 'lock',
						label: `RSB RECALL // ${found.node.label.slice(0, 30)}`,
						timestampMs
					});
				}
			}

			entry = {
				uid: `rsb-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				badge: 'RSB',
				tone: 'cyan',
				runtime: 'Strata Kernel',
				sessionKey: '',
				tool: 'recall',
				target: `${winners}/${candidates} causal nodes hydrated`,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: `RSB hydrated ${winners}/${candidates} Strata nodes · Δ${(rsbQ16 / 65536).toFixed(2)}`,
				relatedNodeId: matchedNodeId
			};
			this.pushAudioTrigger(3, 0.25, 0.1, 0.992);
		} else if (kind === 2) {
			const pre = decodePreToolUseFrame(bytes);
			if (pre) {
				if (pre.receiptDigest) {
					this.seenDigests.add(pre.receiptDigest);
				}
				this.lastRuntime = pre.runtimeName;
				this.lastTool = pre.toolLabel;
				if (pre.latencyUs > 0) {
					this.lastLatencyUs = pre.latencyUs;
					this.pushLatencySample(pre.latencyUs);
				}
				const isBlock = pre.verdict === 2;
				const isWarn = pre.verdict === 1;
				const sessKey = this.recordAgentSession(
					pre.runtimeName,
					pre.sessionHashHex,
					pre.toolLabel,
					pre.targetPreview,
					pre.latencyUs,
					isBlock,
					pre.timestampMs
				);

				if (isBlock) {
					this.blockCount += 1;
					this.pulseEnergy = 1.0;
					this.pulseTone = 'rose';
					this.triggerRailFlash('block');
					this.pushAudioTrigger(2, 0.4, -0.1, 0.95);
				} else if (isWarn) {
					this.warnCount += 1;
					this.pulseEnergy = 0.85;
					this.pulseTone = 'amber';
					this.pushAudioTrigger(1, 0.1, 0.1, 0.7);
				} else {
					this.passCount += 1;
					this.pulseEnergy = 0.72;
					this.pulseTone = 'emerald';
					this.pushAudioTrigger(1, -0.35, 0.05, 0.45);
				}

				// Locate newly upserted or existing target shard in WASM for 3D callout tethering
				let matchedNodeId: string | undefined;
				const targetHit = this.uidKeyToNode.get(
					`${pre.targetResourceHi >>> 0}:${pre.targetResourceLo >>> 0}`
				);
				if (targetHit) {
					matchedNodeId = targetHit.node.id;
					if (isBlock) {
						this.liveHighlightPins.set(targetHit.idx, {
							mode: 'block',
							label: `DENY ${pre.ruleId || pre.toolLabel} // ${(pre.targetPreview || pre.toolLabel).slice(0, 26)}`,
							timestampMs: pre.timestampMs
						});
					}
				}

				const badge = isBlock ? 'BLOCK' : isWarn ? 'WARN' : 'PASS';
				const tone: TelemetryTone = isBlock ? 'rose' : isWarn ? 'amber' : 'emerald';
				entry = {
					uid: pre.receiptDigest || `pre-${seq}-${pre.timestampMs}`,
					seq,
					timestampMs: pre.timestampMs,
					kind,
					kindName,
					badge,
					tone,
					runtime: pre.runtimeName,
					sessionKey: sessKey,
					tool: pre.toolLabel,
					target: pre.targetPreview || pre.toolLabel,
					ruleId: pre.ruleId,
					owaspAsi: pre.owaspAsi,
					receiptDigest: pre.receiptDigest,
					detail: `${pre.runtimeName} · ${pre.toolLabel}${pre.targetPreview ? ` :: ${pre.targetPreview}` : ''}`,
					latencyUs: pre.latencyUs > 0 ? pre.latencyUs : undefined,
					relatedNodeId: matchedNodeId
				};
			}
		} else if (kind === 3) {
			const runtimeId = bytes[24];
			const runtimeName = RUNTIME_NAMES[runtimeId] ?? 'Unknown';
			const exitCode = view.getInt32(28, true);
			const sliceLen = Math.min(128, view.getUint16(26, true));
			const slice = decodeUtf8Field(bytes, 80, sliceLen);
			const sessionBig = view.getBigUint64(208, true);
			const sessionHex = sessionBig === 0n ? '' : sessionBig.toString(16).padStart(16, '0');
			const toolLabelLen = Math.min(32, bytes[248]);
			const toolLabel =
				toolLabelLen > 0 ? decodeUtf8Field(bytes, 216, toolLabelLen) : this.lastTool || 'Tool';
			if (slice.length > 0) this.lastPtySlice = slice;
			this.pulseEnergy = 0.58;
			this.pulseTone = exitCode === 0 ? 'emerald' : 'amber';

			const sessKey = sessionHex ? `${runtimeName}::${sessionHex}` : '';
			entry = {
				uid: `post-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				badge: `EXIT ${exitCode}`,
				tone: exitCode === 0 ? 'emerald' : 'amber',
				runtime: runtimeName,
				sessionKey: sessKey,
				tool: toolLabel,
				target: slice.split('\n')[0] || `exit ${exitCode}`,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: `${runtimeName} · ${toolLabel} -> exit ${exitCode}`,
				stdoutSlice: slice
			};
		} else if (kind === 4) {
			this.commitCount += 1;
			const fullTip = hexSlice(bytes, 24, 32);
			const fullReceipt = hexSlice(bytes, 56, 32);
			if (isNonZeroHexDigest(fullTip)) {
				this.lastMerkleTip = fullTip;
				this.strata = { ...this.strata, headFrameHash: fullTip };
			}
			this.pulseEnergy = 0.9;
			this.pulseTone = 'emerald';
			this.triggerRailFlash('commit');

			const nodeLo = view.getUint32(88, true);
			const nodeHi = view.getUint32(92, true);
			const hit = this.uidKeyToNode.get(`${nodeHi >>> 0}:${nodeLo >>> 0}`);
			if (hit) {
				this.liveHighlightPins.set(hit.idx, {
					mode: 'commit',
					label: `SEALED // ${hit.node.label.slice(0, 32)}`,
					timestampMs
				});
			}

			entry = {
				uid: `commit-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				badge: 'COMMIT',
				tone: 'emerald',
				runtime: 'Strata Log',
				sessionKey: '',
				tool: 'StrataCommit',
				target: isNonZeroHexDigest(fullTip) ? `HEAD ${fullTip.slice(0, 16)}` : 'Strata frame appended',
				ruleId: '',
				owaspAsi: '',
				receiptDigest: isNonZeroHexDigest(fullReceipt) ? fullReceipt : '',
				detail: isNonZeroHexDigest(fullTip)
					? `Strata BLAKE3 head ${fullTip.slice(0, 16)} · Ed25519 sealed`
					: 'Strata log commit appended',
				relatedNodeId: hit?.node.id
			};
			this.pushAudioTrigger(3, -0.2, 0.25, 0.996);
			void this.syncBootstrap(true);
		} else if (kind === 5) {
			const pKind = bytes[24];
			const branchBig = view.getBigUint64(32, true);
			const parentBig = view.getBigUint64(40, true);
			const label = decodeUtf8Field(bytes, 48, 32);
			this.passportCount += 1;
			this.pulseEnergy = 0.84;
			this.pulseTone = 'violet';
			const tag = PASSPORT_KINDS[pKind] ?? 'FORK';
			const branchKey = branchBig.toString(16);
			this.passportMap.set(branchKey, {
				branchId: branchKey,
				parentBranchId: parentBig === 0n ? 'ROOT' : parentBig.toString(16),
				status: tag,
				label: label || `branch-${branchKey.slice(0, 8)}`,
				updatedAtMs: timestampMs
			});
			entry = {
				uid: `passport-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				badge: tag,
				tone: 'violet',
				runtime: 'Subagent Passport',
				sessionKey: '',
				tool: 'Passport',
				target: label || `Branch ${branchKey.slice(0, 10)}`,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: `Subagent Passport ${tag} · ${label || branchKey.slice(0, 10)}`
			};
		} else if (kind === 6) {
			const missed = Number(view.getBigUint64(24, true));
			this.eventsDropped += missed;
			entry = {
				uid: `drop-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				badge: 'DROP',
				tone: 'rose',
				runtime: 'Telemetry Spine',
				sessionKey: '',
				tool: 'Backpressure',
				target: `${missed} frames dropped`,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: `${missed} frames dropped on WebSocket backpressure`
			};
		}

		if (entry) {
			this.recentEvents = [entry, ...this.recentEvents].slice(0, 256);
		}

		this.updateProjectedCallouts();
		this.notify();
	}

	private handleJsonSocketEvent(rawText: string): void {
		try {
			const parsed = JSON.parse(rawText) as {
				type?: string;
				data?: Record<string, unknown>;
			};
			const t = parsed.type;
			const d = parsed.data ?? {};
			if (!t) return;

			if (t === 'Connected') {
				if (typeof d.version === 'string') this.daemonVersion = d.version;
				this.notify();
			} else if (t === 'Heartbeat') {
				if (typeof d.uptime_secs === 'number') this.daemonUptimeSecs = d.uptime_secs;
				if (typeof d.memory_count === 'number') this.totalMemories = d.memory_count;
				if (typeof d.suppressed_count === 'number') this.suppressedCount = d.suppressed_count;
				this.notify();
			} else if (t === 'EventsDropped') {
				if (typeof d.missed === 'number') {
					this.eventsDropped += d.missed;
					this.notify();
				}
			} else if (
				t === 'MemoryCreated' ||
				t === 'MemoryUpdated' ||
				t === 'MemoryDeleted' ||
				t === 'MemorySuppressed' ||
				t === 'MemoryUnsuppressed' ||
				t === 'ConnectionDiscovered'
			) {
				void this.syncBootstrap(t === 'MemoryCreated');
			} else if (t === 'MemoryPrOpened' || t === 'MemoryPrDecided') {
				void this.syncBootstrap(false);
			} else if (t === 'SearchPerformed' && Array.isArray(d.result_ids)) {
				const nowMs = Date.now();
				for (const id of d.result_ids.slice(0, 2)) {
					if (typeof id === 'string') {
						const idx = this.idToGpuIdx.get(id);
						const node = idx !== undefined ? this.gpuIdxToNode.get(idx) : undefined;
						if (idx !== undefined && node) {
							this.liveHighlightPins.set(idx, {
								mode: 'lock',
								label: `RECALL // ${node.label.slice(0, 32)}`,
								timestampMs: nowMs
							});
						}
					}
				}
				this.updateProjectedCallouts();
				this.notify();
			}
		} catch {
			// Ignore malformed frames
		}
	}

	private connectSocket(explicitUrl?: string): void {
		const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
		const url = explicitUrl ?? `${protocol}//${window.location.host}/ws`;
		try {
			const ws = new WebSocket(url);
			ws.binaryType = 'arraybuffer';
			this.ws = ws;

			ws.onopen = () => {
				this.connected = true;
				void this.syncBootstrap(false);
				this.notify();
			};
			ws.onclose = () => {
				this.connected = false;
				this.notify();
				if (!this.destroyed && !this.reconnectTimer) {
					this.reconnectTimer = setTimeout(() => {
						this.reconnectTimer = null;
						if (!this.destroyed) this.connectSocket(explicitUrl);
					}, 2000);
				}
			};
			ws.onerror = () => {
				this.connected = false;
			};
			ws.onmessage = (ev) => {
				if (ev.data instanceof ArrayBuffer && ev.data.byteLength === TELEMETRY_FRAME_BYTES) {
					this.ingestFrameBytes(new Uint8Array(ev.data), true);
				} else if (typeof ev.data === 'string') {
					this.handleJsonSocketEvent(ev.data);
				}
			};
		} catch {
			this.connected = false;
		}
	}

	scrubTo(idx: number): void {
		this.pausedForScrub = idx < this.replay.length - 1;
		const frames = this.replay.sliceUpTo(idx);
		if (this.wasm) {
			for (const f of frames) {
				this.wasm.push_telemetry_frame(f.bytes);
			}
		}
		const target = this.replay.at(idx);
		if (target) {
			this.lastKind = `${target.kindName} @ #${target.seq.toString()}`;
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	resumeLive(): void {
		this.pausedForScrub = false;
		this.notify();
	}

	private renderTacticalFallback2D(w: number, h: number): void {
		const ctx = this.ctx2d;
		if (!ctx) return;

		ctx.fillStyle = '#020407';
		ctx.fillRect(0, 0, w, h);

		const cx = w * 0.5;
		const cy = h * 0.54;
		ctx.strokeStyle = '#152232';
		ctx.lineWidth = 1;

		for (let s = -10; s <= 10; s++) {
			const xEnd = cx + s * (w * 0.11) + Math.sin(this.orbitYaw) * 64;
			ctx.beginPath();
			ctx.moveTo(cx, cy - 40);
			ctx.lineTo(xEnd, h);
			ctx.stroke();
		}

		// Render real hydrated Strata nodes as diamond polyhedra if WebGPU is unavailable
		const count = this.nodes.length;
		for (let i = 0; i < count; i++) {
			const n = this.nodes[i];
			const ang = (i / Math.max(1, count)) * Math.PI * 2 + this.orbitYaw;
			const ring = 90 + (1 - Math.min(1, n.retention)) * Math.min(w, h) * 0.24;
			const nx = cx + Math.cos(ang) * ring;
			const ny = cy + Math.sin(ang) * ring * 0.52;
			const r = 7 + Math.min(10, n.storageStrength * 2.5);
			ctx.strokeStyle = nodeKindFromType(n.nodeType) === 1 ? '#FFD166' : '#66EAFF';
			ctx.fillStyle = '#0A0F16';
			ctx.beginPath();
			ctx.moveTo(nx, ny - r);
			ctx.lineTo(nx + r * 0.78, ny);
			ctx.lineTo(nx, ny + r);
			ctx.lineTo(nx - r * 0.78, ny);
			ctx.closePath();
			ctx.fill();
			ctx.stroke();
		}
	}

	private drainWasmAudio(): void {
		if (!this.wasm) return;
		const count = this.wasm.drain_audio_triggers(this.triggerScratch);
		for (let i = 0; i < count; i++) {
			const baseIdx = i * 4;
			this.pushAudioTrigger(
				this.triggerScratch[baseIdx],
				this.triggerScratch[baseIdx + 1],
				this.triggerScratch[baseIdx + 2],
				this.triggerScratch[baseIdx + 3]
			);
		}
	}

	private stepHudDecay(dt: number): void {
		this.pulseEnergy = Math.max(0, this.pulseEnergy - dt * 0.85);
		if (this.railFlashTimer > 0) {
			this.railFlashTimer = Math.max(0, this.railFlashTimer - dt);
			if (this.railFlashTimer === 0) {
				this.railFlash = 'none';
			}
		}
		this.hudTickAccum += dt;
		if (this.hudTickAccum >= 0.12) {
			this.hudTickAccum = 0;
			this.updateProjectedCallouts();
			this.notify();
		}
	}

	private startLoop(): void {
		const tick = (now: number) => {
			if (this.destroyed) return;
			const dt = this.lastTs === 0 ? 0.016 : Math.min((now - this.lastTs) / 1000, 0.1);
			this.lastTs = now;
			this.stepHudDecay(dt);

			if (this.canvas) {
				const dpr = Math.min(window.devicePixelRatio || 1, 2);
				const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
				const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
				if (this.canvas.width !== w || this.canvas.height !== h) {
					this.canvas.width = w;
					this.canvas.height = h;
				}
				if (this.wasm && !this.useOffscreenWgpu) {
					this.wasm.step_and_render(dt, w, h);
					this.drainWasmAudio();
				} else if (
					this.wasm &&
					this.useOffscreenWgpu &&
					this.wasm.step_and_render_offscreen &&
					this.ctx2d &&
					sharedBlitCanvas &&
					sharedBlitCtx
				) {
					if (!globalOffscreenBusy) {
						globalOffscreenBusy = true;
						const rw = Math.max(64, Math.min(960, Math.floor(w * 0.72)));
						const rh = Math.max(64, Math.min(600, Math.floor(h * 0.72)));
						if (sharedBlitCanvas.width !== rw || sharedBlitCanvas.height !== rh) {
							sharedBlitCanvas.width = rw;
							sharedBlitCanvas.height = rh;
						}
						void this.wasm
							.step_and_render_offscreen(dt, rw, rh)
							.then((rgba) => {
								if (!sharedBlitCanvas || !sharedBlitCtx) return;
								if (rgba.byteLength === rw * rh * 4) {
									const img = sharedBlitCtx.createImageData(rw, rh);
									img.data.set(rgba);
									sharedBlitCtx.putImageData(img, 0, 0);
									if (!this.destroyed && this.ctx2d) {
										this.ctx2d.imageSmoothingEnabled = true;
										this.ctx2d.drawImage(sharedBlitCanvas, 0, 0, w, h);
									}
								}
								if (!this.destroyed) this.drainWasmAudio();
							})
							.finally(() => {
								globalOffscreenBusy = false;
							});
					} else if (this.ctx2d && sharedBlitCanvas) {
						this.ctx2d.drawImage(sharedBlitCanvas, 0, 0, w, h);
					}
				} else {
					this.renderTacticalFallback2D(w, h);
				}
			}
			this.rafId = requestAnimationFrame(tick);
		};
		this.rafId = requestAnimationFrame(tick);
	}

	destroy(): void {
		this.destroyed = true;
		if (this.reconnectTimer !== null) clearTimeout(this.reconnectTimer);
		if (this.rafId !== null) cancelAnimationFrame(this.rafId);
		this.ws?.close();
		this.workletNode?.disconnect();
		void this.audioCtx?.close();
	}
}
