/**
 * Live WASM + Dual-Plane Telemetry Host Bridge connecting:
 *  - `vestige-observatory` (`wgpu` + `CubeCL` + Slang->WGSL 4-column Causal Bus WASM)
 *  - `vestige-audio` (`#![no_std]` zero-alloc `AudioWorklet` WASM over SharedArrayBuffer)
 *  - `GET /api/observatory/bootstrap` (`Strata` causal graph, head hashes, precedent verdicts)
 *  - `/ws` binary 256-byte `TelemetryFrame` + JSON `VestigeEvent` streams
 *
 * Strictly zero synthetic startup seeds, zero fake hashes, zero simulated bursts.
 */

import { base } from '$app/paths';
import {
	DEFAULT_COMMIT_PROOF_CLI,
	enrichBootstrapNode,
	extractFileAnchor,
	extractHeadline,
	fetchObservatoryBootstrap,
	fnv1a32,
	fnv1a64Parts,
	isNonZeroHexDigest,
	normalizeAgentRuntime,
	normalizeNodeTypeLabel,
	smartMiddlePath,
	type ContradictionRecord,
	type EnrichedStrataNode,
	type ObservatoryBootstrapResponse,
	type OperatorChainStatus,
	type OperatorStopItem,
	type StrataBootstrapEdge,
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
	solve_strata_layout?(iterations: number): void;
	solve_causal_layout?(iterations: number): void;
	pick_node_at_ndc(ndcX: number, ndcY: number): number;
	project_node_to_ndc(idx: number): Float32Array;
	node_count?(): number;
	edge_count?(): number;
	node_uid_lo(idx: number): number;
	node_uid_hi(idx: number): number;
	node_kind_at?(idx: number): number;
	set_hovered_node(idx: number): void;
	set_selected_node(idx: number): void;
	focus_on_node(idx: number): void;
	set_active_sector?(sectorId: number): void;
	set_camera_orbit?(yaw: number, pitch: number, distance: number): void;
	orbit_camera?(deltaYaw: number, deltaPitch: number): void;
	zoom_camera?(delta: number): void;
	reset_camera?(): void;
	// Wave 2B Causal Bus & Replay State Methods (wrapped defensively via typeof === 'function')
	set_node_column_and_group?(
		idx: number,
		column: number,
		groupHash: number,
		suppressed: boolean
	): void;
	set_causal_focus_uids?(flatUidPairs: Uint32Array): void;
	mark_node_suppressed?(uidLo: number, uidHi: number, suppressed: boolean): void;
	reset_replay_state?(): void;
	set_top_down_plan?(plan2d: boolean): void;
	step_and_render(dtSec: number, width: number, height: number): void;
	step_and_render_offscreen?(dtSec: number, width: number, height: number): Promise<Uint8Array>;
	drain_audio_triggers(outFloats: Float32Array): number;
	events_dropped_count(): bigint;
}

export type SignalTone = 'cyan' | 'emerald' | 'amber' | 'crimson';
export type HumanVerdict = 'STOPPED' | 'ALLOWED' | 'RECALLED' | 'SAVED';
export type CausalColumn = 0 | 1 | 2 | 3;

export interface DecodedTelemetrySummary {
	uid: string;
	seq: number;
	timestampMs: number;
	kind: number;
	kindName: string;
	verdict: HumanVerdict;
	actorKind: 'agent' | 'strata' | 'passport';
	source: string;
	runtime: string;
	sessionKey: string;
	cwd: string;
	tool: string;
	target: string;
	headline: string;
	fileAnchor: string | null;
	ruleId: string;
	owaspAsi: string;
	receiptDigest: string;
	detail: string;
	tone: SignalTone;
	stdoutSlice?: string;
	latencyUs?: number;
	relatedNodeId?: string;
	uidLo?: number;
	uidHi?: number;
	agentUidLo?: number;
	agentUidHi?: number;
}

export interface LiveAgentSession {
	key: string;
	runtime: string;
	sessionHex: string;
	cwd: string;
	passCount: number;
	blockCount: number;
	lastTool: string;
	lastTarget: string;
	lastLatencyUs: number;
	lastSeenMs: number;
}

export interface CausalBusEntity {
	key: string;
	gpuIdx: number;
	uidLo: number;
	uidHi: number;
	column: CausalColumn;
	entityKind: 'memory' | 'agent' | 'gate' | 'outcome';
	eyebrow: string;
	headline: string;
	tone: SignalTone;
	isSuppressed: boolean;
	timestampMs: number;
	priorityBase: number;
	memoryId?: string;
	stopDigest?: string;
	eventUid?: string;
	ruleId?: string;
	runtime?: string;
	sessionKey?: string;
	fileAnchor?: string | null;
	searchText: string;
}

export interface ProjectedDiegeticCallout {
	key: string;
	entityKey: string;
	gpuIdx: number;
	column: CausalColumn;
	entityKind: CausalBusEntity['entityKind'];
	tx: number;
	ty: number;
	elbowX: number;
	elbowY: number;
	boxX: number;
	boxY: number;
	boxW: number;
	boxH: number;
	eyebrow: string;
	primary: string;
	tone: SignalTone;
	focused: boolean;
	suppressed: boolean;
	memoryId?: string;
	stopDigest?: string;
	eventUid?: string;
	ruleId?: string;
	fileAnchor?: string | null;
}

export interface CalloutPlacementCandidate {
	key: string;
	entityKey: string;
	gpuIdx: number;
	column: CausalColumn;
	entityKind: CausalBusEntity['entityKind'];
	tx: number;
	ty: number;
	eyebrow: string;
	primary: string;
	tone: SignalTone;
	focused: boolean;
	suppressed: boolean;
	priority: number;
	memoryId?: string;
	stopDigest?: string;
	eventUid?: string;
	ruleId?: string;
	fileAnchor?: string | null;
}

export interface ObservatoryStatus {
	connected: boolean;
	daemonVersion: string;
	daemonUptimeSecs: number;
	wasmReady: boolean;
	audioReady: boolean;
	audioMuted: boolean;
	plan2d: boolean;
	zoomedIn: boolean;
	eventsDropped: number;
	frameCount: number;
	scrubIndex: number;
	scrubbing: boolean;
	lastKind: string;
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
	totalMemories: number;
	suppressedCount: number;
	strata: StrataHeadSummary;
	operatorChain: OperatorChainStatus | null;
	commitProofCli: string;
	nodes: EnrichedStrataNode[];
	edges: StrataBootstrapEdge[];
	stops: OperatorStopItem[];
	contradictions: ContradictionRecord[];
	hoveredEntityKey: string | null;
	selectedEntityKey: string | null;
	callouts: ProjectedDiegeticCallout[];
	activeSessions: LiveAgentSession[];
	codingAgents: string[];
	recentEvents: DecodedTelemetrySummary[];
}

export interface ObservatoryHostCallbacks {
	onStatus?: (status: ObservatoryStatus) => void;
	onEntitySelected?: (entity: CausalBusEntity | null) => void;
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
	if (m === 'guard' || m === 'executionstops' || m === 'stops') return 1;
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
	if (
		m === 'ledger' ||
		m === 'integrityproof' ||
		m === 'proof' ||
		m === 'blackbox' ||
		m === 'timeline' ||
		m === 'memory-prs'
	) {
		return 5;
	}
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

/**
 * Byte-exact 64-bit FNV-1a matching `vestige_telemetry::fnv1a_64` and `live_bridge.rs`.
 */
export function fnv1a64Bytes(bytes: Uint8Array): { uidLo: number; uidHi: number } {
	let hash = 0xcbf29ce484222325n;
	for (let i = 0; i < bytes.length; i++) {
		hash ^= BigInt(bytes[i]);
		hash = (hash * 0x0100000001b3n) & 0xffffffffffffffffn;
	}
	return {
		uidLo: Number(hash & 0xffffffffn) >>> 0,
		uidHi: Number((hash >> 32n) & 0xffffffffn) >>> 0
	};
}

/**
 * Computes exact `(agentUid, gateUid)` pairs matching `crates/vestige-observatory/src/live_bridge.rs:1084-1107`.
 */
export function computeLivePreToolUseUids(bytes: Uint8Array): {
	agentUid: { uidLo: number; uidHi: number };
	gateUid: { uidLo: number; uidHi: number };
} {
	const intentKey = new Uint8Array(17);
	// b"V_INTENT"
	intentKey[0] = 0x56;
	intentKey[1] = 0x5f;
	intentKey[2] = 0x49;
	intentKey[3] = 0x4e;
	intentKey[4] = 0x54;
	intentKey[5] = 0x45;
	intentKey[6] = 0x4e;
	intentKey[7] = 0x54;
	intentKey[8] = bytes[24]; // runtime_id
	intentKey.set(bytes.subarray(80, 88), 9); // session_hash LE bytes
	const agentUid = fnv1a64Bytes(intentKey);

	const rlen = Math.min(24, bytes[153]);
	const gateKey = new Uint8Array(24 + rlen);
	gateKey.set(bytes.subarray(8, 16), 0); // header.seq LE bytes
	gateKey.set(bytes.subarray(80, 88), 8); // session_hash LE bytes
	gateKey.set(bytes.subarray(40, 48), 16); // target_resource_id LE bytes
	if (rlen > 0) {
		gateKey.set(bytes.subarray(88, 88 + rlen), 24); // rule_id[..rlen]
	}
	const gateUid = fnv1a64Bytes(gateKey);
	return { agentUid, gateUid };
}

export function decodePassportLifecycleFrame(bytes: Uint8Array): {
	seq: number;
	timestampMs: number;
	lifecycleKind: number;
	tag: 'FORK' | 'JOIN' | 'QUARANTINE';
	statusCode: number;
	branchId: bigint;
	parentBranchId: bigint;
	itcHex: string;
} | null {
	if (bytes.byteLength !== TELEMETRY_FRAME_BYTES || bytes[5] !== 5) return null;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const seq = Number(view.getBigUint64(8, true));
	const tsUs = Number(view.getBigUint64(16, true));
	const timestampMs = tsUs > 0 ? Math.floor(tsUs / 1000) : Date.now();
	const lifecycleKind = bytes[24];
	const tag = PASSPORT_KINDS[lifecycleKind] ?? 'FORK';
	const statusCode = view.getUint32(28, true);
	const branchId = view.getBigUint64(32, true);
	const parentBranchId = view.getBigUint64(40, true);
	const itcHex = hexSlice(bytes, 48, 32);
	return {
		seq,
		timestampMs,
		lifecycleKind,
		tag,
		statusCode,
		branchId,
		parentBranchId,
		itcHex
	};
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
	if (t.includes('rule') || t.includes('directive') || t.includes('policy') || t === 'decision') {
		return 1;
	}
	return 0;
}

function columnForStrataNode(node: EnrichedStrataNode): CausalColumn {
	const t = node.nodeType.toLowerCase();
	if (
		t === 'event' ||
		t === 'commit' ||
		node.source === 'git-hook' ||
		node.tags.some((tag) => tag.startsWith('commit-receipt') || tag === 'git-commit')
	) {
		return 3;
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

function truncateClean(text: string, maxChars: number): string {
	const single = text.replace(/\s+/g, ' ').trim();
	if (single.length <= maxChars) return single;
	return `${single.slice(0, maxChars - 1).trimEnd()}…`;
}

function describeGateReason(
	isStop: boolean,
	ruleId: string,
	detail: string,
	tool: string,
	command: string
): string {
	const cleanDetail = detail.trim();
	if (cleanDetail && !cleanDetail.includes('::')) {
		return truncateClean(cleanDetail, 62);
	}
	if (isStop) {
		return ruleId
			? `${ruleId} blocked ${tool} before process spawn`
			: `Pre-execution gate blocked ${truncateClean(command || tool, 38)}`;
	}
	return `Allowed ${tool} execution`;
}

function percentile(values: number[], q: number): number {
	if (values.length === 0) return 0;
	const sorted = [...values].sort((a, b) => a - b);
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * q)));
	return sorted[idx];
}

interface Rect2D {
	x0: number;
	y0: number;
	x1: number;
	y1: number;
}

function rectsOverlap(a: Rect2D, b: Rect2D, pad = 14): boolean {
	return !(
		a.x1 + pad <= b.x0 ||
		a.x0 - pad >= b.x1 ||
		a.y1 + pad <= b.y0 ||
		a.y0 - pad >= b.y1
	);
}

/**
 * Pure 2D bounding-box collision-culling solver for up to `maxCallouts` projected
 * chamfered telemetry blades across the 4 Causal Bus columns. Two callouts NEVER overlap,
 * and zoomed-in 3D hardware sculptures reserve a wide hero exclusion zone so callouts
 * frame the sculpture from the side instead of occluding its 3D silhouette.
 */
export function cullCalloutOverlaps(
	candidates: CalloutPlacementCandidate[],
	viewportW: number,
	viewportH: number,
	maxCallouts = 10,
	zoomedIn = false
): ProjectedDiegeticCallout[] {
	if (viewportW < 120 || viewportH < 90 || candidates.length === 0) return [];
	const sorted = [...candidates].sort((a, b) => b.priority - a.priority);
	const accepted: ProjectedDiegeticCallout[] = [];
	const occupied: Rect2D[] = [];

	const boxH = 42;
	const topHeaderMargin = 32;
	const bottomHudMargin = 34;
	const edgePad = 8;

	for (let cIdx = 0; cIdx < sorted.length; cIdx++) {
		const cand = sorted[cIdx];
		if (accepted.length >= maxCallouts) break;
		if (
			cand.tx < 16 ||
			cand.tx > viewportW - 16 ||
			cand.ty < topHeaderMargin ||
			cand.ty > viewportH - 12
		) {
			continue;
		}

		const estimatedChars = Math.max(cand.eyebrow.length * 6.1, cand.primary.length * 6.8);
		const boxW = Math.round(Math.max(198, Math.min(294, estimatedChars + 28)));

		const isHeroZoomTarget = zoomedIn && (cIdx === 0 || cand.focused);
		const preferRight = cand.tx < viewportW * (isHeroZoomTarget ? 0.56 : 0.68);
		const sides: Array<1 | -1> = preferRight ? [1, -1] : [-1, 1];
		const dyOffsets = isHeroZoomTarget
			? [-86, 62, -124, 98, -48, 34]
			: [-40, 24, -76, 60, -110, 94];

		let placed: ProjectedDiegeticCallout | null = null;

		for (const dy of dyOffsets) {
			if (placed) break;
			for (const side of sides) {
				const diag = isHeroZoomTarget ? 82 : 18;
				const elbowX = Math.round(cand.tx + side * diag);
				const elbowY = Math.round(cand.ty + (dy < 0 ? (isHeroZoomTarget ? -34 : -13) : isHeroZoomTarget ? 28 : 13));
				const rawBoxX = side === 1 ? elbowX + 6 : elbowX - boxW - 6;
				const rawBoxY = Math.round(cand.ty + dy);

				const boxX = Math.max(edgePad, Math.min(viewportW - boxW - edgePad, rawBoxX));
				const boxY = Math.max(
					topHeaderMargin,
					Math.min(viewportH - boxH - bottomHudMargin, rawBoxY)
				);
				const rect: Rect2D = {
					x0: boxX,
					y0: boxY,
					x1: boxX + boxW,
					y1: boxY + boxH
				};

				// Keep zoomed-in 3D hardware sculptures (including tall 3.5x Crimson Arrest Pylons) completely unobstructed
				const ownTarget: Rect2D = isHeroZoomTarget
					? {
							x0: cand.tx - 78,
							y0: cand.ty - 94,
							x1: cand.tx + 78,
							y1: cand.ty + 46
						}
					: {
							x0: cand.tx - 12,
							y0: cand.ty - 12,
							x1: cand.tx + 12,
							y1: cand.ty + 12
						};

				if (rectsOverlap(rect, ownTarget, 2)) continue;
				if (occupied.some((occ) => rectsOverlap(rect, occ, 6))) continue;

				occupied.push(rect);
				occupied.push(ownTarget);
				placed = {
					key: cand.key,
					entityKey: cand.entityKey,
					gpuIdx: cand.gpuIdx,
					column: cand.column,
					entityKind: cand.entityKind,
					tx: Math.round(cand.tx),
					ty: Math.round(cand.ty),
					elbowX,
					elbowY,
					boxX,
					boxY,
					boxW,
					boxH,
					eyebrow: cand.eyebrow,
					primary: cand.primary,
					tone: cand.tone,
					focused: cand.focused,
					suppressed: cand.suppressed,
					memoryId: cand.memoryId,
					stopDigest: cand.stopDigest,
					eventUid: cand.eventUid,
					ruleId: cand.ruleId,
					fileAnchor: cand.fileAnchor
				};
				break;
			}
		}

		if (placed) {
			accepted.push(placed);
		}
	}

	return accepted;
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
	private cameraGlideTimer = 0;
	private canvas: HTMLCanvasElement | null = null;
	private ctx2d: CanvasRenderingContext2D | null = null;
	private audioCtx: AudioContext | null = null;
	private workletNode: AudioWorkletNode | null = null;
	private sabCtrl: Int32Array | null = null;
	private sabData: Float32Array | null = null;
	private readonly triggerScratch = new Float32Array(32);

	private mode = 'CausalBus';
	private plan2d = false;
	private zoomedIn = false;
	private connected = false;
	private daemonVersion = '';
	private daemonUptimeSecs = 0;
	private wasmReady = false;
	private audioReady = false;
	private audioMuted = false;
	private eventsDropped = 0;
	private lastKind = 'Idle';
	private pausedForScrub = false;
	private scrubIndex = 0;
	private railFlash: 'none' | 'block' | 'commit' | 'rsb' = 'none';
	private railFlashTimer = 0;
	private orbitYaw = 0;
	private orbitPitch = 0.62;
	private orbitDistance = 7.6;

	private basePassCount = 0;
	private baseBlockCount = 0;
	private baseLatencySamples: number[] = [];

	private rsbCount = 0;
	private passCount = 0;
	private warnCount = 0;
	private blockCount = 0;
	private commitCount = 0;
	private passportCount = 0;
	private lastLatencyUs = 0;
	private latencyHistory: number[] = [];

	private totalMemories = 0;
	private suppressedCount = 0;
	private commitProofCli = DEFAULT_COMMIT_PROOF_CLI;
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
	private operatorChain: OperatorChainStatus | null = null;

	private nodes: EnrichedStrataNode[] = [];
	private edges: StrataBootstrapEdge[] = [];
	private stops: OperatorStopItem[] = [];
	private contradictions: ContradictionRecord[] = [];

	private knownNodeIds = new Set<string>();
	private entitiesByKey = new Map<string, CausalBusEntity>();
	private gpuIdxToEntity = new Map<number, CausalBusEntity>();
	private uidKeyToEntity = new Map<string, CausalBusEntity>();
	private idToGpuIdx = new Map<string, number>();

	// 2D fallback layout coordinates in CSS pixels (`entityKey -> { x, y, w, h }`)
	private fallback2dLayout = new Map<string, { x: number; y: number; w: number; h: number }>();
	private fallback2dEdges: Array<{ fromKey: string; toKey: string; tone: SignalTone }> = [];

	private hoveredGpuIdx = -1;
	private selectedGpuIdx = -1;
	private hoveredEntityKey: string | null = null;
	private selectedEntityKey: string | null = null;
	private focusUidKeys = new Set<string>();
	private lastFocusFlatUids = new Uint32Array(0);
	private activeFilterQuery = '';
	private activeRuntimeFilter = 'ALL';

	private callouts: ProjectedDiegeticCallout[] = [];
	private sessionMap = new Map<string, LiveAgentSession>();
	private recentEvents: DecodedTelemetrySummary[] = [];
	private seenDigests = new Set<string>();
	private bootstrapInFlight = false;

	private callbacks: ObservatoryHostCallbacks;

	constructor(callbacks: ObservatoryHostCallbacks = {}) {
		this.callbacks = callbacks;
	}

	private armCameraGlide(seconds = 1.65): void {
		this.cameraGlideTimer = Math.max(this.cameraGlideTimer, seconds);
	}

	setMode(mode: string): void {
		this.mode = mode;
		if (this.wasm && typeof this.wasm.set_active_sector === 'function') {
			this.wasm.set_active_sector(modeToSectorId(mode));
		}
	}

	setFilterContext(query: string, runtimeFilter: string): void {
		const nextQ = query.trim().toLowerCase();
		const nextRt = runtimeFilter || 'ALL';
		if (nextQ === this.activeFilterQuery && nextRt === this.activeRuntimeFilter) return;
		this.activeFilterQuery = nextQ;
		this.activeRuntimeFilter = nextRt;
		this.updateProjectedCallouts();
		this.notify();
	}

	setTopDownPlan(plan2d: boolean): void {
		this.plan2d = plan2d;
		if (plan2d) {
			this.zoomedIn = false;
		}
		this.armCameraGlide(1.4);
		if (this.wasm && typeof this.wasm.set_top_down_plan === 'function') {
			this.wasm.set_top_down_plan(plan2d);
		} else if (this.wasm && typeof this.wasm.set_camera_orbit === 'function') {
			if (plan2d) {
				this.wasm.set_camera_orbit(0, 1.12, 6.8);
			} else {
				this.wasm.set_camera_orbit(this.orbitYaw, this.orbitPitch, this.orbitDistance);
			}
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	toggleTopDownPlan(): boolean {
		this.setTopDownPlan(!this.plan2d);
		return this.plan2d;
	}

	setCausalFocusUids(uids: Array<{ uidLo: number; uidHi: number }>): void {
		this.focusUidKeys.clear();
		const flat = new Uint32Array(uids.length * 2);
		for (let i = 0; i < uids.length; i++) {
			const lo = uids[i].uidLo >>> 0;
			const hi = uids[i].uidHi >>> 0;
			flat[i * 2] = lo;
			flat[i * 2 + 1] = hi;
			this.focusUidKeys.add(`${hi}:${lo}`);
		}
		this.lastFocusFlatUids = flat;
		if (this.wasm && typeof this.wasm.set_causal_focus_uids === 'function') {
			this.wasm.set_causal_focus_uids(flat);
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	clearSelection(): void {
		this.selectedGpuIdx = -1;
		this.selectedEntityKey = null;
		this.zoomedIn = false;
		this.orbitYaw = 0;
		this.orbitPitch = 0.62;
		this.orbitDistance = 7.6;
		this.focusUidKeys.clear();
		this.lastFocusFlatUids = new Uint32Array(0);
		this.armCameraGlide(1.65);
		if (this.wasm) {
			this.wasm.set_selected_node(-1);
			this.wasm.focus_on_node(-1);
			if (typeof this.wasm.set_causal_focus_uids === 'function') {
				this.wasm.set_causal_focus_uids(new Uint32Array(0));
			}
		}
		this.updateProjectedCallouts();
		this.callbacks.onEntitySelected?.(null);
		this.notify();
	}

	markMemorySuppressedLocal(memoryId: string, suppressed = true): void {
		this.nodes = this.nodes.map((n) =>
			n.id === memoryId ? { ...n, isSuppressed: suppressed, retention: suppressed ? 0 : n.retention } : n
		);
		const target = this.nodes.find((n) => n.id === memoryId);
		if (target) {
			const ent = this.entitiesByKey.get(`mem:${memoryId}`);
			if (ent) {
				ent.isSuppressed = suppressed;
			}
			if (this.wasm && typeof this.wasm.mark_node_suppressed === 'function') {
				this.wasm.mark_node_suppressed(target.uidLo >>> 0, target.uidHi >>> 0, suppressed);
			}
		}
		this.suppressedCount = this.nodes.filter((n) => n.isSuppressed).length;
		this.armCameraGlide(0.9);
		this.updateProjectedCallouts();
		this.notify();
	}

	orbitBy(deltaYaw: number, deltaPitch: number): void {
		this.orbitYaw += deltaYaw;
		this.orbitPitch = Math.max(-1.15, Math.min(1.15, this.orbitPitch + deltaPitch));
		this.armCameraGlide(0.95);
		if (this.wasm) {
			if (typeof this.wasm.orbit_camera === 'function') {
				this.wasm.orbit_camera(deltaYaw, deltaPitch);
			} else if (typeof this.wasm.set_camera_orbit === 'function') {
				this.wasm.set_camera_orbit(this.orbitYaw, this.orbitPitch, this.orbitDistance);
			}
		}
		this.updateProjectedCallouts();
	}

	zoomBy(deltaDistance: number): void {
		this.orbitDistance = Math.max(1.85, Math.min(14.0, this.orbitDistance + deltaDistance));
		this.zoomedIn = this.orbitDistance < 4.5;
		this.armCameraGlide(0.95);
		if (this.wasm) {
			if (typeof this.wasm.zoom_camera === 'function') {
				this.wasm.zoom_camera(deltaDistance);
			} else if (typeof this.wasm.set_camera_orbit === 'function') {
				this.wasm.set_camera_orbit(this.orbitYaw, this.orbitPitch, this.orbitDistance);
			}
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	/**
	 * Smoothly swoops and zooms the 3D WebGPU camera directly onto the selected hardware
	 * sculpture (or automatically locks onto the most recent STOPPED gate if none selected).
	 */
	zoomInInspect(): CausalBusEntity | null {
		if (this.plan2d) {
			this.plan2d = false;
			this.wasm?.set_top_down_plan?.(false);
		}
		if (this.selectedEntityKey) {
			const current = this.entitiesByKey.get(this.selectedEntityKey) ?? null;
			if (current && current.gpuIdx >= 0) {
				this.zoomedIn = true;
				this.orbitDistance = 2.55;
				this.orbitPitch = 0.39;
				this.armCameraGlide(1.65);
				this.wasm?.focus_on_node(current.gpuIdx);
				this.updateProjectedCallouts();
				this.notify();
				return current;
			}
		}
		// Pick highest-priority live entity (most recent STOPPED gate first)
		let best: CausalBusEntity | null = null;
		for (const ent of this.entitiesByKey.values()) {
			if (!best || ent.priorityBase > best.priorityBase || (ent.priorityBase === best.priorityBase && ent.timestampMs > best.timestampMs)) {
				best = ent;
			}
		}
		if (best) {
			return this.selectEntity(best.key, true);
		}
		return null;
	}

	/**
	 * Smoothly glides back out to the 4-column macro bus view while keeping any open
	 * forensic selection intact so engineers can compare macro vs close-up live.
	 */
	zoomOutMacro(): void {
		this.orbitYaw = 0;
		this.orbitPitch = 0.62;
		this.orbitDistance = 7.6;
		this.zoomedIn = false;
		this.armCameraGlide(1.65);
		if (this.plan2d) {
			this.plan2d = false;
			if (this.wasm && typeof this.wasm.set_top_down_plan === 'function') {
				this.wasm.set_top_down_plan(false);
			}
		}
		if (this.wasm && typeof this.wasm.reset_camera === 'function') {
			this.wasm.reset_camera();
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	toggleZoomInspect(): boolean {
		if (this.zoomedIn) {
			this.zoomOutMacro();
			return false;
		}
		this.zoomInInspect();
		return this.zoomedIn;
	}

	resetCamera(): void {
		this.zoomOutMacro();
	}

	private clientToCanvasLocal(clientX: number, clientY: number): {
		localX: number;
		localY: number;
		ndcX: number;
		ndcY: number;
	} | null {
		if (!this.canvas) return null;
		const rect = this.canvas.getBoundingClientRect();
		if (rect.width <= 1 || rect.height <= 1) return null;
		const localX = clientX - rect.left;
		const localY = clientY - rect.top;
		const ndcX = (localX / rect.width) * 2 - 1;
		const ndcY = 1 - (localY / rect.height) * 2;
		return { localX, localY, ndcX, ndcY };
	}

	private pickFallback2DEntity(localX: number, localY: number): CausalBusEntity | null {
		for (const [key, box] of this.fallback2dLayout.entries()) {
			if (
				localX >= box.x - box.w * 0.5 &&
				localX <= box.x + box.w * 0.5 &&
				localY >= box.y - box.h * 0.5 &&
				localY <= box.y + box.h * 0.5
			) {
				return this.entitiesByKey.get(key) ?? null;
			}
		}
		return null;
	}

	hoverAtClient(clientX: number, clientY: number): CausalBusEntity | null {
		const coords = this.clientToCanvasLocal(clientX, clientY);
		if (!coords) return null;

		if (this.wasm) {
			const idx = this.wasm.pick_node_at_ndc(coords.ndcX, coords.ndcY);
			if (idx !== this.hoveredGpuIdx) {
				this.hoveredGpuIdx = idx;
				this.wasm.set_hovered_node(idx);
				const ent = idx >= 0 ? (this.gpuIdxToEntity.get(idx) ?? null) : null;
				this.hoveredEntityKey = ent?.key ?? null;
				this.updateProjectedCallouts();
				this.notify();
			}
			return idx >= 0 ? (this.gpuIdxToEntity.get(idx) ?? null) : null;
		}

		const hit2d = this.pickFallback2DEntity(coords.localX, coords.localY);
		const nextKey = hit2d?.key ?? null;
		if (nextKey !== this.hoveredEntityKey) {
			this.hoveredEntityKey = nextKey;
			this.updateProjectedCallouts();
			this.notify();
		}
		return hit2d;
	}

	selectAtClient(clientX: number, clientY: number): CausalBusEntity | null {
		const coords = this.clientToCanvasLocal(clientX, clientY);
		if (!coords) return null;

		if (this.wasm) {
			const idx = this.wasm.pick_node_at_ndc(coords.ndcX, coords.ndcY);
			if (idx >= 0) {
				const ent = this.resolveOrSynthesizeEntityForGpuIdx(idx);
				if (ent) return this.selectEntity(ent.key, true);
			}
			return null;
		}

		const hit2d = this.pickFallback2DEntity(coords.localX, coords.localY);
		if (hit2d) {
			return this.selectEntity(hit2d.key, true);
		}
		return null;
	}

	private resolveOrSynthesizeEntityForGpuIdx(idx: number): CausalBusEntity | null {
		const known = this.gpuIdxToEntity.get(idx);
		if (known) return known;
		if (!this.wasm) return null;
		const uidLo = this.wasm.node_uid_lo(idx) >>> 0;
		const uidHi = this.wasm.node_uid_hi(idx) >>> 0;
		const byUid = this.uidKeyToEntity.get(`${uidHi}:${uidLo}`);
		if (byUid) {
			byUid.gpuIdx = idx;
			this.gpuIdxToEntity.set(idx, byUid);
			return byUid;
		}
		return null;
	}

	selectEntity(entityKey: string | null, zoomCamera = true): CausalBusEntity | null {
		if (!entityKey) {
			this.clearSelection();
			return null;
		}
		const ent = this.entitiesByKey.get(entityKey) ?? null;
		if (!ent) return null;
		this.selectedEntityKey = ent.key;
		this.selectedGpuIdx = ent.gpuIdx;
		if (zoomCamera && this.plan2d) {
			this.plan2d = false;
			this.wasm?.set_top_down_plan?.(false);
		}
		if (this.wasm && ent.gpuIdx >= 0) {
			this.wasm.set_selected_node(ent.gpuIdx);
			if (zoomCamera) {
				this.zoomedIn = true;
				this.orbitDistance = 2.55;
				this.orbitPitch = 0.39;
				this.armCameraGlide(1.65);
				this.wasm.focus_on_node(ent.gpuIdx);
			}
		} else if (zoomCamera) {
			this.zoomedIn = true;
			this.armCameraGlide(1.2);
		}
		this.updateProjectedCallouts();
		this.callbacks.onEntitySelected?.(ent);
		this.notify();
		return ent;
	}

	selectNodeById(memoryId: string | null, zoomCamera = true): CausalBusEntity | null {
		if (!memoryId) {
			this.clearSelection();
			return null;
		}
		return this.selectEntity(`mem:${memoryId}`, zoomCamera);
	}

	getEntityByKey(entityKey: string): CausalBusEntity | null {
		return this.entitiesByKey.get(entityKey) ?? null;
	}

	async syncBootstrap(animateNewNodes = false): Promise<void> {
		if (this.bootstrapInFlight || this.destroyed) return;
		this.bootstrapInFlight = true;
		try {
			const data: ObservatoryBootstrapResponse = await fetchObservatoryBootstrap();
			if (this.destroyed) return;

			this.totalMemories = data.totalMemories ?? (data.nodes?.length ?? 0);
			this.strata = {
				isStrata: data.strata?.isStrata ?? data.isStrata,
				headSeq: data.strata?.headSeq ?? data.headSeq,
				headFrameHash: isNonZeroHexDigest(data.strata?.headFrameHash ?? data.headFrameHash)
					? (data.strata?.headFrameHash ?? data.headFrameHash)
					: '',
				prevSegmentHash: isNonZeroHexDigest(data.strata?.prevSegmentHash ?? data.prevSegmentHash)
					? (data.strata?.prevSegmentHash ?? data.prevSegmentHash)
					: '',
				meshDigest: isNonZeroHexDigest(data.strata?.meshDigest ?? data.meshDigest)
					? (data.strata?.meshDigest ?? data.meshDigest)
					: '',
				clockMs: data.strata?.clockMs ?? data.clockMs,
				checkpointCount: data.strata?.checkpointCount ?? data.checkpointCount,
				proofHeader: data.strata?.proofHeader ?? data.proofHeader,
				verified: data.strata?.verified,
				frames: data.strata?.frames,
				segments: data.strata?.segments
			};

			const cliCandidate =
				data.verifyCommands?.commitProofCli ?? data.verifyCommands?.commit_proof_cli;
			if (cliCandidate && cliCandidate.trim()) {
				this.commitProofCli = cliCandidate.trim();
			}

			this.operatorChain = data.operator?.chain ?? null;
			this.nodes = (data.nodes ?? []).map(enrichBootstrapNode);
			this.suppressedCount = this.nodes.filter((n) => n.isSuppressed).length;
			this.edges = data.edges ?? [];
			this.stops = data.stops ?? data.operator?.items ?? [];
			if (Array.isArray(data.contradictions)) {
				this.contradictions = data.contradictions;
			}

			if (Array.isArray(data.activeSessions)) {
				for (const sess of data.activeSessions) {
					const rt = normalizeAgentRuntime(sess.runtime);
					if (!rt) continue;
					const sessHex = (sess.session ?? 'local').slice(0, 8);
					const key = sess.key || `${rt}::${sessHex}`;
					this.sessionMap.set(key, {
						key,
						runtime: rt,
						sessionHex: sessHex,
						cwd: sess.cwd ?? '',
						passCount: sess.passCount ?? 0,
						blockCount: sess.stopCount ?? sess.blockCount ?? 0,
						lastTool: sess.lastTool ?? 'Tool',
						lastTarget: sess.lastTarget ?? '',
						lastLatencyUs: sess.lastLatencyUs ?? 0,
						lastSeenMs:
							sess.lastSeenMs ?? (sess.lastSeenUtc ? Date.parse(sess.lastSeenUtc) || Date.now() : Date.now())
					});
				}
			}

			this.hydrateHistoricalStops(this.stops);
			// Backfill any live `SAVED` ledger rows that arrived over UDP milliseconds before bootstrap hydrated `this.nodes`
			const nonCommitNodes = [...this.nodes]
				.filter((n) => !n.tags.some((t) => t.startsWith('commit-receipt')))
				.sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
			let fallbackSaveIdx = 0;
			this.recentEvents = this.recentEvents.map((ev) => {
				if (ev.verdict !== 'SAVED') return ev;
				const byUid =
					ev.uidLo !== undefined && ev.uidHi !== undefined
						? this.nodes.find((n) => n.uidLo === ev.uidLo && n.uidHi === ev.uidHi)
						: undefined;
				const resolved =
					byUid ??
					(ev.headline === 'Memory sealed to append-only Strata log'
						? nonCommitNodes[fallbackSaveIdx++]
						: undefined);
				if (!resolved) return ev;
				return {
					...ev,
					target: resolved.headline,
					headline: resolved.headline,
					fileAnchor: resolved.fileAnchor,
					relatedNodeId: resolved.id,
					uidLo: resolved.uidLo,
					uidHi: resolved.uidHi
				};
			});
			this.uploadCausalBusToWasm(animateNewNodes);
			this.updateProjectedCallouts();
			this.notify();
		} catch {
			// Daemon unreachable; UI stays in honest offline / zero state
		} finally {
			this.bootstrapInFlight = false;
		}
	}

	private buildMemoryEyebrow(node: EnrichedStrataNode): string {
		const typeLabel = normalizeNodeTypeLabel(node.nodeType);
		const retLabel = `${Math.round(Math.max(0, Math.min(1, node.retention)) * 100)}%`;
		if (node.fileAnchor) {
			return `${smartMiddlePath(node.fileAnchor, 34)} · ${typeLabel} · ${retLabel}`;
		}
		if (node.projectAnchor) {
			return `${smartMiddlePath(node.projectAnchor, 22)} · ${typeLabel} · ${retLabel}`;
		}
		return `${typeLabel} · ${retLabel}`;
	}

	private findWasmGpuIdxByUid(uidLo: number, uidHi: number): number {
		if (!this.wasm || typeof this.wasm.node_count !== 'function') return -1;
		const total = this.wasm.node_count();
		const wantLo = uidLo >>> 0;
		const wantHi = uidHi >>> 0;
		for (let i = 0; i < total; i++) {
			if (
				(this.wasm.node_uid_lo(i) >>> 0) === wantLo &&
				(this.wasm.node_uid_hi(i) >>> 0) === wantHi
			) {
				return i;
			}
		}
		return -1;
	}

	private registerLivePreToolUseEntities(ev: DecodedTelemetrySummary): void {
		const isStop = ev.verdict === 'STOPPED';
		const agentUid =
			ev.agentUidLo !== undefined && ev.agentUidHi !== undefined
				? { uidLo: ev.agentUidLo >>> 0, uidHi: ev.agentUidHi >>> 0 }
				: fnv1a64Parts(`intent:${ev.uid}`);
		const gateUid =
			ev.uidLo !== undefined && ev.uidHi !== undefined
				? { uidLo: ev.uidLo >>> 0, uidHi: ev.uidHi >>> 0 }
				: fnv1a64Parts(`gate:${ev.uid}`);

		const agentIdx = this.findWasmGpuIdxByUid(agentUid.uidLo, agentUid.uidHi);
		const gateIdx = this.findWasmGpuIdxByUid(gateUid.uidLo, gateUid.uidHi);

		const agentEntity: CausalBusEntity = {
			key: `agent:${ev.uid}`,
			gpuIdx: agentIdx,
			uidLo: agentUid.uidLo,
			uidHi: agentUid.uidHi,
			column: 1,
			entityKind: 'agent',
			eyebrow: `${ev.source || 'Coding Agent'} · ${ev.tool}`,
			headline: truncateClean(ev.target || ev.tool, 58),
			tone: isStop ? 'amber' : 'cyan',
			isSuppressed: false,
			timestampMs: ev.timestampMs,
			priorityBase: isStop ? 280 : 210,
			stopDigest: ev.receiptDigest || undefined,
			eventUid: ev.uid,
			ruleId: ev.ruleId || undefined,
			runtime: ev.runtime || undefined,
			sessionKey: ev.sessionKey || undefined,
			fileAnchor: ev.fileAnchor,
			searchText: `${ev.source} ${ev.tool} ${ev.target} ${ev.fileAnchor ?? ''} ${ev.ruleId}`.toLowerCase()
		};

		const latSegment = ev.latencyUs && ev.latencyUs > 0 ? ` · ${ev.latencyUs} µs` : '';
		const ruleSegment = ev.ruleId
			? ` · ${ev.ruleId}${ev.owaspAsi ? ` (${ev.owaspAsi})` : ''}`
			: '';
		const gateEntity: CausalBusEntity = {
			key: `gate:${ev.uid}`,
			gpuIdx: gateIdx,
			uidLo: gateUid.uidLo,
			uidHi: gateUid.uidHi,
			column: 2,
			entityKind: 'gate',
			eyebrow: `${ev.verdict}${latSegment}${ruleSegment}`,
			headline: describeGateReason(isStop, ev.ruleId, ev.detail, ev.tool, ev.target),
			tone: isStop ? 'crimson' : 'emerald',
			isSuppressed: false,
			timestampMs: ev.timestampMs,
			priorityBase: isStop ? 360 : 225,
			stopDigest: ev.receiptDigest || undefined,
			eventUid: ev.uid,
			ruleId: ev.ruleId || undefined,
			runtime: ev.runtime || undefined,
			sessionKey: ev.sessionKey || undefined,
			fileAnchor: ev.fileAnchor,
			searchText: `${ev.verdict} ${ev.ruleId} ${ev.owaspAsi} ${ev.detail} ${ev.source} ${ev.target}`.toLowerCase()
		};

		this.entitiesByKey.set(agentEntity.key, agentEntity);
		this.entitiesByKey.set(gateEntity.key, gateEntity);
		this.uidKeyToEntity.set(`${agentEntity.uidHi}:${agentEntity.uidLo}`, agentEntity);
		this.uidKeyToEntity.set(`${gateEntity.uidHi}:${gateEntity.uidLo}`, gateEntity);
		if (agentIdx >= 0) this.gpuIdxToEntity.set(agentIdx, agentEntity);
		if (gateIdx >= 0) this.gpuIdxToEntity.set(gateIdx, gateEntity);

		if (!this.wasm) {
			this.fallback2dEdges.push({
				fromKey: agentEntity.key,
				toKey: gateEntity.key,
				tone: isStop ? 'crimson' : 'emerald'
			});
		}
	}

	private uploadCausalBusToWasm(animateNewNodes: boolean): void {
		const hadPreviousLoad = this.knownNodeIds.size > 0;
		const nextNodeIds = new Set(this.nodes.map((n) => n.id));
		let anyRemoved = false;
		for (const prevId of this.knownNodeIds) {
			if (!nextNodeIds.has(prevId)) {
				anyRemoved = true;
				break;
			}
		}

		this.entitiesByKey.clear();
		this.gpuIdxToEntity.clear();
		this.uidKeyToEntity.clear();
		this.idToGpuIdx.clear();

		if (this.wasm && anyRemoved) {
			this.wasm.clear_strata_graph();
			this.knownNodeIds.clear();
		}

		// 1. Register real Strata memories & outcomes (Columns 0 and 3)
		for (const n of this.nodes) {
			const isBirth = animateNewNodes && hadPreviousLoad && !this.knownNodeIds.has(n.id);
			const col = columnForStrataNode(n);
			const groupSeed = n.fileAnchor || n.projectAnchor || n.id;
			const groupHash = fnv1a32(groupSeed);

			let idx = -1;
			if (this.wasm) {
				idx = this.wasm.upsert_strata_node(
					n.uidLo >>> 0,
					n.uidHi >>> 0,
					Math.max(0.1, n.storageStrength || 1.0),
					Math.max(0.05, Math.min(1.0, n.retention || 0.5)),
					nodeKindFromType(n.nodeType),
					n.sealed ? 1 : 0,
					isBirth
				);
				if (idx >= 0 && typeof this.wasm.set_node_column_and_group === 'function') {
					this.wasm.set_node_column_and_group(idx, col, groupHash, n.isSuppressed);
				}
				if (n.isSuppressed && typeof this.wasm.mark_node_suppressed === 'function') {
					this.wasm.mark_node_suppressed(n.uidLo >>> 0, n.uidHi >>> 0, true);
				}
			}

			this.knownNodeIds.add(n.id);
			const tone: SignalTone = n.isSuppressed
				? 'amber'
				: n.retention < 0.35
					? 'amber'
					: col === 3
						? 'emerald'
						: 'cyan';

			const entity: CausalBusEntity = {
				key: `mem:${n.id}`,
				gpuIdx: idx,
				uidLo: n.uidLo >>> 0,
				uidHi: n.uidHi >>> 0,
				column: col,
				entityKind: col === 3 ? 'outcome' : 'memory',
				eyebrow: this.buildMemoryEyebrow(n),
				headline: n.headline,
				tone,
				isSuppressed: n.isSuppressed,
				timestampMs: Date.parse(n.updatedAt || n.createdAt) || 0,
				priorityBase: n.fileAnchor ? 165 : 95,
				memoryId: n.id,
				fileAnchor: n.fileAnchor,
				searchText: `${n.fileAnchor ?? ''} ${n.headline} ${n.content} ${n.nodeType} ${n.tags.join(' ')}`.toLowerCase()
			};

			this.entitiesByKey.set(entity.key, entity);
			this.uidKeyToEntity.set(`${entity.uidHi}:${entity.uidLo}`, entity);
			if (idx >= 0) {
				this.idToGpuIdx.set(n.id, idx);
				this.gpuIdxToEntity.set(idx, entity);
			}
			if (isBirth) {
				this.triggerRailFlash('commit');
			}
		}

		// 2. Register recent real Agent Action (Column 1) & Execution Gate (Column 2) sculptures
		const validEdgeQuads: number[] = [];
		this.fallback2dEdges = [];

		for (const e of this.edges) {
			const srcKey = `mem:${e.source}`;
			const dstKey = `mem:${e.target}`;
			const srcEnt = this.entitiesByKey.get(srcKey);
			const dstEnt = this.entitiesByKey.get(dstKey);
			if (srcEnt && dstEnt) {
				if (!this.wasm) {
					const isContra = edgeKindFromType(e.edgeType) === 2;
					this.fallback2dEdges.push({
						fromKey: srcKey,
						toKey: dstKey,
						tone: isContra ? 'amber' : 'cyan'
					});
				}
				if (this.wasm && srcEnt.gpuIdx >= 0 && dstEnt.gpuIdx >= 0) {
					const wQ16 = Math.max(1024, Math.round((e.weight || 0.5) * 65536));
					validEdgeQuads.push(
						srcEnt.gpuIdx,
						dstEnt.gpuIdx,
						edgeKindFromType(e.edgeType),
						wQ16
					);
				}
			}
		}

		const recentCheckEvents = this.recentEvents
			.filter((ev) => ev.verdict === 'STOPPED' || ev.verdict === 'ALLOWED')
			.slice(0, 14);

		for (const ev of recentCheckEvents) {
			const isStop = ev.verdict === 'STOPPED';
			const groupSeed = ev.fileAnchor || ev.ruleId || ev.runtime || ev.uid;
			const groupHash = fnv1a32(groupSeed);

			const agentUid =
				ev.agentUidLo !== undefined && ev.agentUidHi !== undefined
					? { uidLo: ev.agentUidLo, uidHi: ev.agentUidHi }
					: fnv1a64Parts(`intent:${ev.uid}`);
			const gateUid =
				ev.uidLo !== undefined && ev.uidHi !== undefined
					? { uidLo: ev.uidLo, uidHi: ev.uidHi }
					: fnv1a64Parts(`gate:${ev.uid}`);

			let agentIdx = -1;
			let gateIdx = -1;
			if (this.wasm) {
				agentIdx = this.wasm.upsert_strata_node(
					agentUid.uidLo,
					agentUid.uidHi,
					1.6,
					0.95,
					3, // NODE_KIND_PASSPORT -> Col 1 Forward-Swept Chevron Execution Sled
					0,
					false
				);
				if (agentIdx >= 0 && typeof this.wasm.set_node_column_and_group === 'function') {
					this.wasm.set_node_column_and_group(agentIdx, 1, groupHash, false);
				}

				gateIdx = this.wasm.upsert_strata_node(
					gateUid.uidLo,
					gateUid.uidHi,
					isStop ? 2.6 : 1.3,
					isStop ? 0.15 : 1.0,
					2, // NODE_KIND_INTERCEPT -> Col 2 Hexagonal Gate Fortress + Crimson Guillotine Pylon
					ev.receiptDigest ? 1 : 0,
					false
				);
				if (gateIdx >= 0 && typeof this.wasm.set_node_column_and_group === 'function') {
					this.wasm.set_node_column_and_group(gateIdx, 2, groupHash, false);
				}
			}

			const agentEntity: CausalBusEntity = {
				key: `agent:${ev.uid}`,
				gpuIdx: agentIdx,
				uidLo: agentUid.uidLo,
				uidHi: agentUid.uidHi,
				column: 1,
				entityKind: 'agent',
				eyebrow: `${ev.source || 'Coding Agent'} · ${ev.tool}`,
				headline: truncateClean(ev.target || ev.tool, 58),
				tone: isStop ? 'amber' : 'cyan',
				isSuppressed: false,
				timestampMs: ev.timestampMs,
				priorityBase: isStop ? 280 : 210,
				stopDigest: ev.receiptDigest || undefined,
				eventUid: ev.uid,
				ruleId: ev.ruleId || undefined,
				runtime: ev.runtime || undefined,
				sessionKey: ev.sessionKey || undefined,
				fileAnchor: ev.fileAnchor,
				searchText: `${ev.source} ${ev.tool} ${ev.target} ${ev.fileAnchor ?? ''} ${ev.ruleId}`.toLowerCase()
			};

			const latSegment = ev.latencyUs && ev.latencyUs > 0 ? ` · ${ev.latencyUs} µs` : '';
			const ruleSegment = ev.ruleId
				? ` · ${ev.ruleId}${ev.owaspAsi ? ` (${ev.owaspAsi})` : ''}`
				: '';
			const gateEntity: CausalBusEntity = {
				key: `gate:${ev.uid}`,
				gpuIdx: gateIdx,
				uidLo: gateUid.uidLo,
				uidHi: gateUid.uidHi,
				column: 2,
				entityKind: 'gate',
				eyebrow: `${ev.verdict}${latSegment}${ruleSegment}`,
				headline: describeGateReason(isStop, ev.ruleId, ev.detail, ev.tool, ev.target),
				tone: isStop ? 'crimson' : 'emerald',
				isSuppressed: false,
				timestampMs: ev.timestampMs,
				priorityBase: isStop ? 360 : 225,
				stopDigest: ev.receiptDigest || undefined,
				eventUid: ev.uid,
				ruleId: ev.ruleId || undefined,
				runtime: ev.runtime || undefined,
				sessionKey: ev.sessionKey || undefined,
				fileAnchor: ev.fileAnchor,
				searchText: `${ev.verdict} ${ev.ruleId} ${ev.owaspAsi} ${ev.detail} ${ev.source} ${ev.target}`.toLowerCase()
			};

			this.entitiesByKey.set(agentEntity.key, agentEntity);
			this.entitiesByKey.set(gateEntity.key, gateEntity);
			this.uidKeyToEntity.set(`${agentEntity.uidHi}:${agentEntity.uidLo}`, agentEntity);
			this.uidKeyToEntity.set(`${gateEntity.uidHi}:${gateEntity.uidLo}`, gateEntity);
			if (agentIdx >= 0) this.gpuIdxToEntity.set(agentIdx, agentEntity);
			if (gateIdx >= 0) this.gpuIdxToEntity.set(gateIdx, gateEntity);

			// Connect Agent Action (Col 1) -> Execution Gate (Col 2)
			this.fallback2dEdges.push({
				fromKey: agentEntity.key,
				toKey: gateEntity.key,
				tone: isStop ? 'crimson' : 'emerald'
			});
			if (this.wasm && agentIdx >= 0 && gateIdx >= 0) {
				validEdgeQuads.push(agentIdx, gateIdx, isStop ? 2 : 0, 58982);
			}

			// Connect matching Column 0 Strata memories (by fileAnchor, tag, or command token) -> Col 1 Agent Action
			const stopWords = new Set(['bash', 'cargo', 'test', 'psql', 'drop', 'table', 'from', 'curl', 'https', 'http', 'status']);
			const evTokens = (ev.target || '')
				.toLowerCase()
				.split(/[^a-z0-9_.-]+/)
				.filter((tok) => tok.length >= 4 && !stopWords.has(tok));
			for (const n of this.nodes) {
				const memEnt = this.entitiesByKey.get(`mem:${n.id}`);
				if (!memEnt) continue;
				if (memEnt.column === 0) {
					const fileHit =
						(ev.relatedNodeId && n.id === ev.relatedNodeId) ||
						(ev.fileAnchor && n.fileAnchor === ev.fileAnchor) ||
						(n.fileAnchor && ev.target.includes(n.fileAnchor));
					const hay = `${n.fileAnchor ?? ''} ${n.tags.join(' ')} ${n.content}`.toLowerCase();
					const tokHit = evTokens.some((tok) => hay.includes(tok));
					if (fileHit || tokHit) {
						this.fallback2dEdges.push({
							fromKey: memEnt.key,
							toKey: agentEntity.key,
							tone: isStop ? 'amber' : 'cyan'
						});
						if (this.wasm && memEnt.gpuIdx >= 0 && agentIdx >= 0) {
							validEdgeQuads.push(memEnt.gpuIdx, agentIdx, 0, 49152);
						}
					}
				} else if (memEnt.column === 3 && !isStop) {
					this.fallback2dEdges.push({
						fromKey: gateEntity.key,
						toKey: memEnt.key,
						tone: 'emerald'
					});
					if (this.wasm && gateIdx >= 0 && memEnt.gpuIdx >= 0) {
						validEdgeQuads.push(gateIdx, memEnt.gpuIdx, 0, 42598);
					}
				}
			}
		}

		if (this.wasm) {
			this.wasm.set_strata_edges(new Uint32Array(validEdgeQuads));
			if (typeof this.wasm.solve_causal_layout === 'function') {
				this.wasm.solve_causal_layout(32);
			} else if (typeof this.wasm.solve_strata_layout === 'function') {
				this.wasm.solve_strata_layout(32);
			}
			if (
				this.lastFocusFlatUids.length > 0 &&
				typeof this.wasm.set_causal_focus_uids === 'function'
			) {
				this.wasm.set_causal_focus_uids(this.lastFocusFlatUids);
			}
			if (this.selectedEntityKey) {
				const nextEnt = this.entitiesByKey.get(this.selectedEntityKey);
				if (nextEnt && nextEnt.gpuIdx >= 0) {
					this.selectedGpuIdx = nextEnt.gpuIdx;
					this.wasm.set_selected_node(nextEnt.gpuIdx);
					if (this.zoomedIn) {
						this.wasm.focus_on_node(nextEnt.gpuIdx);
					}
				}
			}
		}
	}

	private hydrateHistoricalStops(stops: OperatorStopItem[]): void {
		for (let i = stops.length - 1; i >= 0; i--) {
			const s = stops[i];
			const digest = s.digest ?? '';
			const dedupeKey = digest || `${s.ts_utc ?? ''}-${s.action_preview ?? ''}-${i}`;
			if (this.seenDigests.has(dedupeKey)) continue;
			this.seenDigests.add(dedupeKey);

			const decUpper = (s.decision ?? '').toUpperCase();
			const isStop = decUpper === 'STOP' || decUpper === 'BLOCK' || decUpper === 'DENY';
			const tsMs = s.ts_utc ? Date.parse(s.ts_utc) || Date.now() : Date.now();
			const rawSource = s.runtime || s.source || '';
			const cleanRuntime = normalizeAgentRuntime(rawSource);
			const sourceLabel = cleanRuntime || (rawSource.trim() || 'Coding Agent');
			const tool = s.tool || 'Bash';
			const target = s.action_preview || s.detail || tool;
			const ruleId = s.rule || s.commitment || '';
			const owaspAsi = s.owasp_asi || '';
			const latencyUs = typeof s.latency_us === 'number' && s.latency_us > 0 ? s.latency_us : undefined;

			if (isStop) {
				this.baseBlockCount += 1;
				this.blockCount += 1;
			} else {
				this.basePassCount += 1;
				this.passCount += 1;
			}

			if (latencyUs && latencyUs > 0) {
				this.lastLatencyUs = latencyUs;
				this.baseLatencySamples = [...this.baseLatencySamples.slice(-31), latencyUs];
				this.pushLatencySample(latencyUs);
			}

			let sessKey = s.session ?? '';
			if (cleanRuntime) {
				sessKey = this.recordAgentSession(
					cleanRuntime,
					s.session ?? '',
					s.cwd ?? '',
					tool,
					target,
					latencyUs ?? 0,
					isStop,
					tsMs
				);
			}

			const uidStr = digest || `hist-${i}-${tsMs}`;
			const agentUid = fnv1a64Parts(`intent:${uidStr}`);
			const gateUid = fnv1a64Parts(`gate:${uidStr}`);
			const fileAnchor = extractFileAnchor([], `${target} ${s.cwd ?? ''}`);

			const summary: DecodedTelemetrySummary = {
				uid: uidStr,
				seq: 0,
				timestampMs: tsMs,
				kind: 2,
				kindName: 'Pre-Execution Check',
				verdict: isStop ? 'STOPPED' : 'ALLOWED',
				actorKind: 'agent',
				source: sourceLabel,
				runtime: cleanRuntime,
				sessionKey: sessKey,
				cwd: s.cwd ?? '',
				tool,
				target,
				headline: truncateClean(target, 76),
				fileAnchor,
				ruleId,
				owaspAsi,
				receiptDigest: digest,
				detail: s.detail || (isStop ? `Stopped by ${ruleId || 'execution gate'}` : `Allowed ${tool}`),
				tone: isStop ? 'crimson' : 'emerald',
				latencyUs,
				uidLo: gateUid.uidLo,
				uidHi: gateUid.uidHi,
				agentUidLo: agentUid.uidLo,
				agentUidHi: agentUid.uidHi
			};
			this.recentEvents = [summary, ...this.recentEvents].slice(0, 256);
		}
	}

	private triggerRailFlash(kind: 'block' | 'commit' | 'rsb'): void {
		this.railFlash = kind;
		this.railFlashTimer = 0.28;
	}

	private updateProjectedCallouts(): void {
		if (!this.canvas) {
			this.callouts = [];
			return;
		}
		const cw = this.canvas.clientWidth;
		const ch = this.canvas.clientHeight;
		if (cw <= 2 || ch <= 2) {
			this.callouts = [];
			return;
		}

		if (!this.wasm) {
			this.computeFallback2DLayout(cw, ch);
		}

		const candidates: CalloutPlacementCandidate[] = [];
		const hasFocusSet = this.focusUidKeys.size > 0;

		for (const ent of this.entitiesByKey.values()) {
			if (
				this.activeRuntimeFilter !== 'ALL' &&
				ent.runtime &&
				ent.runtime !== this.activeRuntimeFilter
			) {
				continue;
			}
			const qTokens = this.activeFilterQuery ? this.activeFilterQuery.split(/\s+/).filter(Boolean) : [];
			const matchesQuery =
				qTokens.length === 0 || qTokens.every((tok) => ent.searchText.includes(tok));
			if (this.activeFilterQuery && !matchesQuery && ent.key !== this.selectedEntityKey) {
				continue;
			}

			let tx = 0;
			let ty = 0;
			if (this.wasm) {
				if (ent.gpuIdx < 0) continue;
				const proj = this.wasm.project_node_to_ndc(ent.gpuIdx);
				if (!proj || proj.length < 4 || proj[3] < 0.5) continue;
				tx = (proj[0] * 0.5 + 0.5) * cw;
				ty = (0.5 - proj[1] * 0.5) * ch;
			} else {
				const box = this.fallback2dLayout.get(ent.key);
				if (!box) continue;
				tx = box.x;
				ty = box.y;
			}

			const uidKey = `${ent.uidHi}:${ent.uidLo}`;
			const isSelected = ent.key === this.selectedEntityKey;
			const isHovered = ent.key === this.hoveredEntityKey;
			const isFocused = isSelected || (hasFocusSet && this.focusUidKeys.has(uidKey));

			let priority = ent.priorityBase;
			if (isSelected) priority += 1400;
			else if (isFocused) priority += 950;
			if (isHovered) priority += 800;
			if (this.activeFilterQuery && matchesQuery) priority += 450;
			if (ent.isSuppressed && !isSelected && !isFocused) priority -= 120;

			candidates.push({
				key: `${ent.key}-${isFocused ? 'f' : 'n'}`,
				entityKey: ent.key,
				gpuIdx: ent.gpuIdx,
				column: ent.column,
				entityKind: ent.entityKind,
				tx,
				ty,
				eyebrow: ent.eyebrow,
				primary: ent.headline,
				tone: ent.tone,
				focused: isFocused,
				suppressed: ent.isSuppressed,
				priority,
				memoryId: ent.memoryId,
				stopDigest: ent.stopDigest,
				eventUid: ent.eventUid,
				ruleId: ent.ruleId,
				fileAnchor: ent.fileAnchor
			});
		}

		this.callouts = cullCalloutOverlaps(
			candidates,
			cw,
			ch,
			this.zoomedIn ? 6 : 10,
			this.zoomedIn
		);
	}

	private notify(): void {
		const activeSessions = [...this.sessionMap.values()].sort(
			(a, b) => b.lastSeenMs - a.lastSeenMs
		);
		const codingAgentSet = new Set<string>();
		for (const s of activeSessions) {
			if (s.runtime) codingAgentSet.add(s.runtime);
		}
		for (const ev of this.recentEvents) {
			if (ev.actorKind === 'agent' && ev.runtime) {
				codingAgentSet.add(ev.runtime);
			}
		}

		this.callbacks.onStatus?.({
			connected: this.connected,
			daemonVersion: this.daemonVersion,
			daemonUptimeSecs: this.daemonUptimeSecs,
			wasmReady: this.wasmReady,
			audioReady: this.audioReady,
			audioMuted: this.audioMuted,
			plan2d: this.plan2d,
			zoomedIn: this.zoomedIn,
			eventsDropped: this.eventsDropped,
			frameCount: this.replay.length,
			scrubIndex: this.scrubIndex,
			scrubbing: this.pausedForScrub,
			lastKind: this.lastKind,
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
			totalMemories: this.totalMemories,
			suppressedCount: this.suppressedCount,
			strata: this.strata,
			operatorChain: this.operatorChain,
			commitProofCli: this.commitProofCli,
			nodes: this.nodes,
			edges: this.edges,
			stops: this.stops,
			contradictions: this.contradictions,
			hoveredEntityKey: this.hoveredEntityKey,
			selectedEntityKey: this.selectedEntityKey,
			callouts: this.callouts,
			activeSessions,
			codingAgents: [...codingAgentSet],
			recentEvents: this.recentEvents
		});
	}

	async mount(canvas: HTMLCanvasElement, mode = 'CausalBus', wsUrl?: string): Promise<void> {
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
				if (typeof mod.set_active_sector === 'function') {
					mod.set_active_sector(modeToSectorId(mode));
				}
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
				const rw = Math.max(64, Math.min(1440, w));
				const rh = Math.max(64, Math.min(900, h));
				await mod.mount_observatory_offscreen(rw, rh);
				if (typeof mod.set_active_sector === 'function') {
					mod.set_active_sector(modeToSectorId(mode));
				}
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

	async toggleAudio(): Promise<boolean> {
		if (typeof window === 'undefined') return false;
		if (this.audioReady && this.audioCtx) {
			this.audioMuted = !this.audioMuted;
			if (this.audioMuted) {
				await this.audioCtx.suspend().catch(() => undefined);
			} else {
				await this.audioCtx.resume().catch(() => undefined);
			}
			this.notify();
			return !this.audioMuted;
		}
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
			this.audioMuted = false;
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
		if (!this.audioReady || this.audioMuted) return;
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
				paramB: this.replay.length % 8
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
		cwd: string,
		tool: string,
		target: string,
		latencyUs: number,
		isBlock: boolean,
		timestampMs: number
	): string {
		const cleanRt = normalizeAgentRuntime(runtimeName);
		if (!cleanRt) return '';
		const shortSess = sessionHex ? sessionHex.slice(0, 8) : 'local';
		const key = `${cleanRt}::${shortSess}`;
		const prev = this.sessionMap.get(key);
		this.sessionMap.set(key, {
			key,
			runtime: cleanRt,
			sessionHex: shortSess,
			cwd: cwd || prev?.cwd || '',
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
		if (
			bytes.byteLength !== TELEMETRY_FRAME_BYTES ||
			bytes[0] !== 0x56 ||
			bytes[1] !== 0x45 ||
			bytes[2] !== 0x53 ||
			bytes[3] !== 0x54 ||
			bytes[4] !== 1
		) {
			return;
		}
		const rec = recordInReplay ? this.replay.push(bytes) : null;
		if (recordInReplay && !rec) return;
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		const kind = bytes[5];
		const seq = Number(view.getBigUint64(8, true));
		const tsUs = Number(view.getBigUint64(16, true));
		const timestampMs = tsUs > 0 ? Math.floor(tsUs / 1000) : Date.now();
		const kindName = rec?.kindName ?? 'Telemetry Frame';
		this.lastKind = kindName;

		if (!this.pausedForScrub) {
			this.scrubIndex = Math.max(0, this.replay.length - 1);
			if (this.wasm) {
				this.wasm.push_telemetry_frame(bytes);
			}
		}

		let entry: DecodedTelemetrySummary | null = null;
		let registerPreEntities = false;

		if (kind === 1) {
			const candidates = view.getUint32(40, true);
			const winners = Math.min(4, view.getUint32(44, true));
			this.rsbCount += 1;
			this.triggerRailFlash('rsb');

			let matchedNode: EnrichedStrataNode | undefined;
			let primaryWinLo: number | undefined;
			let primaryWinHi: number | undefined;
			for (let i = 0; i < winners; i++) {
				const lo = view.getUint32(48 + i * 8, true) >>> 0;
				const hi = view.getUint32(52 + i * 8, true) >>> 0;
				if ((lo !== 0 || hi !== 0) && primaryWinLo === undefined) {
					primaryWinLo = lo;
					primaryWinHi = hi;
				}
				const found = this.nodes.find((n) => n.uidLo === lo && n.uidHi === hi);
				if (found && !matchedNode) {
					matchedNode = found;
				}
			}

			const headline = matchedNode
				? matchedNode.headline
				: `${winners} of ${candidates} Strata memories recalled`;

			entry = {
				uid: `recall-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				verdict: 'RECALLED',
				actorKind: 'strata',
				source: 'Strata',
				runtime: '',
				sessionKey: '',
				cwd: '',
				tool: 'recall',
				target: headline,
				headline,
				fileAnchor: matchedNode?.fileAnchor ?? null,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: matchedNode
					? `Recalled Strata memory (${Math.round(matchedNode.retention * 100)}% retention)`
					: `Hydrated ${winners} causal memories from ${candidates} candidates`,
				tone: 'cyan',
				relatedNodeId: matchedNode?.id,
				uidLo: matchedNode?.uidLo ?? primaryWinLo,
				uidHi: matchedNode?.uidHi ?? primaryWinHi
			};
			if (!this.wasm) {
				this.pushAudioTrigger(2, 0.25, 0.1, 0.992);
			}
		} else if (kind === 2) {
			const pre = decodePreToolUseFrame(bytes);
			if (pre) {
				if (pre.receiptDigest) {
					this.seenDigests.add(pre.receiptDigest);
				}
				if (pre.latencyUs > 0) {
					this.lastLatencyUs = pre.latencyUs;
					this.pushLatencySample(pre.latencyUs);
				}
				const isBlock = pre.verdict === 2;
				const isWarn = pre.verdict === 1;
				const cleanRt = normalizeAgentRuntime(pre.runtimeName);
				const sourceLabel = cleanRt || 'Coding Agent';
				const sessKey = cleanRt
					? this.recordAgentSession(
							cleanRt,
							pre.sessionHashHex,
							'',
							pre.toolLabel,
							pre.targetPreview,
							pre.latencyUs,
							isBlock,
							pre.timestampMs
						)
					: '';

				if (isBlock) {
					this.blockCount += 1;
					this.triggerRailFlash('block');
					if (!this.wasm) this.pushAudioTrigger(1, 0.4, -0.1, 0.95);
				} else if (isWarn) {
					this.warnCount += 1;
					if (!this.wasm) this.pushAudioTrigger(3, 0.1, 0.1, 0.7);
				} else {
					this.passCount += 1;
					if (!this.wasm) this.pushAudioTrigger(3, -0.35, 0.05, 0.45);
				}

				const targetNode = this.nodes.find(
					(n) =>
						n.uidLo === (pre.targetResourceLo >>> 0) &&
						n.uidHi === (pre.targetResourceHi >>> 0)
				);
				const fileAnchor =
					targetNode?.fileAnchor ?? extractFileAnchor([], pre.targetPreview);

				const uidStr = pre.receiptDigest || `pre-${seq}-${pre.timestampMs}`;
				const { agentUid, gateUid } = computeLivePreToolUseUids(bytes);

				entry = {
					uid: uidStr,
					seq,
					timestampMs: pre.timestampMs,
					kind,
					kindName,
					verdict: isBlock ? 'STOPPED' : 'ALLOWED',
					actorKind: 'agent',
					source: sourceLabel,
					runtime: cleanRt,
					sessionKey: sessKey,
					cwd: '',
					tool: pre.toolLabel,
					target: pre.targetPreview || pre.toolLabel,
					headline: truncateClean(pre.targetPreview || pre.toolLabel, 76),
					fileAnchor,
					ruleId: pre.ruleId,
					owaspAsi: pre.owaspAsi,
					receiptDigest: pre.receiptDigest,
					detail: isBlock
						? `Stopped by ${pre.ruleId || 'pre-execution gate'} before process creation`
						: `Allowed ${pre.toolLabel} execution`,
					tone: isBlock ? 'crimson' : isWarn ? 'amber' : 'emerald',
					latencyUs: pre.latencyUs > 0 ? pre.latencyUs : undefined,
					relatedNodeId: targetNode?.id,
					uidLo: gateUid.uidLo,
					uidHi: gateUid.uidHi,
					agentUidLo: agentUid.uidLo,
					agentUidHi: agentUid.uidHi
				};
				registerPreEntities = true;
			}
		} else if (kind === 3) {
			const runtimeId = bytes[24];
			const rawRt = RUNTIME_NAMES[runtimeId] ?? 'Unknown';
			const cleanRt = normalizeAgentRuntime(rawRt);
			const sourceLabel = cleanRt || 'Coding Agent';
			const exitCode = view.getInt32(28, true);
			const sliceLen = Math.min(128, view.getUint16(26, true));
			const slice = decodeUtf8Field(bytes, 80, sliceLen);
			const sessionBig = view.getBigUint64(208, true);
			const sessionHex = sessionBig === 0n ? '' : sessionBig.toString(16).padStart(16, '0');
			const toolLabelLen = Math.min(32, bytes[248]);
			const toolLabel = toolLabelLen > 0 ? decodeUtf8Field(bytes, 216, toolLabelLen) : 'Tool';

			const sessKey = cleanRt && sessionHex ? `${cleanRt}::${sessionHex.slice(0, 8)}` : '';
			const firstLine = slice.split('\n')[0]?.trim() || `${toolLabel} completed (exit ${exitCode})`;
			entry = {
				uid: `post-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				verdict: 'ALLOWED',
				actorKind: 'agent',
				source: sourceLabel,
				runtime: cleanRt,
				sessionKey: sessKey,
				cwd: '',
				tool: toolLabel,
				target: firstLine,
				headline: truncateClean(firstLine, 76),
				fileAnchor: extractFileAnchor([], firstLine),
				ruleId: '',
				owaspAsi: '',
				receiptDigest: '',
				detail: `${sourceLabel} · ${toolLabel} completed with exit code ${exitCode}`,
				tone: exitCode === 0 ? 'emerald' : 'amber',
				stdoutSlice: slice
			};
		} else if (kind === 4) {
			this.commitCount += 1;
			const fullTip = hexSlice(bytes, 24, 32);
			const fullReceipt = hexSlice(bytes, 56, 32);
			if (isNonZeroHexDigest(fullTip)) {
				this.strata = { ...this.strata, headFrameHash: fullTip };
			}
			this.triggerRailFlash('commit');

			const nodeLo = view.getUint32(88, true) >>> 0;
			const nodeHi = view.getUint32(92, true) >>> 0;
			const hitNode = this.nodes.find((n) => n.uidLo === nodeLo && n.uidHi === nodeHi);
			const headline = hitNode
				? hitNode.headline
				: 'Memory sealed to append-only Strata log';

			entry = {
				uid: `commit-${seq}-${timestampMs}`,
				seq,
				timestampMs,
				kind,
				kindName,
				verdict: 'SAVED',
				actorKind: 'strata',
				source: 'Strata',
				runtime: '',
				sessionKey: '',
				cwd: '',
				tool: 'remember',
				target: headline,
				headline,
				fileAnchor: hitNode?.fileAnchor ?? null,
				ruleId: '',
				owaspAsi: '',
				receiptDigest: isNonZeroHexDigest(fullReceipt) ? fullReceipt : '',
				detail: 'BLAKE3 frame appended and sealed in Strata',
				tone: 'cyan',
				relatedNodeId: hitNode?.id,
				uidLo: nodeLo,
				uidHi: nodeHi
			};
			void this.syncBootstrap(true);
		} else if (kind === 5) {
			const pass = decodePassportLifecycleFrame(bytes);
			if (pass) {
				this.passportCount += 1;
				const { tag, statusCode, branchId, parentBranchId, itcHex } = pass;
				const branchShort = branchId.toString(16).slice(0, 8);
				const parentShort = parentBranchId === 0n ? '' : parentBranchId.toString(16).slice(0, 8);
				const itcShort = isNonZeroHexDigest(itcHex) ? itcHex.slice(0, 16) : '';
				const cleanLabel = parentShort
					? `branch:${branchShort} <- parent:${parentShort}`
					: `Subagent branch ${branchShort}`;
				const statusNote = statusCode !== 0 ? ` · status ${statusCode}` : '';
				const itcNote = itcShort ? ` · itc:${itcShort}` : '';
				entry = {
					uid: `passport-${seq}-${timestampMs}`,
					seq,
					timestampMs,
					kind,
					kindName,
					verdict: tag === 'QUARANTINE' ? 'STOPPED' : 'ALLOWED',
					actorKind: 'passport',
					source: 'Strata',
					runtime: '',
					sessionKey: '',
					cwd: '',
					tool: `Passport ${tag}`,
					target: cleanLabel,
					headline: `${tag}: ${cleanLabel}`,
					fileAnchor: null,
					ruleId: tag === 'QUARANTINE' ? 'QUARANTINE' : '',
					owaspAsi: '',
					receiptDigest: '',
					detail: `Subagent Passport ${tag.toLowerCase()} (${cleanLabel}${statusNote}${itcNote})`,
					tone: tag === 'QUARANTINE' ? 'crimson' : 'emerald'
				};
			}
		} else if (kind === 6) {
			const missed = Number(view.getBigUint64(24, true));
			this.eventsDropped += missed;
		} else if (kind === 7) {
			this.connected = true;
		}

		if (entry) {
			this.recentEvents = [entry, ...this.recentEvents].slice(0, 256);
			if (registerPreEntities) {
				// Register entities directly without calling clear_strata_graph() on WASM!
				this.registerLivePreToolUseEntities(entry);
			}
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
			} else if (t === 'SearchPerformed' && Array.isArray(d.result_ids)) {
				const focusPairs: Array<{ uidLo: number; uidHi: number }> = [];
				for (const id of d.result_ids.slice(0, 6)) {
					if (typeof id === 'string') {
						const node = this.nodes.find((n) => n.id === id);
						if (node) {
							focusPairs.push({ uidLo: node.uidLo, uidHi: node.uidHi });
						}
					}
				}
				if (focusPairs.length > 0) {
					this.setCausalFocusUids(focusPairs);
				}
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

	/**
	 * Deterministic frame scrubbing: calls `reset_replay_state()` BEFORE replaying `0..=idx`
	 * so scrubbing backward or forward never inflates counters or corrupts WASM state.
	 */
	scrubTo(idx: number): void {
		if (this.replay.length === 0) return;
		const clamped = Math.max(0, Math.min(idx, this.replay.length - 1));
		this.scrubIndex = clamped;
		this.pausedForScrub = clamped < this.replay.length - 1;
		const frames = this.replay.sliceUpTo(clamped);

		if (this.wasm) {
			if (typeof this.wasm.reset_replay_state === 'function') {
				this.wasm.reset_replay_state();
			} else {
				this.uploadCausalBusToWasm(false);
			}
			for (const f of frames) {
				this.wasm.push_telemetry_frame(f.bytes);
			}
		}

		let pass = this.basePassCount;
		let block = this.baseBlockCount;
		let warn = 0;
		let rsb = 0;
		let commit = 0;
		let passport = 0;
		const latSamples = [...this.baseLatencySamples];

		for (const f of frames) {
			if (f.kind === 1) {
				rsb += 1;
			} else if (f.kind === 2) {
				const pre = decodePreToolUseFrame(f.bytes);
				if (pre) {
					if (pre.verdict === 2) block += 1;
					else if (pre.verdict === 1) warn += 1;
					else pass += 1;
					if (pre.latencyUs > 0) latSamples.push(pre.latencyUs);
				}
			} else if (f.kind === 4) {
				commit += 1;
			} else if (f.kind === 5) {
				passport += 1;
			}
		}

		this.passCount = pass;
		this.blockCount = block;
		this.warnCount = warn;
		this.rsbCount = rsb;
		this.commitCount = commit;
		this.passportCount = passport;
		this.latencyHistory = latSamples.slice(-32);
		this.lastLatencyUs =
			this.latencyHistory.length > 0
				? this.latencyHistory[this.latencyHistory.length - 1]
				: 0;

		const target = this.replay.at(clamped);
		if (target) {
			this.lastKind = `${target.kindName} · #${target.seq.toString()}`;
		}
		this.updateProjectedCallouts();
		this.notify();
	}

	resumeLive(): void {
		if (this.replay.length > 0) {
			this.scrubTo(this.replay.length - 1);
		}
		this.pausedForScrub = false;
		this.notify();
	}

	private computeFallback2DLayout(cssW: number, cssH: number): void {
		this.fallback2dLayout.clear();
		const colCenters = [0.125, 0.375, 0.625, 0.875].map((f) => f * cssW);
		const buckets: Array<CausalBusEntity[]> = [[], [], [], []];
		for (const ent of this.entitiesByKey.values()) {
			buckets[ent.column].push(ent);
		}

		const topPad = 56;
		const botPad = 34;
		const usableH = Math.max(80, cssH - topPad - botPad);
		const slabW = Math.max(46, Math.min(112, cssW * 0.084));
		const slabH = this.plan2d ? 22 : 26;

		for (let col = 0; col < 4; col++) {
			const list = buckets[col];
			const n = list.length;
			if (n === 0) continue;
			const step = usableH / (n + 1);
			for (let i = 0; i < n; i++) {
				const ent = list[i];
				const isoSkewX = this.plan2d ? 0 : (i % 2 === 0 ? -8 : 8) + Math.sin(this.orbitYaw) * 14;
				const cx = colCenters[col] + isoSkewX;
				const cy = topPad + step * (i + 1);
				this.fallback2dLayout.set(ent.key, { x: cx, y: cy, w: slabW, h: slabH });
			}
		}
	}

	/**
	 * Sculpted 4-Column Causal Bus 2D Canvas Renderer (used only when WebGPU is unavailable).
	 * Draws non-rectangular 6-vertex winged memory blades, forward-swept chevron execution sleds,
	 * and hexagonal gate fortresses with crimson guillotine arrest pylons (zero rectangles, zero circles).
	 */
	private renderTacticalFallback2D(pixelW: number, pixelH: number): void {
		const ctx = this.ctx2d;
		if (!ctx || !this.canvas) return;
		const dpr = pixelW / Math.max(1, this.canvas.clientWidth || pixelW);
		const cssW = pixelW / dpr;
		const cssH = pixelH / dpr;

		this.computeFallback2DLayout(cssW, cssH);

		ctx.save();
		ctx.scale(dpr, dpr);

		ctx.fillStyle = '#090B0E';
		ctx.fillRect(0, 0, cssW, cssH);

		const colW = cssW * 0.25;
		for (let col = 0; col < 4; col++) {
			if (col % 2 === 1) {
				ctx.fillStyle = '#0B0E13';
				ctx.fillRect(col * colW, 0, colW, cssH);
			}
			if (col > 0) {
				ctx.strokeStyle = '#19212B';
				ctx.lineWidth = 1;
				ctx.beginPath();
				ctx.moveTo(col * colW + 0.5, 0);
				ctx.lineTo(col * colW + 0.5, cssH);
				ctx.stroke();
			}
		}

		ctx.strokeStyle = '#121820';
		ctx.lineWidth = 1;
		for (let y = 56; y < cssH; y += 48) {
			ctx.beginPath();
			ctx.moveTo(0, y + 0.5);
			ctx.lineTo(cssW, y + 0.5);
			ctx.stroke();
		}

		const hasFocus = this.focusUidKeys.size > 0;
		const colorForTone = (tone: SignalTone): string => {
			if (tone === 'crimson') return '#F04438';
			if (tone === 'emerald') return '#28C780';
			if (tone === 'amber') return '#F79009';
			return '#36BFFA';
		};

		for (const edge of this.fallback2dEdges) {
			const a = this.fallback2dLayout.get(edge.fromKey);
			const b = this.fallback2dLayout.get(edge.toKey);
			const entA = this.entitiesByKey.get(edge.fromKey);
			const entB = this.entitiesByKey.get(edge.toKey);
			if (!a || !b || !entA || !entB) continue;

			const focusedEdge =
				!hasFocus ||
				(this.focusUidKeys.has(`${entA.uidHi}:${entA.uidLo}`) &&
					this.focusUidKeys.has(`${entB.uidHi}:${entB.uidLo}`));

			ctx.globalAlpha = focusedEdge ? 0.88 : 0.18;
			ctx.strokeStyle = colorForTone(edge.tone);
			ctx.lineWidth = focusedEdge && hasFocus ? 1.85 : 1.15;

			const startX = a.x + (b.x >= a.x ? a.w * 0.5 : -a.w * 0.5);
			const startY = a.y;
			const endX = b.x + (b.x >= a.x ? -b.w * 0.5 : b.w * 0.5);
			const endY = b.y;
			const dy = endY - startY;
			const chamfer = Math.min(Math.abs(dy), Math.abs(endX - startX) * 0.45);
			const midX1 = (startX + endX) * 0.5 - Math.sign(endX - startX || 1) * (chamfer * 0.5);
			const midX2 = midX1 + Math.sign(endX - startX || 1) * chamfer;

			ctx.beginPath();
			ctx.moveTo(startX, startY);
			ctx.lineTo(midX1, startY);
			ctx.lineTo(midX2, endY);
			ctx.lineTo(endX, endY);
			ctx.stroke();
		}

		const traceSculptedPath = (
			kind: CausalBusEntity['entityKind'],
			cx: number,
			cy: number,
			w: number,
			h: number
		) => {
			const hw = w * 0.5;
			const hh = h * 0.5;
			ctx.beginPath();
			if (kind === 'agent') {
				// Forward-swept `>` chevron execution sled
				ctx.moveTo(cx - hw, cy - hh);
				ctx.lineTo(cx + hw * 0.48, cy - hh);
				ctx.lineTo(cx + hw, cy);
				ctx.lineTo(cx + hw * 0.48, cy + hh);
				ctx.lineTo(cx - hw, cy + hh);
				ctx.lineTo(cx - hw * 0.52, cy);
			} else if (kind === 'gate') {
				// 6-vertex hexagonal gate fortress
				ctx.moveTo(cx - hw * 0.62, cy - hh);
				ctx.lineTo(cx + hw * 0.62, cy - hh);
				ctx.lineTo(cx + hw, cy);
				ctx.lineTo(cx + hw * 0.62, cy + hh);
				ctx.lineTo(cx - hw * 0.62, cy + hh);
				ctx.lineTo(cx - hw, cy);
			} else {
				// Asymmetric swept winged memory blade
				ctx.moveTo(cx - hw * 0.85, cy - hh);
				ctx.lineTo(cx + hw * 0.65, cy - hh);
				ctx.lineTo(cx + hw, cy);
				ctx.lineTo(cx + hw * 0.65, cy + hh);
				ctx.lineTo(cx - hw * 0.85, cy + hh);
				ctx.lineTo(cx - hw, cy + hh * 0.2);
			}
			ctx.closePath();
		};

		for (const [key, box] of this.fallback2dLayout.entries()) {
			const ent = this.entitiesByKey.get(key);
			if (!ent) continue;
			const uidKey = `${ent.uidHi}:${ent.uidLo}`;
			const isSelected = key === this.selectedEntityKey;
			const isHovered = key === this.hoveredEntityKey;
			const isFocused = !hasFocus || isSelected || this.focusUidKeys.has(uidKey);

			ctx.globalAlpha = ent.isSuppressed ? 0.25 : isFocused ? 1.0 : 0.22;
			const stroke = isSelected ? '#36BFFA' : colorForTone(ent.tone);

			if (!this.plan2d) {
				ctx.fillStyle = '#07090C';
				ctx.strokeStyle = '#1D2632';
				ctx.lineWidth = 1;
				traceSculptedPath(ent.entityKind, box.x + 4, box.y + 5, box.w, box.h);
				ctx.fill();
				ctx.stroke();
			}

			ctx.fillStyle = isSelected || isHovered ? '#1A2330' : '#141A21';
			ctx.strokeStyle = stroke;
			ctx.lineWidth = isSelected ? 1.85 : 1.2;
			traceSculptedPath(ent.entityKind, box.x, box.y, box.w, box.h);
			ctx.fill();
			ctx.stroke();

			if (ent.entityKind === 'gate' && ent.tone === 'crimson' && !this.plan2d) {
				// Extruded crimson guillotine arrest pylon above STOP gate
				ctx.fillStyle = '#3A0E12';
				ctx.strokeStyle = '#F04438';
				ctx.lineWidth = 1.4;
				ctx.beginPath();
				ctx.moveTo(box.x - 5, box.y + 2);
				ctx.lineTo(box.x - 3, box.y - box.h * 0.95);
				ctx.lineTo(box.x + 3, box.y - box.h * 1.1);
				ctx.lineTo(box.x + 5, box.y + 2);
				ctx.closePath();
				ctx.fill();
				ctx.stroke();
			}

			const r = 3.5;
			ctx.fillStyle = stroke;
			ctx.beginPath();
			ctx.moveTo(box.x, box.y - r);
			ctx.lineTo(box.x + r, box.y);
			ctx.lineTo(box.x, box.y + r);
			ctx.lineTo(box.x - r, box.y);
			ctx.closePath();
			ctx.fill();
		}

		ctx.globalAlpha = 1.0;
		ctx.restore();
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
		if (this.railFlashTimer > 0) {
			this.railFlashTimer = Math.max(0, this.railFlashTimer - dt);
			if (this.railFlashTimer === 0) {
				this.railFlash = 'none';
			}
		}
		if (this.cameraGlideTimer > 0) {
			this.cameraGlideTimer = Math.max(0, this.cameraGlideTimer - dt);
			this.hudTickAccum = 0;
			this.updateProjectedCallouts();
			this.notify();
			return;
		}
		this.hudTickAccum += dt;
		if (this.hudTickAccum >= 0.065) {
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
						const rw = Math.max(64, Math.min(1440, w));
						const rh = Math.max(64, Math.min(900, h));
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
