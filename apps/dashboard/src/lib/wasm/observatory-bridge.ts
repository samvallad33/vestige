/**
 * Thin WASM host bridge connecting:
 *  - `vestige-observatory` (`wgpu` + `CubeCL` + 15 Slang->WGSL shaders WASM)
 *  - `vestige-audio` (`#![no_std]` `simd128` `AudioWorklet` WASM over SharedArrayBuffer)
 *  - `/ws` binary `ArrayBuffer` stream + `ReceiptReplayBuffer`
 *
 * Zero Three.js. Zero TS WebGPU pipelines or WGSL strings.
 */

import { base } from '$app/paths';
import { ReceiptReplayBuffer, TELEMETRY_FRAME_BYTES } from '$lib/observatory/receipt-replay';

export interface ObservatoryWasmModule {
	default?: (
		input?: { module_or_path: RequestInfo | URL } | RequestInfo | URL
	) => Promise<unknown>;
	mount_observatory(canvas: HTMLCanvasElement): Promise<void>;
	mount_observatory_offscreen?(width: number, height: number): Promise<void>;
	push_telemetry_frame(bytes: Uint8Array): boolean;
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
	seq: number;
	kind: number;
	kindName: string;
	badge: string;
	tone: TelemetryTone;
	detail: string;
	latencyUs?: number;
}

export interface ObservatoryStatus {
	connected: boolean;
	wasmReady: boolean;
	audioReady: boolean;
	sharedArrayBuffer: boolean;
	eventsDropped: number;
	frameCount: number;
	lastKind: string;
	pulseTone: TelemetryTone;
	pulseEnergy: number;
	rsbCount: number;
	passCount: number;
	warnCount: number;
	blockCount: number;
	commitCount: number;
	passportCount: number;
	lastLatencyUs: number;
	latencyHistory: number[];
	fluxSpectrum: number[];
	lastRuntime: string;
	lastTool: string;
	lastMerkleTip: string;
	lastPtySlice: string;
	recentEvents: DecodedTelemetrySummary[];
}

export interface ObservatoryHostCallbacks {
	onStatus?: (status: ObservatoryStatus) => void;
}

const RUNTIME_NAMES = [
	'Unknown',
	'Claude Code',
	'Codex',
	'Antigravity',
	'Cursor',
	'Windsurf',
	'Gemini CLI',
	'Cline'
];

const PASSPORT_KINDS = ['FORK', 'JOIN', 'QUARANTINE'];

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
		// Software / headless CPU Vulkan adapters (Lavapipe / SwiftShader) lack Linux container
		// DMA-BUF swapchain IPC, so route them directly to offscreen WebGPU without crashing Dawn.
		const info = (adapter as GPUAdapter & {
			info?: { vendor?: string; architecture?: string; description?: string; isFallbackAdapter?: boolean };
		}).info;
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

function hexPrefix(bytes: Uint8Array, offset: number, count: number): string {
	let out = '';
	for (let i = 0; i < count; i++) {
		out += bytes[offset + i].toString(16).padStart(2, '0');
	}
	return out;
}

function decodeAscii(bytes: Uint8Array, offset: number, len: number): string {
	const end = Math.min(bytes.length, offset + len);
	let out = '';
	for (let i = offset; i < end; i++) {
		const c = bytes[i];
		if (c === 0) break;
		if (c === 10 || (c >= 32 && c <= 126)) out += String.fromCharCode(c);
	}
	return out.trim();
}

export class ObservatoryHost {
	readonly replay = new ReceiptReplayBuffer(2048);
	private wasm: ObservatoryWasmModule | null = null;
	private useOffscreenWgpu = false;

	private ws: WebSocket | null = null;
	private rafId: number | null = null;
	private destroyed = false;
	private lastTs = 0;
	private elapsed = 0;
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
	private wasmReady = false;
	private audioReady = false;
	private eventsDropped = 0;
	private lastKind = 'Standby';
	private pausedForScrub = false;
	private pulseEnergy = 0.32;
	private pulseTone: TelemetryTone = 'cyan';
	private orbitYaw = 0;
	private orbitPitch = 0.35;
	private orbitDistance = 6.2;
	private synthSeq = 1;

	private rsbCount = 0;
	private passCount = 0;
	private warnCount = 0;
	private blockCount = 0;
	private commitCount = 0;
	private passportCount = 0;
	private lastLatencyUs = 248;
	private latencyHistory: number[] = [
		210, 235, 198, 264, 242, 310, 228, 245, 276, 219, 254, 248
	];
	private fluxSpectrum: number[] = Array.from(
		{ length: 16 },
		(_, i) => 0.22 + 0.16 * Math.sin(i * 0.6)
	);
	private lastRuntime = 'Claude Code';
	private lastTool = 'Standby';
	private lastMerkleTip = 'a4f91c2e7b08d351';
	private lastPtySlice = '$ vestige-hook --ready\n[strata] Q16.16 deterministic kernel armed';
	private recentEvents: DecodedTelemetrySummary[] = [];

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
		this.orbitDistance = Math.max(2.2, Math.min(14.0, distance));
		this.wasm?.set_camera_orbit?.(this.orbitYaw, this.orbitPitch, this.orbitDistance);
	}

	resetCamera(): void {
		this.orbitYaw = 0;
		this.orbitPitch = 0.35;
		this.orbitDistance = 6.2;
		this.wasm?.reset_camera?.();
	}

	private notify(): void {
		this.callbacks.onStatus?.({
			connected: this.connected,
			wasmReady: this.wasmReady,
			audioReady: this.audioReady,
			sharedArrayBuffer:
				typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated === true,
			eventsDropped: this.eventsDropped,
			frameCount: this.replay.length,
			lastKind: this.lastKind,
			pulseTone: this.pulseTone,
			pulseEnergy: this.pulseEnergy,
			rsbCount: this.rsbCount,
			passCount: this.passCount,
			warnCount: this.warnCount,
			blockCount: this.blockCount,
			commitCount: this.commitCount,
			passportCount: this.passportCount,
			lastLatencyUs: this.lastLatencyUs,
			latencyHistory: this.latencyHistory,
			fluxSpectrum: this.fluxSpectrum,
			lastRuntime: this.lastRuntime,
			lastTool: this.lastTool,
			lastMerkleTip: this.lastMerkleTip,
			lastPtySlice: this.lastPtySlice,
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
				const rw = Math.max(64, Math.min(960, Math.floor(w * 0.67)));
				const rh = Math.max(64, Math.min(600, Math.floor(h * 0.67)));
				await mod.mount_observatory_offscreen(rw, rh);
				mod.set_active_sector?.(modeToSectorId(mode));
				this.ctx2d = canvas.getContext('2d');
				if (!sharedBlitCanvas) {
					sharedBlitCanvas = document.createElement('canvas');
					sharedBlitCanvas.width = rw;
					sharedBlitCanvas.height = rh;
					sharedBlitCtx = sharedBlitCanvas.getContext('2d');
				} else if (this.ctx2d) {
					// Immediately paint last rendered GPU frame on new sector canvas so zero 1-frame flash!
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
		this.latencyHistory = [...this.latencyHistory.slice(-27), Math.max(40, Math.min(4800, us))];
	}

	private exciteSpectrum(centerBand: number, gain: number): void {
		this.fluxSpectrum = this.fluxSpectrum.map((v, idx) => {
			const dist = Math.abs(idx - centerBand);
			const bump = Math.exp(-dist * 0.45) * gain;
			return Math.min(1.0, v + bump);
		});
	}

	private ingestFrameBytes(bytes: Uint8Array, recordInReplay = true): void {
		const rec = recordInReplay ? this.replay.push(bytes) : null;
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		const kind = bytes[5];
		const seq = Number(view.getBigUint64(8, true));
		const kindName = rec?.kindName ?? `Kind(${kind})`;
		this.lastKind = kindName;

		let entry: DecodedTelemetrySummary | null = null;

		if (kind === 1) {
			const candidates = view.getUint32(40, true);
			const winners = view.getUint32(44, true);
			const rsbQ16 = view.getInt32(96, true);
			this.rsbCount += 1;
			this.pulseEnergy = 0.95;
			this.pulseTone = 'cyan';
			this.exciteSpectrum(3, 0.75);
			entry = {
				seq,
				kind,
				kindName,
				badge: 'RSB',
				tone: 'cyan',
				detail: `${winners}/${candidates} Strata nodes · Δ${(rsbQ16 / 65536).toFixed(2)}`
			};
			this.pushAudioTrigger(3, 0.25, 0.1, 0.992);
		} else if (kind === 2) {
			const runtimeId = bytes[24];
			const verdict = bytes[25];
			const labelLen = Math.min(32, bytes[27]);
			const latencyUs = view.getUint32(28, true);
			const label = decodeAscii(bytes, 48, labelLen) || 'Tool';
			this.lastRuntime = RUNTIME_NAMES[runtimeId] ?? 'Agent';
			this.lastTool = label;
			this.lastLatencyUs = latencyUs;
			this.pushLatencySample(latencyUs);
			if (verdict === 0) {
				this.passCount += 1;
				this.pulseEnergy = 0.8;
				this.pulseTone = 'emerald';
				this.exciteSpectrum(6, 0.65);
				entry = {
					seq,
					kind,
					kindName,
					badge: 'PASS',
					tone: 'emerald',
					detail: `${this.lastRuntime} · ${label} (${latencyUs} µs)`,
					latencyUs
				};
				this.pushAudioTrigger(1, -0.35, 0.05, 0.45);
			} else if (verdict === 1) {
				this.warnCount += 1;
				this.pulseEnergy = 0.88;
				this.pulseTone = 'amber';
				this.exciteSpectrum(9, 0.72);
				entry = {
					seq,
					kind,
					kindName,
					badge: 'WARN',
					tone: 'amber',
					detail: `${this.lastRuntime} · ${label} (${latencyUs} µs)`,
					latencyUs
				};
				this.pushAudioTrigger(1, 0.1, 0.1, 0.7);
			} else {
				this.blockCount += 1;
				this.pulseEnergy = 1.0;
				this.pulseTone = 'rose';
				this.exciteSpectrum(13, 0.95);
				entry = {
					seq,
					kind,
					kindName,
					badge: 'BLOCK',
					tone: 'rose',
					detail: `${this.lastRuntime} · ${label} blocked (${latencyUs} µs)`,
					latencyUs
				};
				this.pushAudioTrigger(2, 0.4, -0.1, 0.95);
			}
		} else if (kind === 3) {
			const exitCode = view.getInt32(28, true);
			const sliceLen = Math.min(128, view.getUint16(26, true));
			const slice = decodeAscii(bytes, 80, sliceLen);
			if (slice.length > 0) this.lastPtySlice = slice;
			this.pulseEnergy = 0.65;
			this.pulseTone = exitCode === 0 ? 'emerald' : 'amber';
			this.exciteSpectrum(5, 0.45);
			entry = {
				seq,
				kind,
				kindName,
				badge: `EXIT ${exitCode}`,
				tone: exitCode === 0 ? 'emerald' : 'amber',
				detail: slice.split('\n')[0] || `PostToolUse exit ${exitCode}`
			};
		} else if (kind === 4) {
			this.commitCount += 1;
			this.lastMerkleTip = hexPrefix(bytes, 24, 8);
			this.pulseEnergy = 0.9;
			this.pulseTone = 'amber';
			this.exciteSpectrum(10, 0.8);
			entry = {
				seq,
				kind,
				kindName,
				badge: 'COMMIT',
				tone: 'amber',
				detail: `BLAKE3 ${this.lastMerkleTip}… · Ed25519`
			};
			this.pushAudioTrigger(3, -0.2, 0.25, 0.996);
		} else if (kind === 5) {
			const pKind = bytes[24];
			const branchId = Number(view.getBigUint64(32, true));
			this.passportCount += 1;
			this.pulseEnergy = 0.84;
			this.pulseTone = 'violet';
			this.exciteSpectrum(14, 0.72);
			const tag = PASSPORT_KINDS[pKind] ?? 'FORK';
			entry = {
				seq,
				kind,
				kindName,
				badge: tag,
				tone: 'violet',
				detail: `Passport branch #${branchId} · ITC synced`
			};
		} else if (kind === 6) {
			const missed = Number(view.getBigUint64(24, true));
			this.eventsDropped += missed;
			entry = {
				seq,
				kind,
				kindName,
				badge: 'DROP',
				tone: 'rose',
				detail: `${missed} frames dropped (backpressure)`
			};
		}

		if (entry) {
			this.recentEvents = [entry, ...this.recentEvents].slice(0, 10);
		}

		if (!this.pausedForScrub && this.wasm) {
			this.wasm.push_telemetry_frame(bytes);
		}
		this.notify();
	}

	simulateBurst(): void {
		const mkFrame = (kind: number): { bytes: Uint8Array; view: DataView } => {
			const bytes = new Uint8Array(TELEMETRY_FRAME_BYTES);
			const view = new DataView(bytes.buffer);
			bytes[0] = 0x56;
			bytes[1] = 0x45;
			bytes[2] = 0x53;
			bytes[3] = 0x54;
			bytes[4] = 1;
			bytes[5] = kind;
			view.setBigUint64(8, BigInt(this.synthSeq++), true);
			view.setBigUint64(16, BigInt(Date.now()) * 1000n, true);
			return { bytes, view };
		};

		const jitter = (this.synthSeq * 37) % 130;

		const rsb = mkFrame(1);
		rsb.view.setUint32(40, 32, true);
		rsb.view.setUint32(44, 4, true);
		rsb.view.setInt32(96, 3 * 65536, true);
		this.ingestFrameBytes(rsb.bytes);

		const pass = mkFrame(2);
		pass.bytes[24] = 1;
		pass.bytes[25] = 0;
		pass.bytes[27] = 4;
		pass.view.setUint32(28, 224 + jitter, true);
		pass.bytes.set([66, 97, 115, 104], 48);
		this.ingestFrameBytes(pass.bytes);

		const blk = mkFrame(2);
		blk.bytes[24] = 2;
		blk.bytes[25] = 2;
		blk.bytes[26] = 1;
		blk.bytes[27] = 4;
		blk.view.setUint32(28, 348 + jitter, true);
		blk.bytes.set([66, 97, 115, 104], 48);
		this.ingestFrameBytes(blk.bytes);

		const post = mkFrame(3);
		const pty = new TextEncoder().encode(
			`$ cargo test -p vestige-observatory\nok. 4 passed; 0 failed (15 Slang WGSL modules)`
		);
		post.bytes[24] = 1;
		post.view.setUint16(26, pty.length, true);
		post.view.setInt32(28, 0, true);
		post.bytes.set(pty, 80);
		this.ingestFrameBytes(post.bytes);

		const commit = mkFrame(4);
		for (let i = 0; i < 32; i++) commit.bytes[24 + i] = (0xa4 + i * 17 + this.synthSeq) & 0xff;
		this.ingestFrameBytes(commit.bytes);

		const passp = mkFrame(5);
		passp.bytes[24] = this.synthSeq % 2;
		passp.view.setBigUint64(32, BigInt(100 + this.synthSeq), true);
		this.ingestFrameBytes(passp.bytes);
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
				this.notify();
			};
			ws.onclose = () => {
				this.connected = false;
				this.notify();
			};
			ws.onerror = () => {
				this.connected = false;
			};
			ws.onmessage = (ev) => {
				if (ev.data instanceof ArrayBuffer && ev.data.byteLength === TELEMETRY_FRAME_BYTES) {
					this.ingestFrameBytes(new Uint8Array(ev.data), true);
				} else if (typeof ev.data === 'string') {
					try {
						const parsed = JSON.parse(ev.data) as { type?: string; data?: { missed?: number } };
						if (parsed.type === 'EventsDropped' && typeof parsed.data?.missed === 'number') {
							this.eventsDropped += parsed.data.missed;
							this.notify();
						}
					} catch {
						// Ignore malformed JSON
					}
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
		this.notify();
	}

	resumeLive(): void {
		this.pausedForScrub = false;
		this.notify();
	}

	private renderOpticalFallback(dt: number, w: number, h: number): void {
		const ctx = this.ctx2d;
		if (!ctx) return;

		const cx = w * 0.5;
		const cy = h * 0.5;
		const zoomScale = 6.2 / this.orbitDistance;
		const rBase = Math.min(w, h) * 0.27 * zoomScale;
		const t = this.elapsed;
		const yaw = this.orbitYaw;
		const pitch = this.orbitPitch;

		const accentRgb =
			this.pulseTone === 'rose'
				? '244, 63, 94'
				: this.pulseTone === 'amber'
					? '245, 158, 11'
					: this.pulseTone === 'emerald'
						? '16, 185, 129'
						: this.pulseTone === 'violet'
							? '167, 139, 250'
							: '34, 211, 238';

		const sky = ctx.createLinearGradient(0, 0, 0, h);
		sky.addColorStop(0, '#07142b');
		sky.addColorStop(0.48, '#0b2244');
		sky.addColorStop(0.54, '#081b38');
		sky.addColorStop(1, '#040d1e');
		ctx.fillStyle = sky;
		ctx.fillRect(0, 0, w, h);

		const nebRight = ctx.createRadialGradient(
			w * 0.78,
			h * 0.62,
			10,
			w * 0.78,
			h * 0.62,
			w * 0.55
		);
		nebRight.addColorStop(0, `rgba(${accentRgb}, ${(0.22 + this.pulseEnergy * 0.16).toFixed(3)})`);
		nebRight.addColorStop(0.6, 'rgba(30, 64, 175, 0.15)');
		nebRight.addColorStop(1, 'rgba(0, 0, 0, 0)');
		ctx.fillStyle = nebRight;
		ctx.fillRect(0, 0, w, h);

		ctx.save();
		const horizonY = cy + pitch * 90;
		ctx.strokeStyle = 'rgba(34, 211, 238, 0.16)';
		ctx.lineWidth = 1;
		for (let s = -12; s <= 12; s++) {
			const xEnd = cx + s * (w * 0.16) + Math.sin(yaw) * 80;
			ctx.beginPath();
			ctx.moveTo(cx, horizonY);
			ctx.lineTo(xEnd, h);
			ctx.moveTo(cx, horizonY);
			ctx.lineTo(xEnd, 0);
			ctx.stroke();
		}
		ctx.restore();

		ctx.save();
		ctx.translate(cx, cy);
		const core = ctx.createRadialGradient(0, 0, 2, 0, 0, rBase * 0.65);
		core.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
		core.addColorStop(0.35, `rgba(${accentRgb}, 0.65)`);
		core.addColorStop(1, 'rgba(2, 3, 7, 0)');
		ctx.fillStyle = core;
		ctx.beginPath();
		ctx.arc(0, 0, rBase * 0.65, 0, Math.PI * 2);
		ctx.fill();
		ctx.restore();

		void t;
		void dt;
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

	private stepAmbientHud(dt: number): void {
		this.elapsed += dt;
		this.pulseEnergy = Math.max(0.24, this.pulseEnergy - dt * 0.42);
		this.hudTickAccum += dt;
		if (this.hudTickAccum >= 0.065) {
			this.hudTickAccum = 0;
			const t = this.elapsed;
			this.fluxSpectrum = this.fluxSpectrum.map((v, i) => {
				const baseWave =
					0.18 +
					0.14 * Math.sin(t * 2.6 + i * 0.55) +
					0.08 * Math.cos(t * 4.1 - i * 0.9);
				const decayed = v * 0.88;
				return Math.max(baseWave, Math.min(1.0, decayed));
			});
			this.notify();
		}
	}

	private startLoop(): void {
		const tick = (now: number) => {
			if (this.destroyed) return;
			const dt = this.lastTs === 0 ? 0.016 : Math.min((now - this.lastTs) / 1000, 0.1);
			this.lastTs = now;
			this.stepAmbientHud(dt);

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
						const rw = Math.max(64, Math.min(960, Math.floor(w * 0.67)));
						const rh = Math.max(64, Math.min(600, Math.floor(h * 0.67)));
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
					this.renderOpticalFallback(dt, w, h);
				}
			}
			this.rafId = requestAnimationFrame(tick);
		};
		this.rafId = requestAnimationFrame(tick);
	}

	destroy(): void {
		this.destroyed = true;
		if (this.rafId !== null) cancelAnimationFrame(this.rafId);
		this.ws?.close();
		this.workletNode?.disconnect();
		void this.audioCtx?.close();
	}
}
