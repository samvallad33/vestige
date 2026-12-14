import { DemoClock } from './demo-clock';
import { PARAMS_FLOATS, PARAM_IDX, demoModeId, type DemoMode } from './types';
import { PostChain, SCENE_FORMAT } from './post/post-chain';
import { VOID_CLEAR_HDR } from './post/tone-reference';

export const VOID_CLEAR: GPUColor = {
	r: 0x05 / 255,
	g: 0x06 / 255,
	b: 0x0a / 255,
	a: 1
};

export interface EngineOptions {
	canvas: HTMLCanvasElement;
	demo: DemoMode;
	seed: string;
	maxDpr?: number;
	onFrame?: (frame: number, fps: number) => void;
	freezeFrame?: number | null;
}

export type EngineStatus =
	| { state: 'booting' }
	| { state: 'running' }
	| { state: 'unsupported'; reason: string }
	| { state: 'error'; reason: string }
	| { state: 'recovering'; attempt: number; reason: string }
	| { state: 'disposed' };

export const DEVICE_RECOVERY_DELAYS_MS = [500, 1000, 2000, 4000, 8000] as const;

export interface FramePass {
	compute?(encoder: GPUCommandEncoder, frame: number): void;
	render?(pass: GPURenderPassEncoder, frame: number): void;
	targetFrameRate?(frame: number): number;
	highRefresh?: boolean;
}

export class ObservatoryEngine {
	private canvas: HTMLCanvasElement;
	private device: GPUDevice | null = null;
	private context: GPUCanvasContext | null = null;
	private format: GPUTextureFormat = 'bgra8unorm';

	private clock: DemoClock;
	private demo: DemoMode;
	private freezeFrame: number | null;
	private rafId = 0;
	private running = false;
	private disposed = false;
	private recovering = false;
	private maxDpr: number;
	private onFrame?: (frame: number, fps: number) => void;
	private lastRenderTs = Number.NEGATIVE_INFINITY;
	private visibilityListenerAttached = false;

	readonly params = new Float32Array(PARAMS_FLOATS);
	paramsBuffer: GPUBuffer | null = null;

	private passes: FramePass[] = [];
	private post: PostChain | null = null;
	private _status: EngineStatus = { state: 'booting' };
	private statusListeners = new Set<(s: EngineStatus) => void>();

	private preFrameHook: ((simFrame: number) => void) | null = null;
	private afterRender: Array<() => void> = [];

	private lastRafTs = 0;
	private fpsEstimate = 0;
	private rafIntervalMs = 1000 / 60;
	private gpuTimer: {
		device: GPUDevice;
		set: GPUQuerySet;
		resolve: GPUBuffer;
		read: GPUBuffer;
		pending: boolean;
	} | null = null;
	private gpuMsValue: number | null = null;

	private accumulatorMs = 0;
	private static readonly FIXED_DT_MS = 1000 / 60;
	private paused = false;
	private surge = 0;
	private surgeAt = 0;

	kick(strength = 1): void {
		if (this.freezeFrame !== null) return;
		this.surge = Math.min(1.2, Math.max(this.surge, strength));
		this.surgeAt = performance.now();
		this.requestRender();
	}

	constructor(opts: EngineOptions) {
		this.canvas = opts.canvas;
		this.demo = opts.demo;
		this.maxDpr = opts.maxDpr ?? 2;
		this.onFrame = opts.onFrame;
		this.clock = new DemoClock({ seed: opts.seed });
		this.freezeFrame =
			typeof opts.freezeFrame === 'number' && Number.isFinite(opts.freezeFrame)
				? ((Math.floor(opts.freezeFrame) % this.clock.framesPerLoop) + this.clock.framesPerLoop) %
					this.clock.framesPerLoop
				: null;
		this.params[8] = 1;
		this.setCursorPreNdc(999, 999, 0, 0);
	}

	get status(): EngineStatus {
		return this._status;
	}

	get gpuDevice(): GPUDevice | null {
		return this.device;
	}

	get presentationFormat(): GPUTextureFormat {
		return this.format;
	}

	get sceneFormat(): GPUTextureFormat {
		return SCENE_FORMAT;
	}

	get demoClock(): DemoClock {
		return this.clock;
	}

	get canvasElement(): HTMLCanvasElement {
		return this.canvas;
	}

	get gpuMs(): number | null {
		return this.gpuMsValue;
	}

	onStatus(cb: (s: EngineStatus) => void): () => void {
		this.statusListeners.add(cb);
		cb(this._status);
		return () => this.statusListeners.delete(cb);
	}

	private setStatus(s: EngineStatus) {
		this._status = s;
		for (const cb of this.statusListeners) cb(s);
	}

	addPass(pass: FramePass): void {
		this.passes.push(pass);
	}

	removePass(pass: FramePass): void {
		const i = this.passes.indexOf(pass);
		if (i === -1) return;
		this.passes.splice(i, 1);
		(pass as FramePass & { dispose?: () => void }).dispose?.();
	}

	clearPasses(): void {
		for (const pass of this.passes) {
			(pass as FramePass & { dispose?: () => void }).dispose?.();
		}
		this.passes.length = 0;
	}

	setPreFrameHook(hook: ((simFrame: number) => void) | null): void {
		this.preFrameHook = hook;
	}

	afterNextRender(cb: () => void): void {
		this.afterRender.push(cb);
		this.requestRender();
	}

	get simSeconds(): number {
		const whole = this.clock.state.totalFrames;
		if (this.freezeFrame !== null) return whole / 60;
		return (whole + Math.min(0.999, this.accumulatorMs / ObservatoryEngine.FIXED_DT_MS)) / 60;
	}

	get totalFrames(): number {
		return this.clock.state.totalFrames;
	}

	setCursorPreNdc(x: number, y: number, vx = 0, vy = 0): void {
		this.params[PARAM_IDX.cursorX] = Number.isFinite(x) ? x : 999;
		this.params[PARAM_IDX.cursorY] = Number.isFinite(y) ? y : 999;
		this.params[PARAM_IDX.cursorVx] = Number.isFinite(vx) ? vx : 0;
		this.params[PARAM_IDX.cursorVy] = Number.isFinite(vy) ? vy : 0;
	}

	setPaused(paused: boolean): void {
		this.paused = paused;
		this.requestRender();
	}

	get isPaused(): boolean {
		return this.paused;
	}

	requestRender(): void {
		this.lastRenderTs = Number.NEGATIVE_INFINITY;
	}

	get wallNowMs(): number {
		return Date.now();
	}

	async start(): Promise<boolean> {
		if (this.disposed) return false;

		const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
		if (!gpu) {
			this.setStatus({ state: 'unsupported', reason: 'WebGPU is not available in this browser.' });
			return false;
		}

		let adapter: GPUAdapter | null = null;
		try {
			adapter = await gpu.requestAdapter();
		} catch (e) {
			this.setStatus({ state: 'error', reason: e instanceof Error ? e.message : 'requestAdapter failed' });
			return false;
		}
		if (!adapter) {
			this.setStatus({ state: 'unsupported', reason: 'No suitable GPU adapter found.' });
			return false;
		}

		try {
			const optional: GPUFeatureName[] = ['timestamp-query'];
			const requiredFeatures = optional.filter((f) => adapter!.features.has(f));
			this.device = await adapter.requestDevice({ requiredFeatures });
		} catch (e) {
			this.setStatus({ state: 'error', reason: e instanceof Error ? e.message : 'requestDevice failed' });
			return false;
		}
		if (this.disposed) {
			this.device?.destroy();
			this.device = null;
			return false;
		}

		this.device.lost.then((info) => {
			if (this.disposed || info.reason === 'destroyed') return;
			this.stopLoop();
			void this.recoverFromDeviceLoss(info.message);
		});

		this.device.onuncapturederror = (ev: GPUUncapturedErrorEvent) => {
			console.error('[observatory] WebGPU error:', ev.error.message);
		};

		const context = this.canvas.getContext('webgpu');
		if (!context) {
			this.setStatus({ state: 'error', reason: 'Could not get webgpu canvas context.' });
			return false;
		}
		this.context = context;
		this.format = gpu.getPreferredCanvasFormat();
		this.configureContext();

		this.paramsBuffer = this.device.createBuffer({
			label: 'observatory-params',
			size: this.params.byteLength,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
		});
		this.post = new PostChain(this.device, this.paramsBuffer, this.format);

		this.setStatus({ state: 'running' });
		this.attachVisibilityListener();
		this.resumeLoop();
		return true;
	}

	private async recoverFromDeviceLoss(reason: string): Promise<void> {
		if (this.recovering) return;
		this.recovering = true;
		try {
			for (let attempt = 0; attempt < DEVICE_RECOVERY_DELAYS_MS.length; attempt++) {
				if (this.disposed) return;
				this.setStatus({ state: 'recovering', attempt: attempt + 1, reason });
				await new Promise<void>((resolve) => setTimeout(resolve, DEVICE_RECOVERY_DELAYS_MS[attempt]));
				if (this.disposed) return;
				this.releaseDeviceResources();
				if (await this.start()) return;
			}
			if (!this.disposed) {
				this.setStatus({ state: 'error', reason: `GPU device lost: ${reason}` });
			}
		} finally {
			this.recovering = false;
		}
	}

	private releaseDeviceResources(): void {
		this.clearPasses();
		this.post?.dispose();
		this.post = null;
		this.paramsBuffer?.destroy();
		this.paramsBuffer = null;
		this.context = null;
		this.device = null;
	}

	resize(): void {
		if (!this.device || !this.context) return;
		const dpr = Math.min(window.devicePixelRatio || 1, this.maxDpr);
		const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
		const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
		if (this.canvas.width !== w || this.canvas.height !== h) {
			this.canvas.width = w;
			this.canvas.height = h;
			this.configureContext();
			this.post?.ensure(w, h);
		}
	}

	private configureContext(): void {
		if (!this.device || !this.context) return;
		this.context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
	}

	private attachVisibilityListener(): void {
		if (this.visibilityListenerAttached || typeof document === 'undefined') return;
		document.addEventListener('visibilitychange', this.handleVisibilityChange);
		this.visibilityListenerAttached = true;
	}

	private handleVisibilityChange = () => {
		if (typeof document === 'undefined') return;
		if (document.hidden) this.stopLoop();
		else this.resumeLoop();
	};

	private resumeLoop(): void {
		if (this.running || this.disposed || !this.device || !this.context || !this.paramsBuffer || !this.post) return;
		this.running = true;
		this.lastRafTs = 0;
		this.accumulatorMs = 0;
		this.requestRender();
		this.rafId = requestAnimationFrame(this.frame);
	}

	private frameRateFor(frame: number): number {
		let target = 0;
		for (const pass of this.passes) {
			const requested = pass.targetFrameRate?.(frame);
			if (typeof requested !== 'number' || !Number.isFinite(requested)) {
				target = 60;
				continue;
			}
			target = Math.max(target, requested);
		}
		const cap = this.passes.length > 0 && this.passes.every((p) => p.highRefresh) ? 120 : 60;
		const wanted = target === 60 && cap > 60 ? cap : target || 60;
		return Math.max(1, Math.min(cap, wanted));
	}

	private frame = (ts: number) => {
		if (!this.running || !this.device || !this.context || !this.paramsBuffer || !this.post) return;

		const deltaMs = this.lastRafTs > 0 ? ts - this.lastRafTs : 0;
		this.lastRafTs = ts;
		if (deltaMs > 2 && deltaMs < 60) this.rafIntervalMs = this.rafIntervalMs * 0.9 + deltaMs * 0.1;

		this.accumulatorMs += Math.min(deltaMs, 250);
		while (this.accumulatorMs >= ObservatoryEngine.FIXED_DT_MS) {
			if (!this.paused) this.clock.tick();
			this.accumulatorMs -= ObservatoryEngine.FIXED_DT_MS;
		}

		const state = this.clock.state;
		const frame = this.freezeFrame ?? state.frame;
		const minFrameInterval = 1000 / this.frameRateFor(frame);
		if (
			minFrameInterval > this.rafIntervalMs * 1.25 &&
			ts - this.lastRenderTs < minFrameInterval - this.rafIntervalMs * 0.5
		) {
			this.rafId = requestAnimationFrame(this.frame);
			return;
		}
		if (!this.encodeAndSubmit(frame, state.totalFrames)) {
			this.rafId = requestAnimationFrame(this.frame);
			return;
		}

		if (Number.isFinite(this.lastRenderTs) && ts > this.lastRenderTs) {
			this.fpsEstimate = Math.round(1000 / (ts - this.lastRenderTs));
		}
		this.lastRenderTs = ts;
		this.onFrame?.(frame, this.fpsEstimate);
		this.rafId = requestAnimationFrame(this.frame);
	};

	private encodeAndSubmit(frame: number, totalFrames: number): boolean {
		if (!this.device || !this.context || !this.paramsBuffer || !this.post) return false;
		const phase = frame / this.clock.framesPerLoop;

		const p = this.params;
		p[0] = frame;
		p[1] = phase;
		p[5] = 0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * phase);
		if (this.surge > 0) {
			p[5] = Math.min(1.6, p[5] + this.surge);
			const now = performance.now();
			const dt = Math.min(0.1, Math.max(0, (now - this.surgeAt) / 1000));
			this.surgeAt = now;
			this.surge = this.surge < 0.004 ? 0 : this.surge * Math.pow(0.06, dt);
		}
		p[6] = this.canvas.width;
		p[7] = this.canvas.height;
		p[9] = demoModeId(this.demo);
		p[10] = this.freezeFrame !== null ? frame / 60 : this.simSeconds;
		p[11] = this.freezeFrame !== null ? 1.0 : 0.0;

		this.preFrameHook?.(totalFrames);
		this.device.queue.writeBuffer(this.paramsBuffer, 0, p);

		let swapTex: GPUTexture;
		try {
			swapTex = this.context.getCurrentTexture();
		} catch {
			return false;
		}
		this.post.ensure(swapTex.width, swapTex.height);
		const swapView = swapTex.createView();

		const encoder = this.device.createCommandEncoder({ label: 'observatory-frame' });
		const timer = this.timerFor(this.device);
		const sample = timer !== null && !timer.pending;
		if (timer) {
			encoder
				.beginComputePass({
					label: 'gpu-timer-start',
					timestampWrites: { querySet: timer.set, beginningOfPassWriteIndex: 0 }
				})
				.end();
		}

		for (const pass of this.passes) pass.compute?.(encoder, frame);

		const render = encoder.beginRenderPass({
			label: 'observatory-main',
			colorAttachments: [
				{
					view: this.post.sceneView,
					clearValue: VOID_CLEAR_HDR,
					loadOp: 'clear',
					storeOp: 'store'
				}
			],
			...(timer ? { timestampWrites: { querySet: timer.set, endOfPassWriteIndex: 1 } } : {})
		});
		for (const pass of this.passes) pass.render?.(render, frame);
		render.end();
		if (timer && sample) {
			encoder.resolveQuerySet(timer.set, 0, 2, timer.resolve, 0);
			encoder.copyBufferToBuffer(timer.resolve, 0, timer.read, 0, 16);
		}

		this.post.encode(encoder, swapView);
		this.device.queue.submit([encoder.finish()]);
		if (timer && sample) this.readTimer(timer);
		if (this.afterRender.length) {
			const due = this.afterRender;
			this.afterRender = [];
			for (const cb of due) cb();
		}
		return true;
	}

	private timerFor(device: GPUDevice) {
		if (!device.features.has('timestamp-query')) return null;
		if (this.gpuTimer?.device === device) return this.gpuTimer;
		this.gpuTimer = {
			device,
			set: device.createQuerySet({ label: 'gpu-timer', type: 'timestamp', count: 2 }),
			resolve: device.createBuffer({
				label: 'gpu-timer-resolve',
				size: 16,
				usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC
			}),
			read: device.createBuffer({
				label: 'gpu-timer-read',
				size: 16,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
			}),
			pending: false
		};
		return this.gpuTimer;
	}

	private readTimer(timer: NonNullable<ObservatoryEngine['gpuTimer']>) {
		timer.pending = true;
		timer.read
			.mapAsync(GPUMapMode.READ)
			.then(() => {
				const t = new BigUint64Array(timer.read.getMappedRange());
				const ms = Number(t[1] - t[0]) / 1e6;
				timer.read.unmap();
				if (ms > 0 && ms < 1000) {
					this.gpuMsValue = this.gpuMsValue === null ? ms : this.gpuMsValue * 0.85 + ms * 0.15;
				}
				timer.pending = false;
			})
			.catch(() => {
				timer.pending = false;
			});
	}

	private stopLoop(): void {
		this.running = false;
		if (this.rafId !== 0) {
			cancelAnimationFrame(this.rafId);
			this.rafId = 0;
		}
	}

	dispose(): void {
		if (this.disposed) return;
		this.disposed = true;
		this.stopLoop();
		if (this.visibilityListenerAttached && typeof document !== 'undefined') {
			document.removeEventListener('visibilitychange', this.handleVisibilityChange);
			this.visibilityListenerAttached = false;
		}
		this.paramsBuffer?.destroy();
		this.paramsBuffer = null;
		this.gpuTimer?.set.destroy();
		this.gpuTimer?.resolve.destroy();
		this.gpuTimer = null;
		this.post?.dispose();
		this.post = null;
		this.device?.destroy();
		this.device = null;
		this.context = null;
		this.passes = [];
		this.setStatus({ state: 'disposed' });
		this.statusListeners.clear();
	}
}
