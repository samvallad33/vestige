<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import ObservatoryCanvas from '$lib/components/ObservatoryCanvas.svelte';
	import PickReceipt, { type PickProvenance } from '$lib/observatory/overlays/PickReceipt.svelte';
	import type { ObservatoryEngine, FramePass } from '$lib/observatory/engine';
	import { IMMUNE, RETENTION, rgb01 } from '$lib/observatory/cognitive-palette';
	import { type DemoMode } from '$lib/observatory/types';
	import { TextLayerPass, type TextLayerItem } from '$lib/observatory/text/text-layer';
	import { OS_ROUTES } from '$lib/os-routes';
	import { assertProvenance, emptyScene, type RouteOrgan, type RouteSceneModel } from '$lib/observatory/route-scene';

	export interface RoutePick {
		id: string;
		kind: string;
		index?: number;
		payload?: unknown;
	}

	export interface RouteFramePass extends FramePass {
		uploadScene?: (scene: RouteSceneModel) => void;
		pickAt?: (ndcX: number, ndcY: number) => Promise<RoutePick | null> | RoutePick | null;
		dispose?: () => void;
	}

	export type RoutePassFactory = (engine: ObservatoryEngine, scene: RouteSceneModel) => RouteFramePass[];

	interface Props {
		organ: RouteOrgan;
		seed?: string;
		scene?: RouteSceneModel | null;
		passes?: RoutePassFactory | RouteFramePass[];
		embedded?: boolean;
		onpick?: (pick: RoutePick) => void;
		demo?: DemoMode;
		maxDpr?: number;
		loading?: boolean;
		error?: string | null;
		emptyLabel?: string;
	}

	let {
		organ,
		seed = 'vestige-route-organ-v1',
		scene = null,
		passes,
		embedded = false,
		onpick,
		demo = 'recall-path',
		maxDpr = 2,
		loading = false,
		error = null,
		emptyLabel = 'NO ROUTE DATA IN FIELD'
	}: Props = $props();

	let currentScene = $derived(scene ?? emptyScene(organ));
	let canvasLayerEl: HTMLDivElement | null = $state(null);
	let engine = $state<ObservatoryEngine | null>(null);
	let chromeText: TextLayerPass | null = null;
	let storyStartedAt = 0;
	let storyText = $state('');
	const STORY_MS = 9000;
	const HEARTBEAT_MS = 8000;
	let lastBeatAt = 0;
	let storyVisible = $state(false);
	let routePasses: RouteFramePass[] = [];
	let frameCount = $state(0);
	let fpsEstimate = $state(0);
	let paused = $state(false);
	let userSetPause = $state(false);
	let ready = $state(false);
	let cursorSmoothed: { x: number; y: number } | null = null;
	let focusedChromeRun: string | null = null;
	let lastChromeSignature: string | null = null;
	let hoverAt = 0;
	let lastPick = $state<PickProvenance | null>(null);

	const DIM_GREEN = [...rgb01(RETENTION.recall), 0.58] satisfies [number, number, number, number];
	const OXYGEN = [...rgb01(RETENTION.luciferin), 0.86] satisfies [number, number, number, number];
	const SCARLET = [...rgb01(IMMUNE.veto), 0.9] satisfies [number, number, number, number];

	function togglePause() {
		userSetPause = true;
		paused = !paused;
		updateChromeText();
	}

	$effect(() => {
		engine?.setPaused(paused);
		updateChromeText();
	});

	function upload(sceneToUpload: RouteSceneModel) {
		if (!engine) return;
		if (import.meta.env.DEV) assertProvenance(sceneToUpload);
		for (const pass of routePasses) pass.uploadScene?.(sceneToUpload);
		engine.demoClock.reset();
		engine.kick(sceneToUpload.alive ? 1.0 : 0.35);
		storyStartedAt = performance.now();
		storyText = sceneToUpload.alive ? arrivalStory(sceneToUpload) : '';
		storyVisible = Boolean(storyText);
		updateChromeText();
	}

	function arrivalStory(sceneToTell: RouteSceneModel): string {
		const href = organ === 'witness' ? '/graph' : `/${organ}`;
		const route = OS_ROUTES.find((r) => r.href === href);
		const label = (route?.label ?? organ).toUpperCase();
		const purpose = route?.purpose ?? '';
		const facts = Object.entries(sceneToTell.scalars)
			.filter(([, v]) => Number.isFinite(v))
			.slice(0, 3)
			.map(([k, v]) => {
				const name = k.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').toUpperCase();
				const value = Math.abs(v) < 1 && v !== 0 ? `${Math.round(v * 100)}%` : `${Math.round(v)}`;
				return `${name} ${value}`;
			});
		const counts = `${sceneToTell.nodes.length} CELLS - ${sceneToTell.edges.length} LINKS - ${sceneToTell.events.length} EVENTS`;
		let line = `${label} - ${purpose}`;
		for (const fact of facts.length ? facts : [counts]) {
			if (`${line} - ${fact}`.length > 132) break;
			line = `${line} - ${fact}`;
		}
		return asciiSafe(line);
	}

	function handleFrame(frame: number, fps: number) {
		if (import.meta.env.DEV && organ !== 'witness') {
			frameCount = frame;
			fpsEstimate = fps;
		}
		const now = performance.now();
		if (storyVisible && now - storyStartedAt > STORY_MS) {
			storyVisible = false;
			storyText = '';
		}
		if (!paused && now - lastBeatAt > HEARTBEAT_MS) {
			lastBeatAt = now;
			engine?.kick(0.4);
		}
		updateChromeText(frame, fps);
	}

	async function handleReady(e: ObservatoryEngine) {
		ready = false;
		engine = e;
		for (const pass of routePasses) pass.dispose?.();
		chromeText?.dispose();
		routePasses = typeof passes === 'function' ? passes(e, currentScene) : (passes ?? []);
		for (const pass of routePasses) e.addPass(pass);

		chromeText = new TextLayerPass(e);
		lastChromeSignature = null;
		e.addPass(chromeText);
		await chromeText.init();
		if (engine !== e) return;
		ready = true;
		upload(currentScene);
	}

	$effect(() => {
		const nextScene = currentScene;
		if (!engine || !ready) return;
		untrack(() => upload(nextScene));
	});

	function asciiSafe(value: string): string {
		return value.replace(/[—–]/g, '-').replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/…/g, '...').replace(/[^\x20-\x7E]/g, '?');
	}

	function isPortrait(): boolean {
		let vw = engine?.params[6] || 0;
		let vh = engine?.params[7] || 0;
		if ((vw <= 0 || vh <= 0) && typeof window !== 'undefined') {
			vw = window.innerWidth;
			vh = window.innerHeight;
		}
		return vw > 0 && vh > 0 && vw / vh < 0.85;
	}

	function makeChromeItems(frame = frameCount, fps = fpsEstimate): TextLayerItem[] {
		const portrait = isPortrait();
		const items: TextLayerItem[] = !portrait && import.meta.env.DEV && organ !== 'witness'
			? [{
					id: 'route-chrome:telemetry',
					kind: 'route-telemetry',
					text: `${organ.toUpperCase()} - ${frame}F - ${fps}FPS`,
					x: 0.44,
					y: 0.88,
					size: 0.022,
					color: DIM_GREEN,
					revealSpan: 1
				}]
			: [];

		if (loading) {
			items.push({
				id: 'route-chrome:loading',
				kind: 'route-status',
				text: 'REPLAYING COGNITIVE RECEIPT...',
				x: portrait ? -0.82 : -0.23,
				y: 0.02,
				size: portrait ? 0.03 : 0.046,
				color: OXYGEN,
				startFrame: Math.max(0, frame - 90),
				revealSpan: 72,
				maxWidthEm: portrait ? 26 : undefined
			});
		} else if (error) {
			items.push(
				{
					id: 'route-chrome:error-pulse',
					kind: 'route-status-pulse',
					text: portrait ? '' : '!!!!!!!!!!!!!!!!!!!!!!!!',
					x: -0.36,
					y: -0.035,
					size: 0.025,
					color: SCARLET,
					revealSpan: 1
				},
				{
					id: 'route-chrome:error',
					kind: 'route-status',
					text: asciiSafe(`ERROR - ${error}`).slice(0, 72),
					x: portrait ? -0.82 : -0.54,
					y: 0.025,
					size: portrait ? 0.028 : 0.032,
					color: SCARLET,
					revealSpan: 14,
					maxWidthEm: portrait ? 24 : 48
				}
			);
		} else if (!currentScene.alive) {
			items.push({
				id: 'route-chrome:empty',
				kind: 'route-status',
				text: asciiSafe(emptyLabel),
				x: portrait ? -0.82 : -0.36,
				y: 0.02,
				size: portrait ? 0.03 : 0.034,
				color: DIM_GREEN,
				revealSpan: 24,
				maxWidthEm: 48
			});
		}
		return items;
	}

	function updateChromeText(frame = frameCount, fps = fpsEstimate) {
		if (!chromeText) return;
		const showsTelemetry = import.meta.env.DEV && organ !== 'witness';
		const sampledFrame = showsTelemetry ? Math.floor(frame / 6) * 6 : 0;
		const sampledFps = showsTelemetry ? Math.round(fps / 5) * 5 : 0;
		const signature = [
			organ,
			paused ? 'paused' : 'running',
			loading ? 'loading' : 'ready',
			error ?? '',
			currentScene.alive ? 'alive' : 'empty',
			isPortrait() ? 'portrait' : 'landscape',
			showsTelemetry ? `${sampledFrame}:${sampledFps}` : ''
		].join('|');
		if (signature === lastChromeSignature) return;
		lastChromeSignature = signature;
		chromeText.setText(makeChromeItems(sampledFrame, sampledFps));
	}

	function pointerToNdc(e: PointerEvent | MouseEvent): { x: number; y: number } | null {
		if (!canvasLayerEl) return null;
		const rect = canvasLayerEl.getBoundingClientRect();
		if (rect.width === 0 || rect.height === 0) return null;
		return {
			x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
			y: -(((e.clientY - rect.top) / rect.height) * 2 - 1)
		};
	}

	function writeCursorLens(ndc: { x: number; y: number }) {
		if (!canvasLayerEl || !engine) return;
		const rect = canvasLayerEl.getBoundingClientRect();
		if (rect.width === 0 || rect.height === 0) return;
		const aspect = Math.max(0.0001, rect.width / Math.max(1, rect.height));
		const raw = { x: ndc.x * Math.max(aspect, 1), y: ndc.y / Math.min(aspect, 1) };
		const prev = cursorSmoothed ?? raw;
		const next = { x: prev.x + (raw.x - prev.x) * 0.35, y: prev.y + (raw.y - prev.y) * 0.35 };
		cursorSmoothed = next;
		engine.setCursorPreNdc(next.x, next.y, next.x - prev.x, next.y - prev.y);
	}

	function handlePointerMove(e: PointerEvent) {
		const ndc = pointerToNdc(e);
		if (!ndc) return;
		writeCursorLens(ndc);
		const chromeHit = chromeText?.pickAt(ndc.x, ndc.y);
		const nextFocus = chromeHit?.id ?? null;
		if (nextFocus !== focusedChromeRun) {
			focusedChromeRun = nextFocus;
			chromeText?.setRunDepth(nextFocus, 1.0);
		}
		if (canvasLayerEl) canvasLayerEl.style.cursor = chromeHit || onpick ? 'crosshair' : 'default';
		void hoverScan(ndc);
	}

	async function hoverScan(ndc: { x: number; y: number }) {
		const now = performance.now();
		if (now - hoverAt < 125) return;
		hoverAt = now;
		for (const pass of routePasses) await pass.pickAt?.(ndc.x, ndc.y);
	}

	function handlePointerLeave() {
		focusedChromeRun = null;
		chromeText?.setRunDepth(null);
		cursorSmoothed = null;
		engine?.setCursorPreNdc(999, 999, 0, 0);
		if (canvasLayerEl) canvasLayerEl.style.cursor = 'default';
		for (const pass of routePasses) void pass.pickAt?.(999, 999);
	}

	async function handleFieldClick(e: MouseEvent) {
		const ndc = pointerToNdc(e);
		if (!ndc) return;
		if (chromeText?.pickAt(ndc.x, ndc.y)?.id === 'route-chrome:pause') {
			togglePause();
			return;
		}
		for (let i = routePasses.length - 1; i >= 0; i--) {
			const hit = await routePasses[i].pickAt?.(ndc.x, ndc.y);
			if (hit) {
				lastPick = { kind: hit.kind, id: hit.id, label: hit.kind.replace(/-/g, ' ') };
				onpick?.(hit);
				return;
			}
		}
	}

	onMount(() => {
		const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
		if (mq.matches && !userSetPause) paused = true;
		const onChange = (e: MediaQueryListEvent) => { if (!userSetPause) paused = e.matches; };
		mq.addEventListener('change', onChange);
		return () => {
			mq.removeEventListener('change', onChange);
			for (const pass of routePasses) pass.dispose?.();
			chromeText?.dispose();
			routePasses = [];
			chromeText = null;
			lastChromeSignature = null;
		};
	});
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
<div
	bind:this={canvasLayerEl}
	class="{embedded ? 'absolute' : 'fixed'} inset-0 overflow-hidden"
	role="application"
	aria-label={`Interactive 3D ${organ} field`}
	onclick={handleFieldClick}
	onpointermove={handlePointerMove}
	onpointerleave={handlePointerLeave}
>
	<ObservatoryCanvas {demo} {seed} {maxDpr} onframe={handleFrame} onready={handleReady} />
	{#if storyVisible && storyText}
		<p class="route-story" role="status" aria-live="polite">{storyText}</p>
	{/if}
	<button
		type="button"
		class="route-motion-control"
		onclick={togglePause}
		aria-pressed={paused}
		aria-label={paused ? 'Resume 3D field motion' : 'Pause 3D field motion'}
	>
		{paused ? 'RESUME MOTION' : 'PAUSE MOTION'}
	</button>
	<PickReceipt pick={lastPick} onclose={() => (lastPick = null)} />
</div>

<style>
	.route-story {
		position: fixed;
		left: 4.9rem;
		bottom: 1.15rem;
		z-index: 41;
		margin: 0;
		max-width: min(64vw, 72ch);
		padding: 0;
		color: #e9ffb7;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.66rem;
		letter-spacing: 0.08em;
		line-height: 1.4;
		text-transform: uppercase;
		text-shadow: 0 0 14px rgba(233, 255, 183, 0.35), 0 0 22px rgba(2, 3, 7, 0.95);
		pointer-events: none;
		clip-path: inset(0 100% 0 0);
		animation: route-story-in 1.6s steps(48, end) forwards, route-story-out 1.2s ease 7.8s forwards;
	}
	@keyframes route-story-in { to { clip-path: inset(0 0 0 0); } }
	@keyframes route-story-out { to { opacity: 0; translate: 0 6px; } }
	@media (max-width: 767px) { .route-story { left: 1rem; right: 1rem; bottom: 4.6rem; max-width: none; } }
	@media (prefers-reduced-motion: reduce) { .route-story { animation: none; clip-path: none; } }
	.route-motion-control {
		position: fixed;
		right: 1rem;
		bottom: 1rem;
		z-index: 2;
		border: none;
		background: none;
		color: rgba(143, 232, 242, 0.7);
		padding: 0.3rem 0;
		text-shadow: 0 0 18px rgba(2, 3, 7, 0.95);
		font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
		font-size: 0.65rem;
		letter-spacing: 0.1em;
		cursor: pointer;
	}
	.route-motion-control:focus-visible { outline: 2px solid #8fe8f2; outline-offset: 3px; }
	@media (max-width: 640px) { .route-motion-control { right: 0.75rem; bottom: 4.6rem; } }
</style>
