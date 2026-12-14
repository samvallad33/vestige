<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { api } from '$stores/api';
	import { loadMindGraph } from '$lib/observatory/mind-graph';
	import { memoryHref } from '$lib/inside/enter';
	import {
		ReceiptReplay,
		receiptsToReplayItems,
		fieldNodesToReplayItems,
		mostRecalledMemories
	} from '$lib/observatory/receipt-replay';
	import { eventFeed } from '$stores/websocket';
	import type { GraphResponse } from '$types';
	import TelemetryStrip from '$lib/observatory/overlays/TelemetryStrip.svelte';
	import TimelineSpine from '$lib/observatory/overlays/TimelineSpine.svelte';
	import RescueVerdict from '$lib/observatory/overlays/RescueVerdict.svelte';
	import ObservatoryCanvas from '$lib/components/ObservatoryCanvas.svelte';
	import { DEMO_MODES, type DemoMode } from '$lib/observatory/types';
	import type { ObservatoryEngine } from '$lib/observatory/engine';
	import { NodeRenderer } from '$lib/observatory/node-renderer';
	import { BirthRenderer } from '$lib/observatory/birth-renderer';
	import { RescueRenderer } from '$lib/observatory/rescue-renderer';
	import {
		buildRescuePlan,
		type ReceiptBackfillEvidence,
		type RescuePlan
	} from '$lib/observatory/rescue-plan';
	import { ForgettingRenderer } from '$lib/observatory/forgetting-renderer';
	import { buildForgettingPlan } from '$lib/observatory/forgetting-plan';
	import { FirewallRenderer } from '$lib/observatory/firewall-renderer';
	import { buildFirewallPlan, type FirewallPlan } from '$lib/observatory/firewall-plan';
	import type { PathStepMeta } from '$lib/observatory/path-builder';
	import { LiveBridge } from '$lib/observatory/live-bridge';
	import { ChronoShuttlePass, DEFAULT_RAIL, type RailPlace } from '$lib/observatory/chrono/shuttle-pass';
	import { FossilLightTransportPass } from '$lib/observatory/chrono/radiance-cascade-pass';
	import { CameraRigController } from '$lib/observatory/camera-rig';
	import PickReceipt, { type PickProvenance } from '$lib/observatory/overlays/PickReceipt.svelte';
	import HoverCard from '$lib/trace/HoverCard.svelte';
	import { typeColor } from '$lib/trace/trace-pass';
	import { headline } from '$lib/trace/trace-data';
	import { cursorHot } from '$lib/trace/cursor';

	interface Props {
		demo: DemoMode;
		seed?: string;
		freezeFrame?: number | null;
		capture?: boolean;
		showSwitcher?: boolean;
		ondemochange?: (demo: DemoMode) => void;
		onexit?: () => void;
		embedded?: boolean;
		chrome?: 'full' | 'none';
		onpick?: (memoryId: string, at: { x: number; y: number }) => void;
		fieldFrame?: { scale: number; x: number; y: number };
		ontop?: (list: { id: string; recalls: number; label: string }[], source: 'recalls' | 'retention') => void;
		rail?: RailPlace;
		onready?: (engine: ObservatoryEngine) => void;
		maxDpr?: number;
		focusIds?: string[];
		backfillEvidence?: ReceiptBackfillEvidence;
		live?: boolean;
		graphOverride?: GraphResponse | null;
	}

	let {
		demo,
		seed = 'vestige-observatory-v1',
		freezeFrame = null,
		capture = false,
		showSwitcher = true,
		ondemochange,
		onexit,
		embedded = false,
		chrome = 'none',
		onpick,
		fieldFrame,
		ontop,
		rail,
		onready,
		maxDpr = 2,
		focusIds = [],
		backfillEvidence,
		live = false,
		graphOverride = null
	}: Props = $props();

	let timeAxisDays = $state(0);
	let chronoScrubbing = $state(false);
	let chronoMinDays = $state(0);
	let pendingChronoIso: string | null = null;
	const projectionDays = $derived(Math.max(0, timeAxisDays));
	const chronoOffsetDays = $derived(Math.min(0, timeAxisDays));
	const chronoLabel = $derived(
		timeAxisDays === 0
			? 'now'
			: timeAxisDays > 0
				? `+${Math.round(timeAxisDays)}d`
				: new Date(Date.now() + timeAxisDays * 86_400_000).toLocaleDateString(undefined, {
						month: 'short',
						day: 'numeric'
					})
	);
	let liveBridge: LiveBridge | null = null;
	let shuttlePass: ChronoShuttlePass | null = null;
	let radiancePass: FossilLightTransportPass | null = null;
	let shuttleReady = $state(false);
	const railPlace = $derived(rail ?? DEFAULT_RAIL);
	$effect(() => {
		const place = railPlace;
		if (shuttleReady) shuttlePass?.setPlace(place);
	});
	let liveDecayReady = $state(false);

	let railDragging = false;
	let railGlideRaf = 0;
	let railVel = 0;
	let railLastT = 0;
	let suppressNextClick = false;

	function canvasNdc(clientX: number, clientY: number): { x: number; y: number } | null {
		const rect = canvasLayerEl?.getBoundingClientRect();
		if (!rect || rect.width === 0 || rect.height === 0) return null;
		return {
			x: ((clientX - rect.left) / rect.width) * 2 - 1,
			y: -(((clientY - rect.top) / rect.height) * 2 - 1)
		};
	}

	function railXToDays(clientX: number): number {
		const rect = canvasLayerEl?.getBoundingClientRect();
		if (!rect || rect.width === 0) return timeAxisDays;
		const ndc = ((clientX - rect.left) / rect.width) * 2 - 1;
		const t = Math.max(0, Math.min(1, (ndc - railPlace.left) / Math.max(0.01, railPlace.right - railPlace.left)));
		return chronoMinDays + t * (365 - chronoMinDays);
	}

	function inRailBand(e: PointerEvent): boolean {
		const rect = canvasLayerEl?.getBoundingClientRect();
		if (!rect || rect.height === 0 || !railPlace.show) return false;
		const fy = (e.clientY - rect.top) / rect.height;
		const fx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
		const railFrac = (1 - railPlace.y) / 2;
		return fy > railFrac - 0.075 && fy < railFrac + 0.075 && fx > railPlace.left - 0.04 && fx < railPlace.right + 0.04;
	}

	function stopGlide() {
		if (railGlideRaf) cancelAnimationFrame(railGlideRaf);
		railGlideRaf = 0;
	}

	function railPointerDown(e: PointerEvent) {
		if (!shuttleReady || capture || !inRailBand(e)) return;
		stopGlide();
		railDragging = true;
		chronoScrubbing = true;
		railVel = 0;
		railLastT = performance.now();
		timeAxisDays = railXToDays(e.clientX);
		(e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
		e.preventDefault();
	}

	function railPointerMove(e: PointerEvent) {
		if (!railDragging) return;
		const now = performance.now();
		const days = railXToDays(e.clientX);
		const dt = Math.max(1, now - railLastT);
		railVel = railVel * 0.6 + ((days - timeAxisDays) / dt) * 16 * 0.4;
		railLastT = now;
		timeAxisDays = days;
	}

	function railPointerUp(e: PointerEvent) {
		if (!railDragging) return;
		railDragging = false;
		suppressNextClick = true;
		(e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
		const glide = () => {
			railGlideRaf = 0;
			railVel *= 0.94;
			let next = timeAxisDays + railVel;
			if (next <= chronoMinDays) {
				next = chronoMinDays;
				railVel = 0;
			} else if (next >= 365) {
				next = 365;
				railVel = 0;
			}
			const towardNow = (timeAxisDays < 0 && railVel > 0) || (timeAxisDays > 0 && railVel < 0);
			if (Math.abs(next) < 1 && towardNow) {
				next = 0;
				railVel = 0;
			}
			timeAxisDays = next;
			if (Math.abs(railVel) > 0.02) railGlideRaf = requestAnimationFrame(glide);
			else chronoScrubbing = false;
		};
		if (Math.abs(railVel) > 0.05) railGlideRaf = requestAnimationFrame(glide);
		else chronoScrubbing = false;
	}

	function railPointerCancel() {
		railDragging = false;
		chronoScrubbing = false;
		stopGlide();
	}

	let paused = $state(false);
	let userSetPause = $state(false);
	function initReducedMotion() {
		if (typeof window === 'undefined') return;
		const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
		if (mq.matches && !userSetPause) paused = true;
		const onChange = (e: MediaQueryListEvent) => {
			if (!userSetPause) paused = e.matches;
		};
		mq.addEventListener('change', onChange);
		return () => mq.removeEventListener('change', onChange);
	}
	function togglePause() {
		userSetPause = true;
		paused = !paused;
	}
	$effect(() => {
		engine?.setPaused(paused);
	});

	let liveFirewallLabel = $state('');
	let liveFirewallAt = $state(0);
	let liveFirewallVisible = $derived(liveFirewallLabel !== '' && liveFirewallAt > 0);

	let canvasLayerEl: HTMLDivElement | null = $state(null);
	const cameraRig = new CameraRigController();
	let lastPick = $state<PickProvenance | null>(null);
	let hoverAt = 0;
	let hoverCard = $state<{
		id: string;
		x: number;
		y: number;
		left: boolean;
		tone: string;
		kicker: string;
		text: string;
	} | null>(null);

	function whenOf(iso: string | undefined): string {
		const t = iso ? Date.parse(iso) : NaN;
		if (!Number.isFinite(t)) return '';
		const d = new Date(t);
		return `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })}, ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
	}

	function clearHover() {
		hoverCard = null;
		renderer?.setHovered(-1);
		cursorHot.set(false);
	}
	$effect(() => () => cursorHot.set(false));

	async function handleFieldClick(e: MouseEvent) {
		if (suppressNextClick) {
			suppressNextClick = false;
			return;
		}
		if (!renderer) return;
		const ndc = canvasNdc(e.clientX, e.clientY);
		if (!ndc) return;
		const hit = await renderer.pickAt(ndc.x, ndc.y);
		if (hit) {
			clearHover();
			lastPick = { kind: 'memory', id: hit.id, label: 'Field cell' };
			onpick?.(hit.id, ndc);
		}
	}

	function fieldPointerDown(e: PointerEvent) {
		railPointerDown(e);
		if (railDragging || capture) return;
		cameraRig.enabled = !capture;
		cameraRig.onPointerDown(e);
	}

	function fieldPointerMove(e: PointerEvent) {
		railPointerMove(e);
		if (railDragging || capture) return;
		if (cameraRig.onPointerMove(e)) {
			suppressNextClick = true;
			renderer?.setCameraRig(cameraRig.state);
		}
		const now = performance.now();
		if (now - hoverAt < 60 || !renderer) return;
		hoverAt = now;
		const ndc = canvasNdc(e.clientX, e.clientY);
		if (!ndc) return;
		const px = { x: e.clientX, y: e.clientY };
		void renderer.pickAt(ndc.x, ndc.y).then((hit) => {
			renderer?.setHovered(hit?.index ?? -1);
			if (canvasLayerEl) canvasLayerEl.style.cursor = hit ? 'pointer' : 'grab';
			cursorHot.set(!!hit && !!onpick);
			const node = hit ? graphData?.nodes.find((n) => n.id === hit.id) : undefined;
			if (!hit || !node || capture) {
				hoverCard = null;
				return;
			}
			if (hoverCard?.id === hit.id) return;
			const [r, g, b] = typeColor(node.type);
			const when = whenOf(node.createdAt);
			hoverCard = {
				id: hit.id,
				x: px.x,
				y: px.y,
				left: px.x > innerWidth * 0.62,
				tone: `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`,
				kicker: `${node.type}${when ? ` · ${when}` : ''}${typeof node.retention === 'number' ? ` · ${Math.round(node.retention * 100)}% retained` : ''}`,
				text: headline(node.label || hit.id, 160)
			};
		});
	}

	function fieldPointerUp(e: PointerEvent) {
		railPointerUp(e);
		cameraRig.onPointerUp(e);
	}

	function fieldPointerCancel() {
		railPointerCancel();
		cameraRig.onPointerUp({ pointerId: -1 } as PointerEvent);
	}

	function fieldWheel(e: WheelEvent) {
		if (capture || inRailBand(e as unknown as PointerEvent)) return;
		if (cameraRig.onWheel(e)) renderer?.setCameraRig(cameraRig.state);
	}

	const DEMO_LABELS: Record<DemoMode, string> = {
		'recall-path': 'RECALL',
		'engram-birth': 'BIRTH',
		'salience-rescue': 'RESCUE',
		'forgetting-horizon': 'HORIZON',
		firewall: 'FIREWALL'
	};

	function fossilLightSourceIndices(): Uint32Array {
		if (!renderer?.graph) return new Uint32Array();
		return new Uint32Array(
			renderer.graph.nodes
				.map((node) => ({ index: node.index, id: node.id, retention: node.retention }))
				.sort((a, b) => b.retention - a.retention || a.id.localeCompare(b.id))
				.slice(0, 64)
				.map((node) => node.index)
				.sort((a, b) => a - b)
		);
	}

	// svelte-ignore state_referenced_locally
	let showHud = $state(!capture);

	function onKeydown(e: KeyboardEvent) {
		const target = e.target as HTMLElement | null;
		if (
			target?.isContentEditable ||
			target?.tagName === 'INPUT' ||
			target?.tagName === 'TEXTAREA' ||
			target?.tagName === 'SELECT'
		)
			return;
		if (e.key === 'h' || e.key === 'H') showHud = !showHud;
		if (e.key === 'Escape' && onexit) onexit();
		if ((e.key === ' ' || e.key.toLowerCase() === 'p') && !capture) {
			e.preventDefault();
			togglePause();
		}
	}

	let graphData: GraphResponse | null = $state(null);
	let loading = $state(true);
	let error = $state('');
	let frameCount = $state(0);
	let fpsEstimate = $state(0);
	let nodeCount = $state(0);
	let edgeCount = $state(0);
	let centerId = $state('');

	let engine = $state<ObservatoryEngine | null>(null);
	let renderer: NodeRenderer | null = null;
	let rescuePlan = $state<RescuePlan | null>(null);
	let firewallPlan = $state<FirewallPlan | null>(null);
	let uploaded = false;
	let pathSteps = $state<PathStepMeta[]>([]);

	async function loadGraph() {
		loading = true;
		error = '';
		try {
			if (graphOverride) {
				graphData = graphOverride;
				nodeCount = graphOverride.nodeCount;
				edgeCount = graphOverride.edgeCount;
				centerId = graphOverride.center_id;
				return;
			}
			const focus = new Set(focusIds.filter(Boolean));
			const scoped = focus.size
				? await (async () => {
						const graphs = await Promise.all(
							[...focus].map((center_id) => api.graph({ center_id, max_nodes: 200, depth: 3 }))
						);
						const nodes = [
							...new Map(graphs.flatMap((g) => g.nodes).map((n) => [n.id, n])).values()
						].filter((n) => focus.has(n.id));
						const ids = new Set(nodes.map((n) => n.id));
						const edges = [
							...new Map(graphs.flatMap((g) => g.edges).map((e) => [`${e.source}:${e.target}`, e])).values()
						].filter((e) => ids.has(e.source) && ids.has(e.target));
						return {
							...graphs[0],
							nodes,
							edges,
							center_id: nodes[0]?.id ?? graphs[0]?.center_id ?? '',
							nodeCount: nodes.length,
							edgeCount: edges.length
						} satisfies GraphResponse;
					})()
				: await loadMindGraph();
			graphData = scoped;
			nodeCount = scoped.nodeCount;
			edgeCount = scoped.edgeCount;
			centerId = scoped.center_id;
		} catch (e) {
			const msg = e instanceof Error ? e.message : 'Failed to load graph data';
			if (/\b404\b/.test(msg)) {
				graphData = { nodes: [], edges: [], nodeCount: 0, edgeCount: 0, center_id: '' } as unknown as GraphResponse;
				nodeCount = 0;
				edgeCount = 0;
				centerId = '';
			} else {
				error = msg;
			}
		} finally {
			loading = false;
		}
	}

	let receiptReplay: ReceiptReplay | null = null;
	let topRecalled = $state<{ id: string; recalls: number; label: string }[]>([]);
	let topRecalledSource = $state<'recalls' | 'retention'>('recalls');
	$effect(() => {
		const list = topRecalled;
		const source = topRecalledSource;
		untrack(() => ontop?.(list, source));
	});

	function handleFrame(frame: number, fps: number) {
		frameCount = frame;
		fpsEstimate = fps;
		if (receiptReplay && !chronoScrubbing) receiptReplay.tick(frame);
	}

	async function initReceiptReplay() {
		if (!liveBridge || !renderer?.graph) return;
		const graph = renderer.graph;
		const inField = (id: string) => graph.indexById.has(id);
		const labelFor = (id: string) => graph.nodes[graph.indexById.get(id) ?? -1]?.label ?? id.slice(0, 8);

		let receipts: Awaited<ReturnType<typeof api.receipts.list>>['receipts'] = [];
		try {
			receipts = (await api.receipts.list(60))?.receipts ?? [];
		} catch {
			/* offline fallback */
		}

		let items = receiptsToReplayItems(receipts, inField);
		if (items.length === 0) items = fieldNodesToReplayItems(graph.nodes, 12);
		if (items.length > 0) {
			receiptReplay = new ReceiptReplay(liveBridge, { intervalFrames: 240 });
			receiptReplay.setItems(items);
		}

		const fromReceipts = mostRecalledMemories(receipts, inField, 3);
		if (fromReceipts.length > 0) {
			topRecalledSource = 'recalls';
			topRecalled = fromReceipts.map((m) => ({ ...m, label: labelFor(m.id) }));
		} else {
			topRecalledSource = 'retention';
			topRecalled = [...graph.nodes]
				.filter((n) => (n.label ?? '').trim().length > 0)
				.sort((a, b) => b.retention - a.retention)
				.slice(0, 3)
				.map((n) => ({
					id: n.id,
					recalls: Math.round(n.retention * 100),
					label: n.label || n.id.slice(0, 8)
				}));
		}
	}

	function handleReady(e: ObservatoryEngine) {
		uploaded = false;
		renderer?.dispose();
		engine = e;
		renderer = new NodeRenderer(e);
		cameraRig.enabled = !capture;
		if (capture) cameraRig.reset();
		renderer.setCameraRig(cameraRig.state);
		if (fieldFrame) renderer.setFrame(fieldFrame);
		onready?.(e);
	}

	$effect(() => {
		const f = fieldFrame;
		if (f) renderer?.setFrame(f);
	});

	$effect(() => {
		if (engine && renderer && graphData && !uploaded) {
			uploaded = true;
			const isBirth = demo === 'engram-birth';
			const isRescue = demo === 'salience-rescue';
			const isHorizon = demo === 'forgetting-horizon';
			const isFirewall = demo === 'firewall';
			renderer.upload(graphData, seed, {
				recallPath: !isBirth && !isRescue && !isHorizon && !isFirewall
			});

			if (isBirth) {
				const birthRenderer = new BirthRenderer({ engine, nodeRenderer: renderer, seed });
				birthRenderer.upload(seed);
				const engrave = birthRenderer.engraveSteps;
				const engraveMetas = [];
				for (let i = 0; i < engrave.length / 4; i++) {
					engraveMetas.push({
						sourceIndex: engrave[i * 4],
						targetIndex: engrave[i * 4 + 1],
						beatFrame: engrave[i * 4 + 2],
						kind: engrave[i * 4 + 3],
						beatKind: 'engrave',
						nodeId: `engrave-${i}`,
						label: 'edge engraved'
					});
				}
				renderer.setPathSteps(engrave, engraveMetas);
				pathSteps = birthRenderer.timeline.map((b, i) => ({
					sourceIndex: 0,
					targetIndex: 0,
					beatFrame: b.startFrame,
					kind: 0,
					beatKind: 'birth',
					nodeId: `birth-${i}`,
					label: b.label
				}));
			} else if (isRescue) {
				const plan = buildRescuePlan(graphData, renderer.graph!, seed, backfillEvidence);
				rescuePlan = plan;
				if (plan.viable) {
					const rescueRenderer = new RescueRenderer({ engine, nodeRenderer: renderer, plan });
					rescueRenderer.upload();
					renderer.setPathSteps(plan.pathData, plan.pathMetas);
				}
				pathSteps = plan.spineBeats;
			} else if (isHorizon) {
				const plan = buildForgettingPlan(renderer.graph!);
				if (plan.viable) {
					const forgettingRenderer = new ForgettingRenderer({ engine, nodeRenderer: renderer, plan });
					forgettingRenderer.upload();
					renderer.setPathSteps(plan.pathData, plan.pathMetas);
				}
				pathSteps = plan.spineBeats;
			} else if (isFirewall) {
				const plan = buildFirewallPlan(renderer.graph!, seed);
				firewallPlan = plan;
				if (plan.viable) {
					const firewallRenderer = new FirewallRenderer({ engine, nodeRenderer: renderer, plan });
					firewallRenderer.upload();
					renderer.setPathSteps(plan.pathData, plan.pathMetas);
				}
				pathSteps = plan.spineBeats;
			} else {
				pathSteps = renderer.pathSteps;
			}

			if (live && renderer.graph && graphData) {
				liveBridge = new LiveBridge({
					engine,
					renderer,
					graph: renderer.graph,
					response: graphData,
					seed,
					projectionDays: () => projectionDays,
					chronoOffsetDays: () => chronoOffsetDays,
					onFirewall: (info) => {
						liveFirewallLabel = info.intruderLabel;
						liveFirewallAt = Date.now();
					}
				});
				liveDecayReady = liveBridge.liveDecayAvailable;
				engine.setPreFrameHook((simFrame) => liveBridge?.drain(simFrame));
				if (!capture) void initReceiptReplay();

				let oldest = Number.POSITIVE_INFINITY;
				for (const n of renderer.graph.nodes) {
					if (n.createdAt) {
						const t = Date.parse(n.createdAt);
						if (Number.isFinite(t) && t < oldest) oldest = t;
					}
				}
				if (Number.isFinite(oldest)) {
					chronoMinDays = Math.floor((oldest - Date.now()) / 86_400_000) - 1;
				}
				if (pendingChronoIso) {
					const t = Date.parse(pendingChronoIso);
					if (Number.isFinite(t)) {
						timeAxisDays = Math.min(365, Math.max(chronoMinDays, (t - Date.now()) / 86_400_000));
					}
					pendingChronoIso = null;
				}
				if (!capture) {
					radiancePass = new FossilLightTransportPass(engine, renderer, fossilLightSourceIndices());
					engine.addPass(radiancePass);
					shuttlePass = new ChronoShuttlePass(engine, renderer.graph.nodes, railPlace);
					engine.addPass(shuttlePass);
					shuttleReady = true;
				}
				if (typeof window !== 'undefined') {
					(window as unknown as { __vestigeLiveBridge?: unknown }).__vestigeLiveBridge = liveBridge;
				}
			}

			engine.demoClock.reset();
		}
	});

	$effect(() => {
		const events = $eventFeed;
		if (liveBridge) liveBridge.ingest(events);
	});

	$effect(() => {
		void timeAxisDays;
		liveBridge?.refreshDecay();
		shuttlePass?.setTimeline(timeAxisDays, chronoScrubbing);
		radiancePass?.setScrubbing(chronoScrubbing);
	});

	$effect(() => {
		if (!liveFirewallAt) return;
		const t = setTimeout(() => {
			liveFirewallLabel = '';
			liveFirewallAt = 0;
		}, 7000);
		return () => clearTimeout(t);
	});

	onMount(() => {
		pendingChronoIso = new URLSearchParams(window.location.search).get('t');
		loadGraph();
		const cleanupMotion = initReducedMotion();
		return () => {
			stopGlide();
			cleanupMotion?.();
			renderer?.dispose();
			renderer = null;
			if (typeof window !== 'undefined') {
				const w = window as unknown as { __vestigeLiveBridge?: unknown };
				if (w.__vestigeLiveBridge === liveBridge) delete w.__vestigeLiveBridge;
			}
		};
	});
</script>

<svelte:window onkeydown={onKeydown} />

<div class="{embedded ? 'absolute' : 'fixed'} inset-0 overflow-hidden bg-[#05060a]" class:cursor-none={capture}>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
	<div
		bind:this={canvasLayerEl}
		class="absolute inset-0 z-0 touch-none"
		class:cursor-crosshair={!!onpick && !capture}
		role="application"
		aria-label="Interactive 3D memory field"
		onclick={handleFieldClick}
		onpointerdown={fieldPointerDown}
		onpointermove={fieldPointerMove}
		onpointerleave={clearHover}
		onpointerup={fieldPointerUp}
		onpointercancel={fieldPointerCancel}
		onwheel={fieldWheel}
	>
		<ObservatoryCanvas {demo} {seed} {freezeFrame} {maxDpr} onframe={handleFrame} onready={handleReady} />
	</div>

	{#if showHud}
		<div class="absolute inset-0 z-10 pointer-events-none">
			{#if live && topRecalled.length > 0 && !ontop}
				<div
					class="absolute top-20 right-4 sm:right-6 max-w-[15rem] flex flex-col gap-1.5 pl-3 border-l border-[#A8FF5E]/20 [text-shadow:0_0_18px_rgba(2,3,7,0.95),0_1px_2px_rgba(2,3,7,0.9)]"
				>
					<div class="font-mono text-[10px] tracking-[0.16em] text-[#A8FF5E]/70 uppercase">
						{topRecalledSource === 'recalls' ? 'Most recalled · your mind' : 'Strongest memories · your mind'}
					</div>
					{#each topRecalled as m, i (m.id)}
						<a class="flex items-baseline gap-2 font-mono text-[11px] no-underline hover:underline" href={memoryHref(m.id)}>
							<span class="text-[#E9FFB7]/90 tabular-nums w-4">{i + 1}</span>
							<span class="text-[#d8ded0]/90 truncate flex-1" title={m.label}>{m.label}</span>
							<span class="text-[#A8FF5E]/80 tabular-nums whitespace-nowrap">{m.recalls}{topRecalledSource === 'recalls' ? '×' : '%'}</span>
						</a>
					{/each}
				</div>
			{/if}

			{#if live && liveFirewallVisible}
				<div
					class="absolute top-20 left-1/2 -translate-x-1/2 pointer-events-none flex flex-col items-center gap-1 text-center enter [text-shadow:0_0_18px_rgba(2,3,7,0.95),0_1px_2px_rgba(2,3,7,0.9)]"
				>
					<div class="font-mono text-[11px] tracking-[0.2em] text-[#ff5c78] uppercase">⬤ threat quarantined</div>
					<div class="font-mono text-[13px] text-[#ffd0d8] max-w-sm truncate">{liveFirewallLabel}</div>
					<div class="font-mono text-[10px] tracking-wide text-[#ff5c78]/70">memory held in review · Memory PR opened</div>
				</div>
			{/if}

			{#if !capture}
				<button
					onclick={togglePause}
					class="absolute bottom-4 right-4 pointer-events-auto flex items-center gap-2 py-0.5 border-b border-[#22C7DE]/30 font-mono text-[11px] tracking-wide text-[#22C7DE]/80 hover:text-[#22C7DE] hover:border-[#22C7DE]/60 transition-colors"
					title={paused ? 'Resume field motion' : 'Pause field motion'}
					aria-pressed={paused}
					aria-label={paused ? 'Resume 3D memory field motion' : 'Pause 3D memory field motion'}
				>
					{paused ? '▶ RESUME' : '❚❚ PAUSE'}
				</button>
			{/if}

			{#if live && liveDecayReady}
				<div
					class="absolute bottom-3 left-1/2 -translate-x-1/2 pointer-events-auto flex items-center gap-3 font-mono text-[10px] tracking-[0.14em] [text-shadow:0_0_18px_rgba(2,3,7,0.95)]"
					class:opacity-100={shuttleReady}
					class:opacity-75={!shuttleReady}
				>
					<span class="text-[#91ad8a]/80 uppercase whitespace-nowrap">Chrono</span>
					<input
						type="range"
						min={chronoMinDays}
						max="365"
						step="0.25"
						bind:value={timeAxisDays}
						oninput={() => (chronoScrubbing = true)}
						onchange={() => (chronoScrubbing = false)}
						onpointerup={() => (chronoScrubbing = false)}
						onpointercancel={() => (chronoScrubbing = false)}
						onblur={() => (chronoScrubbing = false)}
						class="w-36 sm:w-52 accent-[#91ad8a] cursor-ew-resize opacity-75 hover:opacity-100 transition-opacity"
						aria-label="Scrub the memory field through time — back to the oldest memory, forward on the forgetting curve"
						title="Rewind the whole brain to any instant, or project it forward — every memory relit on its real FSRS curve"
					/>
					<span class="w-16 text-right tabular-nums" class:text-[#b9d9a9]={timeAxisDays >= 0} class:text-[#dfc68e]={timeAxisDays < 0}>
						{chronoLabel}
					</span>
					{#if timeAxisDays !== 0}
						<button onclick={() => (timeAxisDays = 0)} class="text-[#d8ded0]/55 hover:text-[#d8ded0] transition-colors" title="Return to now">
							now
						</button>
					{/if}
				</div>
			{/if}

			{#if chrome === 'full'}
				<TelemetryStrip
					demoMode={demo}
					{seed}
					{nodeCount}
					{edgeCount}
					{centerId}
					{frameCount}
					{fpsEstimate}
					{freezeFrame}
					{loading}
					{error}
				/>
			{/if}

			{#if chrome === 'full' && onexit}
				<button
					onclick={onexit}
					class="absolute top-10 right-4 pointer-events-auto font-mono text-xs tracking-widest text-[#5dcaa5]/70 hover:text-[#5dcaa5] border border-[#5dcaa5]/25 hover:border-[#5dcaa5]/60 bg-[#05060a]/70 rounded px-3 py-1.5 transition-colors"
					title="Exit Observatory (Esc)"
				>
					× EXIT
				</button>
			{/if}

			{#if chrome === 'full' && showSwitcher}
				<div class="absolute top-10 left-4 pointer-events-auto flex flex-col gap-1.5">
					{#each DEMO_MODES as mode (mode)}
						<button
							onclick={() => ondemochange?.(mode)}
							class="font-mono text-[11px] tracking-widest text-left rounded px-3 py-1.5 border transition-colors
								{mode === demo
									? 'text-[#05060a] bg-[#5dcaa5] border-[#5dcaa5]'
									: 'text-[#5dcaa5]/60 hover:text-[#5dcaa5] bg-[#05060a]/70 border-[#5dcaa5]/20 hover:border-[#5dcaa5]/50'}"
							title="Play the {DEMO_LABELS[mode]} moment"
						>
							{DEMO_LABELS[mode]}
						</button>
					{/each}
				</div>
			{/if}

			{#if loading}
				<div class="absolute inset-0 flex items-center justify-center pointer-events-auto">
					<div class="text-[#5dcaa5] font-mono text-sm tracking-widest animate-pulse">LOADING MEMORY FIELD...</div>
				</div>
			{/if}

			{#if error && !loading}
				<div class="absolute inset-0 flex items-center justify-center pointer-events-auto">
					<div class="text-red-400 font-mono text-sm border border-red-900/50 bg-red-950/30 px-4 py-2 rounded">{error}</div>
				</div>
			{/if}

			{#if chrome === 'full'}
				<TimelineSpine steps={pathSteps} frame={frameCount} />
			{/if}

			{#if chrome === 'full' && demo === 'salience-rescue' && rescuePlan?.viable}
				<RescueVerdict frame={frameCount} verdict={rescuePlan.verdict} />
			{/if}

			{#if chrome === 'full' && demo === 'firewall' && firewallPlan?.viable}
				<RescueVerdict
					frame={frameCount}
					tone="quarantine"
					fadeWindow={[480, 495, 605, 620]}
					verdict={{
						headline: firewallPlan.verdict.headline,
						causeLabel: firewallPlan.verdict.intruderLabel,
						receipt: firewallPlan.verdict.receipt
					}}
				/>
			{/if}

			{#if !loading && graphData && graphData.nodeCount === 0}
				<div class="absolute inset-0 flex items-center justify-center pointer-events-auto">
					<div class="text-[#5dcaa5] font-mono text-sm tracking-widest">NO MEMORIES IN FIELD</div>
				</div>
			{/if}
		</div>
	{/if}
</div>

<PickReceipt pick={lastPick} onclose={() => (lastPick = null)} />
{#if hoverCard && !capture}
	{#key hoverCard.id}
		<HoverCard
			x={hoverCard.x}
			y={hoverCard.y}
			left={hoverCard.left}
			tone={hoverCard.tone}
			kicker={hoverCard.kicker}
			text={hoverCard.text}
			action={onpick ? 'Click to open this memory' : 'A memory in the field'}
		/>
	{/key}
{/if}
