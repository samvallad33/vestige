<script lang="ts">
	import '$lib/trace/trace-organ.css';
	import { alive } from '$lib/trace/alive';
	import { onDestroy, onMount } from 'svelte';
	import { browser } from '$app/environment';
	import { goto } from '$app/navigation';
	import { base } from '$app/paths';
	import { get } from 'svelte/store';
	import ObservatoryStage from '$lib/observatory/ObservatoryStage.svelte';
	import { saliencePalette, salienceEnergy } from '$lib/observatory/cognitive-palette';
	import type { ObservatoryEngine } from '$lib/observatory/engine';
	import { isDemoMode, type DemoMode } from '$lib/observatory/types';
	import { LivingFieldPass } from '$lib/observatory/field/living-field-pass';
	import { NebulaPass } from '$lib/observatory/field/nebula-pass';
	import { layoutGalaxy, type FieldDatum } from '$lib/observatory/field/cell-layout';
	import { api, receiptBackfill, type Receipt } from '$stores/api';
	import { loadMindGraph } from '$lib/observatory/mind-graph';
	import { enterMemory, memoryHref } from '$lib/inside/enter';
	import { markVeilReadyAfterPaint, veil } from '$lib/trace/handoff';
	import { eventFeed } from '$stores/websocket';
	import { typeColor } from '$lib/trace/trace-pass';
	import { headline } from '$lib/trace/trace-data';
	import {
		captureBrainBundle,
		decodeBrainParam,
		encodeBrainParam,
		synthesizeStructureGraph,
		computeBrainPrint,
		type BrainPrint,
		type BrainShape
	} from '$lib/observatory/brain-print';
	import { renderWrappedCard, downloadBlob } from '$lib/observatory/export/wrapped-card';
	import type { GraphNode, GraphResponse } from '$types';

	const params = browser ? new URLSearchParams(window.location.search) : new URLSearchParams();
	const receiptParam = params.get('receipt');
	const brainParam = params.get('brain');
	const demoParam = receiptParam ? 'recall-path' : (params.get('demo') ?? 'recall-path');
	let demo = $state<DemoMode>(isDemoMode(demoParam) ? demoParam : 'recall-path');
	let seedValue = $state(params.get('seed') ?? 'vestige-observatory-v1');
	const frameParam = params.get('frame');
	const freezeFrame = frameParam !== null && frameParam !== '' ? Number(frameParam) : null;
	const captureMode = params.has('capture') || freezeFrame !== null;

	let hostEl: HTMLDivElement | null = $state(null);
	let engineRef: ObservatoryEngine | null = null;
	let fieldPass: LivingFieldPass | null = null;
	let nebulaPass: NebulaPass | null = null;
	let graphData: GraphResponse | null = $state(null);
	let receipt = $state<Receipt | null>(null);
	let receiptError: string | null = $state(null);
	let loading = $state(true);
	let error: string | null = $state(null);
	let cursorSmoothed: { x: number; y: number } | null = null;

	let rescuedIds = new Set<string>();
	let voteTimers: ReturnType<typeof setTimeout>[] = [];
	const VOTE_K = 7;
	const reducedMotion =
		typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

	onMount(() => {
		void loadReceiptThenGraph();
	});

	onDestroy(() => {
		voteTimers.forEach(clearTimeout);
		voteTimers = [];
		fieldPass?.dispose();
		nebulaPass?.dispose();
		fieldPass = null;
		nebulaPass = null;
		engineRef = null;
	});

	function clamp01(value: number): number {
		return Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0.5));
	}

	function portraitAspect(): number | null {
		let vw = engineRef?.params[6] || 0;
		let vh = engineRef?.params[7] || 0;
		if ((vw <= 0 || vh <= 0) && typeof window !== 'undefined') {
			vw = window.innerWidth;
			vh = window.innerHeight;
		}
		if (vw <= 0 || vh <= 0) return null;
		const aspect = vw / vh;
		return aspect < 0.85 ? aspect : null;
	}

	function handleReady(engine: ObservatoryEngine) {
		engineRef = engine;
		nebulaPass?.dispose();
		nebulaPass = new NebulaPass(engine);
		placeNebula();
		engine.addPass(nebulaPass);
		const field = new LivingFieldPass(engine);
		fieldPass = field;
		field.setIntensity(portraitAspect() !== null ? 0.16 : 0.2);
		field.setReadingWell({ x: 0, y: 0, hw: 1.15, hh: 1.15, floor: 0.06, soft: 0.4 });
		field.setCells(buildFieldCells(rescuedIds));
		engine.addPass(field);
		engine.demoClock.reset();
		if (!loading) markVeilReadyAfterPaint();
	}

	function memorySalience(n: GraphNode): number {
		const retention = clamp01(n.retention);
		const stabilityDays = Math.max(0, Number.isFinite(n.stability) ? (n.stability as number) : 0);
		const stability = clamp01(Math.log10(1 + stabilityDays) / 5);
		let recency = 0.3;
		if (n.lastAccessed) {
			const ageDays = (Date.now() - new Date(n.lastAccessed).getTime()) / 86_400_000;
			recency = clamp01(1 - ageDays / 30);
		}
		const base = 0.5 * retention + 0.32 * stability + 0.18 * recency;
		return clamp01(n.isCenter ? Math.max(base, 0.9) : base);
	}

	function buildFieldCells(rescued: Set<string> = new Set()) {
		const nodes = graphData?.nodes ?? [];
		const ranked = [...nodes].map((n) => ({ id: n.id, s: memorySalience(n) })).sort((a, b) => a.s - b.s);
		const pct = new Map<string, number>();
		const denom = Math.max(1, ranked.length - 1);
		ranked.forEach((r, i) => pct.set(r.id, i / denom));
		const data: FieldDatum[] = nodes.map((n) => {
			const percentile = pct.get(n.id) ?? 0;
			const isRescued = rescued.has(n.id);
			const s = n.isCenter ? Math.max(percentile, 0.92) : percentile;
			return {
				id: n.id,
				score: s,
				hue: saliencePalette(s, isRescued),
				energy: salienceEnergy(s, isRescued),
				selected: !!n.isCenter || isRescued,
				scar: (n.suppression_count ?? 0) > 0,
				metric2: clamp01(n.retention),
				kind: 'observatory-cell',
				payload: n
			};
		});
		return layoutGalaxy(data, { maxRadius: 0.95, minCellR: 0.01, maxCellR: 0.04 });
	}

	function topSalientIds(k: number): Set<string> {
		const nodes = graphData?.nodes ?? [];
		return new Set(
			[...nodes]
				.map((n) => ({ id: n.id, s: memorySalience(n) }))
				.sort((a, b) => b.s - a.s)
				.slice(0, k)
				.map((r) => r.id)
		);
	}

	const backfillEvidence = $derived.by(() => {
		const proof = receiptBackfill(receipt);
		if (!proof) return undefined;
		return {
			failureId: proof.failure_id,
			pathIds: proof.path_ids,
			candidates: proof.candidates.map((c) => ({
				memoryId: c.memory_id,
				sharedEntities: c.shared_entities,
				ageDays: c.age_days_before_failure,
				similarityRank: c.similarity_rank,
				promoted: c.promoted
			}))
		};
	});

	const receiptIds = $derived.by(() => {
		if (!receipt) return [] as string[];
		const proof = receiptBackfill(receipt);
		return [
			...new Set([
				...receipt.retrieved,
				...receipt.suppressed.map((entry) => entry.id),
				...(proof ? [proof.failure_id, ...(proof.path_ids ?? []), ...proof.candidates.map((c) => c.memory_id)] : [])
			])
		];
	});

	async function loadReceiptThenGraph() {
		if (receiptParam) {
			try {
				receipt = await api.receipts.get(receiptParam);
				if (receiptBackfill(receipt)) demo = 'salience-rescue';
			} catch (err) {
				receiptError = err instanceof Error ? err.message : 'Receipt unavailable';
			}
		} else if (brainParam) {
			const shape = decodeBrainParam(brainParam);
			if (shape) {
				structureShape = shape;
				const print = computeBrainPrint(shape);
				brainPrint = print;
				seedValue = print.seed;
				graphData = synthesizeStructureGraph(shape, print.printId);
				structureGraph = graphData;
				loading = false;
				return;
			}
		}
		await loadGraph();
	}

	async function loadGraph() {
		loading = true;
		error = null;
		try {
			const ids = new Set(receiptIds);
			if (ids.size) {
				const scopedGraphs = await Promise.all(
					[...ids].map((center_id) => api.graph({ center_id, max_nodes: 200, depth: 3 }))
				);
				const allNodes = scopedGraphs.flatMap((data) => data.nodes);
				const allEdges = scopedGraphs.flatMap((data) => data.edges);
				const nodes = [...new Map(allNodes.map((node) => [node.id, node])).values()].filter((node) => ids.has(node.id));
				const visibleIds = new Set(nodes.map((node) => node.id));
				const edges = [...new Map(allEdges.map((edge) => [`${edge.source}:${edge.target}`, edge])).values()].filter(
					(edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target)
				);
				graphData = {
					...scopedGraphs[0],
					nodes,
					edges,
					center_id: nodes[0]?.id ?? scopedGraphs[0]?.center_id ?? '',
					nodeCount: nodes.length,
					edgeCount: edges.length
				};
			} else {
				graphData = await loadMindGraph();
			}
		} catch (err) {
			graphData = null;
			error = err instanceof Error ? err.message : 'UNKNOWN OBSERVATORY GRAPH ERROR';
		} finally {
			loading = false;
			igniteVote();
			engineRef?.demoClock.reset();
			if (engineRef) markVeilReadyAfterPaint();
		}
	}

	function igniteVote() {
		voteTimers.forEach(clearTimeout);
		voteTimers = [];
		rescuedIds = new Set();
		const winners = [...topSalientIds(VOTE_K)];
		if (!winners.length) {
			fieldPass?.setCells(buildFieldCells(rescuedIds));
			return;
		}
		if (freezeFrame !== null || reducedMotion) {
			rescuedIds = new Set(winners);
			fieldPass?.setCells(buildFieldCells(rescuedIds));
			return;
		}
		fieldPass?.setCells(buildFieldCells(rescuedIds));
		winners.forEach((id, i) => {
			voteTimers.push(
				setTimeout(() => {
					rescuedIds.add(id);
					fieldPass?.setCells(buildFieldCells(rescuedIds));
				}, 420 + i * 130)
			);
		});
	}

	let viewport = $state({ w: 1440, h: 900 });
	onMount(() => {
		const set = () => (viewport = { w: innerWidth, h: innerHeight });
		set();
		addEventListener('resize', set);
		return () => removeEventListener('resize', set);
	});
	const wide = $derived(viewport.w >= 900 && viewport.w >= viewport.h);
	let gather = $state(1);
	onMount(() => {
		if (!get(veil)) return;
		gather = 0;
		const t0 = performance.now();
		const step = (now: number) => {
			const k = Math.min(1, (now - t0) / 2000);
			gather = 1 - Math.pow(1 - k, 2);
			if (k < 1) requestAnimationFrame(step);
		};
		requestAnimationFrame(step);
	});
	const fieldFrame = $derived.by(() => {
		const f = wide ? { scale: 0.74, x: -0.3, y: 0.02 } : { scale: 0.5, x: 0, y: 0.47 };
		return { scale: f.scale * (3.4 - 2.4 * gather), x: f.x * gather, y: f.y * gather };
	});
	function placeNebula() {
		const f = fieldFrame;
		nebulaPass?.setCentre(f.x, f.y, 0.95 * f.scale);
	}
	$effect(() => {
		void fieldFrame;
		placeNebula();
	});
	const rail = $derived(
		wide ? { left: -0.72, right: 0.12, y: -0.8, show: true } : { left: -0.8, right: 0.8, y: -0.7, show: false }
	);

	let top = $state<{ id: string; recalls: number; label: string }[]>([]);
	let topSource = $state<'recalls' | 'retention'>('retention');
	const LIVE_WORDS: Partial<Record<string, string>> = {
		MemoryCreated: 'wrote',
		MemoryUpdated: 'changed',
		MemoryPromoted: 'promoted',
		MemoryDemoted: 'demoted',
		MemorySuppressed: 'suppressed',
		SearchPerformed: 'recalled',
		DeepReferenceCompleted: 'reasoned over',
		DreamCompleted: 'dreamed',
		ConnectionDiscovered: 'linked',
		CausalReceipt: 'walked back from',
		BackfillFired: 'walked back from',
		MemoryShown: 'showed',
		HookVerdictRecorded: 'met the gate',
		MemoryPrOpened: 'opened a review of',
		MemoryPrDecided: 'decided a review of'
	};
	const text = (v: unknown) => (typeof v === 'string' && v.trim() ? v : null);
	const happened = $derived(
		$eventFeed
			.filter((e) => LIVE_WORDS[e.type])
			.slice(0, 9)
			.map((e, i) => {
				const d = (e.data ?? {}) as Record<string, unknown>;
				const ids = Array.isArray(d.result_ids)
					? (d.result_ids as unknown[]).filter((x): x is string => typeof x === 'string')
					: [];
				const id = text(d.id) ?? text(d.primary_id) ?? text(d.source_id) ?? ids[0] ?? null;
				const what =
					e.type === 'SearchPerformed'
						? `${text(d.query) ?? 'a handle'} · ${d.result_count ?? ids.length} found`
						: e.type === 'DreamCompleted'
							? `${d.memories_replayed ?? 0} memories replayed · ${d.connections_found ?? 0} links found`
							: e.type === 'HookVerdictRecorded'
								? `${text(d.verdict) ?? ''} ${text(d.reason) ?? ''}`
								: (text(d.content_preview) ?? text(d.reason) ?? text(d.query) ?? text(d.connection_type) ?? '');
				const ts = text(d.timestamp);
				return {
					key: `${e.type}:${id ?? ''}:${ts ?? i}`,
					verb: LIVE_WORDS[e.type]!,
					by: text(d.by),
					id,
					what: headline(what, 90),
					tone: text(d.node_type) ?? (e.type === 'MemorySuppressed' ? 'correction' : 'fact'),
					when: ts ? new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : ''
				};
			})
	);
	const rgb = (t: string) => {
		const [r, g, b] = typeColor(t);
		return `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;
	};

	let brainPrint = $state<BrainPrint | null>(null);
	let structureShape = $state<BrainShape | null>(null);
	let wrapping = $state(false);
	let structureGraph = $state<GraphResponse | null>(null);

	function applyPrintSeed(printId: string, shape?: BrainShape | null) {
		seedValue = printId;
		const url = new URL(window.location.href);
		url.searchParams.set('seed', printId);
		if (shape) url.searchParams.set('brain', encodeBrainParam(shape));
		history.replaceState(history.state, '', url);
	}

	async function startWrappedCard() {
		if (wrapping) return;
		wrapping = true;
		try {
			const topology =
				receipt || !graphData ? undefined : { nodeCount: graphData.nodeCount, edgeCount: graphData.edgeCount };
			const bundle =
				structureShape && brainPrint
					? { shape: structureShape, print: brainPrint, archiveDays: 0 }
					: await captureBrainBundle(topology);
			if (!structureShape) {
				structureShape = bundle.shape;
				brainPrint = bundle.print;
				applyPrintSeed(bundle.print.printId, bundle.shape);
			}
			const card = await renderWrappedCard({
				shape: bundle.shape,
				print: bundle.print,
				archiveDays: bundle.archiveDays,
				fieldBitmap: engineRef?.canvasElement ?? null
			});
			downloadBlob(card.blob, card.filename);
		} finally {
			wrapping = false;
		}
	}

	function pointerToNdc(e: PointerEvent | MouseEvent): { x: number; y: number } | null {
		if (!hostEl) return null;
		const rect = hostEl.getBoundingClientRect();
		if (rect.width <= 0 || rect.height <= 0) return null;
		return {
			x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
			y: -(((e.clientY - rect.top) / rect.height) * 2 - 1)
		};
	}

	function writeCursorLens(ndc: { x: number; y: number }) {
		if (!hostEl || !engineRef) return;
		const rect = hostEl.getBoundingClientRect();
		const aspect = Math.max(0.0001, rect.width / Math.max(1, rect.height));
		const raw = { x: ndc.x * Math.max(aspect, 1), y: ndc.y / Math.min(aspect, 1) };
		const prev = cursorSmoothed ?? raw;
		const next = { x: prev.x + (raw.x - prev.x) * 0.35, y: prev.y + (raw.y - prev.y) * 0.35 };
		cursorSmoothed = next;
		engineRef.setCursorPreNdc(next.x, next.y, next.x - prev.x, next.y - prev.y);
	}

	function handlePointerMove(e: PointerEvent) {
		const ndc = pointerToNdc(e);
		if (ndc) writeCursorLens(ndc);
	}

	function handlePointerLeave() {
		cursorSmoothed = null;
		engineRef?.setCursorPreNdc(999, 999, 0, 0);
	}

	async function handlePointerDown(e: PointerEvent) {
		const ndc = pointerToNdc(e);
		if (!ndc) return;
		const cell = fieldPass?.pickAt(ndc.x, ndc.y);
		if (cell && typeof cell.id === 'string') {
			await enterMemory(cell.id, { canvas: hostEl?.querySelector('canvas') ?? null, focus: ndc });
		}
	}
</script>

<svelte:head>
	<title>Observatory · Vestige</title>
</svelte:head>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div bind:this={hostEl} class="fixed inset-0 bg-[#020307]" onpointerdown={handlePointerDown} onpointermove={handlePointerMove} onpointerleave={handlePointerLeave}>
	{#key `${demo}:${seedValue}:${receipt?.receipt_id ?? 'all'}:${structureGraph ? 'brain' : 'live'}`}
		<ObservatoryStage
			{demo}
			seed={seedValue}
			{freezeFrame}
			capture={captureMode}
			showSwitcher={false}
			chrome="none"
			live={!structureGraph}
			graphOverride={structureGraph}
			focusIds={receiptIds}
			{backfillEvidence}
			onready={handleReady}
			onpick={(memoryId, at) => void enterMemory(memoryId, { canvas: hostEl?.querySelector('canvas') ?? null, focus: at, engine: engineRef })}
			{fieldFrame}
			{rail}
			ontop={(list, source) => {
				top = list;
				topSource = source;
			}}
			onexit={() => goto(`${base}/palace`)}
		/>
	{/key}
</div>

<aside class="obs-col" class:narrow={!wide} aria-live="polite">
	<p class="obs-eyebrow" use:alive={{ text: 'Field', glow: true }}></p>
	<!-- svelte-ignore a11y_missing_content (alive renders the text and its aria-label) -->
	<h1 class="obs-title" use:alive={{ text: backfillEvidence ? 'Backfill replay' : receipt ? 'One receipt, replayed' : 'Your mind, live.', glow: true }}></h1>
	<p class="obs-sub">
		{#if backfillEvidence}
			Only the candidate evidence recorded in receipt <code>{receipt?.receipt_id}</code>.
		{:else if receipt}
			Only the memories named by receipt <code>{receipt.receipt_id}</code>: {receipt.retrieved.length} retrieved, {receipt.suppressed.length} suppressed.
		{:else}
			Every star is one of your memories, coloured by kind. Lit paths replay your agents' real recalls; whatever an agent does now plays here on the memories it touches.
		{/if}
	</p>
	<p class="obs-stats">
		{#if loading}
			Reading the field…
		{:else if error}
			<span class="obs-err">{error}</span>
		{:else if graphData}
			<b use:alive={{ text: graphData.nodeCount.toLocaleString(), count: true }}></b> memories ·
			<b use:alive={{ text: graphData.edgeCount.toLocaleString(), count: true }}></b> recorded links
		{/if}
		{#if receiptError}<span class="obs-err"> · {receiptError}</span>{/if}
	</p>

	{#if !receipt}
		<p class="obs-kicker">Live from your agents</p>
		{#if happened.length}
			{#each happened as h (h.key)}
				{#if h.id}
					<a class="obs-item" href={memoryHref(h.id)} style:--tone={rgb(h.tone)}>
						<span class="obs-item-head">{h.when ? `${h.when} · ` : ''}{h.by ? `${h.by} ` : ''}{h.verb}</span>
						<span class="obs-item-text">{h.what || 'a memory'}</span>
					</a>
				{:else}
					<p class="obs-item" style:--tone={rgb(h.tone)}>
						<span class="obs-item-head">{h.when ? `${h.when} · ` : ''}{h.by ? `${h.by} ` : ''}{h.verb}</span>
						<span class="obs-item-text">{h.what}</span>
					</p>
				{/if}
			{/each}
		{:else}
			<p class="obs-note">Nothing yet while this page has been open. The next recall, write, dream or contradiction any agent makes appears here, and lights the memories it touched.</p>
		{/if}
	{/if}

	{#if top.length}
		<p class="obs-kicker">{topSource === 'recalls' ? 'Most recalled' : 'Held strongest'}</p>
		{#each top as m, i (m.id)}
			<a class="obs-item" href={memoryHref(m.id)}>
				<span class="obs-item-head">{i + 1} · {m.recalls}{topSource === 'recalls' ? ' recalls' : '% retained'}</span>
				<span class="obs-item-text">{headline(m.label, 90)}</span>
			</a>
		{/each}
	{/if}

	<p class="obs-note">Hover a star to read it; click it to go inside.</p>
	<div class="obs-actions">
		<button class="obs-act" onclick={startWrappedCard} disabled={wrapping} type="button">
			{wrapping ? 'Rendering report…' : 'Memory report (PNG)'}
		</button>
		<a class="obs-act" href="{base}/graph">What shaped each decision →</a>
	</div>
</aside>

<style>
	.obs-col {
		position: fixed;
		z-index: 10;
		top: 1.6rem;
		right: 1.8rem;
		bottom: 3.4rem;
		width: min(25rem, 30vw);
		overflow-y: auto;
		scrollbar-width: none;
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
		padding-left: 1.1rem;
		border-left: 1px solid rgba(127, 243, 230, 0.14);
		cursor: auto;
	}
	.obs-col.narrow {
		top: auto;
		left: 1rem;
		right: 1rem;
		bottom: calc(4.2rem + env(safe-area-inset-bottom));
		width: auto;
		max-height: 44dvh;
		padding: 1rem 0.2rem 0.4rem;
		border-left: none;
		border-top: 1px solid rgba(127, 243, 230, 0.12);
	}
	@media (min-width: 768px) {
		.obs-col.narrow { left: 6.2rem; bottom: 1.2rem; }
	}
	.obs-eyebrow {
		margin: 0;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.66rem;
		letter-spacing: 0.34em;
		text-transform: uppercase;
		color: #5dcaa5;
		text-shadow: 0 0 12px rgba(93, 202, 165, 0.6);
	}
	.obs-title {
		margin: 0;
		font-size: clamp(1.5rem, 2.2vw, 2.1rem);
		font-weight: 300;
		letter-spacing: -0.01em;
		color: #f4fbfa;
		text-shadow: 0 0 18px rgba(127, 243, 230, 0.5), 0 0 44px rgba(184, 158, 255, 0.32);
	}
	.obs-sub { margin: 0; font-size: 0.86rem; line-height: 1.5; color: rgba(190, 224, 226, 0.82); }
	.obs-stats { margin: 0.1rem 0 0.4rem; font-size: 0.78rem; color: rgba(150, 190, 195, 0.75); }
	.obs-stats b {
		color: #7ff3e6;
		text-shadow: 0 0 12px rgba(127, 243, 230, 0.6);
		font-weight: 700;
		font-variant-numeric: tabular-nums;
	}
	.obs-err { color: #ff6b5e; }
	.obs-kicker {
		margin: 0.7rem 0 0.1rem;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.6rem;
		letter-spacing: 0.22em;
		text-transform: uppercase;
		color: #c9a35a;
		text-shadow: 0 0 12px rgba(255, 190, 90, 0.5);
	}
	.obs-item {
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
		margin: 0;
		padding: 0.2rem 0 0.2rem 0.7rem;
		border-left: 1px solid color-mix(in srgb, var(--tone, #7ff3e6) 45%, transparent);
		color: inherit;
		text-decoration: none;
		transition: border-color 0.16s ease, transform 0.16s ease;
	}
	a.obs-item:hover, a.obs-item:focus-visible { border-left-color: var(--tone, #7ff3e6); transform: translateX(3px); }
	.obs-item-head {
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.6rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: color-mix(in srgb, var(--tone, #7ff3e6) 70%, #9fb3b0);
		text-shadow: 0 0 10px color-mix(in srgb, var(--tone, #7ff3e6) 55%, transparent);
	}
	.obs-item-text {
		font-size: 0.8rem;
		line-height: 1.4;
		color: #dfeeed;
		text-shadow: 0 0 10px color-mix(in srgb, var(--tone, #7ff3e6) 28%, transparent);
	}
	.obs-note { margin: 0.2rem 0 0; font-size: 0.76rem; line-height: 1.45; color: rgba(160, 190, 192, 0.7); }
	.obs-actions { display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; margin-top: auto; padding-top: 0.8rem; }
	.obs-act {
		padding: 0 0 0.15rem;
		border: none;
		border-bottom: 1px solid rgba(127, 243, 230, 0.3);
		background: none;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.62rem;
		letter-spacing: 0.14em;
		text-transform: uppercase;
		color: #7ff3e6;
		text-decoration: none;
		cursor: pointer;
	}
	.obs-act:hover { color: #fff; }
	.obs-act:disabled { opacity: 0.5; cursor: default; }
	code { font-size: 0.78em; color: #9fe9df; }
</style>
