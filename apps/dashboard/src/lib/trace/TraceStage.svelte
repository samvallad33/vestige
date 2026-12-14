<script lang="ts">
	import { onDestroy, onMount, untrack } from 'svelte';
	import { afterNavigate, preloadCode, replaceState } from '$app/navigation';
	import { base } from '$app/paths';
	import { cursorHot as cursorHotStore } from './cursor';
	import { markVeilReady, takeHandoff } from './handoff';
	import { enterMemory } from '$lib/inside/enter';
	import ObservatoryCanvas from '$lib/components/ObservatoryCanvas.svelte';
	import HoverCard from './HoverCard.svelte';
	import type { ObservatoryEngine } from '$lib/observatory/engine';
	import { headline, type TraceLink, type TraceMemory, type WalkResult } from './trace-data';
	import {
		createTracePass,
		edgeColor,
		typeColor,
		type Axis,
		type Lane,
		type RowZoom,
		type Story,
		type TimeTick,
		type TracePass,
		type VerifyState
	} from './trace-pass';

	export interface StageWords {
		kicker: string;
		text: string;
		tone?: string;
	}

	interface Props {
		memories: TraceMemory[];
		range?: { start: number; end: number } | null;
		links?: TraceLink[];
		walk?: WalkResult | null;
		selectedId?: string | null;
		verify?: VerifyState;
		now?: number | null;
		origin?: () => { x: number; y: number } | undefined;
		describe?: (id: string) => StageWords | null;
		labelIds?: string[];
		onpick?: (id: string, kind: 'answer' | 'walk') => void;
		seed?: string;
		quiet?: boolean;
		axis?: Axis;
		story?: Story;
		enter?: boolean | 'second';
	}

	let {
		memories,
		range = null,
		links = [],
		walk = null,
		selectedId = null,
		verify = 'idle',
		now = null,
		origin,
		describe,
		labelIds: _labelIds = [],
		onpick,
		seed = 'vestige-trace-v1',
		quiet = false,
		axis = 'time',
		story = 'trace',
		enter = true
	}: Props = $props();

	const PARTICLES = 48_000 + 36_000 + 256 * 64;
	const DOCK_DESKTOP = 88;
	const DOCK_PHONE = 8;
	const ROW_LIST_MAX = 400;

	let engine: ObservatoryEngine | null = null;
	let pass = $state<TracePass | null>(null);
	let stage = $state<HTMLDivElement | null>(null);
	let ticks = $state<{ ticks: TimeTick[]; floorY: number }>({ ticks: [], floorY: -0.7 });
	let fps = $state(0);
	let gpuMs = $state<number | null>(null);
	let hover = $state<{ id: string; x: number; y: number; left: boolean; words: StageWords } | null>(null);
	let lanes = $state<Lane[]>([]);
	let phone = $state(false);
	let laneKey = '';
	let preloaded = false;

	let row = $state<string | null>(null);
	let zoom = $state<RowZoom | null>(null);
	const keyOfMemory = (m: TraceMemory) => m.laneLabel ?? m.type;
	const rowMembers = $derived(
		row ? memories.filter((m) => keyOfMemory(m) === row).sort((a, b) => Date.parse(a.createdAt) - Date.parse(b.createdAt)) : []
	);

	function openRow(key: string | null) {
		row = key;
		hover = null;
		pass?.setFocusLane(key);
		const u = new URL(location.href);
		if (key) u.searchParams.set('row', key);
		else u.searchParams.delete('row');
		if (u.href !== location.href) replaceState(u, {});
	}

	afterNavigate(() => {
		const r = new URL(location.href).searchParams.get('row');
		if (r !== row) {
			row = r;
			pass?.setFocusLane(r);
		}
	});

	const rowPanel = $derived(!!zoom && !selectedId);
	$effect(() => {
		document.documentElement.dataset.rowPanel = rowPanel ? '1' : '';
		return () => {
			delete document.documentElement.dataset.rowPanel;
		};
	});

	let cursorHot = $state(false);
	$effect(() => cursorHotStore.set(cursorHot));
	$effect(() => () => cursorHotStore.set(false));

	let tether = $state<{ d: string; tone: string } | null>(null);
	let tetherId: string | null = null;
	let tetherEl: HTMLElement | null = null;
	function tetherPath(): { d: string; tone: string } | null {
		if (!pass || !tetherId || !tetherEl || !stage) return null;
		const at = pass.ndcOf(tetherId);
		if (!at) return null;
		const r = stage.getBoundingClientRect();
		const e = tetherEl.getBoundingClientRect();
		const tx = ((at.x + 1) / 2) * r.width;
		const ty = ((1 - at.y) / 2) * r.height;
		const fromRight = e.left + e.width / 2 < tx;
		const sx = (fromRight ? e.right + 6 : e.left - 6) - r.left;
		const sy = e.top + Math.min(e.height / 2, 14) - r.top;
		const mx = (sx + tx) / 2;
		return { d: `M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ty}, ${tx} ${ty}`, tone: describe?.(tetherId)?.tone ?? '' };
	}

	function onDocOver(e: PointerEvent) {
		const el = (e.target as Element | null)?.closest?.('[data-trace-id]') as HTMLElement | null;
		const id = el?.dataset.traceId ?? null;
		if (id === tetherId) return;
		tetherId = id;
		tetherEl = el;
		pass?.setHover(id);
		tether = tetherPath();
	}

	onMount(() => {
		const onKey = (e: KeyboardEvent) => {
			if (e.key === 'Escape' && row && !selectedId) openRow(null);
		};
		const onDocMove = (e: PointerEvent) => {
			if (!stage || !pass) return;
			const r = stage.getBoundingClientRect();
			pass.setCursor({ x: ((e.clientX - r.left) / r.width) * 2 - 1, y: 1 - ((e.clientY - r.top) / r.height) * 2 });
		};
		const onDocOut = (e: PointerEvent) => {
			if (!e.relatedTarget) pass?.setCursor(null);
		};
		document.addEventListener('pointerover', onDocOver);
		window.addEventListener('keydown', onKey);
		window.addEventListener('pointermove', onDocMove, { passive: true });
		window.addEventListener('pointerout', onDocOut);
		return () => {
			window.removeEventListener('keydown', onKey);
			window.removeEventListener('pointermove', onDocMove);
			window.removeEventListener('pointerout', onDocOut);
		};
	});
	onDestroy(() => {
		if (typeof document !== 'undefined') document.removeEventListener('pointerover', onDocOver);
	});

	let handoffArmed = false;
	function onready(e: ObservatoryEngine) {
		engine = e;
		pass?.dispose();
		const p = createTracePass(e);
		e.addPass(p);
		if (import.meta.env.DEV) (window as unknown as { __trace?: TracePass }).__trace = p;
		p.setAxis(axis);
		p.setStory(story);
		p.setFocusLane(row);
		const h = takeHandoff();
		if (h) {
			p.beginHandoff(h.points, h.count);
			handoffArmed = true;
		}
		p.setAnswer(memories, range, origin?.());
		p.setLinks(links);
		p.setNow(now);
		if (selectedId) p.setSelected(selectedId);
		if (walk) p.setWalk(walk);
		pass = p;
	}

	let storyShown: string | null = null;
	$effect(() => {
		document.documentElement.dataset.universe = story;
		return () => {
			delete document.documentElement.dataset.universe;
		};
	});
	$effect(() => {
		const s = story;
		untrack(() => {
			const before = storyShown;
			storyShown = s;
			if (!pass) return;
			if (before !== null && before !== s) pass.continueNext();
			pass.setStory(s);
		});
	});
	$effect(() => {
		const m = memories;
		const r = range;
		untrack(() => pass?.setAnswer(m, r, origin?.()));
	});
	$effect(() => {
		const a = axis;
		untrack(() => pass?.setAxis(a));
	});
	$effect(() => {
		const l = links;
		untrack(() => pass?.setLinks(l));
	});
	$effect(() => {
		const n = now;
		untrack(() => pass?.setNow(n));
	});
	$effect(() => {
		const id = selectedId;
		untrack(() => pass?.setSelected(id));
	});
	$effect(() => {
		const w = walk;
		untrack(() => pass?.setWalk(w));
	});
	$effect(() => {
		const v = verify;
		untrack(() => pass?.setVerify(v));
	});

	let tickKey = '';
	let quietAt = 0;
	let lastAt = 0;
	function onframe(_frame: number, f: number) {
		if (handoffArmed) {
			handoffArmed = false;
			markVeilReady();
		}
		const t = performance.now();
		if (t - lastAt < 70 || !pass) return;
		lastAt = t;
		fps = f;
		gpuMs = engine?.gpuMs ?? null;
		const next = pass.timeTicks();
		const key = JSON.stringify(next);
		if (key !== tickKey) {
			tickKey = key;
			ticks = next;
		}
		if (t - quietAt > 500 && stage) {
			quietAt = t;
			const r = stage.getBoundingClientRect();
			const rects = [...document.querySelectorAll('.tr-ask, .tr-lane, .tr-beats, [data-quiet]')]
				.map((el) => el.getBoundingClientRect())
				.filter((b) => b.width > 8 && b.height > 8)
				.slice(0, 4)
				.map((b) => ({
					x0: ((b.left - r.left) / r.width) * 2 - 1,
					x1: ((b.right - r.left) / r.width) * 2 - 1,
					y0: 1 - ((b.bottom - r.top) / r.height) * 2,
					y1: 1 - ((b.top - r.top) / r.height) * 2
				}));
			pass.setQuiet(rects);
		}
		if (tetherId) tether = tetherPath();
		const z = pass.zoom();
		if (
			z?.key !== zoom?.key ||
			z?.count !== zoom?.count ||
			z?.page !== zoom?.page ||
			z?.pages !== zoom?.pages ||
			Math.abs((z?.top ?? 0) - (zoom?.top ?? 0)) > 0.002 ||
			Math.abs((z?.x ?? 0) - (zoom?.x ?? 0)) > 0.002
		)
			zoom = z;
		const nextLanes = pass.lanes();
		if (stage) {
			phone = stage.clientWidth < 768;
			pass.setInset(phone ? DOCK_PHONE : DOCK_DESKTOP);
		}
		const lk = JSON.stringify(nextLanes);
		if (lk !== laneKey) {
			laneKey = lk;
			lanes = nextLanes;
		}
		if (hover) placeCard(hover.id);
	}

	function placeCard(id: string) {
		if (!hover || !pass || !stage) return;
		const at = pass.ndcOf(id);
		if (!at) return;
		const W = stage.clientWidth;
		const H = stage.clientHeight;
		const x = ((at.x + 1) / 2) * W;
		const y = ((1 - at.y) / 2) * H;
		if (Math.abs(x - hover.x) < 0.5 && Math.abs(y - hover.y) < 0.5) return;
		hover = { ...hover, x, y, left: x > W * 0.62 };
	}

	function ndc(e: PointerEvent | MouseEvent) {
		if (!stage) return null;
		const r = stage.getBoundingClientRect();
		return { x: ((e.clientX - r.left) / r.width) * 2 - 1, y: 1 - ((e.clientY - r.top) / r.height) * 2, r };
	}

	let wheelAt = 0;
	function turnPage(step: number) {
		if (!zoom || !pass) return;
		const next = Math.min(zoom.pages - 1, Math.max(0, zoom.page + step));
		if (next === zoom.page) return;
		hover = null;
		pass.setPage(next);
	}

	function onWheel(e: WheelEvent) {
		if (!zoom || zoom.pages <= 1) return;
		e.preventDefault();
		const nowMs = performance.now();
		if (nowMs - wheelAt < 420) return;
		const step = Math.sign(e.deltaY || e.deltaX);
		if (!step) return;
		wheelAt = nowMs;
		turnPage(step);
	}

	$effect(() => {
		const el = stage;
		if (!el) return;
		el.addEventListener('wheel', onWheel, { passive: false });
		return () => el.removeEventListener('wheel', onWheel);
	});

	function onMove(e: PointerEvent) {
		const p = ndc(e);
		if (!p || !pass) return;
		const hit = pass.pickAt(p.x, p.y);
		pass.setHover(hit?.id ?? null);
		cursorHot = !!hit;
		const rowKey = hit ? null : pass.laneAt(p.x, p.y);
		pass.setHoverLane(rowKey);
		if (rowKey) {
			cursorHot = true;
			const lane = lanes.find((l) => l.label === rowKey);
			const n = lane?.count ?? 0;
			const x = e.clientX - p.r.left;
			hover = {
				id: `row:${rowKey}`,
				x,
				y: e.clientY - p.r.top,
				left: x > p.r.width * 0.62,
				words: {
					kicker: `${laneName(rowKey)} · ${n} ${n === 1 ? 'memory' : 'memories'}`,
					text:
						lane && lane.shown < n
							? `Open it to see all ${n.toLocaleString()}, big and spaced out. The ${lane.shown} here are ${axis === 'day' || axis === 'week' ? 'spread across its hours' : 'the newest'}.`
							: 'Open it to see every memory in it, big and spaced out.',
					tone: memories.find((m) => keyOfMemory(m) === rowKey)?.type ?? rowKey
				}
			};
			return;
		}
		const words = hit && (hit.id !== selectedId || enter === 'second') ? describe?.(hit.id) : null;
		if (!hit || !words) {
			hover = null;
			return;
		}
		if (enter && !preloaded) {
			preloaded = true;
			void preloadCode(`${base}/memory`).catch(() => (preloaded = false));
		}
		if (hover?.id !== hit.id) {
			hover = { id: hit.id, x: 0, y: 0, left: false, words };
			placeCard(hit.id);
		}
	}

	function onLeave() {
		hover = null;
		cursorHot = false;
		pass?.setHover(tetherId);
		pass?.setHoverLane(null);
	}

	let entering = false;
	function onClick(e: MouseEvent) {
		const p = ndc(e);
		if (!p || !pass) return;
		const hit = pass.pickAt(p.x, p.y);
		hover = null;
		if (!hit) {
			const rowKey = pass.laneAt(p.x, p.y);
			if (rowKey) openRow(rowKey);
			return;
		}
		openMemory(hit.id, hit.kind);
	}

	function openMemory(id: string, kind: 'answer' | 'walk') {
		if (!pass) return;
		hover = null;
		if (!enter || (enter === 'second' && kind === 'answer' && id !== selectedId)) {
			onpick?.(id, kind);
			return;
		}
		if (entering) return;
		entering = true;
		const tone = describe?.(id)?.tone;
		pass.setSelected(id);
		setTimeout(() => {
			const focus = pass?.ndcOf(id) ?? null;
			const [r, g, b] = typeColor(tone ?? '');
			void enterMemory(id, {
				canvas: stage?.querySelector('canvas') ?? null,
				engine,
				focus,
				color: `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`
			}).finally(() => (entering = false));
		}, 340);
	}

	function actionFor(id: string): string {
		if (id.startsWith('row:')) return 'Click to open it';
		if (enter === true) return 'Click to open this memory';
		if (enter === false) return 'Click to read it here';
		return memories.some((m) => m.id === id) && id !== selectedId
			? 'Click to see what shaped it'
			: 'Click to go inside this memory';
	}

	const LANE_NAMES: Record<string, string> = {
		decision: 'decisions',
		correction: 'corrections',
		fact: 'facts',
		event: 'events',
		pattern: 'patterns',
		note: 'notes',
		intention: 'intentions',
		stop: 'stopped',
		permit: 'permitted',
		pass: 'went through',
		shadow: 'shadow'
	};
	const laneName = (k: string) => LANE_NAMES[k] ?? k;
	const rgbOf = (c: [number, number, number]) => `rgb(${Math.round(c[0] * 255)} ${Math.round(c[1] * 255)} ${Math.round(c[2] * 255)})`;
	const sameDay = (z: RowZoom) => new Date(z.from).toDateString() === new Date(z.to).toDateString();

	function spanText(z: RowZoom): string {
		if (!z.from) return '';
		const day = (t: number) => new Date(t).toLocaleDateString([], { month: 'short', day: 'numeric' });
		const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
		return sameDay(z) ? `${day(z.from)}, ${clock(z.from)} to ${clock(z.to)}` : `${day(z.from)} to ${day(z.to)}`;
	}

	function timeOf(iso: string, z: RowZoom): string {
		const t = Date.parse(iso);
		if (!Number.isFinite(t)) return '';
		const d = new Date(t);
		return sameDay(z)
			? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
			: `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
	}

	const EDGE_TYPES = new Set(['derived_from', 'evidence_of', 'closes', 'closed_by', 'supersedes', 'corrects', 'contradicts', 'touched']);
	const rgb = (t: string | undefined) => {
		const [r, g, b] = t && EDGE_TYPES.has(t) ? edgeColor(t) : typeColor(t ?? '');
		return `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;
	};
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
<div class="stage" bind:this={stage} onpointermove={onMove} onpointerleave={onLeave} onclick={onClick}>
	<ObservatoryCanvas demo="recall-path" {seed} maxDpr={2} {onready} {onframe} />
	{#each ticks.ticks as tk, k (`${k}:${tk.label}`)}
		<span class="tick" class:away={!!selectedId} style:left="{(tk.x + 1) * 50}%" style:top="{(1 - tk.y) * 50}%">{tk.label}</span>
	{/each}
	{#each lanes as lane (lane.label)}
		<button
			type="button"
			class="isle-name"
			class:phone
			class:away={!!selectedId}
			style:left="{(lane.x + 1) * 50}%"
			style:top="{(1 - (lane.y - lane.r)) * 50}%"
			style:max-width="{Math.max(6, lane.w * 50 - 1)}vw"
			style:--lane={rgbOf(lane.color)}
			title="Open {laneName(lane.label)}"
			onpointerenter={() => pass?.setHoverLane(lane.label)}
			onpointerleave={() => pass?.setHoverLane(null)}
			onclick={(e) => {
				e.stopPropagation();
				openRow(lane.label);
			}}
		>
			<span class="isle-label">{laneName(lane.label)}</span>
			<span class="isle-count"><b>{lane.count.toLocaleString()}</b>{lane.shown < lane.count && !phone ? ` · ${lane.shown} shown` : ''}</span>
		</button>
	{/each}
	{#if zoom}
		<div
			class="isle-head"
			class:phone
			class:away={!!selectedId}
			style:left="{(zoom.x + 1) * 50}%"
			style:top="{(1 - zoom.top) * 50}%"
			style:--lane={rgbOf(zoom.color)}
		>
			<button type="button" class="isle-back" onclick={(e) => { e.stopPropagation(); openRow(null); }}>← all</button>
			<span class="isle-title">{laneName(zoom.key)}</span>
			<span class="isle-meta">{zoom.count.toLocaleString()} {zoom.count === 1 ? 'memory' : 'memories'} · {spanText(zoom)}</span>
			{#if zoom.pages > 1}
				<span class="isle-pages">
					<button type="button" class="isle-page" disabled={zoom.page === 0} onclick={(e) => { e.stopPropagation(); turnPage(-1); }}>‹ newer</button>
					<span class="isle-page-n">{zoom.page + 1} / {zoom.pages}</span>
					<button type="button" class="isle-page" disabled={zoom.page >= zoom.pages - 1} onclick={(e) => { e.stopPropagation(); turnPage(1); }}>older ›</button>
				</span>
			{/if}
		</div>
	{/if}
	{#if hover}
		{#key hover.id}
			<HoverCard
				x={hover.x}
				y={hover.y}
				left={hover.left}
				tone={rgb(hover.words.tone)}
				kicker={hover.words.kicker}
				text={headline(hover.words.text, 160)}
				action={actionFor(hover.id)}
			/>
		{/key}
	{/if}
	{#if tether}
		<svg class="tether" aria-hidden="true">
			<path d={tether.d} style:stroke={tether.tone ? rgb(tether.tone) : '#7ff3e6'} />
			<path class="tether-run" d={tether.d} />
		</svg>
	{/if}
</div>
{#if rowPanel && zoom}
	<aside class="tr-lane tr-row" data-quiet aria-label="Every memory in this row" style:--lane={rgbOf(zoom.color)}>
		<p class="tr-proof-kicker row-kicker">{laneName(zoom.key)} · {zoom.count}</p>
		<p class="tr-note">{spanText(zoom)}. In the order they were written: hover one to find its orb, click it to {enter === true ? 'go inside' : enter === false ? 'read it here' : 'see what shaped it'}.</p>
		{#each rowMembers.slice(0, ROW_LIST_MAX) as m (m.id)}
			<button type="button" class="tr-item" data-trace-id={m.id} onclick={() => openMemory(m.id, 'answer')}>
				<span class="tr-edge row-time">{timeOf(m.createdAt, zoom)}</span>
				<span>{headline(describe?.(m.id)?.text ?? m.content, 120)}</span>
			</button>
		{/each}
		{#if rowMembers.length > ROW_LIST_MAX}
			<p class="tr-note">and {(rowMembers.length - ROW_LIST_MAX).toLocaleString()} more: turn the pages on the field to reach them.</p>
		{/if}
	</aside>
{/if}
{#if !quiet}
	<p class="telemetry">
		{PARTICLES.toLocaleString()} particles · WebGPU compute{gpuMs !== null ? ` · GPU ${gpuMs.toFixed(2)} ms a frame` : ''}{fps ? ` · ${fps} fps` : ''}
	</p>
{/if}

<style>
	.stage { position: fixed; inset: 0; background: #05060a; cursor: crosshair; }
	.tether { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; z-index: 25; }
	.tether path { fill: none; stroke-width: 1.2; opacity: 0.55; filter: drop-shadow(0 0 4px currentColor); }
	.tether .tether-run { stroke: #ffffff; stroke-width: 1.6; stroke-dasharray: 3 22; opacity: 0.9; animation: tether-run 0.9s linear infinite; }
	@keyframes tether-run { to { stroke-dashoffset: -25; } }
	.tick {
		position: absolute;
		transform: translate(-50%, -50%);
		pointer-events: none;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.72rem;
		letter-spacing: 0.14em;
		text-transform: uppercase;
		color: color-mix(in srgb, var(--uni-ink, #e4fff8) 80%, transparent);
		text-shadow: 0 0 12px var(--uni-glow, rgba(127, 243, 230, 0.5)), 0 0 3px rgba(2, 3, 7, 0.9);
		white-space: nowrap;
		transition: opacity 0.3s ease;
		z-index: 21;
	}
	.isle-name {
		position: absolute;
		transform: translate(-50%, 0.85rem);
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.2rem;
		padding: 0.15rem 0.4rem;
		border: none;
		background: none;
		cursor: pointer;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		text-align: center;
		white-space: nowrap;
		transition: opacity 0.3s ease, transform 0.2s ease;
		z-index: 22;
	}
	.isle-name:hover, .isle-name:focus-visible { transform: translate(-50%, 0.85rem) scale(1.06); }
	.isle-label {
		max-width: 100%;
		overflow: hidden;
		text-overflow: ellipsis;
		font-size: 0.98rem;
		font-weight: 600;
		letter-spacing: 0.16em;
		text-transform: uppercase;
		color: color-mix(in srgb, var(--lane) 70%, white);
		text-shadow: 0 0 12px color-mix(in srgb, var(--lane) 75%, transparent), 0 0 28px color-mix(in srgb, var(--uni-glow, var(--lane)) 55%, transparent);
	}
	.isle-name:hover .isle-label, .isle-name:focus-visible .isle-label { color: #fff; }
	.isle-count { font-size: 0.74rem; letter-spacing: 0.08em; color: color-mix(in srgb, var(--lane) 50%, #8aa0a6); text-shadow: 0 0 10px color-mix(in srgb, var(--lane) 35%, transparent); }
	.isle-count b { font-size: 0.86rem; font-weight: 700; color: color-mix(in srgb, var(--lane) 80%, white); }
	.isle-name.phone .isle-label { font-size: 0.72rem; letter-spacing: 0.08em; }
	.isle-name.phone .isle-count { font-size: 0.62rem; }
	.isle-name.away, .isle-head.away, .tick.away { opacity: 0; pointer-events: none; }
	.isle-head {
		position: absolute;
		transform: translate(-50%, 0.3rem);
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: center;
		gap: 0.4rem 1.1rem;
		max-width: 92vw;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		white-space: nowrap;
		z-index: 22;
		transition: opacity 0.3s ease;
	}
	.isle-back, .isle-page {
		padding: 0.35rem 0.7rem;
		border: 1px solid color-mix(in srgb, var(--lane) 45%, transparent);
		border-radius: 999px;
		background: color-mix(in srgb, var(--lane) 10%, rgba(3, 5, 9, 0.6));
		cursor: pointer;
		font: inherit;
		font-size: 0.74rem;
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: color-mix(in srgb, var(--lane) 75%, white);
		box-shadow: 0 0 18px color-mix(in srgb, var(--lane) 25%, transparent);
		transition: background 0.16s ease, color 0.16s ease;
	}
	.isle-back:hover, .isle-back:focus-visible, .isle-page:hover:not(:disabled), .isle-page:focus-visible {
		color: #fff;
		background: color-mix(in srgb, var(--lane) 26%, rgba(3, 5, 9, 0.6));
	}
	.isle-page:disabled { opacity: 0.35; cursor: default; }
	.isle-title {
		font-size: 1.25rem;
		font-weight: 600;
		letter-spacing: 0.16em;
		text-transform: uppercase;
		color: color-mix(in srgb, var(--lane) 70%, white);
		text-shadow: 0 0 14px color-mix(in srgb, var(--lane) 75%, transparent), 0 0 34px color-mix(in srgb, var(--uni-glow, var(--lane)) 55%, transparent);
	}
	.isle-meta { font-size: 0.78rem; letter-spacing: 0.06em; color: color-mix(in srgb, var(--lane) 45%, #9fb3b8); }
	.isle-pages { display: inline-flex; align-items: baseline; gap: 0.6rem; }
	.isle-page-n { font-size: 0.8rem; color: color-mix(in srgb, var(--lane) 70%, white); }
	.isle-head.phone .isle-title { font-size: 0.92rem; }
	.isle-head.phone .isle-meta { display: none; }
	.row-kicker { color: color-mix(in srgb, var(--lane) 85%, white); }
	.row-time { min-width: 4.2rem; color: color-mix(in srgb, var(--lane) 70%, #9fb3b0); }
	.telemetry {
		position: fixed;
		z-index: 20;
		right: 1.8rem;
		bottom: 1.4rem;
		margin: 0;
		font-family: ui-monospace, 'SF Mono', Menlo, monospace;
		font-size: 0.6rem;
		letter-spacing: 0.14em;
		color: #3f5855;
		pointer-events: none;
	}
	@media (max-width: 767px) { .telemetry { display: none; } }
</style>
