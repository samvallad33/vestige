<script lang="ts">
	import { goto } from '$app/navigation';
	import { base } from '$app/paths';
	import { onDestroy, onMount } from 'svelte';
	import {
		decideMemoryPr,
		demoteMemory,
		fetchContradictions,
		fetchMemoryAudit,
		fetchMemoryDetail,
		fetchMemoryPrs,
		fetchOperatorStops,
		fetchReceiptDetail,
		isNonZeroHexDigest,
		promoteMemory,
		recallStrataHandle,
		setGovernanceMode,
		suppressMemory,
		verifyStrataLog,
		type ContradictionRecord,
		type GovernanceMode,
		type MemoryPrRecord,
		type OperatorChainStatus,
		type StrataBootstrapEdge,
		type StrataBootstrapNode,
		type StrataHeadSummary,
		type StrataMemoryAuditEvent,
		type StrataMemoryDetail,
		type StrataVerifyResponse
	} from '$lib/api/vestige-client';
	import DiegeticCalloutOverlay from './DiegeticCalloutOverlay.svelte';
	import SteppedFanDropdown, { type FanOption } from './SteppedFanDropdown.svelte';
	import {
		ObservatoryHost,
		type DecodedTelemetrySummary,
		type LiveAgentSession,
		type LivePassportBranch,
		type ProjectedDiegeticCallout,
		type TelemetryTone
	} from '$lib/wasm/observatory-bridge';

	let { mode = 'Palace' }: { mode?: string } = $props();

	type PrimarySector = 'intercept' | 'topology' | 'vault' | 'proof';
	type StreamFilter = 'ALL' | 'BLOCK' | 'PASS' | 'RSB' | 'COMMIT' | 'PASSPORT';
	type InspectorTab = 'intercept' | 'strata' | 'proof';

	function modeToPrimarySector(m: string): PrimarySector {
		const lower = m.trim().toLowerCase();
		if (
			lower === 'graph' ||
			lower === 'field' ||
			lower === 'causal' ||
			lower === 'explore' ||
			lower === 'activation' ||
			lower === 'patterns'
		) {
			return 'topology';
		}
		if (
			lower === 'memories' ||
			lower === 'memory' ||
			lower === 'memory-prs' ||
			lower === 'contradictions' ||
			lower === 'duplicates' ||
			lower === 'healing' ||
			lower === 'intentions' ||
			lower === 'importance' ||
			lower === 'dreams' ||
			lower === 'schedule'
		) {
			return 'vault';
		}
		if (
			lower === 'ledger' ||
			lower === 'trace' ||
			lower === 'blackbox' ||
			lower === 'timeline' ||
			lower === 'reasoning' ||
			lower === 'stats' ||
			lower === 'system' ||
			lower === 'settings'
		) {
			return 'proof';
		}
		return 'intercept';
	}

	let canvasEl: HTMLCanvasElement | null = $state(null);
	let searchInputEl: HTMLInputElement | null = $state(null);
	let host: ObservatoryHost | null = null;

	let activeSector = $state<PrimarySector>('intercept');
	let inspectorTab = $state<InspectorTab>('intercept');
	let streamFilter = $state<StreamFilter>('ALL');
	let runtimeFilter = $state<string>('ALL');
	let sessionFilter = $state<string>('');
	let streamSearch = $state<string>('');
	let probeQuery = $state<string>('');
	let probeBusy = $state(false);
	let probeResultLabel = $state<string>('');

	// Live kernel state — strictly zero/empty until daemon hydrates
	let connected = $state(false);
	let daemonVersion = $state('');
	let daemonUptimeSecs = $state(0);
	let wasmReady = $state(false);
	let audioReady = $state(false);
	let eventsDropped = $state(0);
	let frameCount = $state(0);
	let lastKind = $state('IDLE');
	let pulseTone = $state<TelemetryTone>('cyan');
	let pulseEnergy = $state(0);
	let railFlash = $state<'none' | 'block' | 'commit' | 'rsb'>('none');

	let rsbCount = $state(0);
	let passCount = $state(0);
	let warnCount = $state(0);
	let blockCount = $state(0);
	let commitCount = $state(0);
	let passportCount = $state(0);
	let lastLatencyUs = $state(0);
	let p50LatencyUs = $state(0);
	let p99LatencyUs = $state(0);
	let latencyHistory = $state<number[]>([]);
	let lastRuntime = $state('');
	let lastTool = $state('');
	let lastMerkleTip = $state('');
	let lastPtySlice = $state('');

	let totalMemories = $state(0);
	let suppressedCount = $state(0);
	let strata = $state<StrataHeadSummary>({
		isStrata: false,
		headSeq: 0,
		headFrameHash: '',
		prevSegmentHash: '',
		meshDigest: '',
		clockMs: 0,
		checkpointCount: 0,
		proofHeader: null
	});
	let governanceMode = $state<GovernanceMode>('risk_gated');
	let pendingPrCount = $state(0);
	let operatorChain = $state<OperatorChainStatus | null>(null);

	let nodes = $state<StrataBootstrapNode[]>([]);
	let edges = $state<StrataBootstrapEdge[]>([]);
	let selectedNodeId = $state<string | null>(null);
	let callouts = $state<ProjectedDiegeticCallout[]>([]);
	let activeSessions = $state<LiveAgentSession[]>([]);
	let activePassports = $state<LivePassportBranch[]>([]);
	let recentEvents = $state<DecodedTelemetrySummary[]>([]);

	// Inspector deep details
	let selectedEvent = $state<DecodedTelemetrySummary | null>(null);
	let selectedMemoryDetail = $state<StrataMemoryDetail | null>(null);
	let selectedMemoryAudit = $state<StrataMemoryAuditEvent[]>([]);
	let selectedReceiptJson = $state<Record<string, unknown> | null>(null);
	let strataVerifyReport = $state<StrataVerifyResponse | null>(null);
	let verifyBusy = $state(false);
	let memoryActionBusy = $state(false);
	let memoryPrs = $state<MemoryPrRecord[]>([]);
	let contradictions = $state<ContradictionRecord[]>([]);
	let copiedHash = $state(false);

	let scrubIndex = $state(0);
	let scrubbing = $state(false);
	let nowTickMs = $state(Date.now());

	// 3D Orbit pointer state (distinguishes click vs drag)
	let dragging = $state(false);
	let pointerStartX = 0;
	let pointerStartY = 0;
	let lastPtrX = 0;
	let lastPtrY = 0;
	let movedDist = 0;
	let yaw = $state(0);
	let pitch = $state(0.35);
	let distance = $state(6.2);

	$effect(() => {
		activeSector = modeToPrimarySector(mode);
		host?.setMode(mode);
	});

	const selectedBootstrapNode = $derived(
		selectedNodeId ? (nodes.find((n) => n.id === selectedNodeId) ?? null) : null
	);

	const runtimeFanOptions = $derived.by<FanOption[]>(() => {
		const counts = new Map<string, number>();
		for (const ev of recentEvents) {
			if (ev.runtime) {
				counts.set(ev.runtime, (counts.get(ev.runtime) ?? 0) + 1);
			}
		}
		for (const s of activeSessions) {
			if (!counts.has(s.runtime)) counts.set(s.runtime, s.passCount + s.blockCount);
		}
		const opts: FanOption[] = [
			{
				value: 'ALL',
				label: 'ALL TRACKS',
				code: '0x00',
				count: recentEvents.length,
				tone: 'volt'
			}
		];
		let idx = 1;
		for (const [rt, cnt] of counts.entries()) {
			opts.push({
				value: rt,
				label: rt,
				code: `0x${idx.toString(16).padStart(2, '0').toUpperCase()}`,
				count: cnt,
				tone: 'cyan'
			});
			idx += 1;
		}
		return opts;
	});

	const governanceFanOptions = $derived<FanOption[]>([
		{ value: 'fast', label: 'FAST // AUTO', code: 'G1', tone: 'cyan' },
		{
			value: 'risk_gated',
			label: 'RISK GATED',
			code: 'G2',
			count: pendingPrCount,
			tone: 'volt'
		},
		{
			value: 'paranoid',
			label: 'PARANOID // LOCK',
			code: 'G3',
			count: pendingPrCount,
			tone: 'amber'
		}
	]);

	const routeMatrixOptions: FanOption[] = [
		{ value: '/palace', label: 'PALACE // LIVE', code: 'S1', tone: 'volt' },
		{ value: '/guard', label: 'GUARD // STOPS', code: 'S2', tone: 'danger' },
		{ value: '/graph', label: 'CAUSAL GRAPH', code: 'S3', tone: 'cyan' },
		{ value: '/memories', label: 'STRATA VAULT', code: 'S4', tone: 'mint' },
		{ value: '/memory-prs', label: 'MEMORY PR QUEUE', code: 'S5', tone: 'amber' },
		{ value: '/contradictions', label: 'CONTRADICTIONS', code: 'S6', tone: 'danger' },
		{ value: '/ledger', label: 'STRATA LEDGER', code: 'S7', tone: 'mint' },
		{ value: '/trace', label: 'PASSPORT TRACE', code: 'S8', tone: 'cyan' }
	];

	const filteredEvents = $derived.by(() => {
		const q = streamSearch.trim().toLowerCase();
		return recentEvents.filter((ev) => {
			if (streamFilter === 'BLOCK' && ev.badge !== 'BLOCK') return false;
			if (streamFilter === 'PASS' && ev.badge !== 'PASS') return false;
			if (streamFilter === 'RSB' && ev.badge !== 'RSB') return false;
			if (streamFilter === 'COMMIT' && ev.badge !== 'COMMIT') return false;
			if (
				streamFilter === 'PASSPORT' &&
				ev.badge !== 'FORK' &&
				ev.badge !== 'JOIN' &&
				ev.badge !== 'QUARANTINE'
			) {
				return false;
			}
			if (runtimeFilter !== 'ALL' && ev.runtime !== runtimeFilter) return false;
			if (sessionFilter && ev.sessionKey !== sessionFilter) return false;
			if (q) {
				const hay = `${ev.runtime} ${ev.tool} ${ev.target} ${ev.ruleId} ${ev.owaspAsi} ${ev.detail}`.toLowerCase();
				if (!hay.includes(q)) return false;
			}
			return true;
		});
	});

	const latencySparkPolyline = $derived.by(() => {
		if (latencyHistory.length < 2) return '';
		const maxV = Math.max(...latencyHistory, 500);
		const minV = Math.min(...latencyHistory, 0);
		const span = Math.max(1, maxV - minV);
		return latencyHistory
			.map((v, idx) => {
				const x = (idx / (latencyHistory.length - 1)) * 188;
				const y = 30 - ((v - minV) / span) * 26;
				return `${x.toFixed(1)},${y.toFixed(1)}`;
			})
			.join(' ');
	});

	function formatAge(tsMs: number): string {
		const sec = Math.max(0, Math.floor((nowTickMs - tsMs) / 1000));
		if (sec < 60) return `00:${String(sec).padStart(2, '0')}s`;
		const m = Math.floor(sec / 60);
		const s = sec % 60;
		if (m < 60) return `${String(m).padStart(2, '0')}m:${String(s).padStart(2, '0')}s`;
		return `${Math.floor(m / 60)}h`;
	}

	async function loadVaultExtras(): Promise<void> {
		try {
			const [prsRes, contraRes] = await Promise.all([
				fetchMemoryPrs().catch(() => null),
				fetchContradictions().catch(() => null)
			]);
			if (prsRes) {
				memoryPrs = prsRes.prs ?? [];
				pendingPrCount = prsRes.pendingCount ?? memoryPrs.length;
			}
			if (contraRes) {
				contradictions = contraRes.contradictions ?? [];
			}
		} catch {
			// Ignore when offline
		}
	}

	async function runStrataVerification(): Promise<void> {
		if (verifyBusy) return;
		verifyBusy = true;
		try {
			strataVerifyReport = await verifyStrataLog();
		} catch (err) {
			strataVerifyReport = {
				verified: false,
				error: err instanceof Error ? err.message : 'Verification request failed',
				segments: 0,
				sealedSegments: 0,
				frames: 0,
				headSeq: strata.headSeq,
				headFrameHash: strata.headFrameHash,
				prevSegmentHash: strata.prevSegmentHash,
				meshDigest: strata.meshDigest,
				proofHeader: strata.proofHeader
			};
		} finally {
			verifyBusy = false;
		}
	}

	async function inspectNodeDetails(nodeId: string): Promise<void> {
		selectedNodeId = nodeId;
		inspectorTab = 'strata';
		host?.selectNodeById(nodeId);
		try {
			const [detail, audit] = await Promise.all([
				fetchMemoryDetail(nodeId).catch(() => null),
				fetchMemoryAudit(nodeId).catch(() => null)
			]);
			if (detail) selectedMemoryDetail = detail;
			selectedMemoryAudit = audit?.events ?? [];
		} catch {
			selectedMemoryDetail = null;
			selectedMemoryAudit = [];
		}
	}

	async function inspectTelemetryEvent(ev: DecodedTelemetrySummary): Promise<void> {
		selectedEvent = ev;
		inspectorTab = 'intercept';
		selectedReceiptJson = null;
		if (ev.relatedNodeId) {
			host?.selectNodeById(ev.relatedNodeId);
			selectedNodeId = ev.relatedNodeId;
		}
		if (ev.receiptDigest) {
			try {
				if (ev.kind === 2) {
					const stopsRes = await fetchOperatorStops(60);
					const match = (stopsRes.items ?? []).find((it) => it.digest === ev.receiptDigest);
					selectedReceiptJson = match ? (match as unknown as Record<string, unknown>) : null;
				} else {
					selectedReceiptJson = await fetchReceiptDetail(ev.receiptDigest);
				}
			} catch {
				selectedReceiptJson = null;
			}
		}
	}

	async function handleMemoryMutation(action: 'promote' | 'demote' | 'suppress'): Promise<void> {
		const targetId = selectedNodeId;
		if (!targetId || memoryActionBusy) return;
		memoryActionBusy = true;
		try {
			if (action === 'promote') await promoteMemory(targetId);
			else if (action === 'demote') await demoteMemory(targetId);
			else await suppressMemory(targetId);
			await host?.syncBootstrap(false);
			await inspectNodeDetails(targetId);
		} finally {
			memoryActionBusy = false;
		}
	}

	async function handleGovernanceSelect(val: string): Promise<void> {
		const next = val as GovernanceMode;
		host?.setGovernanceModeLocal(next);
		try {
			await setGovernanceMode(next);
			await loadVaultExtras();
		} catch {
			// Keep optimistic state if offline
		}
	}

	async function handlePrDecision(id: string, action: 'approve' | 'reject'): Promise<void> {
		try {
			await decideMemoryPr(id, action);
			await loadVaultExtras();
			await host?.syncBootstrap(true);
		} catch {
			// Ignore error
		}
	}

	async function submitCausalProbe(e: SubmitEvent): Promise<void> {
		e.preventDefault();
		const q = probeQuery.trim();
		if (!q || probeBusy) return;
		probeBusy = true;
		const t0 = performance.now();
		try {
			// Resolve exact Strata handle/tag (or fallback to first matching loaded node handle)
			const ql = q.toLowerCase();
			const localHit =
				nodes.find((n) => n.id === q || n.tags.includes(q)) ??
				nodes.find(
					(n) =>
						n.id.toLowerCase().startsWith(ql) ||
						n.tags.some((t) => t.toLowerCase() === ql) ||
						n.content.toLowerCase().includes(ql)
				);
			const handleToRecall = localHit ? (localHit.tags.includes(q) ? q : localHit.id) : q;
			const res = await recallStrataHandle(handleToRecall, 12);
			const items = res.memories ?? res.results ?? [];
			const elapsedMs = (performance.now() - t0).toFixed(1);
			const winId = items[0]?.id ?? localHit?.id;
			probeResultLabel = `${Math.max(items.length, winId ? 1 : 0)} HANDLE · ${elapsedMs}ms`;
			if (winId) {
				await inspectNodeDetails(winId);
			}
		} catch {
			probeResultLabel = '0 HANDLE MATCH';
		} finally {
			probeBusy = false;
		}
	}

	function switchPrimarySector(sec: PrimarySector): void {
		activeSector = sec;
		if (sec === 'intercept') {
			host?.setMode('Palace');
		} else if (sec === 'topology') {
			host?.setMode('Graph');
		} else if (sec === 'vault') {
			host?.setMode('Memories');
			void loadVaultExtras();
		} else if (sec === 'proof') {
			host?.setMode('Ledger');
			void runStrataVerification();
		}
	}

	async function copyHeadHash(): Promise<void> {
		const h = strata.headFrameHash || lastMerkleTip;
		if (!isNonZeroHexDigest(h) || typeof navigator === 'undefined' || !navigator.clipboard) return;
		await navigator.clipboard.writeText(h);
		copiedHash = true;
		setTimeout(() => (copiedHash = false), 1400);
	}

	async function copyVerifyCli(): Promise<void> {
		if (typeof navigator === 'undefined' || !navigator.clipboard) return;
		const digest = selectedEvent?.receiptDigest || strata.headFrameHash || '';
		const cmd = digest
			? `vestige-verify-proof --digest ${digest}`
			: 'vestige-verify-proof --store ~/.vestige/store';
		await navigator.clipboard.writeText(cmd);
		copiedHash = true;
		setTimeout(() => (copiedHash = false), 1400);
	}

	function onPointerDown(e: PointerEvent): void {
		if (e.button !== 0) return;
		dragging = true;
		pointerStartX = e.clientX;
		pointerStartY = e.clientY;
		lastPtrX = e.clientX;
		lastPtrY = e.clientY;
		movedDist = 0;
		(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
	}

	function onPointerMove(e: PointerEvent): void {
		if (!dragging) {
			host?.hoverAtClient(e.clientX, e.clientY);
			return;
		}
		const dx = e.clientX - lastPtrX;
		const dy = e.clientY - lastPtrY;
		movedDist += Math.hypot(dx, dy);
		lastPtrX = e.clientX;
		lastPtrY = e.clientY;
		if (movedDist > 4) {
			yaw += dx * 0.0065;
			pitch = Math.max(-1.05, Math.min(1.05, pitch + dy * 0.0052));
			host?.setCameraOrbit(yaw, pitch, distance);
		}
	}

	function onPointerUp(e: PointerEvent): void {
		if (!dragging) return;
		dragging = false;
		const totalMove = Math.hypot(e.clientX - pointerStartX, e.clientY - pointerStartY);
		if (totalMove <= 5) {
			const hit = host?.selectAtClient(e.clientX, e.clientY);
			if (hit) {
				void inspectNodeDetails(hit.id);
			}
		}
	}

	function onWheel(e: WheelEvent): void {
		e.preventDefault();
		distance = Math.max(2.0, Math.min(14.0, distance + e.deltaY * 0.0045));
		host?.setCameraOrbit(yaw, pitch, distance);
	}

	function resetCamera(): void {
		yaw = 0;
		pitch = 0.35;
		distance = 6.2;
		host?.resetCamera();
	}

	function onScrub(e: Event): void {
		const target = e.currentTarget as HTMLInputElement;
		const idx = Number(target.value);
		scrubIndex = idx;
		scrubbing = idx < Math.max(0, frameCount - 1);
		host?.scrubTo(idx);
	}

	function resumeLive(): void {
		scrubbing = false;
		scrubIndex = Math.max(0, frameCount - 1);
		host?.resumeLive();
	}

	function onGlobalKeydown(e: KeyboardEvent): void {
		const tag = (e.target as HTMLElement | null)?.tagName;
		if (tag === 'INPUT' || tag === 'TEXTAREA') {
			if (e.key === 'Escape') (e.target as HTMLElement).blur();
			return;
		}
		if (e.key === '/') {
			e.preventDefault();
			searchInputEl?.focus();
		} else if (e.key === '1') {
			switchPrimarySector('intercept');
		} else if (e.key === '2') {
			switchPrimarySector('topology');
		} else if (e.key === '3') {
			switchPrimarySector('vault');
		} else if (e.key === '4') {
			switchPrimarySector('proof');
		} else if (e.key === 'r' || e.key === 'R') {
			resetCamera();
		}
	}

	let ageTimer: ReturnType<typeof setInterval> | null = null;

	onMount(() => {
		activeSector = modeToPrimarySector(mode);
		ageTimer = setInterval(() => {
			nowTickMs = Date.now();
		}, 1000);

		if (!canvasEl) return;
		host = new ObservatoryHost({
			onStatus: (s) => {
				connected = s.connected;
				daemonVersion = s.daemonVersion;
				daemonUptimeSecs = s.daemonUptimeSecs;
				wasmReady = s.wasmReady;
				audioReady = s.audioReady;
				eventsDropped = s.eventsDropped;
				frameCount = s.frameCount;
				lastKind = s.lastKind;
				pulseTone = s.pulseTone;
				pulseEnergy = s.pulseEnergy;
				railFlash = s.railFlash;
				rsbCount = s.rsbCount;
				passCount = s.passCount;
				warnCount = s.warnCount;
				blockCount = s.blockCount;
				commitCount = s.commitCount;
				passportCount = s.passportCount;
				lastLatencyUs = s.lastLatencyUs;
				p50LatencyUs = s.p50LatencyUs;
				p99LatencyUs = s.p99LatencyUs;
				latencyHistory = s.latencyHistory;
				lastRuntime = s.lastRuntime;
				lastTool = s.lastTool;
				lastMerkleTip = s.lastMerkleTip;
				lastPtySlice = s.lastPtySlice;
				totalMemories = s.totalMemories;
				suppressedCount = s.suppressedCount;
				strata = s.strata;
				governanceMode = s.governanceMode;
				pendingPrCount = s.pendingPrCount;
				operatorChain = s.operatorChain;
				nodes = s.nodes;
				edges = s.edges;
				selectedNodeId = s.selectedNodeId;
				callouts = s.callouts;
				activeSessions = s.activeSessions;
				activePassports = s.activePassports;
				recentEvents = s.recentEvents;
				if (!scrubbing) {
					scrubIndex = Math.max(0, s.frameCount - 1);
				}
				if (!selectedEvent && s.recentEvents.length > 0) {
					selectedEvent = s.recentEvents[0];
				}
			},
			onNodeSelected: (node) => {
				if (node) {
					selectedNodeId = node.id;
				}
			}
		});
		void host.mount(canvasEl, mode);
		if (activeSector === 'vault') void loadVaultExtras();
		if (activeSector === 'proof') void runStrataVerification();
	});

	onDestroy(() => {
		if (ageTimer) clearInterval(ageTimer);
		host?.destroy();
		host = null;
	});
</script>

<svelte:window onkeydown={onGlobalKeydown} />

<div class="v-chassis" data-rail-flash={railFlash}>
	<!-- =====================================================================
	     TOP AUTHORITY SPINE (Zero Boxes, Zero Circles, Angular Crystal Emblem)
	     ===================================================================== -->
	<header class="v-top-spine">
		<div class="v-brand-cluster">
			<a href={`${base}/palace`} class="v-brand-link" aria-label="Vestige Control Plane Home">
				<!-- Machined Bipyramid SVG Crystal Emblem -->
				<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
					<polygon
						points="12,1.5 21,9.5 12,22.5 3,9.5"
						stroke="#66EAFF"
						stroke-width="1.35"
						fill="#0A0F16"
					/>
					<polygon points="12,1.5 17,9.5 12,14.5 7,9.5" fill="#DFF140" fill-opacity="0.24" />
					<polyline points="3,9.5 12,14.5 21,9.5" stroke="#DFF140" stroke-width="1.15" />
					<line x1="12" y1="1.5" x2="12" y2="22.5" stroke="#66EAFF" stroke-width="0.9" opacity="0.65" />
				</svg>
				<span class="v-brand-title">VESTIGE</span>
				<span class="v-brand-sub">CONTROL PLANE</span>
			</a>

			<!-- Rotated 45deg Diamond Daemon Link Readout -->
			<div class="v-daemon-status" data-online={connected ? 'true' : 'false'}>
				<span class="v-diamond-indicator"></span>
				<span class="v-daemon-text">
					{#if connected}
						ONLINE{daemonVersion ? ` · v${daemonVersion}` : ''}
					{:else}
						DAEMON OFFLINE
					{/if}
				</span>
			</div>

			<!-- Live Strata Vault & Head Frame Digest Blade -->
			<button
				type="button"
				class="v-head-blade"
				onclick={copyHeadHash}
				title="Click to copy full 64-char Strata BLAKE3 head frame hash"
			>
				<span class="v-hex-marker"></span>
				<span class="v-eyebrow">STRATA</span>
				<span class="v-telemetry-val">{totalMemories} NODES</span>
				<span class="v-sep">//</span>
				<span class="v-eyebrow">HEAD</span>
				<span class="v-hash-val">
					{#if copiedHash}
						COPIED
					{:else if isNonZeroHexDigest(strata.headFrameHash)}
						{strata.headFrameHash.slice(0, 14)}
					{:else if isNonZeroHexDigest(lastMerkleTip)}
						{lastMerkleTip.slice(0, 14)}
					{:else}
						--
					{/if}
				</span>
			</button>
		</div>

		<!-- Bespoke Diagonal Stepped-Blade Tactical Fan Selectors -->
		<div class="v-top-controls">
			<SteppedFanDropdown
				eyebrow="TRACK"
				value={runtimeFilter}
				options={runtimeFanOptions}
				onSelect={(v) => (runtimeFilter = v)}
				align="right"
				minWidthPx={178}
			/>

			<SteppedFanDropdown
				eyebrow="GATE"
				value={governanceMode}
				options={governanceFanOptions}
				onSelect={handleGovernanceSelect}
				align="right"
				minWidthPx={182}
			/>

			<SteppedFanDropdown
				eyebrow="ROUTE"
				value={`/${mode.toLowerCase()}`}
				options={routeMatrixOptions}
				onSelect={(path) => void goto(`${base}${path}`)}
				align="right"
				minWidthPx={178}
			/>

			<button
				type="button"
				class="v-btn-tactical"
				data-active={audioReady ? 'true' : 'false'}
				onclick={() => host?.enableAudio()}
			>
				<span class="v-diamond-sm"></span>
				<span>{audioReady ? 'KEMAR ON' : 'AUDIO'}</span>
			</button>
		</div>
	</header>

	<!-- =====================================================================
	     INTERLOCKING AXIAL VERNIER SECTOR BLADE TRACK (Primary Navigation)
	     ===================================================================== -->
	<nav class="v-vernier-blade-track" aria-label="Control Plane Sectors">
		<button
			type="button"
			class="v-sector-blade"
			data-active={activeSector === 'intercept'}
			onclick={() => switchPrimarySector('intercept')}
		>
			<span class="v-blade-idx">[1]</span>
			<span class="v-blade-name">01 // LIVE INTERCEPT</span>
			<span class="v-blade-metric" data-alert={blockCount > 0 ? 'true' : 'false'}>
				{blockCount} DENY · {passCount} PASS
			</span>
		</button>

		<button
			type="button"
			class="v-sector-blade"
			data-active={activeSector === 'topology'}
			onclick={() => switchPrimarySector('topology')}
		>
			<span class="v-blade-idx">[2]</span>
			<span class="v-blade-name">02 // CAUSAL TOPOLOGY</span>
			<span class="v-blade-metric">{nodes.length} CRYSTALS · {edges.length} EDGES</span>
		</button>

		<button
			type="button"
			class="v-sector-blade"
			data-active={activeSector === 'vault'}
			onclick={() => switchPrimarySector('vault')}
		>
			<span class="v-blade-idx">[3]</span>
			<span class="v-blade-name">03 // STRATA VAULT &amp; PRs</span>
			<span class="v-blade-metric">{totalMemories} MEM · {pendingPrCount} PR</span>
		</button>

		<button
			type="button"
			class="v-sector-blade"
			data-active={activeSector === 'proof'}
			onclick={() => switchPrimarySector('proof')}
		>
			<span class="v-blade-idx">[4]</span>
			<span class="v-blade-name">04 // CRYPTO PROOF</span>
			<span class="v-blade-metric">SEQ #{strata.headSeq}</span>
		</button>

		<div class="v-track-tail">
			<span class="v-eyebrow">ENGINE</span>
			<span class="v-engine-tag">{wasmReady ? 'SLANG + CUBECL' : '2D FALLBACK'}</span>
			<span class="v-sep">//</span>
			<span class="v-eyebrow">DROP</span>
			<span class="v-telemetry-val" data-alert={eventsDropped > 0 ? 'true' : 'false'}>
				{eventsDropped}
			</span>
		</div>
	</nav>

	<!-- =====================================================================
	     MAIN WORKSPACE GRID: Left Agent Rail | Center 3D WebGPU + Stream | Right Proof Blade
	     ===================================================================== -->
	<div class="v-workspace" data-sector={activeSector}>
		<!-- LEFT RAIL: GATE SLA CALIPER & ACTIVE CODING-AGENT SESSIONS -->
		<aside class="v-left-rail">
			<!-- Deterministic Gate Latency Caliper Hull -->
			<div class="v-panel-hull">
				<div class="v-panel-surface">
					<div class="v-panel-head">
						<span class="v-eyebrow">PRE-EXECUTION GATE SLA</span>
						<span class="v-sla-cap">&lt; 5,000 µs</span>
					</div>

					<div class="v-caliper-readout-row">
						<div class="v-caliper-kpi">
							{#if lastLatencyUs > 0}
								{lastLatencyUs}<span class="v-unit">µs</span>
							{:else}
								--<span class="v-unit">IDLE</span>
							{/if}
						</div>
						<div class="v-percentile-stack">
							<div>P50 <span>{p50LatencyUs > 0 ? `${p50LatencyUs}µs` : '--'}</span></div>
							<div>P99 <span>{p99LatencyUs > 0 ? `${p99LatencyUs}µs` : '--'}</span></div>
						</div>
					</div>

					<!-- Angular Polyline Sparkline (strictly real samples only) -->
					<div class="v-spark-frame">
						{#if latencySparkPolyline}
							<svg width="100%" height="34" viewBox="0 0 188 34" preserveAspectRatio="none">
								<line x1="0" y1="6" x2="188" y2="6" stroke="#223042" stroke-dasharray="3 3" />
								<polyline
									fill="none"
									stroke={pulseTone === 'rose' ? '#FF3B38' : '#DFF140'}
									stroke-width="1.5"
									points={latencySparkPolyline}
								/>
							</svg>
						{:else}
							<div class="v-idle-spark">0 HOOK SAMPLES RECORDED</div>
						{/if}
					</div>

					<!-- Honest Zero/Live Counter Matrix -->
					<div class="v-counter-grid">
						<div class="v-counter-cell">
							<span class="v-eyebrow">PASS</span>
							<span class="v-cnt-mint">{passCount}</span>
						</div>
						<div class="v-counter-cell" data-danger={blockCount > 0 ? 'true' : 'false'}>
							<span class="v-eyebrow">BLOCK</span>
							<span class="v-cnt-danger">{blockCount}</span>
						</div>
						<div class="v-counter-cell">
							<span class="v-eyebrow">RSB</span>
							<span class="v-cnt-cyan">{rsbCount}</span>
						</div>
						<div class="v-counter-cell">
							<span class="v-eyebrow">COMMIT</span>
							<span class="v-cnt-volt">{commitCount}</span>
						</div>
					</div>
				</div>
			</div>

			<!-- Live Coding-Agent Tracks Hull -->
			<div class="v-panel-hull v-flex-fill">
				<div class="v-panel-surface v-scroll-y">
					<div class="v-panel-head">
						<span class="v-eyebrow">LIVE AGENT SESSIONS ({activeSessions.length})</span>
						{#if sessionFilter}
							<button type="button" class="v-micro-clear" onclick={() => (sessionFilter = '')}>
								CLEAR
							</button>
						{/if}
					</div>

					{#if activeSessions.length === 0}
						<div class="v-empty-callout">
							<div class="v-empty-title">0 ACTIVE AGENT TRACKS</div>
							<div class="v-empty-copy">
								Run Claude Code, Cursor, or Codex with <code>vestige-hook</code> to stream live pre-execution
								verdicts over UDP &rarr; <code>/ws</code>.
							</div>
						</div>
					{:else}
						<div class="v-track-list">
							{#each activeSessions as sess (sess.key)}
								{@const locked = sessionFilter === sess.key}
								<button
									type="button"
									class="v-session-blade"
									data-locked={locked ? 'true' : 'false'}
									data-has-block={sess.blockCount > 0 ? 'true' : 'false'}
									onclick={() => (sessionFilter = locked ? '' : sess.key)}
								>
									<div class="v-sess-top">
										<span class="v-sess-name">
											<span class="v-volt-prick"></span>
											{sess.runtime}
										</span>
										<span class="v-sess-age">{formatAge(sess.lastSeenMs)} AGO</span>
									</div>
									<div class="v-sess-mid">
										<span>#{sess.sessionHex}</span>
										<span>{sess.lastTool}</span>
										<span>{sess.lastLatencyUs > 0 ? `${sess.lastLatencyUs}µs` : '--'}</span>
									</div>
									<div class="v-sess-bot">
										<span class="v-cnt-mint">{sess.passCount} PASS</span>
										<span class="v-cnt-danger">{sess.blockCount} DENY</span>
									</div>
								</button>
							{/each}
						</div>
					{/if}

					<!-- Subagent Passport Delegation Tree -->
					<div class="v-panel-head v-mt">
						<span class="v-eyebrow">SUBAGENT PASSPORTS ({activePassports.length})</span>
					</div>
					{#if activePassports.length === 0}
						<div class="v-muted-line">0 DELEGATED SUBAGENT BRANCHES</div>
					{:else}
						<div class="v-track-list">
							{#each activePassports as pp (pp.branchId)}
								<div class="v-passport-blade" data-status={pp.status}>
									<div class="v-sess-top">
										<span class="v-pp-tag">{pp.status}</span>
										<span class="v-sess-age">{formatAge(pp.updatedAtMs)} AGO</span>
									</div>
									<div class="v-sess-mid">
										<span>{pp.label}</span>
										<span>PARENT: {pp.parentBranchId.slice(0, 8)}</span>
									</div>
								</div>
							{/each}
						</div>
					{/if}
				</div>
			</div>
		</aside>

		<!-- CENTER COLUMN: 3D SLANG WEBGPU STAGE + DOCKED LIVE INTERCEPT STREAM -->
		<section class="v-center-col">
			<!-- 3D SLANG + CUBECL CAUSAL STAGE -->
			<div class="v-stage-wrap" data-expanded={activeSector === 'topology' ? 'true' : 'false'}>
				<!-- Left & Right 4px Caliper Vernier Tick Rails -->
				<div class="v-vernier-rail v-vernier-left" aria-hidden="true"></div>
				<div class="v-vernier-rail v-vernier-right" aria-hidden="true"></div>

				<canvas
					bind:this={canvasEl}
					onpointerdown={onPointerDown}
					onpointermove={onPointerMove}
					onpointerup={onPointerUp}
					onpointercancel={onPointerUp}
					onwheel={onWheel}
					class="v-webgpu-canvas"
					aria-label="Vestige Slang WebGPU 3D Strata Causal Stage"
				></canvas>

				<!-- 60fps WASM-Projected 45-Degree SVG Leader-Line Callout Arms -->
				<DiegeticCalloutOverlay
					{callouts}
					onSelectNode={(id) => void inspectNodeDetails(id)}
				/>

				<!-- Top-Left Floating Live Strata Causal Recall Probe (`/` Hotkey) -->
				<form class="v-probe-bar" onsubmit={submitCausalProbe}>
					<span class="v-probe-key">/</span>
					<input
						bind:this={searchInputEl}
						bind:value={probeQuery}
						type="text"
						placeholder="PROBE STRATA LATTICE [/]..."
						class="v-probe-input"
					/>
					<button type="submit" class="v-probe-btn" disabled={probeBusy}>
						{probeBusy ? 'PROBING' : 'RECALL'}
					</button>
					{#if probeResultLabel}
						<span class="v-probe-stat">{probeResultLabel}</span>
					{/if}
				</form>

				<!-- Top-Right Stage Controls & Crystal Legend -->
				<div class="v-stage-legend">
					<span class="v-leg-item"><i class="v-leg-amber"></i>RULE</span>
					<span class="v-leg-item"><i class="v-leg-cyan"></i>CRYSTAL</span>
					<span class="v-leg-item"><i class="v-leg-danger"></i>INTERCEPT</span>
					<button type="button" class="v-stage-reset" onclick={resetCamera}>
						[R] CAM
					</button>
				</div>

				<!-- Honest Empty-Vault Datum Overlay (only when 0 real memories & 0 frames) -->
				{#if nodes.length === 0 && frameCount === 0}
					<div class="v-stage-zero-placard">
						<div class="v-zero-eyebrow">STRATA ASTROLABE DATUM // 0 CRYSTALS HYDRATED</div>
						<div class="v-zero-sub">
							{connected
								? 'Connected to vestige-mcp. Save a memory via MCP remember or trigger vestige-hook to watch real-time 3D crystallization.'
								: 'Waiting for vestige-mcp daemon on 127.0.0.1:3927.'}
						</div>
					</div>
				{/if}

				<!-- Millisecond Black-Box Telemetry Replay Scrubber (visible once frames arrive) -->
				{#if frameCount > 0}
					<div class="v-scrubber-bar">
						<span class="v-eyebrow">BLACK-BOX REPLAY</span>
						<input
							type="range"
							min="0"
							max={Math.max(0, frameCount - 1)}
							value={scrubIndex}
							oninput={onScrub}
							class="v-scrub-range"
							aria-label="Scrub live binary telemetry frames"
						/>
						<span class="v-telemetry-val">#{scrubIndex + 1}/{frameCount} · {lastKind}</span>
						{#if scrubbing}
							<button type="button" class="v-resume-btn" onclick={resumeLive}>LIVE</button>
						{/if}
					</div>
				{/if}

				<!-- =================================================================
				     SECTOR 03 OVERLAY DECK: STRATA VAULT, MEMORY PRs & CONTRADICTIONS
				     ================================================================= -->
				{#if activeSector === 'vault'}
					<div class="v-sector-deck">
						<div class="v-deck-header">
							<div>
								<div class="v-eyebrow">SECTOR 03 // STRATA CAUSAL VAULT &amp; GOVERNANCE</div>
								<div class="v-deck-title">
									{nodes.length} Hydrated Crystals · {memoryPrs.length} Memory PRs · {contradictions.length}
									Contradictions
								</div>
							</div>
							<button
								type="button"
								class="v-btn-tactical"
								onclick={() => switchPrimarySector('intercept')}
							>
								RETURN TO 3D STAGE
							</button>
						</div>

						<div class="v-vault-columns">
							<!-- Column 1: Live Strata Memories -->
							<div class="v-vault-col">
								<div class="v-eyebrow v-mb">ACTIVE STRATA CRYSTALS ({nodes.length})</div>
								{#if nodes.length === 0}
									<div class="v-muted-line">0 MEMORIES IN STRATA STORE</div>
								{:else}
									{#each nodes as n (n.id)}
										<button
											type="button"
											class="v-vault-card"
											data-selected={selectedNodeId === n.id ? 'true' : 'false'}
											onclick={() => void inspectNodeDetails(n.id)}
										>
											<div class="v-vc-top">
												<span class="v-vc-type">{n.nodeType}</span>
												<span class="v-vc-ret">
													FSRS {Math.round(n.retention * 100)}% · S={n.storageStrength.toFixed(1)}
												</span>
											</div>
											<div class="v-vc-body">{n.label}</div>
											<div class="v-vc-id">{n.id}</div>
										</button>
									{/each}
								{/if}
							</div>

							<!-- Column 2: Pending Memory PRs & Contradictions -->
							<div class="v-vault-col">
								<div class="v-eyebrow v-mb">
									RISK-GATED MEMORY PR QUEUE ({memoryPrs.length}) · MODE: {governanceMode.toUpperCase()}
								</div>
								{#if memoryPrs.length === 0}
									<div class="v-muted-line">0 PENDING MEMORY PR MUTATIONS</div>
								{:else}
									{#each memoryPrs as pr (pr.id)}
										<div class="v-vault-card">
											<div class="v-vc-top">
												<span class="v-vc-type">{pr.kind} · {pr.status}</span>
												<span class="v-vc-id">{pr.id.slice(0, 12)}</span>
											</div>
											<div class="v-vc-body">{pr.title}</div>
											{#if pr.status === 'pending'}
												<div class="v-pr-actions">
													<button
														type="button"
														class="v-btn-tactical"
														onclick={() => void handlePrDecision(pr.id, 'approve')}
													>
														APPROVE
													</button>
													<button
														type="button"
														class="v-btn-tactical"
														onclick={() => void handlePrDecision(pr.id, 'reject')}
													>
														REJECT
													</button>
												</div>
											{/if}
										</div>
									{/each}
								{/if}

								<div class="v-eyebrow v-mt v-mb">
									DETECTED CAUSAL CONTRADICTIONS ({contradictions.length})
								</div>
								{#if contradictions.length === 0}
									<div class="v-muted-line">0 BITEMPORAL CONTRADICTIONS</div>
								{:else}
									{#each contradictions as c, idx (`${c.memory_a_id}-${c.memory_b_id}-${idx}`)}
										<div class="v-vault-card v-hazard-blocked">
											<div class="v-vc-top">
												<span class="v-cnt-danger">CONFLICT · {c.topic || 'CAUSAL'}</span>
												<span>SIM {(c.similarity * 100).toFixed(0)}%</span>
											</div>
											<div class="v-vc-body">A: {c.memory_a_preview}</div>
											<div class="v-vc-body">B: {c.memory_b_preview}</div>
										</div>
									{/each}
								{/if}
							</div>
						</div>
					</div>
				{/if}

				<!-- =================================================================
				     SECTOR 04 OVERLAY DECK: WHOLE-LOG STRATA CRYPTOGRAPHIC VERIFICATION
				     ================================================================= -->
				{#if activeSector === 'proof'}
					<div class="v-sector-deck">
						<div class="v-deck-header">
							<div>
								<div class="v-eyebrow">
									SECTOR 04 // WHOLE-LOG STRATA BLAKE3 &amp; ED25519 VERIFICATION
								</div>
								<div class="v-deck-title">
									{#if strataVerifyReport?.verified}
										CRYPTOGRAPHIC INTEGRITY VERIFIED · {strataVerifyReport.frames} FRAMES RE-HASHED
									{:else if verifyBusy}
										RE-HASHING STRATA SEGMENTS &amp; SEALED ED25519 TRAILERS...
									{:else}
										LIVE STRATA MERKLE &amp; PRECEDENT RECEIPT AUDITOR
									{/if}
								</div>
							</div>
							<div class="v-deck-btns">
								<button
									type="button"
									class="v-btn-tactical"
									onclick={() => void runStrataVerification()}
									disabled={verifyBusy}
								>
									{verifyBusy ? 'VERIFYING...' : 'RE-VERIFY WHOLE STRATA LOG'}
								</button>
								<button type="button" class="v-btn-tactical" onclick={copyVerifyCli}>
									COPY OFFLINE VERIFY CLI
								</button>
							</div>
						</div>

						<div class="v-proof-grid">
							<div class="v-proof-plate">
								<div class="v-eyebrow">STRATA LOG HEAD SEQUENCE</div>
								<div class="v-caliper-kpi">#{strataVerifyReport?.headSeq ?? strata.headSeq}</div>
								<div class="v-proof-kv">
									<span>SEGMENTS SCANNED</span>
									<strong>{strataVerifyReport?.segments ?? '--'}</strong>
								</div>
								<div class="v-proof-kv">
									<span>SEALED ED25519 TRAILERS</span>
									<strong>{strataVerifyReport?.sealedSegments ?? '--'}</strong>
								</div>
								<div class="v-proof-kv">
									<span>FRAMES RE-HASHED</span>
									<strong>{strataVerifyReport?.frames ?? '--'}</strong>
								</div>
							</div>

							<div class="v-proof-plate">
								<div class="v-eyebrow">CRYPTOGRAPHIC DIGESTS (BLAKE3)</div>
								<div class="v-digest-block">
									<span>HEAD FRAME HASH</span>
									<code>
										{isNonZeroHexDigest(strata.headFrameHash) ? strata.headFrameHash : '--'}
									</code>
								</div>
								<div class="v-digest-block">
									<span>PREV SEGMENT HASH</span>
									<code>
										{isNonZeroHexDigest(strata.prevSegmentHash) ? strata.prevSegmentHash : '--'}
									</code>
								</div>
								<div class="v-digest-block">
									<span>MESH PROVENANCE DIGEST</span>
									<code>{isNonZeroHexDigest(strata.meshDigest) ? strata.meshDigest : '--'}</code>
								</div>
							</div>

							<div class="v-proof-plate v-col-span-2">
								<div class="v-eyebrow">CONNECT PROOF HEADER &amp; PRECEDENT CHAIN</div>
								<code class="v-proof-line">
									{strataVerifyReport?.proofHeader ??
										strata.proofHeader ??
										'No active Strata proof header (daemon offline or empty store).'}
								</code>
								{#if operatorChain}
									<div class="v-chain-row">
										<span>PRECEDENT CHAIN STATUS: <strong>{operatorChain.status ?? 'OK'}</strong></span>
										<span>RECEIPTS CHECKED: <strong>{operatorChain.receipts_checked ?? 0}</strong></span>
										<span>CHAIN BREAKS: <strong>{operatorChain.breaks_total ?? 0}</strong></span>
									</div>
								{/if}
							</div>
						</div>
					</div>
				{/if}
			</div>

			<!-- DOCKED BOTTOM TACTICAL STREAM: LIVE PRE-EXECUTION INTERCEPTS & COMMITS -->
			{#if activeSector !== 'topology'}
				<div class="v-stream-dock">
					<div class="v-stream-toolbar">
						<div class="v-filter-blades">
							{#each ['ALL', 'BLOCK', 'PASS', 'RSB', 'COMMIT', 'PASSPORT'] as const as f (f)}
								<button
									type="button"
									class="v-filter-blade"
									data-active={streamFilter === f ? 'true' : 'false'}
									data-danger={f === 'BLOCK' ? 'true' : 'false'}
									onclick={() => (streamFilter = f)}
								>
									{f}
								</button>
							{/each}
						</div>

						<input
							bind:value={streamSearch}
							type="text"
							placeholder="FILTER COMMANDS, PATHS, RULE IDs..."
							class="v-stream-search"
						/>
					</div>

					<div class="v-stream-rows">
						{#if filteredEvents.length === 0}
							<div class="v-stream-empty">
								0 LIVE EVENTS MATCHING FILTER · WAITING FOR VESTIGE-HOOK OR MCP TRAFFIC
							</div>
						{:else}
							{#each filteredEvents as ev (ev.uid)}
								{@const isBlocked = ev.badge === 'BLOCK'}
								{@const isCommit = ev.badge === 'COMMIT'}
								{@const activeRow = selectedEvent?.uid === ev.uid}
								<button
									type="button"
									class="v-stream-row"
									class:v-hazard-blocked={isBlocked}
									data-selected={activeRow ? 'true' : 'false'}
									onclick={() => void inspectTelemetryEvent(ev)}
								>
									<!-- Geometric Status Primitive (Zero Circles) -->
									<span class="v-row-glyph">
										{#if isBlocked}
											<svg width="13" height="13" viewBox="0 0 12 12" aria-hidden="true">
												<polygon
													points="6,0.75 11.25,6 6,11.25 0.75,6"
													fill="none"
													stroke="#FF3B38"
													stroke-width="1.3"
												/>
												<path
													d="M 3.6 3.6 L 8.4 8.4 M 8.4 3.6 L 3.6 8.4"
													stroke="#FF3B38"
													stroke-width="1.1"
												/>
											</svg>
										{:else if isCommit}
											<span class="v-hex-marker"></span>
										{:else}
											<span class="v-row-diamond" data-tone={ev.tone}></span>
										{/if}
									</span>

									<span class="v-row-badge" data-tone={ev.tone}>{ev.badge}</span>
									<span class="v-row-runtime">{ev.runtime}</span>
									<span class="v-row-tool">{ev.tool}</span>
									<span class="v-row-target">{ev.target}</span>

									{#if ev.ruleId}
										<span class="v-row-rule">
											{ev.ruleId}{ev.owaspAsi ? ` · ${ev.owaspAsi}` : ''}
										</span>
									{/if}

									<span class="v-row-lat">
										{ev.latencyUs ? `${ev.latencyUs}µs` : ''}
									</span>
									<span class="v-row-age">{formatAge(ev.timestampMs)} AGO</span>
								</button>
							{/each}
						{/if}
					</div>
				</div>
			{/if}
		</section>

		<!-- RIGHT TACTICAL BLADE INSPECTOR: INTERCEPT PAYLOAD, STRATA CRYSTAL & PROOF -->
		<aside class="v-right-rail">
			<div class="v-panel-hull v-flex-fill">
				<div class="v-panel-surface v-inspector-surface">
					<!-- Interlocking Slanted Sub-Tab Blades -->
					<div class="v-insp-tabs">
						<button
							type="button"
							class="v-insp-tab"
							data-active={inspectorTab === 'intercept'}
							onclick={() => (inspectorTab = 'intercept')}
						>
							INTERCEPT
						</button>
						<button
							type="button"
							class="v-insp-tab"
							data-active={inspectorTab === 'strata'}
							onclick={() => (inspectorTab = 'strata')}
						>
							STRATA NODE
						</button>
						<button
							type="button"
							class="v-insp-tab"
							data-active={inspectorTab === 'proof'}
							onclick={() => {
								inspectorTab = 'proof';
								if (!strataVerifyReport) void runStrataVerification();
							}}
						>
							PROOF
						</button>
					</div>

					<div class="v-insp-body">
						{#if inspectorTab === 'intercept'}
							{#if selectedEvent}
								<div
									class="v-insp-verdict-banner"
									class:v-hazard-blocked={selectedEvent.badge === 'BLOCK'}
									data-tone={selectedEvent.tone}
								>
									<div class="v-eyebrow">VERDICT // {selectedEvent.kindName}</div>
									<div class="v-verdict-headline">
										<span>{selectedEvent.badge}</span>
										<span>{selectedEvent.latencyUs ? `${selectedEvent.latencyUs} µs` : ''}</span>
									</div>
								</div>

								<div class="v-kv-list">
									<div class="v-kv-row">
										<span>AGENT HOST</span>
										<strong>{selectedEvent.runtime || '--'}</strong>
									</div>
									<div class="v-kv-row">
										<span>TOOL</span>
										<strong>{selectedEvent.tool || '--'}</strong>
									</div>
									{#if selectedEvent.ruleId}
										<div class="v-kv-row">
											<span>FIRING RULE</span>
											<strong class="v-cnt-danger">
												{selectedEvent.ruleId}
												{selectedEvent.owaspAsi ? ` (${selectedEvent.owaspAsi})` : ''}
											</strong>
										</div>
									{/if}
									{#if selectedEvent.sessionKey}
										<div class="v-kv-row">
											<span>SESSION TRACK</span>
											<strong>{selectedEvent.sessionKey}</strong>
										</div>
									{/if}
								</div>

								<div class="v-code-section">
									<div class="v-eyebrow">INTERCEPTED TARGET / COMMAND</div>
									<pre class="v-code-plate">{selectedEvent.target || selectedEvent.detail}</pre>
								</div>

								{#if selectedEvent.stdoutSlice || lastPtySlice}
									<div class="v-code-section">
										<div class="v-eyebrow">POST-TOOL STDOUT / STDERR SLICE</div>
										<pre class="v-code-plate">{selectedEvent.stdoutSlice || lastPtySlice}</pre>
									</div>
								{/if}

								{#if selectedEvent.receiptDigest}
									<div class="v-code-section">
										<div class="v-eyebrow">GATE RECEIPT DIGEST</div>
										<code class="v-digest-inline">{selectedEvent.receiptDigest}</code>
										<button type="button" class="v-btn-tactical v-mt-sm" onclick={copyVerifyCli}>
											COPY VESTIGE-VERIFY-PROOF CMD
										</button>
									</div>
								{/if}

								{#if selectedReceiptJson}
									<div class="v-code-section">
										<div class="v-eyebrow">PERSISTED RECEIPT ENVELOPE</div>
										<pre class="v-code-plate">{JSON.stringify(selectedReceiptJson, null, 2)}</pre>
									</div>
								{/if}
							{:else}
								<div class="v-empty-callout">
									<div class="v-empty-title">NO INTERCEPT SELECTED</div>
									<div class="v-empty-copy">
										Trigger a tool call through <code>vestige-hook</code> or click any row in the live
										intercept stream to inspect its command, firing rule, and receipt digest.
									</div>
								</div>
							{/if}
						{:else if inspectorTab === 'strata'}
							{@const mem = selectedMemoryDetail ?? selectedBootstrapNode}
							{#if mem}
								<div class="v-node-header">
									<span class="v-vc-type">{mem.nodeType}</span>
									<span class="v-vc-id">{mem.id}</span>
								</div>

								<div class="v-code-section">
									<div class="v-eyebrow">STRATA MEMORY CONTENT</div>
									<div class="v-memory-prose">{mem.content}</div>
								</div>

								<!-- FSRS-7 Dual-Stability Linear Vernier Bars -->
								<div class="v-fsrs-bars">
									<div class="v-bar-row">
										<div class="v-bar-lbl">
											<span>FSRS-7 RETENTION</span>
											<strong>
												{Math.round(
													(('retentionStrength' in mem ? mem.retentionStrength : mem.retention) ||
														0) * 100
												)}%
											</strong>
										</div>
										<div class="v-bar-track">
											<div
												class="v-bar-fill-mint"
												style="width: {Math.min(
													100,
													Math.round(
														(('retentionStrength' in mem ? mem.retentionStrength : mem.retention) ||
															0) * 100
													)
												)}%;"
											></div>
										</div>
									</div>

									<div class="v-bar-row">
										<div class="v-bar-lbl">
											<span>STORAGE STABILITY</span>
											<strong>{mem.storageStrength.toFixed(2)}</strong>
										</div>
										<div class="v-bar-track">
											<div
												class="v-bar-fill-cyan"
												style="width: {Math.min(100, Math.round(mem.storageStrength * 12))}%;"
											></div>
										</div>
									</div>
								</div>

								{#if mem.tags && mem.tags.length > 0}
									<div class="v-tag-row">
										{#each mem.tags as t (t)}
											<span class="v-tag-blade">{t}</span>
										{/each}
									</div>
								{/if}

								<div class="v-action-row">
									<button
										type="button"
										class="v-btn-tactical"
										disabled={memoryActionBusy}
										onclick={() => void handleMemoryMutation('promote')}
									>
										PROMOTE
									</button>
									<button
										type="button"
										class="v-btn-tactical"
										disabled={memoryActionBusy}
										onclick={() => void handleMemoryMutation('demote')}
									>
										DEMOTE
									</button>
									<button
										type="button"
										class="v-btn-tactical"
										disabled={memoryActionBusy}
										onclick={() => void handleMemoryMutation('suppress')}
									>
										SUPPRESS
									</button>
								</div>

								{#if selectedMemoryAudit.length > 0}
									<div class="v-code-section">
										<div class="v-eyebrow">CAUSAL AUDIT LOG ({selectedMemoryAudit.length})</div>
										{#each selectedMemoryAudit.slice(0, 6) as a, i (`${a.timestamp}-${i}`)}
											<div class="v-audit-item">
												<span>{a.action}</span>
												<span>{a.reason}</span>
											</div>
										{/each}
									</div>
								{/if}
							{:else}
								<div class="v-empty-callout">
									<div class="v-empty-title">NO STRATA CRYSTAL LOCKED</div>
									<div class="v-empty-copy">
										Click any 3D polyhedral crystal in the WebGPU viewport or run a causal recall
										probe with <code>/</code> to inspect its FSRS-7 stability and bitemporal audit log.
									</div>
								</div>
							{/if}
						{:else}
							<!-- PROOF TAB -->
							<div class="v-kv-list">
								<div class="v-kv-row">
									<span>STRATA BACKEND</span>
									<strong class="v-cnt-mint">{strata.isStrata ? 'ACTIVE LOG' : 'OFFLINE'}</strong>
								</div>
								<div class="v-kv-row">
									<span>HEAD SEQUENCE</span>
									<strong>#{strata.headSeq}</strong>
								</div>
								<div class="v-kv-row">
									<span>CHECKPOINTS</span>
									<strong>{strata.checkpointCount}</strong>
								</div>
								{#if strataVerifyReport}
									<div class="v-kv-row">
										<span>WHOLE-LOG VERIFY</span>
										<strong class={strataVerifyReport.verified ? 'v-cnt-mint' : 'v-cnt-danger'}>
											{strataVerifyReport.verified
												? `PASS (${strataVerifyReport.frames} FRAMES)`
												: 'FAILED'}
										</strong>
									</div>
								{/if}
							</div>

							<div class="v-code-section">
								<div class="v-eyebrow">BLAKE3 HEAD FRAME HASH</div>
								<code class="v-digest-inline">
									{isNonZeroHexDigest(strata.headFrameHash) ? strata.headFrameHash : '--'}
								</code>
							</div>

							<div class="v-code-section">
								<div class="v-eyebrow">MESH PROVENANCE DIGEST</div>
								<code class="v-digest-inline">
									{isNonZeroHexDigest(strata.meshDigest) ? strata.meshDigest : '--'}
								</code>
							</div>

							<div class="v-action-row">
								<button
									type="button"
									class="v-btn-tactical"
									disabled={verifyBusy}
									onclick={() => void runStrataVerification()}
								>
									{verifyBusy ? 'VERIFYING...' : 'VERIFY LOG'}
								</button>
								<button type="button" class="v-btn-tactical" onclick={copyVerifyCli}>
									COPY CLI PROOF
								</button>
							</div>
						{/if}
					</div>
				</div>
			</div>
		</aside>
	</div>
</div>

<style>
	/* Strict Zero-Radius, Zero-Shadow Tactical Avionics Law */
	.v-chassis,
	.v-chassis *,
	.v-chassis *::before,
	.v-chassis *::after {
		border-radius: 0 !important;
		box-shadow: none !important;
		box-sizing: border-box;
	}

	.v-chassis {
		position: relative;
		display: flex;
		flex-direction: column;
		width: 100%;
		height: 100dvh;
		overflow: hidden;
		background: #020407;
		color: #f2f5f8;
		font-family: 'Inter Tight', system-ui, sans-serif;
		user-select: none;
	}

	.v-eyebrow {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		font-weight: 600;
		letter-spacing: 0.14em;
		text-transform: uppercase;
		color: #cfd8e3;
	}

	.v-telemetry-val {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		font-variant-numeric: tabular-nums;
		color: #f2f5f8;
	}

	.v-telemetry-val[data-alert='true'] {
		color: #ffd6d6;
	}

	.v-sep {
		color: #3a516e;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
	}

	/* =========================================================================
	   TOP AUTHORITY SPINE
	   ========================================================================= */
	.v-top-spine {
		position: relative;
		z-index: 60;
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		height: 44px;
		padding: 0 14px;
		background: #06090e;
		border-bottom: 1px solid #223042;
	}

	.v-brand-cluster {
		display: flex;
		align-items: center;
		gap: 12px;
		min-width: 0;
	}

	.v-brand-link {
		display: inline-flex;
		align-items: center;
		gap: 8px;
		text-decoration: none;
		color: #f2f5f8;
	}

	.v-brand-title {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 12.5px;
		font-weight: 700;
		letter-spacing: 0.22em;
	}

	.v-brand-sub {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		letter-spacing: 0.16em;
		color: #dff140;
		padding: 2px 7px;
		background: #0e151f;
		clip-path: polygon(6px 0, 100% 0, calc(100% - 6px) 100%, 0 100%);
	}

	.v-daemon-status {
		display: inline-flex;
		align-items: center;
		gap: 7px;
		height: 26px;
		padding: 0 12px;
		background: #0a0f16;
		border-left: 2px solid #ff3b38;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		letter-spacing: 0.1em;
		color: #ffd6d6;
		clip-path: polygon(7px 0, 100% 0, calc(100% - 7px) 100%, 0 100%);
	}

	.v-daemon-status[data-online='true'] {
		border-left-color: #00e68a;
		color: #47ffb2;
	}

	.v-diamond-indicator {
		width: 8px;
		height: 8px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-diamond-sm {
		width: 6px;
		height: 6px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-hex-marker {
		display: inline-block;
		width: 10px;
		height: 9px;
		flex-shrink: 0;
		background: #47ffb2;
		clip-path: polygon(25% 0%, 75% 0%, 100% 50%, 75% 100%, 25% 100%, 0% 50%);
	}

	.v-head-blade {
		display: none;
		align-items: center;
		gap: 8px;
		height: 28px;
		padding: 0 14px;
		border: 0;
		background: #0a0f16;
		color: #f2f5f8;
		cursor: pointer;
		clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%);
	}

	@media (min-width: 1120px) {
		.v-head-blade {
			display: inline-flex;
		}
	}

	.v-head-blade:hover {
		background: #131d2b;
	}

	.v-hash-val {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		color: #66eaff;
		font-variant-numeric: tabular-nums;
	}

	.v-top-controls {
		display: flex;
		align-items: center;
		gap: 8px;
	}

	/* 8-Vertex Double-Notched Tactical Trigger */
	.v-btn-tactical {
		display: inline-flex;
		align-items: center;
		gap: 7px;
		height: 30px;
		padding: 0 14px;
		border: 0;
		background: #0e151f;
		color: #f2f5f8;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		font-weight: 600;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		clip-path: polygon(
			8px 0,
			calc(100% - 4px) 0,
			100% 4px,
			100% calc(100% - 8px),
			calc(100% - 8px) 100%,
			4px 100%,
			0 calc(100% - 4px),
			0 8px
		);
		transition:
			background 90ms cubic-bezier(0.4, 1, 0.75, 0.9),
			color 90ms cubic-bezier(0.4, 1, 0.75, 0.9);
	}

	.v-btn-tactical:hover,
	.v-btn-tactical[data-active='true'] {
		background: #dff140;
		color: #020407;
	}

	.v-btn-tactical:disabled {
		opacity: 0.45;
		cursor: not-allowed;
	}

	/* =========================================================================
	   INTERLOCKING AXIAL VERNIER SECTOR BLADE TRACK
	   ========================================================================= */
	.v-vernier-blade-track {
		position: relative;
		z-index: 40;
		display: flex;
		align-items: stretch;
		height: 34px;
		padding-left: 14px;
		background: #020407;
		border-bottom: 1px solid #223042;
		overflow-x: auto;
	}

	.v-sector-blade {
		position: relative;
		display: inline-flex;
		align-items: center;
		gap: 9px;
		padding: 0 16px;
		margin-left: -10px;
		border: 0;
		background: #06090e;
		color: #cfd8e3;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		white-space: nowrap;
		clip-path: polygon(13px 0, 100% 0, calc(100% - 13px) 100%, 0 100%);
		transition:
			background 90ms cubic-bezier(0.4, 1, 0.75, 0.9),
			color 90ms cubic-bezier(0.4, 1, 0.75, 0.9);
	}

	.v-sector-blade:first-child {
		margin-left: 0;
	}

	.v-sector-blade:hover {
		background: #0c131d;
		color: #f2f5f8;
	}

	.v-sector-blade[data-active='true'] {
		z-index: 2;
		background: #0e151f;
		color: #dff140;
	}

	.v-sector-blade[data-active='true']::after {
		content: '';
		position: absolute;
		left: 13px;
		right: 13px;
		bottom: 0;
		height: 3px;
		background: repeating-linear-gradient(
			90deg,
			#dff140 0px,
			#dff140 1.5px,
			transparent 1.5px,
			transparent 5px
		);
	}

	.v-blade-idx {
		font-size: 9.5px;
		opacity: 0.7;
	}

	.v-blade-name {
		font-size: 11px;
		font-weight: 600;
		letter-spacing: 0.08em;
	}

	.v-blade-metric {
		font-size: 10px;
		color: #66eaff;
		font-variant-numeric: tabular-nums;
	}

	.v-blade-metric[data-alert='true'] {
		color: #ffd6d6;
	}

	.v-track-tail {
		margin-left: auto;
		white-space: nowrap;
		flex-shrink: 0;
		display: none;
		align-items: center;
		gap: 8px;
		padding: 0 14px;
	}

	@media (min-width: 1200px) {
		.v-track-tail {
			display: flex;
		}
	}

	.v-engine-tag {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #47ffb2;
		letter-spacing: 0.08em;
	}

	/* =========================================================================
	   4-ZONE WORKSPACE LAYOUT
	   ========================================================================= */
	.v-workspace {
		flex: 1;
		min-height: 0;
		display: grid;
		grid-template-columns: 272px minmax(0, 1fr) 344px;
		gap: 6px;
		padding: 6px;
		background: #020407;
	}

	@media (max-width: 1100px) {
		.v-workspace {
			grid-template-columns: minmax(0, 1fr);
		}
		.v-left-rail,
		.v-right-rail {
			display: none;
		}
	}

	.v-left-rail,
	.v-right-rail {
		display: flex;
		flex-direction: column;
		gap: 6px;
		min-height: 0;
	}

	.v-flex-fill {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
	}

	/* Asymmetric 6-Vertex Chamfered Double-Hull Panel */
	.v-panel-hull {
		padding: 1px;
		background: #223042;
		clip-path: polygon(
			12px 0,
			100% 0,
			100% calc(100% - 16px),
			calc(100% - 16px) 100%,
			0 100%,
			0 12px
		);
	}

	.v-panel-surface {
		background: #06090e;
		padding: 11px 12px;
		clip-path: polygon(
			12px 0,
			100% 0,
			100% calc(100% - 16px),
			calc(100% - 16px) 100%,
			0 100%,
			0 12px
		);
	}

	.v-scroll-y {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
	}

	.v-panel-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		margin-bottom: 8px;
	}

	.v-sla-cap {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		color: #47ffb2;
	}

	.v-caliper-readout-row {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		margin-bottom: 6px;
	}

	.v-caliper-kpi {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 27px;
		font-weight: 300;
		letter-spacing: -0.03em;
		font-variant-numeric: tabular-nums;
		color: #f2f5f8;
	}

	.v-unit {
		margin-left: 4px;
		font-size: 11px;
		font-weight: 500;
		color: #cfd8e3;
	}

	.v-percentile-stack {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #cfd8e3;
		text-align: right;
		font-variant-numeric: tabular-nums;
	}

	.v-percentile-stack span {
		color: #66eaff;
	}

	.v-spark-frame {
		height: 36px;
		padding: 1px 4px;
		background: #0a0f16;
		border: 1px solid #182332;
		margin-bottom: 8px;
		display: flex;
		align-items: center;
		justify-content: center;
	}

	.v-idle-spark {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		letter-spacing: 0.1em;
		color: #cfd8e3;
	}

	.v-counter-grid {
		display: grid;
		grid-template-columns: repeat(4, 1fr);
		gap: 4px;
	}

	.v-counter-cell {
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: 5px 6px;
		background: #0a0f16;
		border-left: 2px solid #223042;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 13px;
		font-variant-numeric: tabular-nums;
	}

	.v-counter-cell[data-danger='true'] {
		border-left-color: #ff3b38;
	}

	.v-cnt-mint {
		color: #47ffb2;
	}
	.v-cnt-danger {
		color: #ffd6d6;
	}
	.v-cnt-cyan {
		color: #66eaff;
	}
	.v-cnt-volt {
		color: #dff140;
	}

	.v-track-list {
		display: flex;
		flex-direction: column;
		gap: 5px;
	}

	.v-session-blade {
		width: 100%;
		text-align: left;
		padding: 7px 10px;
		border: 0;
		border-left: 2px solid #00c8f0;
		background: #0a0f16;
		color: #dde4ed;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
	}

	.v-session-blade[data-has-block='true'] {
		border-left-color: #ff3b38;
	}

	.v-session-blade[data-locked='true'],
	.v-session-blade:hover {
		background: #131e2c;
		border-left-color: #dff140;
	}

	.v-sess-top,
	.v-sess-mid,
	.v-sess-bot {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 6px;
	}

	.v-sess-name {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: 11px;
		font-weight: 600;
		color: #f2f5f8;
	}

	.v-volt-prick {
		width: 6px;
		height: 6px;
		background: #dff140;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-sess-age {
		font-size: 9.5px;
		color: #cfd8e3;
		font-variant-numeric: tabular-nums;
	}

	.v-sess-mid {
		margin-top: 3px;
		font-size: 10px;
		color: #66eaff;
	}

	.v-sess-bot {
		margin-top: 3px;
		font-size: 9.5px;
	}

	.v-passport-blade {
		padding: 6px 9px;
		background: #0a0f16;
		border-left: 2px solid #a855f7;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
	}

	.v-pp-tag {
		font-size: 10px;
		font-weight: 700;
		color: #dff140;
	}

	/* =========================================================================
	   CENTER 3D WEBGPU STAGE & VERNIER CALIPER RAILS
	   ========================================================================= */
	.v-center-col {
		display: flex;
		flex-direction: column;
		gap: 6px;
		min-width: 0;
		min-height: 0;
	}

	.v-stage-wrap {
		position: relative;
		flex: 1 1 58%;
		min-height: 260px;
		background: #020407;
		border: 1px solid #223042;
		overflow: hidden;
	}

	.v-stage-wrap[data-expanded='true'] {
		flex: 1 1 100%;
	}

	.v-webgpu-canvas {
		display: block;
		width: 100%;
		height: 100%;
		cursor: crosshair;
	}

	.v-vernier-rail {
		position: absolute;
		top: 0;
		bottom: 0;
		width: 5px;
		z-index: 18;
		pointer-events: none;
		background: repeating-linear-gradient(
			180deg,
			#3a516e 0px,
			#3a516e 1px,
			transparent 1px,
			transparent 8px
		);
		transition: background-color 110ms ease-out;
	}

	.v-vernier-left {
		left: 0;
	}
	.v-vernier-right {
		right: 0;
	}

	.v-chassis[data-rail-flash='block'] .v-vernier-rail {
		background-color: #ff3b38;
	}
	.v-chassis[data-rail-flash='commit'] .v-vernier-rail {
		background-color: #00e68a;
	}
	.v-chassis[data-rail-flash='rsb'] .v-vernier-rail {
		background-color: #00c8f0;
	}

	.v-probe-bar {
		position: absolute;
		top: 10px;
		left: 14px;
		z-index: 22;
		display: flex;
		align-items: center;
		gap: 6px;
		height: 30px;
		padding: 0 8px 0 10px;
		background: rgba(10, 15, 22, 0.92);
		border: 1px solid #223042;
		clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%);
	}

	.v-probe-key {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		font-weight: 700;
		color: #dff140;
	}

	.v-probe-input {
		width: 176px;
		background: transparent;
		border: 0;
		outline: none;
		color: #f2f5f8;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
	}

	.v-probe-btn {
		height: 22px;
		padding: 0 10px;
		border: 0;
		background: #0e151f;
		color: #66eaff;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		font-weight: 600;
		letter-spacing: 0.1em;
		clip-path: polygon(5px 0, 100% 0, calc(100% - 5px) 100%, 0 100%);
	}

	.v-probe-btn:hover {
		background: #dff140;
		color: #020407;
	}

	.v-probe-stat {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		color: #47ffb2;
	}

	.v-stage-legend {
		position: absolute;
		top: 10px;
		right: 14px;
		z-index: 22;
		display: none;
		align-items: center;
		gap: 10px;
		height: 28px;
		padding: 0 12px;
		background: rgba(10, 15, 22, 0.88);
		border: 1px solid #223042;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		color: #cfd8e3;
		clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%);
	}

	@media (min-width: 1280px) {
		.v-stage-legend {
			display: flex;
		}
	}

	.v-leg-item {
		display: inline-flex;
		align-items: center;
		gap: 5px;
	}

	.v-leg-amber,
	.v-leg-cyan,
	.v-leg-danger {
		display: inline-block;
		width: 7px;
		height: 7px;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-leg-amber {
		background: #ffd166;
	}
	.v-leg-cyan {
		background: #66eaff;
	}
	.v-leg-danger {
		background: #ff3b38;
	}

	.v-stage-reset {
		border: 0;
		background: #131d2b;
		color: #dff140;
		padding: 3px 8px;
		cursor: pointer;
		font-family: inherit;
		font-size: 9.5px;
	}

	.v-stage-zero-placard {
		position: absolute;
		left: 50%;
		bottom: 16px;
		transform: translateX(-50%);
		z-index: 16;
		padding: 8px 18px;
		background: rgba(6, 9, 14, 0.9);
		border: 1px solid #223042;
		text-align: center;
		pointer-events: none;
		clip-path: polygon(10px 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
	}

	.v-zero-eyebrow {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		letter-spacing: 0.14em;
		color: #66eaff;
	}

	.v-zero-sub {
		margin-top: 3px;
		font-size: 11.5px;
		color: #dde4ed;
	}

	.v-scrubber-bar {
		position: absolute;
		left: 14px;
		right: 14px;
		bottom: 10px;
		z-index: 22;
		display: flex;
		align-items: center;
		gap: 10px;
		height: 28px;
		padding: 0 12px;
		background: rgba(6, 9, 14, 0.92);
		border: 1px solid #223042;
		clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%);
	}

	.v-scrub-range {
		flex: 1;
		-webkit-appearance: none;
		appearance: none;
		height: 4px;
		background: #182332;
		outline: none;
		cursor: pointer;
	}
	.v-scrub-range::-webkit-slider-thumb {
		-webkit-appearance: none;
		appearance: none;
		width: 12px;
		height: 12px;
		background: #dff140;
		border: 0;
		cursor: pointer;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}
	.v-scrub-range::-moz-range-thumb {
		width: 12px;
		height: 12px;
		background: #dff140;
		border: 0;
		cursor: pointer;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-resume-btn {
		border: 0;
		background: #dff140;
		color: #020407;
		padding: 2px 9px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		font-weight: 700;
		cursor: pointer;
	}

	/* =========================================================================
	   SECTOR 03 & 04 OVERLAY DECKS
	   ========================================================================= */
	.v-sector-deck {
		position: absolute;
		inset: 0;
		z-index: 30;
		display: flex;
		flex-direction: column;
		padding: 16px 20px;
		background: rgba(4, 7, 12, 0.93);
		overflow-y: auto;
	}

	.v-deck-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		padding-bottom: 12px;
		border-bottom: 1px solid #223042;
		margin-bottom: 14px;
	}

	.v-deck-title {
		margin-top: 4px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 14px;
		font-weight: 600;
		color: #dff140;
	}

	.v-deck-btns {
		display: flex;
		gap: 8px;
	}

	.v-vault-columns {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 14px;
	}

	.v-vault-col {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.v-vault-card {
		width: 100%;
		text-align: left;
		padding: 9px 12px;
		border: 1px solid #223042;
		border-left: 2px solid #00c8f0;
		background: #0a0f16;
		color: #f2f5f8;
		cursor: pointer;
		clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
	}

	.v-vault-card[data-selected='true'],
	.v-vault-card:hover {
		border-color: #dff140;
		background: #101926;
	}

	.v-vc-top {
		display: flex;
		justify-content: space-between;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #66eaff;
		margin-bottom: 4px;
	}

	.v-vc-type {
		text-transform: uppercase;
		color: #dff140;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
	}

	.v-vc-ret {
		color: #47ffb2;
	}

	.v-vc-body {
		font-size: 12.5px;
		color: #f2f5f8;
		line-height: 1.35;
	}

	.v-vc-id {
		margin-top: 3px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		color: #cfd8e3;
	}

	.v-pr-actions {
		display: flex;
		gap: 8px;
		margin-top: 8px;
	}

	.v-proof-grid {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 12px;
	}

	.v-proof-plate {
		padding: 12px 14px;
		background: #0a0f16;
		border: 1px solid #223042;
		clip-path: polygon(10px 0, 100% 0, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%, 0 10px);
	}

	.v-col-span-2 {
		grid-column: span 2;
	}

	.v-proof-kv {
		display: flex;
		justify-content: space-between;
		margin-top: 6px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		color: #cfd8e3;
	}

	.v-proof-kv strong {
		color: #47ffb2;
	}

	.v-digest-block {
		margin-top: 8px;
		display: flex;
		flex-direction: column;
		gap: 2px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #cfd8e3;
	}

	.v-digest-block code {
		color: #66eaff;
		word-break: break-all;
		font-size: 11px;
	}

	.v-proof-line {
		display: block;
		margin-top: 6px;
		padding: 8px 10px;
		background: #06090e;
		border-left: 2px solid #00e68a;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		color: #47ffb2;
		word-break: break-all;
	}

	.v-chain-row {
		margin-top: 8px;
		display: flex;
		gap: 18px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		color: #cfd8e3;
	}

	/* =========================================================================
	   DOCKED TACTICAL INTERCEPT STREAM & -45DEG HAZARD HATCHING
	   ========================================================================= */
	.v-stream-dock {
		flex: 0 0 39%;
		min-height: 170px;
		display: flex;
		flex-direction: column;
		background: #06090e;
		border: 1px solid #223042;
		clip-path: polygon(10px 0, 100% 0, 100% 100%, 0 100%, 0 10px);
	}

	.v-stream-toolbar {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		padding: 5px 10px;
		background: #0a0f16;
		border-bottom: 1px solid #223042;
	}

	.v-filter-blades {
		display: flex;
		align-items: center;
		gap: 3px;
	}

	.v-filter-blade {
		height: 23px;
		padding: 0 12px;
		border: 0;
		background: #0e151f;
		color: #cfd8e3;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		font-weight: 600;
		letter-spacing: 0.1em;
		clip-path: polygon(6px 0, 100% 0, calc(100% - 6px) 100%, 0 100%);
	}

	.v-filter-blade[data-active='true'] {
		background: #dff140;
		color: #020407;
	}

	.v-filter-blade[data-danger='true'][data-active='true'] {
		background: #ff3b38;
		color: #f2f5f8;
	}

	.v-stream-search {
		width: 240px;
		height: 23px;
		padding: 0 8px;
		background: #020407;
		border: 1px solid #223042;
		outline: none;
		color: #f2f5f8;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
	}

	.v-stream-rows {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
	}

	.v-stream-empty {
		padding: 24px 16px;
		text-align: center;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		letter-spacing: 0.1em;
		color: #cfd8e3;
	}

	.v-stream-row {
		display: grid;
		grid-template-columns: 18px 68px 112px 92px minmax(0, 1fr) auto 58px 72px;
		align-items: center;
		gap: 8px;
		width: 100%;
		min-height: 29px;
		padding: 4px 10px;
		border: 0;
		border-bottom: 1px solid #121b27;
		background: #06090e;
		color: #dde4ed;
		text-align: left;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		font-variant-numeric: tabular-nums;
	}

	.v-stream-row:hover,
	.v-stream-row[data-selected='true'] {
		background-color: #101926;
		outline: 1px solid #dff140;
		outline-offset: -1px;
	}

	/* -45deg Tactical Hazard Hatching for Blocked Executions */
	.v-hazard-blocked {
		background-color: #0d0a0e !important;
		background-image: repeating-linear-gradient(
			-45deg,
			rgba(255, 59, 56, 0.2) 0px,
			rgba(255, 59, 56, 0.2) 6px,
			transparent 6px,
			transparent 12px
		) !important;
	}

	.v-row-glyph {
		display: inline-flex;
		align-items: center;
		justify-content: center;
	}

	.v-row-diamond {
		width: 7px;
		height: 7px;
		background: #66eaff;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-row-diamond[data-tone='emerald'] {
		background: #47ffb2;
	}
	.v-row-diamond[data-tone='amber'] {
		background: #ffd166;
	}
	.v-row-diamond[data-tone='violet'] {
		background: #c084fc;
	}

	.v-row-badge {
		font-size: 10px;
		font-weight: 700;
		letter-spacing: 0.08em;
		color: #66eaff;
	}

	.v-row-badge[data-tone='rose'] {
		color: #ffd6d6;
	}
	.v-row-badge[data-tone='emerald'] {
		color: #47ffb2;
	}
	.v-row-badge[data-tone='amber'] {
		color: #ffd166;
	}
	.v-row-badge[data-tone='violet'] {
		color: #e9d5ff;
	}

	.v-row-runtime {
		color: #f2f5f8;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-row-tool {
		color: #66eaff;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-row-target {
		color: #dde4ed;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-row-rule {
		padding: 1px 6px;
		background: rgba(255, 59, 56, 0.22);
		border-left: 2px solid #ff3b38;
		font-size: 9.5px;
		color: #ffd6d6;
		white-space: nowrap;
	}

	.v-row-lat {
		text-align: right;
		color: #dff140;
		font-size: 10.5px;
	}

	.v-row-age {
		text-align: right;
		color: #cfd8e3;
		font-size: 9.5px;
	}

	/* =========================================================================
	   RIGHT TACTICAL INSPECTOR DRAWER
	   ========================================================================= */
	.v-inspector-surface {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
		padding: 0;
	}

	.v-insp-tabs {
		display: flex;
		border-bottom: 1px solid #223042;
		background: #0a0f16;
	}

	.v-insp-tab {
		flex: 1;
		height: 32px;
		border: 0;
		background: transparent;
		color: #cfd8e3;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		font-weight: 600;
		letter-spacing: 0.1em;
		clip-path: polygon(7px 0, 100% 0, calc(100% - 7px) 100%, 0 100%);
	}

	.v-insp-tab[data-active='true'] {
		background: #0e151f;
		color: #dff140;
		border-bottom: 2px solid #dff140;
	}

	.v-insp-body {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		padding: 12px;
		display: flex;
		flex-direction: column;
		gap: 10px;
	}

	.v-insp-verdict-banner {
		padding: 8px 10px;
		background: #0a0f16;
		border-left: 3px solid #00e68a;
	}

	.v-insp-verdict-banner[data-tone='rose'] {
		border-left-color: #ff3b38;
	}

	.v-verdict-headline {
		margin-top: 3px;
		display: flex;
		justify-content: space-between;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 16px;
		font-weight: 700;
		color: #f2f5f8;
	}

	.v-kv-list {
		display: flex;
		flex-direction: column;
		gap: 5px;
	}

	.v-kv-row {
		display: flex;
		justify-content: space-between;
		gap: 8px;
		padding-bottom: 4px;
		border-bottom: 1px solid #141e2b;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		color: #cfd8e3;
	}

	.v-kv-row strong {
		color: #f2f5f8;
		text-align: right;
		word-break: break-all;
	}

	.v-code-section {
		display: flex;
		flex-direction: column;
		gap: 4px;
	}

	.v-code-plate {
		margin: 0;
		padding: 8px 10px;
		background: #0a0f16;
		border: 1px solid #1b2838;
		color: #dde4ed;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		line-height: 1.4;
		white-space: pre-wrap;
		word-break: break-all;
		user-select: text;
		max-height: 180px;
		overflow-y: auto;
	}

	.v-digest-inline {
		padding: 6px 8px;
		background: #0a0f16;
		border-left: 2px solid #00c8f0;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		color: #66eaff;
		word-break: break-all;
		user-select: text;
	}

	.v-node-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 8px;
	}

	.v-memory-prose {
		padding: 9px 10px;
		background: #0a0f16;
		border-left: 2px solid #47ffb2;
		font-size: 12.5px;
		line-height: 1.45;
		color: #f2f5f8;
		user-select: text;
	}

	.v-fsrs-bars {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.v-bar-row {
		display: flex;
		flex-direction: column;
		gap: 3px;
	}

	.v-bar-lbl {
		display: flex;
		justify-content: space-between;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #cfd8e3;
	}

	.v-bar-track {
		height: 6px;
		background: #0e151f;
		border: 1px solid #223042;
	}

	.v-bar-fill-mint {
		height: 100%;
		background: #00e68a;
	}

	.v-bar-fill-cyan {
		height: 100%;
		background: #00c8f0;
	}

	.v-tag-row {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}

	.v-tag-blade {
		padding: 2px 8px;
		background: #0e151f;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		color: #66eaff;
		clip-path: polygon(5px 0, 100% 0, calc(100% - 5px) 100%, 0 100%);
	}

	.v-action-row {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
	}

	.v-audit-item {
		display: flex;
		justify-content: space-between;
		gap: 8px;
		padding: 4px 6px;
		background: #0a0f16;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10px;
		color: #dde4ed;
	}

	.v-empty-callout {
		padding: 12px 10px;
		background: #0a0f16;
		border-left: 2px solid #3a516e;
	}

	.v-empty-title {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 10.5px;
		font-weight: 600;
		letter-spacing: 0.1em;
		color: #dff140;
		margin-bottom: 4px;
	}

	.v-empty-copy {
		font-size: 11.5px;
		line-height: 1.4;
		color: #dde4ed;
	}

	.v-empty-copy code {
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		color: #66eaff;
	}

	.v-muted-line {
		padding: 8px 6px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9.5px;
		letter-spacing: 0.1em;
		color: #cfd8e3;
	}

	.v-micro-clear {
		border: 0;
		background: #172334;
		color: #dff140;
		padding: 1px 6px;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 9px;
		cursor: pointer;
	}

	.v-mt {
		margin-top: 10px;
	}
	.v-mt-sm {
		margin-top: 6px;
	}
	.v-mb {
		margin-bottom: 4px;
	}
</style>
