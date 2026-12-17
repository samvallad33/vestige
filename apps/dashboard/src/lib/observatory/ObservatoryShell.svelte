<script lang="ts">
	import { goto } from '$app/navigation';
	import { base } from '$app/paths';
	import { onDestroy, onMount } from 'svelte';
	import {
		DEFAULT_COMMIT_PROOF_CLI,
		extractHeadline,
		fetchBlastRadius,
		fetchContradictions,
		fnv1a64Parts,
		normalizeNodeTypeLabel,
		recallStrata,
		rememberCorrectiveRule,
		resolveObservatoryWhy,
		shortDigest,
		smartMiddlePath,
		suppressStrataMemory,
		verifyStrataLog,
		walkCausalLineage,
		type ContradictionRecord,
		type DependentMemorySummary,
		type EnrichedStrataNode,
		type LocalWhyFallbackContext,
		type ObservatoryWhyResponse,
		type OperatorStopItem,
		type StrataBootstrapEdge,
		type StrataHeadSummary,
		type StrataVerifyResponse,
		type WhyInputItem,
		type WhyQueryParams
	} from '$lib/api/vestige-client';
	import {
		ObservatoryHost,
		type CausalBusEntity,
		type DecodedTelemetrySummary,
		type LiveAgentSession,
		type ProjectedDiegeticCallout
	} from '$lib/wasm/observatory-bridge';
	import AgentSwimlaneTimeline from './AgentSwimlaneTimeline.svelte';
	import DiegeticCalloutOverlay from './DiegeticCalloutOverlay.svelte';
	import SteppedFanDropdown, { type FanOption } from './SteppedFanDropdown.svelte';
	import WhyForensicDrawer from './WhyForensicDrawer.svelte';

	let { mode = 'CausalBus' }: { mode?: string } = $props();

	type WorkspaceView = 'bus' | 'stops' | 'memories' | 'proof';
	type LedgerTab = 'all' | 'stopped' | 'commands' | 'writes' | 'contradictions' | 'memories';

	function modeToWorkspaceView(m: string): WorkspaceView {
		const lower = m.trim().toLowerCase();
		if (
			lower === 'guard' ||
			lower === 'executionstops' ||
			lower === 'stops' ||
			lower === 'trace' ||
			lower === 'reasoning' ||
			lower === 'blackbox' ||
			lower === 'timeline'
		) {
			return 'stops';
		}
		if (
			lower === 'memories' ||
			lower === 'memory' ||
			lower === 'contradictions' ||
			lower === 'duplicates' ||
			lower === 'patterns' ||
			lower === 'healing' ||
			lower === 'importance' ||
			lower === 'intentions' ||
			lower === 'dreams' ||
			lower === 'schedule' ||
			lower === 'feed' ||
			lower === 'memory-prs'
		) {
			return 'memories';
		}
		if (
			lower === 'ledger' ||
			lower === 'integrityproof' ||
			lower === 'proof' ||
			lower === 'stats' ||
			lower === 'system' ||
			lower === 'settings'
		) {
			return 'proof';
		}
		return 'bus';
	}

	let canvasEl: HTMLCanvasElement | null = $state(null);
	let searchInputEl: HTMLInputElement | null = $state(null);
	let verifyMenuRootEl: HTMLDivElement | null = $state(null);
	let host: ObservatoryHost | null = null;

	let activeView = $state<WorkspaceView>('bus');
	let ledgerTab = $state<LedgerTab>('all');
	let dockCollapsed = $state(false);
	let runtimeFilter = $state<string>('ALL');
	let omniboxQuery = $state<string>('');
	let recallBusy = $state(false);
	let recallSummaryBadge = $state<string>('');

	// Live kernel telemetry state — strictly zero/Idle until hydrated from Strata & vestige-hook
	let connected = $state(false);
	let daemonVersion = $state('');
	let wasmReady = $state(false);
	let audioReady = $state(false);
	let audioMuted = $state(false);
	let plan2d = $state(false);
	let zoomedIn = $state(false);
	let frameCount = $state(0);
	let scrubIndex = $state(0);
	let scrubbing = $state(false);
	let railFlash = $state<'none' | 'block' | 'commit' | 'rsb'>('none');

	let passCount = $state(0);
	let blockCount = $state(0);
	let p99LatencyUs = $state(0);
	let totalMemories = $state(0);
	let commitProofCli = $state(DEFAULT_COMMIT_PROOF_CLI);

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

	let nodes = $state<EnrichedStrataNode[]>([]);
	let edges = $state<StrataBootstrapEdge[]>([]);
	let stops = $state<OperatorStopItem[]>([]);
	let contradictions = $state<ContradictionRecord[]>([]);
	let callouts = $state<ProjectedDiegeticCallout[]>([]);
	let activeSessions = $state<LiveAgentSession[]>([]);
	let codingAgents = $state<string[]>([]);
	let recentEvents = $state<DecodedTelemetrySummary[]>([]);

	// Integrity Seal non-blocking popover state
	let verifyDropdownOpen = $state(false);
	let verifyBusy = $state(false);
	let strataVerifyReport = $state<StrataVerifyResponse | null>(null);
	let verifyTransportError = $state<string | null>(null);
	let copiedSealCli = $state(false);

	// On-Selection Right Forensic WHY & REMEDIATION Drawer state (ONLY open when explicitly selected!)
	let drawerOpen = $state(false);
	let selectedEventUid = $state<string | null>(null);
	let selectedMemoryId = $state<string | null>(null);
	let whyLoading = $state(false);
	let whyData = $state<ObservatoryWhyResponse | null>(null);
	let busySuppressId = $state<string | null>(null);
	let walkingMemoryId = $state<string | null>(null);
	let teachBusy = $state(false);
	let teachSavedMessage = $state('');

	let nowTickMs = $state(Date.now());
	let ageTimer: ReturnType<typeof setInterval> | null = null;

	// Pointer drag vs click state on 3D Causal Bus canvas
	let dragging = $state(false);
	let pointerStartX = 0;
	let pointerStartY = 0;
	let lastPtrX = 0;
	let lastPtrY = 0;
	let movedDist = 0;

	$effect(() => {
		const view = modeToWorkspaceView(mode);
		activeView = view;
		host?.setMode(mode);
		if (mode.trim().toLowerCase() === 'contradictions') {
			dockCollapsed = false;
			ledgerTab = 'contradictions';
			void refreshContradictions();
		} else if (view === 'stops') {
			dockCollapsed = false;
			ledgerTab = 'stopped';
		} else if (view === 'memories') {
			dockCollapsed = false;
			ledgerTab = 'memories';
			void refreshContradictions();
		} else if (view === 'proof') {
			verifyDropdownOpen = true;
			void runStrataVerification(false);
		}
	});

	$effect(() => {
		host?.setFilterContext(omniboxQuery, runtimeFilter);
	});

	const workspaceViewOptions = $derived<FanOption[]>([
		{
			value: '/observatory',
			label: 'Causal Bus [1]',
			count: nodes.length,
			tone: 'cyan'
		},
		{
			value: '/guard',
			label: 'Execution Stops [2]',
			count: blockCount,
			tone: blockCount > 0 ? 'crimson' : 'emerald'
		},
		{
			value: '/memories',
			label: 'Memory & Contradictions [3]',
			count: totalMemories,
			tone: contradictions.length > 0 ? 'amber' : 'cyan'
		},
		{
			value: '/ledger',
			label: 'Integrity Proof [4]',
			count: strataVerifyReport?.frames ?? strata.frames ?? strata.headSeq,
			tone: 'emerald'
		}
	]);

	const activeViewRoute = $derived(
		activeView === 'stops'
			? '/guard'
			: activeView === 'memories'
				? '/memories'
				: activeView === 'proof'
					? '/ledger'
					: '/observatory'
	);

	const sealFrameCount = $derived(
		strataVerifyReport?.frames ?? strata.frames ?? strata.headSeq ?? 0
	);

	const sealVerified = $derived(
		strataVerifyReport ? strataVerifyReport.verified : (strata.verified ?? strata.isStrata)
	);

	const filteredEventsByAgentAndQuery = $derived.by(() => {
		const q = omniboxQuery.trim().toLowerCase();
		return recentEvents.filter((ev) => {
			if (runtimeFilter !== 'ALL') {
				if (ev.actorKind !== 'agent' || ev.runtime !== runtimeFilter) return false;
			}
			if (q) {
				const qTokens = q.split(/\s+/).filter(Boolean);
				const hay =
					`${ev.verdict} ${ev.source} ${ev.tool} ${ev.target} ${ev.headline} ${ev.fileAnchor ?? ''} ${ev.ruleId} ${ev.owaspAsi} ${ev.detail}`.toLowerCase();
				if (!qTokens.every((tok) => hay.includes(tok))) return false;
			}
			return true;
		});
	});

	const ledgerCounts = $derived.by(() => {
		const baseList = filteredEventsByAgentAndQuery;
		return {
			all: baseList.length,
			stopped: baseList.filter((e) => e.verdict === 'STOPPED').length,
			commands: baseList.filter((e) => e.actorKind === 'agent').length,
			writes: baseList.filter((e) => e.verdict === 'SAVED' || e.verdict === 'RECALLED').length
		};
	});

	const visibleLedgerEvents = $derived.by(() => {
		const list = filteredEventsByAgentAndQuery;
		if (ledgerTab === 'stopped') return list.filter((e) => e.verdict === 'STOPPED');
		if (ledgerTab === 'commands') return list.filter((e) => e.actorKind === 'agent');
		if (ledgerTab === 'writes') {
			return list.filter((e) => e.verdict === 'SAVED' || e.verdict === 'RECALLED');
		}
		return list;
	});

	const filteredMemoryRows = $derived.by(() => {
		const q = omniboxQuery.trim().toLowerCase();
		if (!q) return nodes;
		const qTokens = q.split(/\s+/).filter(Boolean);
		return nodes.filter((n) => {
			const hay =
				`${n.headline} ${n.content} ${n.fileAnchor ?? ''} ${n.nodeType} ${n.tags.join(' ')}`.toLowerCase();
			return qTokens.every((tok) => hay.includes(tok));
		});
	});

	function formatRelativeAge(tsMs: number): string {
		if (!tsMs || tsMs <= 0) return 'now';
		const sec = Math.max(0, Math.floor((nowTickMs - tsMs) / 1000));
		if (sec < 60) return `${String(sec).padStart(2, '0')}s ago`;
		const m = Math.floor(sec / 60);
		const s = sec % 60;
		if (m < 60) return `${String(m).padStart(2, '0')}m:${String(s).padStart(2, '0')}s ago`;
		const h = Math.floor(m / 60);
		if (h < 24) return `${h}h ago`;
		return `${Math.floor(h / 24)}d ago`;
	}

	function buildLocalWhyContext(
		eventHint?: LocalWhyFallbackContext['eventHint']
	): LocalWhyFallbackContext {
		return {
			nodes,
			edges,
			stops,
			contradictions,
			commitProofCli,
			eventHint
		};
	}

	async function openWhyForQuery(
		params: WhyQueryParams,
		eventHint?: LocalWhyFallbackContext['eventHint']
	): Promise<void> {
		drawerOpen = true;
		whyLoading = true;
		teachSavedMessage = '';
		try {
			const resolved = await resolveObservatoryWhy(params, buildLocalWhyContext(eventHint));
			whyData = resolved;
			if (resolved.focusUids.length > 0) {
				host?.setCausalFocusUids(resolved.focusUids);
			}
		} finally {
			whyLoading = false;
		}
	}

	async function selectMemoryForWhy(memoryId: string): Promise<void> {
		selectedMemoryId = memoryId;
		selectedEventUid = null;
		host?.selectNodeById(memoryId, true);
		const node = nodes.find((n) => n.id === memoryId);
		await openWhyForQuery({
			memory_id: memoryId,
			file: node?.fileAnchor ?? undefined
		});
	}

	async function selectTelemetryEventForWhy(ev: DecodedTelemetrySummary): Promise<void> {
		selectedEventUid = ev.uid;
		selectedMemoryId = ev.relatedNodeId ?? null;
		const gateKey = `gate:${ev.uid}`;
		const memKey = ev.relatedNodeId ? `mem:${ev.relatedNodeId}` : null;
		if (host?.getEntityByKey(gateKey)) {
			host.selectEntity(gateKey, true);
		} else if (memKey && host?.getEntityByKey(memKey)) {
			host.selectEntity(memKey, true);
		}

		await openWhyForQuery(
			{
				memory_id: ev.relatedNodeId,
				stop_digest: ev.receiptDigest || undefined,
				decision: ev.verdict,
				uid_lo: ev.uidLo !== undefined ? String(ev.uidLo) : undefined,
				uid_hi: ev.uidHi !== undefined ? String(ev.uidHi) : undefined,
				session: ev.sessionKey || undefined,
				file: ev.fileAnchor ?? undefined,
				rule: ev.ruleId || undefined,
				target: ev.target || undefined
			},
			{
				verdict: ev.verdict,
				runtime: ev.source,
				sessionKey: ev.sessionKey,
				cwd: ev.cwd,
				tool: ev.tool,
				target: ev.target,
				ruleId: ev.ruleId,
				owaspAsi: ev.owaspAsi,
				latencyUs: ev.latencyUs,
				receiptDigest: ev.receiptDigest,
				detail: ev.detail,
				timestampMs: ev.timestampMs,
				uidLo: ev.uidLo,
				uidHi: ev.uidHi,
				agentUidLo: ev.agentUidLo,
				agentUidHi: ev.agentUidHi
			}
		);
	}

	async function selectBusEntityForWhy(ent: CausalBusEntity): Promise<void> {
		if (ent.eventUid) {
			const matchedEv = recentEvents.find((e) => e.uid === ent.eventUid);
			if (matchedEv) {
				await selectTelemetryEventForWhy(matchedEv);
				return;
			}
		}
		if (ent.memoryId) {
			await selectMemoryForWhy(ent.memoryId);
			return;
		}
		await openWhyForQuery({
			stop_digest: ent.stopDigest,
			decision:
				ent.tone === 'crimson'
					? 'STOPPED'
					: ent.entityKind === 'gate' || ent.entityKind === 'agent'
						? 'ALLOWED'
						: 'RECALLED',
			uid_lo: ent.uidLo ? String(ent.uidLo) : undefined,
			uid_hi: ent.uidHi ? String(ent.uidHi) : undefined,
			rule: ent.ruleId,
			file: ent.fileAnchor ?? undefined,
			target: ent.headline
		});
	}

	function handleSelectCallout(callout: ProjectedDiegeticCallout): void {
		const ent = host?.selectEntity(callout.entityKey, true);
		if (ent) {
			void selectBusEntityForWhy(ent);
		} else if (callout.memoryId) {
			void selectMemoryForWhy(callout.memoryId);
		}
	}

	function handleZoomToggle(): void {
		if (!host) return;
		if (zoomedIn) {
			host.zoomOutMacro();
			return;
		}
		const target = host.zoomInInspect();
		if (target && !drawerOpen) {
			void selectBusEntityForWhy(target);
		}
	}

	function closeWhyDrawer(): void {
		drawerOpen = false;
		whyData = null;
		selectedEventUid = null;
		selectedMemoryId = null;
		teachSavedMessage = '';
		host?.clearSelection();
	}

	async function handleFocusUpstream(memoryId: string): Promise<void> {
		if (walkingMemoryId) return;
		walkingMemoryId = memoryId;
		try {
			const [walkRes, blastRes] = await Promise.all([
				walkCausalLineage(memoryId, 2, 'both').catch(() => null),
				fetchBlastRadius(memoryId, 4).catch(() => null)
			]);
			if (!whyData) return;

			const nodeById = new Map(nodes.map((n) => [n.id, n]));
			const nextInputs: WhyInputItem[] = [...whyData.inputs];
			const nextDeps: DependentMemorySummary[] = [...whyData.blastRadius.dependentMemories];
			const nextFocusUids = [...whyData.focusUids];

			const harvestList = [
				...(Array.isArray(walkRes?.nodes) ? (walkRes.nodes as unknown[]) : []),
				...(Array.isArray(walkRes?.reached) ? (walkRes.reached as unknown[]) : []),
				...(Array.isArray(blastRes?.affected) ? (blastRes.affected as unknown[]) : []),
				...(Array.isArray(blastRes?.items) ? (blastRes.items as unknown[]) : [])
			];

			for (const raw of harvestList) {
				if (!raw || typeof raw !== 'object') continue;
				const rec = raw as Record<string, unknown>;
				const id = String(rec.id ?? rec.node_id ?? rec.memory_id ?? '').trim();
				if (!id) continue;
				const local = nodeById.get(id);
				const uid = local ? { uidLo: local.uidLo, uidHi: local.uidHi } : fnv1a64Parts(id);
				nextFocusUids.push(uid);

				if (!nextInputs.some((i) => i.id === id) && !nextDeps.some((d) => d.id === id)) {
					const content = typeof rec.content === 'string' ? rec.content : (local?.content ?? '');
					nextInputs.push({
						id,
						kind: 'memory',
						headline: local?.headline ?? extractHeadline(content, id, 68),
						content: content || local?.headline || id,
						nodeType: local?.nodeType ?? 'decision',
						fileAnchor: local?.fileAnchor ?? null,
						retention: local?.retention ?? 1,
						ruleId: '',
						owaspAsi: '',
						isSuppressed: local?.isSuppressed ?? false,
						uidLo: uid.uidLo,
						uidHi: uid.uidHi
					});
				}
			}

			for (const e of edges) {
				if (e.target === memoryId || e.source === memoryId) {
					const otherId = e.target === memoryId ? e.source : e.target;
					const other = nodeById.get(otherId);
					if (other && !nextInputs.some((i) => i.id === other.id)) {
						nextFocusUids.push({ uidLo: other.uidLo, uidHi: other.uidHi });
						nextInputs.push({
							id: other.id,
							kind: 'memory',
							headline: other.headline,
							content: other.content,
							nodeType: other.nodeType,
							fileAnchor: other.fileAnchor,
							retention: other.retention,
							ruleId: '',
							owaspAsi: '',
							isSuppressed: other.isSuppressed,
							uidLo: other.uidLo,
							uidHi: other.uidHi
						});
					}
				}
			}

			whyData = {
				...whyData,
				inputs: nextInputs,
				blastRadius: {
					...whyData.blastRadius,
					dependentMemories: nextDeps
				},
				focusUids: nextFocusUids
			};
			host?.setCausalFocusUids(nextFocusUids);
			host?.selectNodeById(memoryId, true);
		} finally {
			walkingMemoryId = null;
		}
	}

	async function handleSuppressMemory(memoryId: string): Promise<void> {
		if (busySuppressId) return;
		busySuppressId = memoryId;
		try {
			await suppressStrataMemory(memoryId, 'Suppressed from Vestige Control Plane');
			host?.markMemorySuppressedLocal(memoryId, true);
			if (whyData) {
				whyData = {
					...whyData,
					inputs: whyData.inputs.map((inp) =>
						inp.id === memoryId ? { ...inp, isSuppressed: true, retention: 0 } : inp
					)
				};
			}
			await host?.syncBootstrap(false);
			void refreshContradictions();
		} finally {
			busySuppressId = null;
		}
	}

	async function handleSaveCorrectiveRule(params: {
		content: string;
		nodeType: 'decision' | 'fact' | 'pattern';
		tags: string[];
	}): Promise<void> {
		teachBusy = true;
		teachSavedMessage = '';
		try {
			const targetFileTag = params.tags.find((t) => t.startsWith('file:'));
			const firstMemoryInput = whyData?.inputs.find((inp) => inp.kind === 'memory' && !inp.isSuppressed);
			await rememberCorrectiveRule({
				...params,
				repoPath: whyData?.intent?.cwd ?? null,
				targetFile: targetFileTag ? targetFileTag.slice(5) : null,
				supersedesId: firstMemoryInput?.id ?? null,
				incidentSummary: whyData?.verdict?.detail ?? null
			});
			teachSavedMessage = 'Rule sealed to Strata';
			await host?.syncBootstrap(true);
		} catch {
			teachSavedMessage = 'Failed to reach daemon';
		} finally {
			teachBusy = false;
		}
	}

	async function submitOmniboxRecall(e: SubmitEvent): Promise<void> {
		e.preventDefault();
		const q = omniboxQuery.trim();
		if (!q || recallBusy) return;
		recallBusy = true;
		const t0 = performance.now();
		try {
			const res = await recallStrata(q, 12, nodes);
			const hits = res.memories ?? res.results ?? res.items ?? [];
			const elapsed = (performance.now() - t0).toFixed(1);
			recallSummaryBadge = `${hits.length} recalled · ${elapsed} ms`;

			const focusPairs: Array<{ uidLo: number; uidHi: number }> = [];
			for (const h of hits) {
				if (!h.id) continue;
				const local = nodes.find((n) => n.id === h.id);
				focusPairs.push(local ? { uidLo: local.uidLo, uidHi: local.uidHi } : fnv1a64Parts(h.id));
			}
			if (focusPairs.length > 0) {
				host?.setCausalFocusUids(focusPairs);
			}
			if (hits.length > 0) {
				ledgerTab = 'memories';
			}
			if (hits[0]?.id) {
				await selectMemoryForWhy(hits[0].id);
			}
		} catch {
			recallSummaryBadge = '0 matches';
		} finally {
			recallBusy = false;
		}
	}

	function clearOmnibox(): void {
		omniboxQuery = '';
		recallSummaryBadge = '';
		if (!drawerOpen) {
			host?.setCausalFocusUids([]);
		}
	}

	async function refreshContradictions(): Promise<void> {
		try {
			const res = await fetchContradictions();
			contradictions = res.contradictions ?? [];
		} catch {
			// Keep bootstrap contradictions when offline
		}
	}

	async function runStrataVerification(toggleIfAlreadyVerified = true): Promise<void> {
		if (
			toggleIfAlreadyVerified &&
			verifyDropdownOpen &&
			strataVerifyReport &&
			!verifyTransportError
		) {
			verifyDropdownOpen = false;
			return;
		}
		verifyDropdownOpen = true;
		if (verifyBusy) return;
		verifyBusy = true;
		try {
			const report = await verifyStrataLog();
			verifyTransportError = null;
			strataVerifyReport = report;
		} catch (err) {
			// Separate transient HTTP fetch/network errors from cryptographic tamper faults!
			verifyTransportError =
				err instanceof Error ? err.message : 'Unable to reach Strata daemon';
		} finally {
			verifyBusy = false;
		}
	}

	async function copyCommitProofCommand(): Promise<void> {
		if (typeof navigator === 'undefined' || !navigator.clipboard) return;
		await navigator.clipboard.writeText(commitProofCli || DEFAULT_COMMIT_PROOF_CLI);
		copiedSealCli = true;
		setTimeout(() => (copiedSealCli = false), 1500);
	}

	function navigateWorkspaceRoute(routePath: string): void {
		void goto(`${base}${routePath}`);
	}

	function jumpToLatestStop(): void {
		const latest = recentEvents.find((e) => e.verdict === 'STOPPED');
		if (latest) {
			dockCollapsed = false;
			ledgerTab = 'stopped';
			void selectTelemetryEventForWhy(latest);
		}
	}

	function handleScrub(idx: number): void {
		host?.scrubTo(idx);
	}

	function handleStepFrame(delta: -1 | 1): void {
		if (frameCount === 0) return;
		const next = Math.max(0, Math.min(frameCount - 1, scrubIndex + delta));
		host?.scrubTo(next);
	}

	function handleResumeLive(): void {
		host?.resumeLive();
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
			host?.orbitBy(dx * 0.0065, dy * 0.0052);
		}
	}

	function onPointerUp(e: PointerEvent): void {
		if (!dragging) return;
		dragging = false;
		const totalMove = Math.hypot(e.clientX - pointerStartX, e.clientY - pointerStartY);
		if (totalMove <= 5) {
			const hit = host?.selectAtClient(e.clientX, e.clientY);
			if (hit) {
				void selectBusEntityForWhy(hit);
			}
		}
	}

	function onWheel(e: WheelEvent): void {
		e.preventDefault();
		host?.zoomBy(e.deltaY * 0.0045);
	}

	function onWindowPointerDown(e: PointerEvent): void {
		if (verifyDropdownOpen && verifyMenuRootEl && !verifyMenuRootEl.contains(e.target as Node)) {
			verifyDropdownOpen = false;
		}
	}

	function onGlobalKeydown(e: KeyboardEvent): void {
		const target = e.target as HTMLElement | null;
		const tag = target?.tagName;
		if (tag === 'INPUT' || tag === 'TEXTAREA') {
			if (e.key === 'Escape') {
				target?.blur();
			}
			return;
		}
		if (e.metaKey || e.ctrlKey || e.altKey) return;

		if (e.key === '/') {
			e.preventDefault();
			searchInputEl?.focus();
		} else if (e.key === 'Tab') {
			e.preventDefault();
			host?.toggleTopDownPlan();
		} else if (e.key === 'Escape') {
			if (verifyDropdownOpen) {
				verifyDropdownOpen = false;
			} else if (drawerOpen) {
				closeWhyDrawer();
			} else if (zoomedIn) {
				host?.zoomOutMacro();
			}
		} else if (e.key === 'z' || e.key === 'Z') {
			e.preventDefault();
			handleZoomToggle();
		} else if (e.key === 'q' || e.key === 'Q') {
			e.preventDefault();
			dockCollapsed = !dockCollapsed;
		} else if (e.key === 'r' || e.key === 'R') {
			e.preventDefault();
			host?.resetCamera();
		} else if (e.key === 'b' || e.key === 'B') {
			e.preventDefault();
			jumpToLatestStop();
		} else if (e.key === ',') {
			e.preventDefault();
			handleStepFrame(-1);
		} else if (e.key === '.') {
			e.preventDefault();
			handleStepFrame(1);
		} else if (e.key === '1') {
			navigateWorkspaceRoute('/observatory');
		} else if (e.key === '2') {
			navigateWorkspaceRoute('/guard');
		} else if (e.key === '3') {
			navigateWorkspaceRoute('/memories');
		} else if (e.key === '4') {
			navigateWorkspaceRoute('/ledger');
		}
	}

	onMount(() => {
		ageTimer = setInterval(() => {
			nowTickMs = Date.now();
		}, 1000);

		if (!canvasEl) return;
		host = new ObservatoryHost({
			onStatus: (s) => {
				connected = s.connected;
				daemonVersion = s.daemonVersion;
				wasmReady = s.wasmReady;
				audioReady = s.audioReady;
				audioMuted = s.audioMuted;
				plan2d = s.plan2d;
				zoomedIn = s.zoomedIn;
				frameCount = s.frameCount;
				scrubIndex = s.scrubIndex;
				scrubbing = s.scrubbing;
				railFlash = s.railFlash;
				passCount = s.passCount;
				blockCount = s.blockCount;
				p99LatencyUs = s.p99LatencyUs;
				totalMemories = s.totalMemories;
				commitProofCli = s.commitProofCli;
				strata = s.strata;
				nodes = s.nodes;
				edges = s.edges;
				stops = s.stops;
				if (s.contradictions.length > 0 || contradictions.length === 0) {
					contradictions = s.contradictions;
				}
				callouts = s.callouts;
				activeSessions = s.activeSessions;
				codingAgents = s.codingAgents;
				recentEvents = s.recentEvents;
			}
		});
		void host.mount(canvasEl, mode);
		void refreshContradictions();
	});

	onDestroy(() => {
		if (ageTimer) clearInterval(ageTimer);
		host?.destroy();
		host = null;
	});
</script>

<svelte:window onkeydown={onGlobalKeydown} onpointerdown={onWindowPointerDown} />

<div class="v-chassis" data-rail-flash={railFlash}>
	<!-- =====================================================================
	     TOP 36PX BARE-METAL COMMAND SPINE (Single Row — Zero Double Header)
	     ===================================================================== -->
	<header class="v-command-spine">
		<div class="v-spine-left">
			<a href="{base}/observatory" class="v-brand" title="Vestige Live Control Plane">
				<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
					<polygon points="8,1 15,8 8,15 1,8" stroke="#36BFFA" stroke-width="1.35" fill="#141A21" />
					<polygon points="8,4.5 11.5,8 8,11.5 4.5,8" fill="#28C780" />
				</svg>
				<span class="v-brand-word">VESTIGE</span>
			</a>

			<div
				class="v-conn-pill"
				data-online={connected ? 'true' : 'false'}
				title={connected
					? `Connected to vestige-mcp${daemonVersion ? ` v${daemonVersion}` : ''}`
					: 'vestige-mcp daemon offline'}
			>
				<span class="v-conn-diamond"></span>
				<span>{connected ? 'LIVE' : 'OFFLINE'}</span>
			</div>

			<button
				type="button"
				class="v-repo-summary"
				data-warn={contradictions.length > 0 ? 'true' : 'false'}
				onclick={() => {
					dockCollapsed = false;
					ledgerTab = contradictions.length > 0 ? 'contradictions' : 'memories';
				}}
				title="Inspect repository Strata memories and contradictions"
			>
				<span>{totalMemories} Memories</span>
				<span class="v-dot">·</span>
				<span class:v-contra-alert={contradictions.length > 0}>
					{contradictions.length} {contradictions.length === 1 ? 'Contradiction' : 'Contradictions'}
				</span>
			</button>

			<SteppedFanDropdown
				value={activeViewRoute}
				options={workspaceViewOptions}
				onSelect={navigateWorkspaceRoute}
				align="left"
				minWidthPx={152}
			/>

			<!-- Active Coding-Agent Filter Blades (angled parallelogram blades, only real coding agents) -->
			<div class="v-agent-blades" role="group" aria-label="Filter by active coding agent">
				<button
					type="button"
					class="v-agent-blade"
					data-active={runtimeFilter === 'ALL' ? 'true' : 'false'}
					onclick={() => (runtimeFilter = 'ALL')}
				>
					All Agents
				</button>
				{#each codingAgents as agent (agent)}
					<button
						type="button"
						class="v-agent-blade"
						data-active={runtimeFilter === agent ? 'true' : 'false'}
						onclick={() => (runtimeFilter = runtimeFilter === agent ? 'ALL' : agent)}
					>
						<span class="v-blade-diamond"></span>
						<span>{agent}</span>
					</button>
				{/each}
			</div>
		</div>

		<!-- Center Omnibox Search & Recall Bar -->
		<form class="v-omnibox" onsubmit={submitOmniboxRecall}>
			<span class="v-omni-slash" aria-hidden="true">/</span>
			<input
				bind:this={searchInputEl}
				bind:value={omniboxQuery}
				type="text"
				placeholder="Filter by file, command, or rule — Enter to recall..."
				class="v-omni-input"
				aria-label="Filter causal bus and ledger or press Enter to recall Strata"
			/>
			{#if recallBusy}
				<span class="v-omni-badge">Recalling…</span>
			{:else if recallSummaryBadge && omniboxQuery.trim()}
				<span class="v-omni-badge">{recallSummaryBadge}</span>
			{/if}
			{#if omniboxQuery.length > 0}
				<button
					type="button"
					class="v-omni-clear"
					onclick={clearOmnibox}
					aria-label="Clear search filter"
					title="Clear filter"
				>
					×
				</button>
			{/if}
		</form>

		<!-- Right Viewport Controls, Live 3D Zoom, Gate p99 SLA & 1-Click Integrity Seal -->
		<div class="v-spine-right">
			<button
				type="button"
				class="v-spine-btn"
				data-active={zoomedIn ? 'true' : 'false'}
				onclick={handleZoomToggle}
				title="Zoom 3D camera into selected fault or return to 4-column macro bus [Z]"
			>
				{zoomedIn ? 'Zoomed 3D [Z]' : 'Zoom 3D [Z]'}
			</button>

			<button
				type="button"
				class="v-spine-btn"
				data-active={plan2d ? 'true' : 'false'}
				onclick={() => host?.toggleTopDownPlan()}
				title="Toggle 3D Sculpted Bus vs 2D Blueprint Plan [Tab]"
			>
				{plan2d ? '2D Plan [Tab]' : '3D Bus [Tab]'}
			</button>

			<button
				type="button"
				class="v-spine-btn"
				onclick={() => host?.resetCamera()}
				title="Return to 4-column macro camera framing [R]"
			>
				Macro [R]
			</button>

			<button
				type="button"
				class="v-spine-btn"
				data-active={!dockCollapsed ? 'true' : 'false'}
				onclick={() => (dockCollapsed = !dockCollapsed)}
				title="Toggle lower execution waterfall dock [Q]"
			>
				Dock [Q]
			</button>

			<button
				type="button"
				class="v-spine-btn"
				data-active={audioReady && !audioMuted ? 'true' : 'false'}
				onclick={() => void host?.toggleAudio()}
				title="Toggle telemetry audio feedback"
			>
				{audioReady && !audioMuted ? 'Audio On' : 'Audio'}
			</button>

			<div class="v-gate-readout" title="Pre-execution hook p99 latency">
				{#if p99LatencyUs > 0}
					Gate p99: <strong>{p99LatencyUs} µs</strong>
				{:else}
					Gate: <span>Idle</span>
				{/if}
			</div>

			<div bind:this={verifyMenuRootEl} class="v-seal-anchor">
				<button
					type="button"
					class="v-seal-btn"
					data-verified={sealVerified ? 'true' : 'false'}
					onclick={() => void runStrataVerification(true)}
					title="Run cryptographic BLAKE3 + Ed25519 verification across Strata log"
				>
					<span class="v-seal-diamond"></span>
					<span>
						{verifyBusy
							? 'Verifying…'
							: `${sealVerified ? 'Strata Verified' : 'Verify Strata'} · ${sealFrameCount} frames`}
					</span>
				</button>

				{#if verifyDropdownOpen}
					<div class="v-seal-popover" role="dialog" aria-label="Strata cryptographic verification">
						<div class="v-seal-pop-head">
							<span class="v-seal-pop-status" data-ok={strataVerifyReport?.verified === false ? 'false' : 'true'}>
								<span class="v-seal-diamond"></span>
								{#if verifyBusy}
									Re-hashing Strata log…
								{:else if verifyTransportError}
									Daemon Unreachable (Retry)
								{:else if strataVerifyReport?.verified}
									BLAKE3 + Ed25519 Verified
								{:else if strataVerifyReport?.verified === false}
									Verification Fault
								{:else}
									Strata Head Ready
								{/if}
							</span>
							<button
								type="button"
								class="v-pop-close"
								onclick={() => (verifyDropdownOpen = false)}
								aria-label="Close verification readout"
							>
								×
							</button>
						</div>

						{#if verifyTransportError}
							<div class="v-seal-err">{verifyTransportError}</div>
						{:else if strataVerifyReport?.error}
							<div class="v-seal-err">{strataVerifyReport.error}</div>
						{/if}

						<dl class="v-seal-kv">
							<div class="v-seal-row">
								<dt>Segments</dt>
								<dd>
									{strataVerifyReport?.segments ?? strata.segments ?? 0}
									{#if strataVerifyReport}
										({strataVerifyReport.sealedSegments} sealed)
									{/if}
								</dd>
							</div>
							<div class="v-seal-row">
								<dt>Frames Re-hashed</dt>
								<dd>{strataVerifyReport?.frames ?? strata.frames ?? strata.headSeq}</dd>
							</div>
							<div class="v-seal-row">
								<dt>Head Digest</dt>
								<dd class="v-digest-badge">
									{shortDigest(
										strataVerifyReport?.headFrameHash || strata.headFrameHash,
										12
									) || 'Empty'}
								</dd>
							</div>
							<div class="v-seal-row">
								<dt>Mesh Digest</dt>
								<dd class="v-digest-badge">
									{shortDigest(strataVerifyReport?.meshDigest || strata.meshDigest, 12) || 'Empty'}
								</dd>
							</div>
						</dl>

						<div class="v-seal-cli-box">
							<code>{commitProofCli}</code>
							<button type="button" class="v-copy-cli-btn" onclick={copyCommitProofCommand}>
								{copiedSealCli ? 'Copied' : 'Copy Commit Proof CLI'}
							</button>
						</div>
					</div>
				{/if}
			</div>
		</div>
	</header>

	<!-- =====================================================================
	     MAIN WORKSPACE BODY + ON-SELECTION RIGHT FORENSIC DRAWER
	     ===================================================================== -->
	<div class="v-body-row">
		<main class="v-main-stack">
			<!-- UPPER WORKSPACE (64% height, 100% height when lower dock collapsed via Q) -->
			<section
				class="v-upper-bus"
				data-expanded={dockCollapsed ? 'true' : 'false'}
				aria-label="4-Column Causal Bus Stage"
			>
				<!-- Pinned 4-Column World Header Bar -->
				<div class="v-bus-columns-bar">
					<div class="v-bus-col-head">
						<span class="v-col-num">01</span>
						<span class="v-col-dot">·</span>
						<span class="v-col-title">Strata Inputs &amp; Rules</span>
					</div>
					<div class="v-bus-col-head">
						<span class="v-col-num">02</span>
						<span class="v-col-dot">·</span>
						<span class="v-col-title">Agent Action</span>
					</div>
					<div class="v-bus-col-head">
						<span class="v-col-num">03</span>
						<span class="v-col-dot">·</span>
						<span class="v-col-title">Execution Gate</span>
					</div>
					<div class="v-bus-col-head">
						<span class="v-col-num">04</span>
						<span class="v-col-dot">·</span>
						<span class="v-col-title">Repo &amp; Memory Impact</span>
					</div>
				</div>

				<canvas
					bind:this={canvasEl}
					onpointerdown={onPointerDown}
					onpointermove={onPointerMove}
					onpointerup={onPointerUp}
					onpointercancel={onPointerUp}
					onwheel={onWheel}
					class="v-bus-canvas"
					aria-label="Vestige 3D Sculpted Causal Bus Canvas"
				></canvas>

				<DiegeticCalloutOverlay {callouts} onSelectCallout={handleSelectCallout} />

				{#if nodes.length === 0 && recentEvents.length === 0}
					<div class="v-bus-empty-placard">
						<div class="v-empty-head">
							{connected
								? '0 Strata Memories · 0 Hook Events Recorded'
								: 'Waiting for vestige-mcp on 127.0.0.1:3927'}
						</div>
						<div class="v-empty-sub">
							{connected
								? 'Run Claude Code, Codex, or Cursor with vestige-hook or save a rule via MCP remember to populate the live 4-column causal bus.'
								: 'Start vestige-mcp to hydrate live Strata causal lineage and pre-execution hook verdicts.'}
						</div>
					</div>
				{/if}

				<div class="v-bus-status-foot">
					<span>{wasmReady ? 'WebGPU Slang + CubeCL' : '2D Blueprint Bus'}</span>
					<span>·</span>
					<span>{blockCount} Stopped</span>
					<span>·</span>
					<span>{passCount} Allowed</span>
					{#if activeSessions.length > 0}
						<span>·</span>
						<span>{activeSessions.length} Active {activeSessions.length === 1 ? 'Session' : 'Sessions'}</span>
					{/if}
				</div>

				<!-- Live 3D Camera Zoom & Orbit Inspection Controls -->
				<div class="v-bus-cam-hud" data-zoomed={zoomedIn ? 'true' : 'false'}>
					<span class="v-cam-mode">
						<span class="v-cam-diamond"></span>
						{plan2d ? '2D PLAN' : zoomedIn ? '3D CLOSE-UP · 3.0X' : '4-COL MACRO · 1.0X'}
					</span>
					<button
						type="button"
						class="v-cam-btn"
						data-active={zoomedIn ? 'true' : 'false'}
						onclick={handleZoomToggle}
						title="Zoom 3D camera into live hardware module [Z]"
					>
						{zoomedIn ? 'Macro [R]' : 'Zoom In [Z]'}
					</button>
					<button
						type="button"
						class="v-cam-btn"
						onclick={() => host?.orbitBy(-0.24, 0)}
						title="Orbit 3D camera left"
						aria-label="Orbit 3D camera left"
					>
						◂ Orbit
					</button>
					<button
						type="button"
						class="v-cam-btn"
						onclick={() => host?.orbitBy(0.24, 0)}
						title="Orbit 3D camera right"
						aria-label="Orbit 3D camera right"
					>
						Orbit ▸
					</button>
				</div>
			</section>

			<!-- LOWER SYNCHRONIZED EXECUTION WATERFALL & VERDICT LEDGER (36% height, toggleable via Q) -->
			{#if !dockCollapsed}
				<div class="v-lower-dock">
					<!-- Left (46%): Perfetto-Style Multi-Agent Execution Swimlanes -->
					<AgentSwimlaneTimeline
						events={filteredEventsByAgentAndQuery}
						{codingAgents}
						{selectedEventUid}
						{frameCount}
						{scrubIndex}
						{scrubbing}
						onSelectEvent={(ev) => void selectTelemetryEventForWhy(ev)}
						onScrub={handleScrub}
						onStepFrame={handleStepFrame}
						onResumeLive={handleResumeLive}
						onJumpLatestStop={jumpToLatestStop}
					/>

					<!-- Right (54%): Cilium Hubble-Style Plain-English Flow Ledger -->
					<section class="v-ledger-pane" aria-label="Execution Verdict and Memory Flow Ledger">
						<div class="v-ledger-tabs" role="tablist">
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'all'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'all' ? 'true' : 'false'}
								onclick={() => (ledgerTab = 'all')}
							>
								All <span class="v-tab-cnt">{ledgerCounts.all}</span>
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'stopped'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'stopped' ? 'true' : 'false'}
								data-alert={ledgerCounts.stopped > 0 ? 'true' : 'false'}
								onclick={() => (ledgerTab = 'stopped')}
							>
								Stopped <span class="v-tab-cnt">{ledgerCounts.stopped}</span>
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'commands'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'commands' ? 'true' : 'false'}
								onclick={() => (ledgerTab = 'commands')}
							>
								Commands <span class="v-tab-cnt">{ledgerCounts.commands}</span>
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'writes'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'writes' ? 'true' : 'false'}
								onclick={() => (ledgerTab = 'writes')}
							>
								Memory Writes <span class="v-tab-cnt">{ledgerCounts.writes}</span>
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'contradictions'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'contradictions' ? 'true' : 'false'}
								data-warn={contradictions.length > 0 ? 'true' : 'false'}
								onclick={() => {
									ledgerTab = 'contradictions';
									void refreshContradictions();
								}}
							>
								Contradictions <span class="v-tab-cnt">{contradictions.length}</span>
							</button>
							<button
								type="button"
								role="tab"
								aria-selected={ledgerTab === 'memories'}
								class="v-ledger-tab"
								data-active={ledgerTab === 'memories' ? 'true' : 'false'}
								onclick={() => (ledgerTab = 'memories')}
							>
								Memories <span class="v-tab-cnt">{filteredMemoryRows.length}</span>
							</button>
						</div>

						<div class="v-ledger-scroll">
							{#if ledgerTab === 'contradictions'}
								{#if contradictions.length === 0}
									<div class="v-ledger-empty">
										0 contradictions detected across {totalMemories} Strata memories.
									</div>
								{:else}
									{#each contradictions as contra (`${contra.memory_a_id}-${contra.memory_b_id}`)}
										<div class="v-contra-row">
											<div class="v-contra-pair">
												<button
													type="button"
													class="v-contra-side"
													onclick={() => void selectMemoryForWhy(contra.memory_a_id)}
												>
													<span class="v-verdict-cell" data-verdict="CONFLICT">CONFLICT A</span>
													<span class="v-contra-text">{contra.memory_a_preview}</span>
												</button>
												<button
													type="button"
													class="v-contra-side"
													onclick={() => void selectMemoryForWhy(contra.memory_b_id)}
												>
													<span class="v-verdict-cell" data-verdict="CONFLICT">CONFLICT B</span>
													<span class="v-contra-text">{contra.memory_b_preview}</span>
												</button>
											</div>
											<div class="v-contra-actions">
												<span class="v-rule-lat">{Math.round(contra.similarity * 100)}% overlap</span>
												<button
													type="button"
													class="v-mini-suppress"
													onclick={() => void handleSuppressMemory(contra.memory_a_id)}
												>
													Suppress A
												</button>
											</div>
										</div>
									{/each}
								{/if}
							{:else if ledgerTab === 'memories'}
								{#if filteredMemoryRows.length === 0}
									<div class="v-ledger-empty">
										{omniboxQuery.trim()
											? '0 Strata memories match active filter.'
											: '0 Strata memories stored yet.'}
									</div>
								{:else}
									<div class="v-ledger-head-row">
										<span>Updated</span>
										<span>Type</span>
										<span>Source</span>
										<span>Memory Headline &amp; File Anchor</span>
										<span class="v-align-right">Retention</span>
									</div>
									{#each filteredMemoryRows as mem (mem.id)}
										{@const selected = selectedMemoryId === mem.id}
										<button
											type="button"
											class="v-ledger-row"
											data-selected={selected ? 'true' : 'false'}
											data-suppressed={mem.isSuppressed ? 'true' : 'false'}
											onclick={() => void selectMemoryForWhy(mem.id)}
										>
											<span class="v-col-time">
												{formatRelativeAge(Date.parse(mem.updatedAt || mem.createdAt) || 0)}
											</span>
											<span class="v-verdict-cell" data-verdict="SAVED">
												{normalizeNodeTypeLabel(mem.nodeType).toUpperCase()}
											</span>
											<span class="v-col-source">{mem.source || 'Strata'}</span>
											<span class="v-col-target">
												{#if mem.fileAnchor}
													<span class="v-row-file" title={mem.fileAnchor}>
														{smartMiddlePath(mem.fileAnchor, 28)}
													</span>
												{/if}
												<span class="v-row-text">{mem.headline}</span>
											</span>
											<span class="v-col-metric">
												{mem.isSuppressed ? 'Suppressed' : `${Math.round(mem.retention * 100)}%`}
											</span>
										</button>
									{/each}
								{/if}
							{:else}
								{#if visibleLedgerEvents.length === 0}
									<div class="v-ledger-empty">
										{omniboxQuery.trim() || runtimeFilter !== 'ALL'
											? '0 execution or memory events match active filter.'
											: '0 execution or memory events recorded in current window.'}
									</div>
								{:else}
									<div class="v-ledger-head-row">
										<span>Time</span>
										<span>Verdict</span>
										<span>Source</span>
										<span>Target File / Command / Memory</span>
										<span class="v-align-right">Rule / Latency</span>
									</div>
									{#each visibleLedgerEvents as ev (ev.uid)}
										{@const selected = selectedEventUid === ev.uid}
										<button
											type="button"
											class="v-ledger-row"
											data-selected={selected ? 'true' : 'false'}
											data-verdict={ev.verdict}
											onclick={() => void selectTelemetryEventForWhy(ev)}
										>
											<span class="v-col-time">{formatRelativeAge(ev.timestampMs)}</span>
											<span class="v-verdict-cell" data-verdict={ev.verdict}>{ev.verdict}</span>
											<span class="v-col-source">{ev.source}</span>
											<span class="v-col-target">
												{#if ev.fileAnchor}
													<span class="v-row-file" title={ev.fileAnchor}>
														{smartMiddlePath(ev.fileAnchor, 26)}
													</span>
												{/if}
												<span class="v-row-text">{ev.headline}</span>
											</span>
											<span class="v-col-metric">
												{#if ev.ruleId && ev.latencyUs}
													{ev.ruleId} · {ev.latencyUs} µs
												{:else if ev.ruleId}
													{ev.ruleId}
												{:else if ev.latencyUs}
													{ev.latencyUs} µs
												{:else}
													{ev.tool}
												{/if}
											</span>
										</button>
									{/each}
								{/if}
							{/if}
						</div>
					</section>
				</div>
			{/if}
		</main>

		<!-- ON-SELECTION RIGHT FORENSIC WHY & REMEDIATION DRAWER (388px — ONLY renders when selected!) -->
		{#if drawerOpen}
			<WhyForensicDrawer
				{whyData}
				loading={whyLoading}
				{zoomedIn}
				busyMemoryId={busySuppressId}
				{walkingMemoryId}
				{teachBusy}
				{teachSavedMessage}
				onClose={closeWhyDrawer}
				onToggleZoom={handleZoomToggle}
				onFocusUpstream={(id) => void handleFocusUpstream(id)}
				onSuppressMemory={(id) => void handleSuppressMemory(id)}
				onSelectMemory={(id) => void selectMemoryForWhy(id)}
				onFilterByFile={(fp) => {
					omniboxQuery = fp;
				}}
				onSaveCorrectiveRule={handleSaveCorrectiveRule}
			/>
		{/if}
	</div>
</div>

<style>
	.v-chassis {
		display: flex;
		flex-direction: column;
		width: 100%;
		height: 100dvh;
		background: #090B0E;
		color: #EDF2F7;
		overflow: hidden;
		font-family: 'JetBrains Mono', 'IBM Plex Mono', 'SF Mono', ui-monospace, monospace;
		font-variant-numeric: tabular-nums;
	}

	/* =====================================================================
	   TOP 36PX BARE-METAL COMMAND SPINE
	   ===================================================================== */
	.v-command-spine {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		height: 36px;
		padding: 0 10px;
		background: #0E1217;
		border-bottom: 1px solid #232C38;
		flex-shrink: 0;
		z-index: 40;
	}

	.v-chassis[data-rail-flash='block'] .v-command-spine {
		border-bottom-color: #F04438;
	}

	.v-chassis[data-rail-flash='commit'] .v-command-spine {
		border-bottom-color: #28C780;
	}

	.v-chassis[data-rail-flash='rsb'] .v-command-spine {
		border-bottom-color: #36BFFA;
	}

	.v-spine-left {
		display: flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
		flex-shrink: 1;
	}

	.v-brand {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		text-decoration: none;
		color: #EDF2F7;
		padding-right: 4px;
		flex-shrink: 0;
	}

	.v-brand-word {
		font-size: 12px;
		font-weight: 700;
		letter-spacing: 0.09em;
	}

	.v-conn-pill {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 24px;
		padding: 0 8px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		font-size: 10px;
		color: #6E7E91;
		white-space: nowrap;
		flex-shrink: 0;
	}

	.v-conn-pill[data-online='true'] {
		color: #28C780;
		border-color: rgba(40, 199, 128, 0.45);
	}

	.v-conn-diamond {
		width: 6px;
		height: 6px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-repo-summary {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 26px;
		padding: 0 9px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10.5px;
		white-space: nowrap;
		cursor: pointer;
		flex-shrink: 0;
	}

	.v-repo-summary:hover {
		border-color: #36BFFA;
		color: #EDF2F7;
	}

	.v-repo-summary[data-warn='true'] {
		border-color: rgba(247, 144, 9, 0.5);
	}

	.v-contra-alert {
		color: #F79009;
		font-weight: 600;
	}

	.v-dot {
		color: #6E7E91;
	}

	.v-agent-blades {
		display: flex;
		align-items: center;
		gap: 3px;
		overflow-x: auto;
		max-width: 280px;
	}

	.v-agent-blade {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 26px;
		padding: 0 10px;
		background: #090B0E;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(5px 0, 100% 0, calc(100% - 5px) 100%, 0 100%);
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10.5px;
		white-space: nowrap;
		cursor: pointer;
	}

	.v-agent-blade:hover {
		background: #141A21;
		color: #EDF2F7;
	}

	.v-agent-blade[data-active='true'] {
		background: #141A21;
		border-color: #36BFFA;
		color: #36BFFA;
	}

	.v-blade-diamond {
		width: 5px;
		height: 5px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	/* Center Omnibox */
	.v-omnibox {
		display: flex;
		align-items: center;
		gap: 6px;
		flex: 1;
		min-width: 175px;
		max-width: 410px;
		height: 26px;
		padding: 0 9px;
		background: #090B0E;
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 7px 100%, 0 calc(100% - 7px));
	}

	.v-omnibox:focus-within {
		border-color: #36BFFA;
	}

	.v-omni-slash {
		padding: 0 5px;
		background: #141A21;
		border: 1px solid #232C38;
		clip-path: polygon(3px 0, 100% 0, calc(100% - 3px) 100%, 0 100%);
		font-size: 10px;
		color: #6E7E91;
		line-height: 16px;
	}

	.v-omni-input {
		flex: 1;
		min-width: 0;
		height: 100%;
		border: 0;
		background: transparent;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 11px;
	}

	.v-omni-input::placeholder {
		color: #6E7E91;
	}

	.v-omni-input:focus {
		outline: none;
	}

	.v-omni-badge {
		font-size: 10px;
		color: #36BFFA;
		white-space: nowrap;
	}

	.v-omni-clear {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 20px;
		height: 18px;
		padding: 0;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(3px 0, 100% 0, calc(100% - 3px) 100%, 0 100%);
		color: #A3B1C2;
		font-family: inherit;
		font-size: 12px;
		line-height: 1;
		cursor: pointer;
	}

	.v-omni-clear:hover {
		border-color: #36BFFA;
		color: #EDF2F7;
	}

	/* Right cluster */
	.v-spine-right {
		display: flex;
		align-items: center;
		gap: 5px;
		flex-shrink: 0;
	}

	.v-spine-btn {
		height: 26px;
		padding: 0 8px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10.5px;
		white-space: nowrap;
		cursor: pointer;
	}

	.v-spine-btn:hover {
		border-color: #344255;
		color: #EDF2F7;
	}

	.v-spine-btn[data-active='true'] {
		border-color: #36BFFA;
		color: #36BFFA;
		background: rgba(54, 191, 250, 0.1);
	}

	.v-gate-readout {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		height: 26px;
		padding: 0 8px;
		background: #090B0E;
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		font-size: 10.5px;
		color: #A3B1C2;
		white-space: nowrap;
	}

	.v-gate-readout strong {
		color: #28C780;
		font-weight: 600;
	}

	/* 1-Click Integrity Seal */
	.v-seal-anchor {
		position: relative;
	}

	.v-seal-btn {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		height: 26px;
		padding: 0 10px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #EDF2F7;
		font-family: inherit;
		font-size: 10.5px;
		white-space: nowrap;
		cursor: pointer;
	}

	.v-seal-btn[data-verified='true'] {
		border-color: rgba(40, 199, 128, 0.55);
		color: #28C780;
	}

	.v-seal-btn:hover {
		background: #1A222D;
	}

	.v-seal-diamond {
		width: 6px;
		height: 6px;
		background: currentColor;
		flex-shrink: 0;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-seal-popover {
		position: absolute;
		top: calc(100% + 4px);
		right: 0;
		width: 320px;
		padding: 10px;
		background: #0E1217;
		border: 1px solid #232C38;
		border-top: 2px solid #28C780;
		clip-path: polygon(0 0, 100% 0, 100% calc(100% - 12px), calc(100% - 12px) 100%, 0 100%);
		z-index: 95;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.v-seal-pop-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}

	.v-seal-pop-status {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		font-size: 11px;
		font-weight: 600;
		color: #28C780;
	}

	.v-seal-pop-status[data-ok='false'] {
		color: #F04438;
	}

	.v-pop-close {
		width: 22px;
		height: 20px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #A3B1C2;
		font-family: inherit;
		cursor: pointer;
	}

	.v-seal-err {
		padding: 6px 8px;
		background: rgba(240, 68, 56, 0.1);
		border: 1px solid #F04438;
		font-size: 10.5px;
		color: #F04438;
	}

	.v-seal-kv {
		margin: 0;
		border: 1px solid #232C38;
		background: #090B0E;
	}

	.v-seal-row {
		display: grid;
		grid-template-columns: 124px 1fr;
		border-bottom: 1px solid #19202A;
		font-size: 10.5px;
	}

	.v-seal-row:last-child {
		border-bottom: 0;
	}

	.v-seal-row dt {
		padding: 4px 8px;
		color: #6E7E91;
		border-right: 1px solid #19202A;
	}

	.v-seal-row dd {
		margin: 0;
		padding: 4px 8px;
		color: #EDF2F7;
	}

	.v-digest-badge {
		color: #36BFFA;
	}

	.v-seal-cli-box {
		display: flex;
		flex-direction: column;
		gap: 6px;
		padding: 7px;
		background: #141A21;
		border: 1px solid #232C38;
	}

	.v-seal-cli-box code {
		font-size: 10px;
		color: #EDF2F7;
		word-break: break-all;
	}

	.v-copy-cli-btn {
		height: 24px;
		background: #090B0E;
		border: 1px solid #28C780;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #28C780;
		font-family: inherit;
		font-size: 10.5px;
		font-weight: 600;
		cursor: pointer;
	}

	.v-copy-cli-btn:hover {
		background: rgba(40, 199, 128, 0.12);
	}

	/* =====================================================================
	   MAIN BODY & UPPER 4-COLUMN CAUSAL BUS
	   ===================================================================== */
	.v-body-row {
		display: flex;
		flex: 1;
		min-height: 0;
		width: 100%;
	}

	.v-main-stack {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-width: 0;
		min-height: 0;
	}

	.v-upper-bus {
		position: relative;
		height: 64%;
		min-height: 240px;
		background: #090B0E;
		overflow: hidden;
	}

	.v-upper-bus[data-expanded='true'] {
		height: 100%;
	}

	.v-bus-columns-bar {
		position: absolute;
		top: 0;
		left: 0;
		right: 0;
		height: 28px;
		display: grid;
		grid-template-columns: repeat(4, 1fr);
		background: rgba(14, 18, 23, 0.92);
		border-bottom: 1px solid #232C38;
		z-index: 18;
		pointer-events: none;
	}

	.v-bus-col-head {
		display: flex;
		align-items: center;
		gap: 5px;
		padding: 0 12px;
		border-right: 1px solid #19202A;
		font-size: 10.5px;
	}

	.v-bus-col-head:last-child {
		border-right: 0;
	}

	.v-col-num {
		color: #36BFFA;
		font-weight: 700;
	}

	.v-col-dot {
		color: #6E7E91;
	}

	.v-col-title {
		color: #A3B1C2;
		font-weight: 500;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-bus-canvas {
		display: block;
		width: 100%;
		height: 100%;
		cursor: grab;
		touch-action: none;
	}

	.v-bus-canvas:active {
		cursor: grabbing;
	}

	.v-bus-empty-placard {
		position: absolute;
		left: 50%;
		top: 52%;
		transform: translate(-50%, -50%);
		max-width: 460px;
		padding: 14px 18px;
		background: rgba(14, 18, 23, 0.94);
		border: 1px solid #232C38;
		border-left: 2px solid #36BFFA;
		clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
		pointer-events: none;
		z-index: 16;
	}

	.v-empty-head {
		font-size: 12px;
		font-weight: 600;
		color: #EDF2F7;
		margin-bottom: 5px;
	}

	.v-empty-sub {
		font-size: 11px;
		line-height: 1.5;
		color: #A3B1C2;
	}

	.v-bus-status-foot {
		position: absolute;
		left: 10px;
		bottom: 8px;
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 3px 10px;
		background: rgba(14, 18, 23, 0.9);
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 7px 100%, 0 calc(100% - 7px));
		font-size: 10px;
		color: #6E7E91;
		pointer-events: none;
		z-index: 16;
	}

	.v-bus-cam-hud {
		position: absolute;
		right: 10px;
		bottom: 8px;
		display: inline-flex;
		align-items: center;
		gap: 5px;
		padding: 3px 8px;
		background: rgba(14, 18, 23, 0.92);
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
		z-index: 17;
	}

	.v-bus-cam-hud[data-zoomed='true'] {
		border-color: #36BFFA;
		background: rgba(16, 24, 34, 0.95);
	}

	.v-cam-mode {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		padding-right: 4px;
		font-size: 10px;
		font-weight: 600;
		color: #A3B1C2;
		white-space: nowrap;
	}

	.v-bus-cam-hud[data-zoomed='true'] .v-cam-mode {
		color: #36BFFA;
	}

	.v-cam-diamond {
		width: 6px;
		height: 6px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-cam-btn {
		height: 20px;
		padding: 0 8px;
		background: #141A21;
		border: 1px solid #273240;
		border-radius: 0;
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #EDF2F7;
		font-family: inherit;
		font-size: 9.5px;
		font-weight: 600;
		white-space: nowrap;
		cursor: pointer;
	}

	.v-cam-btn:hover,
	.v-cam-btn[data-active='true'] {
		border-color: #36BFFA;
		color: #36BFFA;
		background: rgba(54, 191, 250, 0.14);
	}

	/* =====================================================================
	   LOWER SYNCHRONIZED EXECUTION WATERFALL & CILIUM HUBBLE FLOW LEDGER (36%)
	   ===================================================================== */
	.v-lower-dock {
		display: flex;
		height: 36%;
		min-height: 168px;
		border-top: 1px solid #232C38;
		background: #090B0E;
	}

	.v-ledger-pane {
		display: flex;
		flex-direction: column;
		width: 54%;
		min-width: 0;
		height: 100%;
		background: #090B0E;
	}

	.v-ledger-tabs {
		display: flex;
		align-items: center;
		height: 28px;
		background: #0E1217;
		border-bottom: 1px solid #232C38;
		overflow-x: auto;
		flex-shrink: 0;
	}

	.v-ledger-tab {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 100%;
		padding: 0 11px;
		background: transparent;
		border: 0;
		border-right: 1px solid #19202A;
		border-bottom: 2px solid transparent;
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10.5px;
		white-space: nowrap;
		cursor: pointer;
	}

	.v-ledger-tab:hover {
		background: #141A21;
		color: #EDF2F7;
	}

	.v-ledger-tab[data-active='true'] {
		background: #141A21;
		color: #EDF2F7;
		border-bottom-color: #36BFFA;
	}

	.v-ledger-tab[data-alert='true'] .v-tab-cnt {
		color: #F04438;
	}

	.v-ledger-tab[data-warn='true'] .v-tab-cnt {
		color: #F79009;
	}

	.v-tab-cnt {
		font-size: 10px;
		color: #6E7E91;
	}

	.v-ledger-scroll {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
	}

	.v-ledger-empty {
		padding: 16px 12px;
		font-size: 11px;
		color: #6E7E91;
	}

	.v-ledger-head-row {
		display: grid;
		grid-template-columns: 82px 74px 96px 1fr 118px;
		align-items: center;
		gap: 8px;
		height: 24px;
		padding: 0 10px;
		background: #0B0F14;
		border-bottom: 1px solid #19202A;
		font-size: 9.5px;
		color: #6E7E91;
		position: sticky;
		top: 0;
		z-index: 2;
	}

	.v-align-right {
		text-align: right;
	}

	.v-ledger-row {
		display: grid;
		grid-template-columns: 82px 74px 96px 1fr 118px;
		align-items: center;
		gap: 8px;
		height: 28px;
		min-height: 28px;
		padding: 0 10px;
		background: #090B0E;
		border: 0;
		border-bottom: 1px solid #151B24;
		border-left: 2px solid transparent;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 11px;
		text-align: left;
		cursor: pointer;
	}

	.v-ledger-row:hover {
		background: #141A21;
	}

	.v-ledger-row[data-verdict='STOPPED'] {
		background: rgba(240, 68, 56, 0.05);
	}

	.v-ledger-row[data-selected='true'] {
		background: #141A21;
		border-left-color: #36BFFA;
	}

	.v-ledger-row[data-suppressed='true'] {
		opacity: 0.5;
	}

	.v-col-time {
		font-size: 10px;
		color: #6E7E91;
		white-space: nowrap;
		font-variant-numeric: tabular-nums;
	}

	.v-verdict-cell {
		font-size: 10px;
		font-weight: 700;
		white-space: nowrap;
		color: #36BFFA;
	}

	.v-verdict-cell[data-verdict='STOPPED'] {
		color: #F04438;
	}

	.v-verdict-cell[data-verdict='ALLOWED'] {
		color: #28C780;
	}

	.v-verdict-cell[data-verdict='RECALLED'],
	.v-verdict-cell[data-verdict='SAVED'] {
		color: #36BFFA;
	}

	.v-verdict-cell[data-verdict='CONFLICT'] {
		color: #F79009;
	}

	.v-col-source {
		font-size: 10.5px;
		color: #A3B1C2;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-col-target {
		display: flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
		overflow: hidden;
	}

	.v-row-file {
		padding: 0 6px;
		height: 18px;
		line-height: 16px;
		background: #141A21;
		border: 1px solid #232C38;
		clip-path: polygon(3px 0, 100% 0, calc(100% - 3px) 100%, 0 100%);
		color: #36BFFA;
		font-size: 9.5px;
		white-space: nowrap;
		flex-shrink: 0;
	}

	.v-row-text {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		color: #EDF2F7;
	}

	.v-col-metric {
		font-size: 10px;
		color: #A3B1C2;
		text-align: right;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		font-variant-numeric: tabular-nums;
	}

	.v-contra-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 10px;
		padding: 6px 10px;
		border-bottom: 1px solid #19202A;
		background: rgba(247, 144, 9, 0.05);
	}

	.v-contra-pair {
		display: flex;
		flex-direction: column;
		gap: 4px;
		min-width: 0;
		flex: 1;
	}

	.v-contra-side {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 2px 4px;
		background: transparent;
		border: 0;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 10.5px;
		text-align: left;
		cursor: pointer;
	}

	.v-contra-side:hover {
		background: #141A21;
	}

	.v-contra-text {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-contra-actions {
		display: flex;
		align-items: center;
		gap: 8px;
		flex-shrink: 0;
	}

	.v-rule-lat {
		font-size: 10px;
		color: #F79009;
		white-space: nowrap;
	}

	.v-mini-suppress {
		height: 22px;
		padding: 0 8px;
		background: #141A21;
		border: 1px solid rgba(240, 68, 56, 0.45);
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 5px 100%, 0 calc(100% - 5px));
		color: #F04438;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
	}

	.v-mini-suppress:hover {
		border-color: #F04438;
		background: rgba(240, 68, 56, 0.12);
	}
</style>
