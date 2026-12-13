<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { base } from '$app/paths';
	import {
		ObservatoryHost,
		type DecodedTelemetrySummary,
		type TelemetryTone
	} from '$lib/wasm/observatory-bridge';

	let { mode = 'Palace' }: { mode?: string } = $props();

	let canvas = $state<HTMLCanvasElement | null>(null);
	let host: ObservatoryHost | null = null;

	let connected = $state(false);
	let wasmReady = $state(false);
	let audioReady = $state(false);
	let sabEnabled = $state(false);
	let eventsDropped = $state(0);
	let frameCount = $state(0);
	let lastKind = $state('Standby');
	let pulseTone = $state<TelemetryTone>('cyan');
	let pulseEnergy = $state(0.32);
	let scrubIndex = $state(0);
	let scrubbing = $state(false);
	let hudVisible = $state(true);

	let rsbCount = $state(0);
	let passCount = $state(0);
	let warnCount = $state(0);
	let blockCount = $state(0);
	let commitCount = $state(0);
	let passportCount = $state(0);
	let lastLatencyUs = $state(248);
	let latencyHistory = $state<number[]>([
		210, 235, 198, 264, 242, 310, 228, 245, 276, 219, 254, 248
	]);
	let fluxSpectrum = $state<number[]>(Array.from({ length: 16 }, () => 0.25));
	let lastRuntime = $state('Claude Code');
	let lastTool = $state('Standby');
	let lastMerkleTip = $state('a4f91c2e7b08d351');
	let lastPtySlice = $state('$ vestige-hook --ready\n[strata] Q16.16 deterministic kernel armed');
	let recentEvents = $state<DecodedTelemetrySummary[]>([]);
	let selectedSeq = $state<number | null>(null);

	let orbitYaw = $state(0);
	let orbitPitch = $state(0.35);
	let orbitDistance = $state(6.2);
	let dragging = $state(false);
	let dragLastX = 0;
	let dragLastY = 0;

	const SECTOR_HOTKEYS = [
		'/palace',
		'/guard',
		'/graph',
		'/field',
		'/trace',
		'/ledger',
		'/memories'
	];

	const MODE_META: Record<string, { subtitle: string; shader: string; coords: string }> = {
		Palace: {
			subtitle: 'H³ Hyperbolic Chladni Cathedral · 16K Physarum · ReSTIR GI',
			shader: 'environment_sky + strata_chladni + bloom.slang',
			coords: 'H³-00 // UNIFIED CORTEX'
		},
		Guard: {
			subtitle: 'Kerr Singularity (a=0.999) · Einstein Ring · 32-Band Sellmeier Shockwaves',
			shader: 'guard_kerr.slang + 4-Mip Kawase Bloom',
			coords: 'KERR-999 // PRE-TOOL FIREWALL'
		},
		Graph: {
			subtitle: 'FSRS-7 Crystal Shards · 12-Species Physarum Mycelium · Causal Beams',
			shader: 'sim_physarum_agents + causal_edges.slang',
			coords: 'DAG-12 // CAUSAL TOPOLOGY'
		},
		Field: {
			subtitle: 'Horizon-to-Horizon Obsidian Ferrofluid & Live 128² Gray-Scott Turing Ocean',
			shader: 'sim_gray_scott + field_ferrofluid.slang',
			coords: 'FLD-128 // REACTION-DIFFUSION'
		},
		Trace: {
			subtitle: 'Subagent Passport Hyperbolic Fork/Join Tree & ITC Vector-Clock Spine',
			shader: 'strata_chladni + causal_edges.slang',
			coords: 'ITC-64 // PASSPORT LINEAGE'
		},
		Ledger: {
			subtitle: 'Towering 3D BLAKE3 Double-Helix Spire & Ed25519 / ML-DSA-65 Laser Pillars',
			shader: 'ledger_helix + persistence + tonemap.slang',
			coords: 'BLK3-256 // CRYPTOGRAPHIC AUDIT'
		},
		Blackbox: {
			subtitle: 'Zero-Drop Flight Recorder · 256-Byte Binary Frame Scrubber',
			shader: 'ReceiptReplayBuffer · BLAKE3 Helix',
			coords: 'FLT-256 // RING RECORDER'
		},
		Memories: {
			subtitle: 'Concentric Golden FSRS-7 Planetary Memory Orbitals & RSB Salience Flux',
			shader: 'strata_chladni.slang · Orbital Harmonic',
			coords: 'FSRS-07 // MEMORY VAULT'
		}
	};

	let meta = $derived(
		MODE_META[mode] ?? {
			subtitle: `Live ${mode} Telemetry Sector · Q16.16 Deterministic Spine`,
			shader: 'environment_sky + strata_chladni + tonemap.slang',
			coords: `SEC-${mode.slice(0, 3).toUpperCase()} // DETERMINISTIC SPINE`
		}
	);

	let selectedEvent = $derived(
		selectedSeq !== null
			? (recentEvents.find((ev) => ev.seq === selectedSeq) ?? recentEvents[0] ?? null)
			: (recentEvents[0] ?? null)
	);

	let cameraCustom = $derived(
		Math.abs(orbitYaw) > 0.02 ||
			Math.abs(orbitPitch - 0.35) > 0.02 ||
			Math.abs(orbitDistance - 6.2) > 0.05
	);

	let yawDeg = $derived((((Math.round((orbitYaw * 180) / Math.PI) % 360) + 360) % 360));
	let pitchDeg = $derived(Math.round((orbitPitch * 180) / Math.PI));

	let visorHex = $derived(
		pulseTone === 'rose'
			? '#fb7185'
			: pulseTone === 'amber'
				? '#fbbf24'
				: pulseTone === 'emerald'
					? '#34d399'
					: pulseTone === 'violet'
						? '#a78bfa'
						: '#22d3ee'
	);

	let visorBorderGlow = $derived(
		pulseTone === 'rose'
			? 'border-rose-400/35 shadow-[0_0_28px_rgba(244,63,94,0.16)]'
			: pulseTone === 'amber'
				? 'border-amber-400/30 shadow-[0_0_28px_rgba(245,158,11,0.14)]'
				: pulseTone === 'emerald'
					? 'border-emerald-400/30 shadow-[0_0_28px_rgba(16,185,129,0.14)]'
					: pulseTone === 'violet'
						? 'border-violet-400/30 shadow-[0_0_28px_rgba(167,139,250,0.14)]'
						: 'border-cyan-400/25 shadow-[0_0_28px_rgba(34,211,238,0.14)]'
	);

	let latencySparkPoints = $derived.by(() => {
		const pts = latencyHistory.length > 1 ? latencyHistory : [220, 248];
		const maxV = Math.max(800, ...pts);
		const w = 244;
		const h = 38;
		return pts
			.map((v, i) => {
				const x = (i / (pts.length - 1)) * w;
				const y = h - Math.min(1, v / maxV) * (h - 6) - 3;
				return `${x.toFixed(1)},${y.toFixed(1)}`;
			})
			.join(' ');
	});

	let latencyAreaPoints = $derived(`0,38 ${latencySparkPoints} 244,38`);

	$effect(() => {
		host?.setMode(mode);
	});

	onMount(() => {
		if (!canvas) return;
		host = new ObservatoryHost({
			onStatus(st) {
				connected = st.connected;
				wasmReady = st.wasmReady;
				audioReady = st.audioReady;
				sabEnabled = st.sharedArrayBuffer;
				eventsDropped = st.eventsDropped;
				frameCount = st.frameCount;
				lastKind = st.lastKind;
				pulseTone = st.pulseTone;
				pulseEnergy = st.pulseEnergy;
				rsbCount = st.rsbCount;
				passCount = st.passCount;
				warnCount = st.warnCount;
				blockCount = st.blockCount;
				commitCount = st.commitCount;
				passportCount = st.passportCount;
				lastLatencyUs = st.lastLatencyUs;
				latencyHistory = st.latencyHistory;
				fluxSpectrum = st.fluxSpectrum;
				lastRuntime = st.lastRuntime;
				lastTool = st.lastTool;
				lastMerkleTip = st.lastMerkleTip;
				lastPtySlice = st.lastPtySlice;
				recentEvents = st.recentEvents;
				if (!scrubbing && st.frameCount > 0) {
					scrubIndex = st.frameCount - 1;
				}
			}
		});
		void host.mount(canvas, mode);
		return () => {
			host?.destroy();
			host = null;
		};
	});

	function onPointerDown(e: PointerEvent) {
		if (e.button !== 0) return;
		dragging = true;
		dragLastX = e.clientX;
		dragLastY = e.clientY;
		(e.currentTarget as HTMLCanvasElement).setPointerCapture(e.pointerId);
	}

	function onPointerMove(e: PointerEvent) {
		if (!dragging) return;
		const dx = e.clientX - dragLastX;
		const dy = e.clientY - dragLastY;
		dragLastX = e.clientX;
		dragLastY = e.clientY;
		orbitYaw += dx * 0.0075;
		orbitPitch = Math.max(-1.15, Math.min(1.15, orbitPitch + dy * 0.006));
		host?.setCameraOrbit(orbitYaw, orbitPitch, orbitDistance);
	}

	function onPointerUp(e: PointerEvent) {
		if (!dragging) return;
		dragging = false;
		try {
			(e.currentTarget as HTMLCanvasElement).releasePointerCapture(e.pointerId);
		} catch {
			// Ignore if pointer capture already released
		}
	}

	function onWheel(e: WheelEvent) {
		e.preventDefault();
		orbitDistance = Math.max(2.2, Math.min(14.0, orbitDistance + e.deltaY * 0.004));
		host?.setCameraOrbit(orbitYaw, orbitPitch, orbitDistance);
	}

	function resetCamera() {
		orbitYaw = 0;
		orbitPitch = 0.35;
		orbitDistance = 6.2;
		host?.resetCamera();
	}

	function onKeydown(e: KeyboardEvent) {
		if (
			e.target instanceof HTMLInputElement ||
			e.target instanceof HTMLTextAreaElement ||
			e.metaKey ||
			e.ctrlKey ||
			e.altKey
		) {
			return;
		}
		const num = Number(e.key);
		if (num >= 1 && num <= SECTOR_HOTKEYS.length) {
			e.preventDefault();
			void goto(`${base}${SECTOR_HOTKEYS[num - 1]}`);
			return;
		}
		const k = e.key.toLowerCase();
		if (k === 'b') {
			e.preventDefault();
			host?.simulateBurst();
		} else if (k === 'a') {
			e.preventDefault();
			void host?.enableAudio();
		} else if (k === 'h') {
			e.preventDefault();
			hudVisible = !hudVisible;
		} else if (k === 'r') {
			e.preventDefault();
			resetCamera();
		}
	}

	function onScrubInput(e: Event) {
		const idx = Number((e.currentTarget as HTMLInputElement).value);
		scrubIndex = idx;
		scrubbing = idx < frameCount - 1;
		host?.scrubTo(idx);
	}

	function goLive() {
		scrubbing = false;
		if (frameCount > 0) scrubIndex = frameCount - 1;
		host?.resumeLive();
	}

	function toneClass(tone: DecodedTelemetrySummary['tone']): string {
		if (tone === 'emerald') return 'border-emerald-400/45 bg-emerald-500/18 text-emerald-200';
		if (tone === 'amber') return 'border-amber-400/45 bg-amber-500/18 text-amber-200';
		if (tone === 'rose') return 'border-rose-400/50 bg-rose-500/20 text-rose-200';
		if (tone === 'violet') return 'border-violet-400/45 bg-violet-500/18 text-violet-200';
		return 'border-cyan-400/45 bg-cyan-500/18 text-cyan-200';
	}
</script>

<svelte:window onkeydown={onKeydown} />

<div class="relative h-[100dvh] w-full overflow-hidden bg-[#030816] text-[#e8f0f8]">
	<!-- Full-Bleed WebGPU + Slang + CubeCL Observatory Canvas -->
	<canvas
		bind:this={canvas}
		onpointerdown={onPointerDown}
		onpointermove={onPointerMove}
		onpointerup={onPointerUp}
		onpointercancel={onPointerUp}
		onwheel={onWheel}
		ondblclick={resetCamera}
		aria-label="Interactive 3D Observatory Canvas — drag to orbit, scroll to zoom, double-click to reset"
		class="block h-full w-full touch-none {dragging ? 'cursor-grabbing' : 'cursor-grab'}"
	></canvas>

	<!-- Diegetic 2100 Peripheral Optical Visor Overlay (Reticles, Curved Azimuth Arcs, Scan Ticks) -->
	<svg
		aria-hidden="true"
		viewBox="0 0 1440 900"
		preserveAspectRatio="none"
		class="pointer-events-none fixed inset-0 z-10 h-full w-full opacity-80"
	>
		<!-- Outer Corner Optical Registration Reticles -->
		<g stroke={visorHex} stroke-width="1.5" fill="none" opacity={0.42 + pulseEnergy * 0.35}>
			<path d="M 16 96 L 16 68 L 46 68" />
			<path d="M 1424 96 L 1424 68 L 1394 68" />
			<path d="M 16 856 L 16 884 L 46 884" />
			<path d="M 1424 856 L 1424 884 L 1394 884" />
		</g>

		<!-- Curved Peripheral Visor Horizon Arcs Hugging Left & Right Center Field -->
		<g stroke={visorHex} fill="none" opacity="0.24">
			<path d="M 332 190 A 380 380 0 0 0 332 710" stroke-width="1.1" stroke-dasharray="5 7" />
			<path d="M 1108 190 A 380 380 0 0 1 1108 710" stroke-width="1.1" stroke-dasharray="5 7" />
			<circle cx="720" cy="450" r="245" stroke-width="0.75" stroke-dasharray="2 10" opacity="0.55" />
		</g>

		<!-- Center Micro-Crosshair Pitch/Yaw Reference -->
		<g stroke="#38bdf8" stroke-width="1" opacity="0.28">
			<line x1="712" y1="450" x2="717" y2="450" />
			<line x1="723" y1="450" x2="728" y2="450" />
			<line x1="720" y1="442" x2="720" y2="447" />
			<line x1="720" y1="453" x2="720" y2="458" />
		</g>
	</svg>

	<!-- Top-Center Diegetic Sector Compass & Azimuth Tape -->
	<div
		class="pointer-events-none fixed top-[64px] left-1/2 z-20 flex max-w-[92vw] -translate-x-1/2 flex-col items-center text-center"
	>
		<div
			class="flex items-center gap-2.5 rounded-full border bg-[#040a1a]/62 px-4 py-1 font-mono text-[10px] tracking-[0.24em] uppercase backdrop-blur-xl transition-all {visorBorderGlow}"
		>
			<span class="text-cyan-400/80">{meta.coords}</span>
			<span class="text-slate-600">·</span>
			<span class="font-semibold text-white">{mode}</span>
			<span class="text-slate-600">·</span>
			<span class="text-cyan-300/90">AZ {String(yawDeg).padStart(3, '0')}°</span>
			<span class="text-slate-600">/</span>
			<span class="text-amber-300/90">EL {pitchDeg >= 0 ? `+${pitchDeg}` : pitchDeg}°</span>
		</div>
		<p
			class="mt-1 max-w-xl truncate font-mono text-[11px] tracking-wide text-cyan-100/75 drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)]"
		>
			{meta.subtitle}
		</p>

		<!-- Compact Telemetry Strip for < xl viewports -->
		{#if hudVisible}
			<div
				class="mt-2 flex items-center gap-3 rounded-full border border-cyan-400/25 bg-[#040a1a]/72 px-3.5 py-1 font-mono text-[10px] backdrop-blur-xl xl:hidden"
			>
				<span class="text-emerald-300">{lastLatencyUs}µs</span>
				<span class="text-slate-600">·</span>
				<span class="text-cyan-300">RSB {rsbCount}</span>
				<span class="text-slate-600">·</span>
				<span>
					<span class="text-emerald-300">{passCount}</span>/<span class="text-rose-400"
						>{blockCount}</span
					>
				</span>
				<span class="text-slate-600">·</span>
				<span class="text-amber-300">C {commitCount}</span>
			</div>
		{/if}
	</div>

	{#if hudVisible}
		<!-- Left Diegetic Visor Rail -->
		<aside
			aria-label="Live Telemetry Metrics"
			class="pointer-events-auto fixed top-[72px] bottom-[80px] left-4 z-30 hidden w-[292px] flex-col gap-3 overflow-hidden xl:flex"
		>
			<!-- Deterministic Spine + Live Hook Latency Micro-Oscilloscope -->
			<section
				class="relative overflow-hidden rounded-2xl border bg-[#040b1c]/54 p-3.5 backdrop-blur-xl transition-all {visorBorderGlow}"
			>
				<div
					class="pointer-events-none absolute inset-x-0 top-0 h-[1px] bg-gradient-to-r from-transparent via-cyan-300/70 to-transparent"
				></div>

				<div class="mb-2.5 flex items-center justify-between">
					<div class="flex items-center gap-1.5">
						<span class="h-1.5 w-1.5 rounded-full bg-cyan-300 shadow-[0_0_8px_#22d3ee]"></span>
						<span class="font-mono text-[10px] font-semibold tracking-[0.22em] text-cyan-200 uppercase">
							Telemetry Spine
						</span>
					</div>
					<span class="font-mono text-[10px] text-cyan-300/60">256B · Q16.16</span>
				</div>

				<div class="grid grid-cols-2 gap-2">
					<div class="rounded-xl border border-cyan-400/15 bg-[#061126]/65 p-2.5">
						<div class="font-mono text-[9px] tracking-wider text-slate-400">HOOK LATENCY</div>
						<div class="mt-0.5 font-mono text-base font-semibold text-emerald-300">
							{lastLatencyUs} µs
						</div>
					</div>
					<div class="rounded-xl border border-cyan-400/15 bg-[#061126]/65 p-2.5">
						<div class="font-mono text-[9px] tracking-wider text-slate-400">RSB RECALLS</div>
						<div class="mt-0.5 font-mono text-base font-semibold text-cyan-300">
							{rsbCount}
						</div>
					</div>
					<div class="rounded-xl border border-cyan-400/15 bg-[#061126]/65 p-2.5">
						<div class="font-mono text-[9px] tracking-wider text-slate-400">PASS / BLOCK</div>
						<div class="mt-0.5 font-mono text-base font-semibold">
							<span class="text-emerald-300">{passCount}</span>
							<span class="mx-1 text-slate-600">/</span>
							<span class="text-rose-400">{blockCount}</span>
						</div>
					</div>
					<div class="rounded-xl border border-cyan-400/15 bg-[#061126]/65 p-2.5">
						<div class="font-mono text-[9px] tracking-wider text-slate-400">STRATA / FORK</div>
						<div class="mt-0.5 font-mono text-base font-semibold text-amber-300">
							{commitCount}
							<span class="mx-1 text-slate-600">/</span>
							<span class="text-violet-300">{passportCount}</span>
						</div>
					</div>
				</div>

				<!-- Rolling Sub-Millisecond Latency Oscilloscope -->
				<div class="mt-2.5 rounded-xl border border-cyan-400/15 bg-[#030816]/75 px-2.5 py-2">
					<div class="mb-1 flex items-center justify-between font-mono text-[9px]">
						<span class="tracking-widest text-emerald-300/85 uppercase">PreToolUse Waveform</span>
						<span class="text-slate-400">CEIL &lt; 5000 µs</span>
					</div>
					<svg viewBox="0 0 244 38" class="h-9 w-full overflow-visible">
						<defs>
							<linearGradient id="latFill" x1="0" y1="0" x2="0" y2="1">
								<stop offset="0%" stop-color="#34d399" stop-opacity="0.38" />
								<stop offset="100%" stop-color="#22d3ee" stop-opacity="0.02" />
							</linearGradient>
						</defs>
						<line
							x1="0"
							y1="8"
							x2="244"
							y2="8"
							stroke="#334155"
							stroke-width="0.6"
							stroke-dasharray="2 4"
						/>
						<polygon points={latencyAreaPoints} fill="url(#latFill)" />
						<polyline
							points={latencySparkPoints}
							fill="none"
							stroke="#34d399"
							stroke-width="1.6"
							stroke-linecap="round"
							stroke-linejoin="round"
						/>
					</svg>
				</div>
			</section>

			<!-- Live Binary Frame Stream -->
			<section
				class="relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-2xl border bg-[#040b1c]/54 p-3.5 backdrop-blur-xl transition-all {visorBorderGlow}"
			>
				<div class="mb-2 flex items-center justify-between">
					<span class="font-mono text-[10px] font-semibold tracking-[0.2em] text-cyan-100 uppercase">
						Live Event Stream
					</span>
					<span class="font-mono text-[10px] text-cyan-300/70">{frameCount} pkts</span>
				</div>
				{#if recentEvents.length === 0}
					<div
						class="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-cyan-400/20 bg-[#040a1a]/45 px-3 text-center"
					>
						<p class="font-mono text-[11px] text-cyan-200/85">
							16,384 Physarum Agents · 48 Shards Active
						</p>
						<p class="mt-1 font-mono text-[10px] text-slate-400">
							Press [B] or BURST · Drag to orbit 3D world
						</p>
					</div>
				{:else}
					<div class="flex min-h-0 flex-1 flex-col gap-1.5 overflow-y-auto pr-0.5">
						{#each recentEvents as ev (ev.seq)}
							<button
								type="button"
								onclick={() => (selectedSeq = ev.seq)}
								class="flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left transition-all {selectedEvent?.seq ===
								ev.seq
									? 'border-cyan-300/60 bg-cyan-400/15 shadow-[0_0_14px_rgba(34,211,238,0.18)]'
									: 'border-cyan-400/12 bg-[#061126]/65 hover:border-cyan-400/35'}"
							>
								<span
									class="shrink-0 rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider {toneClass(
										ev.tone
									)}"
								>
									{ev.badge}
								</span>
								<span class="min-w-0 flex-1 truncate font-mono text-[10px] text-slate-200">
									{ev.detail}
								</span>
							</button>
						{/each}
					</div>
				{/if}
			</section>
		</aside>

		<!-- Right Diegetic Inspector Rail -->
		<aside
			aria-label="Subsystem Inspector"
			class="pointer-events-auto fixed top-[72px] right-4 bottom-[80px] z-30 hidden w-[292px] flex-col gap-3 overflow-hidden xl:flex"
		>
			<!-- GPU Compute Pipeline & 16-Band Causal Flux Spectrum -->
			<section
				class="relative overflow-hidden rounded-2xl border bg-[#040b1c]/54 p-3.5 backdrop-blur-xl transition-all {visorBorderGlow}"
			>
				<div
					class="pointer-events-none absolute inset-x-0 top-0 h-[1px] bg-gradient-to-r from-transparent via-amber-300/70 to-transparent"
				></div>

				<div class="mb-2 flex items-center justify-between">
					<span class="font-mono text-[10px] font-semibold tracking-[0.2em] text-amber-300 uppercase">
						Slang + CubeCL Pipe
					</span>
					<span class="rounded border border-cyan-400/25 bg-cyan-400/10 px-1.5 py-0.5 font-mono text-[9px] text-cyan-200">
						{lastRuntime}
					</span>
				</div>

				<div class="space-y-1.5 font-mono text-[10.5px]">
					<div class="flex items-center justify-between gap-2">
						<span class="text-slate-400">Active Kernels</span>
						<span class="truncate text-cyan-200">{meta.shader}</span>
					</div>
					<div class="flex items-center justify-between gap-2">
						<span class="text-slate-400">Merkle Tip</span>
						<span class="truncate text-amber-200">0x{lastMerkleTip}</span>
					</div>
					<div class="flex items-center justify-between gap-2">
						<span class="text-slate-400">Operator Gate</span>
						<span class="truncate text-slate-100">{lastTool} · {warnCount} warn</span>
					</div>
				</div>

				<!-- 16-Band Causal Flux & KEMAR Spatial Spectrum -->
				<div class="mt-2.5 rounded-xl border border-cyan-400/15 bg-[#030816]/75 px-2.5 py-2">
					<div class="mb-1.5 flex items-center justify-between font-mono text-[9px]">
						<span class="tracking-widest text-cyan-300/85 uppercase">Causal / KEMAR Flux</span>
						<span class="text-amber-300/85">{(pulseEnergy * 100).toFixed(0)}% HDR</span>
					</div>
					<div class="flex h-8 items-end gap-1">
						{#each fluxSpectrum as bar, bIdx (bIdx)}
							<div
								class="flex-1 rounded-t-xs transition-all duration-75"
								style="height: {Math.round(Math.max(14, bar * 100))}%; background: {bIdx > 11
									? 'linear-gradient(to top, #f43f5e, #fbbf24)'
									: bIdx > 6
										? 'linear-gradient(to top, #8b5cf6, #22d3ee)'
										: 'linear-gradient(to top, #0ea5e9, #34d399)'}; opacity: {(0.55 + bar * 0.45).toFixed(2)};"
							></div>
						{/each}
					</div>
				</div>
			</section>

			<!-- Selected Binary Frame Inspector -->
			{#if selectedEvent}
				<section
					class="rounded-2xl border bg-[#040b1c]/54 p-3.5 backdrop-blur-xl transition-all {visorBorderGlow}"
				>
					<div class="mb-1.5 flex items-center justify-between">
						<span class="font-mono text-[10px] font-semibold tracking-[0.2em] text-violet-300 uppercase">
							Packet #{selectedEvent.seq}
						</span>
						<span
							class="rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold {toneClass(
								selectedEvent.tone
							)}"
						>
							{selectedEvent.badge}
						</span>
					</div>
					<div class="font-mono text-[11px] font-medium text-white">{selectedEvent.kindName}</div>
					<div class="mt-0.5 font-mono text-[10px] break-words text-cyan-100/75">
						{selectedEvent.detail}
					</div>
				</section>
			{/if}

			<!-- Live 3D PTY Quad / Diff Slice Preview -->
			<section
				class="flex min-h-0 flex-1 flex-col rounded-2xl border bg-[#040b1c]/54 p-3.5 backdrop-blur-xl transition-all {visorBorderGlow}"
			>
				<div class="mb-2 flex items-center justify-between">
					<span class="font-mono text-[10px] font-semibold tracking-[0.2em] text-emerald-300 uppercase">
						PTY Hologram · OSC 133
					</span>
					<span class="font-mono text-[9px] text-cyan-300/60">WORLD + HUD</span>
				</div>
				<pre
					class="min-h-0 flex-1 overflow-auto rounded-xl border border-cyan-400/15 bg-[#020611]/82 p-3 font-mono text-[10.5px] leading-relaxed whitespace-pre-wrap text-emerald-200">{lastPtySlice}</pre>
			</section>
		</aside>
	{/if}

	<!-- Bottom Flight-Recorder Visor Dock -->
	<div
		class="pointer-events-auto fixed bottom-3.5 left-1/2 z-40 flex h-11 max-w-[95vw] -translate-x-1/2 items-center gap-2.5 overflow-x-auto rounded-full border bg-[#040a1a]/76 px-4 font-mono text-[11px] whitespace-nowrap backdrop-blur-2xl transition-all {visorBorderGlow}"
	>
		<span
			class="h-2 w-2 shrink-0 rounded-full {connected
				? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
				: 'bg-cyan-400 shadow-[0_0_8px_#22d3ee]'}"
		></span>
		<span class="text-slate-200">{connected ? 'WS LIVE' : 'SIM ARMED'}</span>
		<span class="text-slate-700">|</span>
		<span
			class="rounded border px-1.5 py-0.5 text-[10px] font-semibold {wasmReady
				? 'border-emerald-400/40 bg-emerald-400/15 text-emerald-200'
				: 'border-cyan-400/35 bg-cyan-400/12 text-cyan-200'}"
		>
			{wasmReady ? 'WGPU+SLANG' : 'OPTICAL 2D'}
		</span>
		<span class="text-slate-700">|</span>
		<span class="text-[10px] text-cyan-200/80">ZOOM {(6.2 / orbitDistance).toFixed(2)}×</span>
		<span class="text-slate-700">|</span>
		<span class="max-w-[135px] truncate text-amber-300">{lastKind}</span>

		{#if eventsDropped > 0}
			<span class="rounded bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
				DROP: {eventsDropped}
			</span>
		{/if}

		{#if frameCount > 1}
			<input
				type="range"
				min="0"
				max={Math.max(0, frameCount - 1)}
				value={scrubIndex}
				oninput={onScrubInput}
				aria-label="Black-box telemetry replay scrubber"
				class="w-24 accent-cyan-400"
			/>
			{#if scrubbing}
				<button
					type="button"
					onclick={goLive}
					class="rounded-full bg-cyan-500/25 px-2 py-0.5 text-[10px] text-cyan-100 hover:bg-cyan-500/35"
				>
					LIVE
				</button>
			{/if}
		{/if}

		<button
			type="button"
			onclick={() => host?.simulateBurst()}
			title="Fire 6-channel telemetry burst [B]"
			class="rounded-full border border-amber-400/50 bg-amber-400/15 px-3 py-0.5 text-[10px] font-semibold tracking-wider text-amber-200 uppercase shadow-[0_0_12px_rgba(251,191,36,0.2)] transition-all hover:bg-amber-400/28"
		>
			Burst
		</button>

		<button
			type="button"
			onclick={() => host?.enableAudio()}
			title={sabEnabled
				? 'SharedArrayBuffer AudioWorklet ready [A]'
				: 'MessagePort AudioWorklet fallback [A]'}
			class="rounded-full border border-cyan-400/40 bg-cyan-400/12 px-2.5 py-0.5 text-[10px] tracking-wider text-cyan-200 uppercase transition-colors hover:bg-cyan-400/25"
		>
			{audioReady ? 'KEMAR ON' : 'AUDIO'}
		</button>

		{#if cameraCustom}
			<button
				type="button"
				onclick={resetCamera}
				title="Reset 3D camera orbit [R]"
				class="rounded-full border border-violet-400/45 bg-violet-400/15 px-2.5 py-0.5 text-[10px] tracking-wider text-violet-200 uppercase transition-colors hover:bg-violet-400/25"
			>
				Reset Cam
			</button>
		{/if}

		<button
			type="button"
			onclick={() => (hudVisible = !hudVisible)}
			title="Toggle HUD rails [H]"
			class="hidden rounded-full border border-cyan-400/25 bg-slate-900/60 px-2.5 py-0.5 text-[10px] tracking-wider text-slate-200 uppercase transition-colors hover:border-cyan-300/50 hover:text-white xl:inline"
		>
			{hudVisible ? 'Hide HUD' : 'Show HUD'}
		</button>
	</div>
</div>
