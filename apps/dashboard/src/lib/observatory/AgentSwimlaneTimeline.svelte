<script lang="ts">
	import type { DecodedTelemetrySummary } from '$lib/wasm/observatory-bridge';

	interface Props {
		events: DecodedTelemetrySummary[];
		codingAgents: string[];
		selectedEventUid: string | null;
		frameCount: number;
		scrubIndex: number;
		scrubbing: boolean;
		onSelectEvent: (ev: DecodedTelemetrySummary) => void;
		onScrub: (idx: number) => void;
		onStepFrame: (delta: -1 | 1) => void;
		onResumeLive: () => void;
		onJumpLatestStop: () => void;
	}

	let {
		events,
		codingAgents,
		selectedEventUid,
		frameCount,
		scrubIndex,
		scrubbing,
		onSelectEvent,
		onScrub,
		onStepFrame,
		onResumeLive,
		onJumpLatestStop
	}: Props = $props();

	interface SwimlaneTrack {
		id: string;
		label: string;
		isStrata: boolean;
		stopCount: number;
		totalCount: number;
		items: Array<{
			ev: DecodedTelemetrySummary;
			pct: number;
		}>;
	}

	const hasAnyStop = $derived(events.some((e) => e.verdict === 'STOPPED'));

	const timeBounds = $derived.by(() => {
		if (events.length === 0) {
			const now = Date.now();
			return { minTs: now - 60_000, spanMs: 60_000 };
		}
		let minTs = Infinity;
		let maxTs = -Infinity;
		for (const ev of events) {
			if (ev.timestampMs < minTs) minTs = ev.timestampMs;
			if (ev.timestampMs > maxTs) maxTs = ev.timestampMs;
		}
		if (!Number.isFinite(minTs) || !Number.isFinite(maxTs)) {
			const now = Date.now();
			return { minTs: now - 60_000, spanMs: 60_000 };
		}
		const spanMs = Math.max(2000, maxTs - minTs);
		return { minTs, spanMs };
	});

	const tracks = $derived.by<SwimlaneTrack[]>(() => {
		const agentNames = [...codingAgents];
		for (const ev of events) {
			if (ev.actorKind === 'agent' && ev.runtime && !agentNames.includes(ev.runtime)) {
				agentNames.push(ev.runtime);
			}
		}

		const computePct = (ev: DecodedTelemetrySummary, idxInTrack: number, trackLen: number): number => {
			if (events.length <= 1 || timeBounds.spanMs <= 2000) {
				if (trackLen <= 1) return 86;
				return 10 + ((trackLen - 1 - idxInTrack) / Math.max(1, trackLen - 1)) * 82;
			}
			const raw = ((ev.timestampMs - timeBounds.minTs) / timeBounds.spanMs) * 86 + 7;
			return Math.max(5, Math.min(95, raw));
		};

		const built: SwimlaneTrack[] = [];

		for (const agent of agentNames) {
			const matching = events.filter((e) => e.actorKind === 'agent' && e.runtime === agent);
			const stops = matching.filter((e) => e.verdict === 'STOPPED').length;
			built.push({
				id: `agent:${agent}`,
				label: agent,
				isStrata: false,
				stopCount: stops,
				totalCount: matching.length,
				items: matching.slice(0, 64).map((ev, i, arr) => ({
					ev,
					pct: computePct(ev, i, arr.length)
				}))
			});
		}

		// Fallback unassigned coding-agent commands if an event arrived without runtime ID
		const genericAgentEvents = events.filter((e) => e.actorKind === 'agent' && !e.runtime);
		if (genericAgentEvents.length > 0 && built.length === 0) {
			built.push({
				id: 'agent:Coding Agent',
				label: 'Coding Agent',
				isStrata: false,
				stopCount: genericAgentEvents.filter((e) => e.verdict === 'STOPPED').length,
				totalCount: genericAgentEvents.length,
				items: genericAgentEvents.slice(0, 64).map((ev, i, arr) => ({
					ev,
					pct: computePct(ev, i, arr.length)
				}))
			});
		}

		if (built.length === 0) {
			built.push({
				id: 'agent:idle',
				label: 'Coding Agents',
				isStrata: false,
				stopCount: 0,
				totalCount: 0,
				items: []
			});
		}

		// Dedicated Strata Memory track below agent tracks (never pretends to be an AI agent)
		const strataEvents = events.filter((e) => e.actorKind !== 'agent');
		built.push({
			id: 'strata:memory',
			label: 'Strata Memory',
			isStrata: true,
			stopCount: strataEvents.filter((e) => e.verdict === 'STOPPED').length,
			totalCount: strataEvents.length,
			items: strataEvents.slice(0, 64).map((ev, i, arr) => ({
				ev,
				pct: computePct(ev, i, arr.length)
			}))
		});

		return built;
	});

	function handleRangeInput(e: Event): void {
		const input = e.currentTarget as HTMLInputElement;
		onScrub(Number(input.value));
	}
</script>

<section class="v-swimlane-pane" aria-label="Multi-Agent Execution Swimlanes">
	<div class="v-swimlane-toolbar">
		<div class="v-toolbar-left">
			<button
				type="button"
				class="v-live-btn"
				data-live={!scrubbing ? 'true' : 'false'}
				onclick={onResumeLive}
				title={scrubbing ? 'Return to live telemetry tail' : 'Locked to live telemetry stream'}
			>
				<span class="v-live-diamond"></span>
				<span>{scrubbing ? 'Scrubbed' : 'Live'}</span>
			</button>

			<button
				type="button"
				class="v-step-btn"
				disabled={frameCount === 0 || scrubIndex <= 0}
				onclick={() => onStepFrame(-1)}
				title="Step backward one frame [,]"
				aria-label="Step backward one frame"
			>
				‹
			</button>
			<button
				type="button"
				class="v-step-btn"
				disabled={frameCount === 0 || scrubIndex >= frameCount - 1}
				onclick={() => onStepFrame(1)}
				title="Step forward one frame [.]"
				aria-label="Step forward one frame"
			>
				›
			</button>

			<div class="v-scrubber-track">
				<input
					type="range"
					min="0"
					max={Math.max(0, frameCount - 1)}
					value={frameCount > 0 ? scrubIndex : 0}
					disabled={frameCount === 0}
					oninput={handleRangeInput}
					aria-label="Replay telemetry frame scrubber"
				/>
				<span class="v-frame-readout">
					{frameCount > 0 ? `${scrubIndex + 1}/${frameCount}` : '0 frames'}
				</span>
			</div>
		</div>

		<button
			type="button"
			class="v-stop-jump-btn"
			disabled={!hasAnyStop}
			onclick={onJumpLatestStop}
			title="Zoom into most recent STOPPED command [B]"
		>
			Latest Stop [B]
		</button>
	</div>

	<div class="v-tracks-scroll">
		{#each tracks as track (track.id)}
			<div class="v-track-row" data-strata={track.isStrata ? 'true' : 'false'}>
				<div class="v-track-header">
					<span class="v-track-title">
						<span
							class="v-track-diamond"
							data-strata={track.isStrata ? 'true' : 'false'}
							data-alert={track.stopCount > 0 ? 'true' : 'false'}
						></span>
						<span class="v-track-name">{track.label}</span>
					</span>
					<span class="v-track-stats">
						{#if track.totalCount === 0}
							Idle
						{:else if track.stopCount > 0}
							<span class="v-stat-stop">{track.stopCount} stop</span> · {track.totalCount}
						{:else}
							{track.totalCount}
						{/if}
					</span>
				</div>

				<div class="v-track-timeline">
					<div class="v-track-axis"></div>
					{#if track.items.length === 0}
						<span class="v-track-idle-note">
							{track.isStrata ? 'No Strata writes in session window' : 'Waiting for vestige-hook events'}
						</span>
					{:else}
						{#each track.items as item (item.ev.uid)}
							{@const selected = selectedEventUid === item.ev.uid}
							{@const kindClass =
								item.ev.verdict === 'STOPPED'
									? 'stop'
									: item.ev.verdict === 'RECALLED' || item.ev.verdict === 'SAVED'
										? 'memory'
										: 'allow'}
							<button
								type="button"
								class="v-span-marker"
								data-kind={kindClass}
								data-selected={selected ? 'true' : 'false'}
								style="left: {item.pct.toFixed(2)}%;"
								onclick={() => onSelectEvent(item.ev)}
								title="{item.ev.verdict} · {item.ev.source} · {item.ev.headline}{item.ev.ruleId ? ` (${item.ev.ruleId})` : ''}"
								aria-label="{item.ev.verdict} {item.ev.source} {item.ev.headline}"
							></button>
						{/each}
					{/if}
				</div>
			</div>
		{/each}
	</div>
</section>

<style>
	.v-swimlane-pane {
		display: flex;
		flex-direction: column;
		width: 46%;
		min-width: 320px;
		height: 100%;
		background: #090B0E;
		border-right: 1px solid #232C38;
	}

	.v-swimlane-toolbar {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		height: 28px;
		padding: 0 8px;
		background: #0E1217;
		border-bottom: 1px solid #232C38;
		flex-shrink: 0;
	}

	.v-toolbar-left {
		display: flex;
		align-items: center;
		gap: 5px;
		flex: 1;
		min-width: 0;
	}

	.v-live-btn {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 20px;
		padding: 0 9px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 5px 100%, 0 calc(100% - 5px));
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
		flex-shrink: 0;
	}

	.v-live-btn[data-live='true'] {
		border-color: rgba(40, 199, 128, 0.55);
		color: #28C780;
	}

	.v-live-btn[data-live='false'] {
		border-color: #F79009;
		color: #F79009;
	}

	.v-live-diamond {
		width: 6px;
		height: 6px;
		background: currentColor;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-step-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 24px;
		height: 20px;
		padding: 0;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #EDF2F7;
		font-family: inherit;
		font-size: 12px;
		font-weight: 700;
		cursor: pointer;
		flex-shrink: 0;
	}

	.v-step-btn:hover:not(:disabled) {
		border-color: #36BFFA;
		color: #36BFFA;
	}

	.v-step-btn:disabled {
		opacity: 0.38;
		cursor: default;
	}

	.v-scrubber-track {
		display: flex;
		align-items: center;
		gap: 7px;
		flex: 1;
		min-width: 72px;
	}

	.v-scrubber-track input[type='range'] {
		flex: 1;
		min-width: 48px;
		height: 16px;
		margin: 0;
	}

	.v-scrubber-track input[type='range']:disabled {
		opacity: 0.35;
	}

	.v-frame-readout {
		font-size: 10px;
		color: #6E7E91;
		white-space: nowrap;
		font-variant-numeric: tabular-nums;
	}

	.v-stop-jump-btn {
		height: 20px;
		padding: 0 10px;
		background: rgba(240, 68, 56, 0.1);
		border: 1px solid rgba(240, 68, 56, 0.55);
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #F04438;
		font-family: inherit;
		font-size: 10px;
		font-weight: 600;
		white-space: nowrap;
		cursor: pointer;
		flex-shrink: 0;
	}

	.v-stop-jump-btn:hover:not(:disabled) {
		background: rgba(240, 68, 56, 0.2);
		border-color: #F04438;
	}

	.v-stop-jump-btn:disabled {
		opacity: 0.35;
		background: #141A21;
		border-color: #232C38;
		color: #6E7E91;
		cursor: default;
	}

	.v-tracks-scroll {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
	}

	.v-track-row {
		display: grid;
		grid-template-columns: 146px 1fr;
		min-height: 36px;
		border-bottom: 1px solid #19202A;
		background: #090B0E;
	}

	.v-track-row[data-strata='true'] {
		background: #0B0F14;
		border-top: 1px solid #232C38;
	}

	.v-track-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 6px;
		padding: 0 9px;
		border-right: 1px solid #19202A;
		font-size: 11px;
	}

	.v-track-title {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
	}

	.v-track-diamond {
		width: 6px;
		height: 6px;
		flex-shrink: 0;
		background: #28C780;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-track-diamond[data-strata='true'] {
		background: #36BFFA;
	}

	.v-track-diamond[data-alert='true'] {
		background: #F04438;
	}

	.v-track-name {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		color: #EDF2F7;
		font-weight: 500;
	}

	.v-track-stats {
		font-size: 10px;
		color: #6E7E91;
		white-space: nowrap;
		font-variant-numeric: tabular-nums;
	}

	.v-stat-stop {
		color: #F04438;
	}

	.v-track-timeline {
		position: relative;
		display: flex;
		align-items: center;
		padding: 0 10px;
		overflow: hidden;
	}

	.v-track-axis {
		position: absolute;
		left: 8px;
		right: 8px;
		top: 50%;
		height: 1px;
		background: #171E28;
		pointer-events: none;
	}

	.v-track-idle-note {
		position: relative;
		z-index: 1;
		font-size: 10px;
		color: #6E7E91;
	}

	.v-span-marker {
		position: absolute;
		top: 50%;
		padding: 0;
		border: 0;
		border-radius: 0;
		cursor: pointer;
		transform: translate(-50%, -50%);
		transition: transform 120ms ease, filter 120ms ease;
		z-index: 2;
	}

	/* STOPPED = sculpted 5-vertex crimson arrest pylon spike (zero plain rectangle) */
	.v-span-marker[data-kind='stop'] {
		width: 11px;
		height: 21px;
		background: #F04438;
		clip-path: polygon(50% 0%, 100% 26%, 80% 100%, 20% 100%, 0% 26%);
		z-index: 4;
	}

	/* ALLOWED = forward-swept emerald chevron wedge (zero plain rectangle) */
	.v-span-marker[data-kind='allow'] {
		width: 8px;
		height: 13px;
		background: #28C780;
		clip-path: polygon(0% 0%, 68% 0%, 100% 50%, 68% 100%, 0% 100%, 30% 50%);
		z-index: 2;
	}

	/* MEMORY RECALLED / SAVED = swept cyan diamond blade */
	.v-span-marker[data-kind='memory'] {
		width: 11px;
		height: 10px;
		background: #36BFFA;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
		z-index: 3;
	}

	.v-span-marker:hover,
	.v-span-marker[data-selected='true'] {
		outline: none;
		transform: translate(-50%, -50%) scale(1.26);
		filter: drop-shadow(0 0 3px #36BFFA);
		z-index: 6;
	}
</style>
