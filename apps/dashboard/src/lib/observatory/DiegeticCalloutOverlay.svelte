<script lang="ts">
	import type { ProjectedDiegeticCallout, SignalTone } from '$lib/wasm/observatory-bridge';

	interface Props {
		callouts: ProjectedDiegeticCallout[];
		onSelectCallout?: (callout: ProjectedDiegeticCallout) => void;
	}

	let { callouts, onSelectCallout }: Props = $props();

	const CUT_TR = 13;
	const CUT_BL = 9;

	function accentFor(tone: SignalTone, focused: boolean): string {
		if (focused && tone !== 'crimson') return '#36BFFA';
		if (tone === 'crimson') return '#F04438';
		if (tone === 'emerald') return '#28C780';
		if (tone === 'amber') return '#F79009';
		return '#36BFFA';
	}

	function plateAnchorX(c: ProjectedDiegeticCallout): number {
		if (c.tx <= c.boxX) return c.boxX;
		if (c.tx >= c.boxX + c.boxW) return c.boxX + c.boxW;
		return c.elbowX < c.boxX + c.boxW * 0.5 ? c.boxX : c.boxX + c.boxW;
	}

	function plateAnchorY(c: ProjectedDiegeticCallout): number {
		return Math.round(c.boxY + c.boxH * 0.5);
	}

	function bladeOuterPoints(w: number, h: number): string {
		return `0.6,0.6 ${w - CUT_TR},0.6 ${w - 0.6},${CUT_TR} ${w - 0.6},${h - 0.6} ${CUT_BL},${h - 0.6} 0.6,${h - CUT_BL}`;
	}

	function bladeWedgePoints(h: number): string {
		const mid = (h * 0.5).toFixed(1);
		return `0.6,0.6 5.4,0.6 3.2,${mid} ${CUT_BL + 2.6},${h - 0.6} ${CUT_BL},${h - 0.6} 0.6,${h - CUT_BL}`;
	}
</script>

{#if callouts.length > 0}
	<!-- Decorative geometric vector layer: strictly zero interactive roles inside aria-hidden -->
	<svg class="v-diegetic-svg" aria-hidden="true">
		{#each callouts as c (c.key)}
			{@const stroke = accentFor(c.tone, c.focused)}
			{@const ax = plateAnchorX(c)}
			{@const ay = plateAnchorY(c)}
			<g opacity={c.suppressed ? 0.42 : 0.95}>
				<!-- Outer sculpted 4-vertex diamond target reticle (zero circles) -->
				<polygon
					points="{c.tx},{c.ty - 7} {c.tx + 7},{c.ty} {c.tx},{c.ty + 7} {c.tx - 7},{c.ty}"
					fill="#090B0E"
					fill-opacity="0.78"
					stroke={stroke}
					stroke-width={c.focused ? '1.75' : '1.25'}
					shape-rendering="geometricPrecision"
				/>
				{#if c.tone === 'crimson'}
					<path
						d="M {c.tx - 3} {c.ty - 3} L {c.tx + 3} {c.ty + 3} M {c.tx + 3} {c.ty - 3} L {c.tx - 3} {c.ty + 3}"
						stroke={stroke}
						stroke-width="1.2"
					/>
				{:else if c.focused}
					<polygon
						points="{c.tx},{c.ty - 3} {c.tx + 3},{c.ty} {c.tx},{c.ty + 3} {c.tx - 3},{c.ty}"
						fill={stroke}
					/>
				{/if}

				<!-- 45-degree chamfered blueprint leader arm + elbow joint -->
				<polyline
					points="{c.tx},{c.ty} {c.elbowX},{c.elbowY} {ax},{ay}"
					fill="none"
					stroke={stroke}
					stroke-opacity={c.focused ? '0.96' : '0.68'}
					stroke-width={c.focused ? '1.5' : '1.05'}
					shape-rendering="geometricPrecision"
				/>
				<polygon
					points="{c.elbowX},{c.elbowY - 2.5} {c.elbowX + 2.5},{c.elbowY} {c.elbowX},{c.elbowY + 2.5} {c.elbowX - 2.5},{c.elbowY}"
					fill={stroke}
				/>
			</g>
		{/each}
	</svg>

	<!-- Accessible interactive 6-vertex 45-degree chamfered telemetry blades -->
	<div class="v-callout-layer">
		{#each callouts as c (c.key)}
			{@const accent = accentFor(c.tone, c.focused)}
			<button
				type="button"
				class="v-callout-plate"
				data-tone={c.tone}
				data-focused={c.focused ? 'true' : 'false'}
				data-suppressed={c.suppressed ? 'true' : 'false'}
				style="transform: translate3d({c.boxX}px, {c.boxY}px, 0); width: {c.boxW}px; height: {c.boxH}px; --plate-accent: {accent};"
				onclick={() => onSelectCallout?.(c)}
				title="{c.eyebrow} — {c.primary}"
			>
				<svg
					class="v-plate-chassis"
					width={c.boxW}
					height={c.boxH}
					viewBox="0 0 {c.boxW} {c.boxH}"
					aria-hidden="true"
				>
					<polygon
						class="v-plate-poly"
						points={bladeOuterPoints(c.boxW, c.boxH)}
						shape-rendering="geometricPrecision"
					/>
					<polygon
						class="v-plate-wedge"
						points={bladeWedgePoints(c.boxH)}
						fill={accent}
						shape-rendering="geometricPrecision"
					/>
					<polyline
						points="{c.boxW - CUT_TR},0.6 {c.boxW - 0.6},{CUT_TR}"
						fill="none"
						stroke={accent}
						stroke-width={c.focused ? '1.8' : '1.3'}
						shape-rendering="geometricPrecision"
					/>
				</svg>
				<span class="v-plate-eyebrow">{c.eyebrow}</span>
				<span class="v-plate-headline">{c.primary}</span>
			</button>
		{/each}
	</div>
{/if}

<style>
	.v-diegetic-svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		z-index: 14;
		overflow: hidden;
	}

	.v-callout-layer {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		z-index: 15;
		overflow: hidden;
	}

	.v-callout-plate {
		position: absolute;
		top: 0;
		left: 0;
		display: flex;
		flex-direction: column;
		justify-content: center;
		gap: 2px;
		padding: 4px 12px 4px 12px;
		background: transparent;
		border: 0;
		border-radius: 0;
		clip-path: polygon(
			0 0,
			calc(100% - 13px) 0,
			100% 13px,
			100% 100%,
			9px 100%,
			0 calc(100% - 9px)
		);
		color: #EDF2F7;
		font-family: inherit;
		text-align: left;
		pointer-events: auto;
		cursor: pointer;
	}

	.v-plate-chassis {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		z-index: 0;
	}

	.v-plate-poly {
		fill: rgba(14, 18, 24, 0.94);
		stroke: #2A3646;
		stroke-width: 1.15;
	}

	.v-callout-plate:hover .v-plate-poly,
	.v-callout-plate[data-focused='true'] .v-plate-poly {
		fill: rgba(20, 27, 36, 0.97);
		stroke: var(--plate-accent);
		stroke-width: 1.45;
	}

	.v-callout-plate:focus-visible {
		outline: none;
	}

	.v-callout-plate[data-suppressed='true'] {
		opacity: 0.55;
	}

	.v-plate-eyebrow {
		position: relative;
		z-index: 1;
		display: block;
		width: 100%;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-size: 9.5px;
		line-height: 1.25;
		color: #A3B1C2;
		font-variant-numeric: tabular-nums;
	}

	.v-callout-plate[data-tone='crimson'] .v-plate-eyebrow {
		color: #F98A82;
	}

	.v-plate-headline {
		position: relative;
		z-index: 1;
		display: block;
		width: 100%;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-size: 11px;
		font-weight: 600;
		line-height: 1.25;
		color: #EDF2F7;
	}

	.v-callout-plate[data-suppressed='true'] .v-plate-headline {
		text-decoration: line-through;
		color: #6E7E91;
	}
</style>
