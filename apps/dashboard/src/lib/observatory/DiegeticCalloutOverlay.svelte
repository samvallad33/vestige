<script lang="ts">
	import type { ProjectedDiegeticCallout, SignalTone } from '$lib/wasm/observatory-bridge';

	interface Props {
		callouts: ProjectedDiegeticCallout[];
		onSelectCallout?: (callout: ProjectedDiegeticCallout) => void;
	}

	let { callouts, onSelectCallout }: Props = $props();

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
</script>

{#if callouts.length > 0}
	<!-- Decorative geometric vector layer: strictly zero interactive roles inside aria-hidden -->
	<svg class="v-diegetic-svg" aria-hidden="true">
		{#each callouts as c (c.key)}
			{@const stroke = accentFor(c.tone, c.focused)}
			{@const ax = plateAnchorX(c)}
			{@const ay = plateAnchorY(c)}
			<g opacity={c.suppressed ? 0.42 : 0.92}>
				<!-- 4-vertex rotated square diamond target reticle (zero circles) -->
				<polygon
					points="{c.tx},{c.ty - 6} {c.tx + 6},{c.ty} {c.tx},{c.ty + 6} {c.tx - 6},{c.ty}"
					fill="#090B0E"
					fill-opacity="0.7"
					stroke={stroke}
					stroke-width={c.focused ? '1.6' : '1.2'}
					shape-rendering="geometricPrecision"
				/>
				{#if c.tone === 'crimson'}
					<path
						d="M {c.tx - 3} {c.ty - 3} L {c.tx + 3} {c.ty + 3} M {c.tx + 3} {c.ty - 3} L {c.tx - 3} {c.ty + 3}"
						stroke={stroke}
						stroke-width="1.1"
					/>
				{/if}

				<!-- 45-degree chamfered blueprint leader arm -->
				<polyline
					points="{c.tx},{c.ty} {c.elbowX},{c.elbowY} {ax},{ay}"
					fill="none"
					stroke={stroke}
					stroke-opacity={c.focused ? '0.92' : '0.62'}
					stroke-width={c.focused ? '1.35' : '1'}
					shape-rendering="geometricPrecision"
				/>
			</g>
		{/each}
	</svg>

	<!-- Accessible interactive HTML blueprint callout plates -->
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
		padding: 4px 8px 4px 9px;
		background: rgba(14, 18, 23, 0.94);
		border: 1px solid #232C38;
		border-left: 2px solid var(--plate-accent);
		border-radius: 0;
		color: #EDF2F7;
		font-family: inherit;
		text-align: left;
		pointer-events: auto;
		cursor: pointer;
	}

	.v-callout-plate:hover,
	.v-callout-plate[data-focused='true'] {
		background: #141A21;
		border-color: var(--plate-accent);
	}

	.v-callout-plate[data-suppressed='true'] {
		opacity: 0.55;
	}

	.v-plate-eyebrow {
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
