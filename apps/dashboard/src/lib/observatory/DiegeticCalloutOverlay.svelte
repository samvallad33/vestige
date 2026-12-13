<script lang="ts">
	import type { ProjectedDiegeticCallout } from '$lib/wasm/observatory-bridge';

	interface Props {
		callouts: ProjectedDiegeticCallout[];
		onSelectNode?: (nodeId: string) => void;
	}

	let { callouts, onSelectNode }: Props = $props();

	function strokeFor(mode: ProjectedDiegeticCallout['mode']): string {
		if (mode === 'block') return '#FF3B38';
		if (mode === 'commit') return '#00E68A';
		return '#DFF140';
	}

	function inkFor(mode: ProjectedDiegeticCallout['mode']): string {
		if (mode === 'block') return '#FFD6D6';
		if (mode === 'commit') return '#47FFB2';
		return '#DFF140';
	}
</script>

{#if callouts.length > 0}
	<svg class="v-diegetic-svg" aria-hidden="true">
		{#each callouts as c (c.key)}
			{@const diag = Math.abs(c.offsetY)}
			{@const elbowX = c.tx + c.side * diag}
			{@const elbowY = c.ty + c.offsetY}
			{@const shelfW = 248}
			{@const endX = elbowX + c.side * shelfW}
			{@const minX = Math.min(elbowX, endX)}
			{@const maxX = Math.max(elbowX, endX)}
			{@const stroke = strokeFor(c.mode)}
			{@const ink = inkFor(c.mode)}
			{@const signY = c.offsetY < 0 ? -1 : 1}

			<g
				class="v-callout-arm"
				onclick={() => c.nodeId && onSelectNode?.(c.nodeId)}
				role={c.nodeId ? 'button' : undefined}
			>
				<!-- Rotated 45-degree diamond target reticle (strictly zero circles) -->
				<polygon
					points="{c.tx},{c.ty - 8} {c.tx + 8},{c.ty} {c.tx},{c.ty + 8} {c.tx - 8},{c.ty}"
					fill="none"
					stroke={stroke}
					stroke-width="1.35"
					shape-rendering="geometricPrecision"
				/>
				{#if c.mode === 'block'}
					<!-- MIL-STD-2525D hostile inner cross -->
					<path
						d="M {c.tx - 4} {c.ty - 4} L {c.tx + 4} {c.ty + 4} M {c.tx + 4} {c.ty - 4} L {c.tx - 4} {c.ty + 4}"
						stroke={stroke}
						stroke-width="1.1"
					/>
				{/if}

				<!-- Vernier cross-ticks outside diamond vertices -->
				<path
					d="M {c.tx} {c.ty - 14} L {c.tx} {c.ty - 10}
					   M {c.tx} {c.ty + 10} L {c.tx} {c.ty + 14}
					   M {c.tx - 14} {c.ty} L {c.tx - 10} {c.ty}
					   M {c.tx + 10} {c.ty} L {c.tx + 14} {c.ty}"
					stroke={stroke}
					stroke-width="1"
				/>

				<!-- Exact 45-degree diagonal + horizontal shelf leader arm -->
				<polyline
					points="{c.tx + c.side * 8},{c.ty + signY * 8} {elbowX},{elbowY} {endX},{elbowY}"
					fill="none"
					stroke={stroke}
					stroke-width="1.15"
					shape-rendering="geometricPrecision"
				/>

				<!-- 4px mechanical gusset joint triangle -->
				<polygon
					points="{elbowX},{elbowY} {elbowX + c.side * 6},{elbowY} {elbowX - c.side * 3},{elbowY - signY * 3}"
					fill={stroke}
				/>

				<!-- 5-vertex chamfered flag backing plate -->
				<polygon
					points="{minX + 3},{elbowY - 38}
					        {maxX - 9},{elbowY - 38}
					        {maxX},{elbowY - 29}
					        {maxX},{elbowY - 2}
					        {minX + 3},{elbowY - 2}"
					fill="#0A0F16"
					fill-opacity="0.93"
					stroke="#223042"
					stroke-width="1"
				/>

				<!-- Vertical accent spine on flag plate -->
				<line
					x1={minX + 3}
					y1={elbowY - 38}
					x2={minX + 3}
					y2={elbowY - 2}
					stroke={stroke}
					stroke-width="2"
				/>

				<!-- High-contrast tabular readouts (>= 13.8:1 contrast) -->
				<text
					x={minX + 10}
					y={elbowY - 24}
					fill="#CFD8E3"
					font-family="JetBrains Mono, ui-monospace, monospace"
					font-size="9.5"
					letter-spacing="1.1"
				>
					{c.eyebrow} · {c.ageLabel}
				</text>
				<text
					x={minX + 10}
					y={elbowY - 9}
					fill={ink}
					font-family="JetBrains Mono, ui-monospace, monospace"
					font-size="11"
					font-weight="600"
				>
					{c.primary}
				</text>
			</g>
		{/each}
	</svg>
{/if}

<style>
	.v-diegetic-svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		z-index: 15;
		overflow: visible;
	}

	.v-callout-arm {
		pointer-events: auto;
		cursor: pointer;
	}
</style>
