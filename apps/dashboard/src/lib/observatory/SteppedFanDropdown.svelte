<script lang="ts">
	export interface FanOption {
		value: string;
		label: string;
		code?: string;
		count?: number;
		tone?: 'volt' | 'cyan' | 'mint' | 'amber' | 'danger';
	}

	interface Props {
		eyebrow: string;
		value: string;
		options: FanOption[];
		onSelect: (value: string) => void;
		align?: 'left' | 'right';
		minWidthPx?: number;
	}

	let {
		eyebrow,
		value,
		options,
		onSelect,
		align = 'left',
		minWidthPx = 196
	}: Props = $props();

	let open = $state(false);
	let highlightIdx = $state(0);
	let rootEl: HTMLDivElement | null = $state(null);

	const activeOption = $derived(options.find((o) => o.value === value) ?? options[0]);

	function toneColor(tone?: FanOption['tone']): string {
		if (tone === 'danger') return '#FF3B38';
		if (tone === 'mint') return '#47FFB2';
		if (tone === 'amber') return '#FFD166';
		if (tone === 'cyan') return '#66EAFF';
		return '#DFF140';
	}

	function toggleOpen(): void {
		open = !open;
		if (open) {
			const idx = options.findIndex((o) => o.value === value);
			highlightIdx = idx >= 0 ? idx : 0;
		}
	}

	function choose(opt: FanOption): void {
		open = false;
		onSelect(opt.value);
	}

	function onKeydown(e: KeyboardEvent): void {
		if (!open) {
			if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
				e.preventDefault();
				toggleOpen();
			}
			return;
		}
		if (e.key === 'Escape') {
			e.preventDefault();
			open = false;
		} else if (e.key === 'ArrowDown') {
			e.preventDefault();
			highlightIdx = (highlightIdx + 1) % Math.max(1, options.length);
		} else if (e.key === 'ArrowUp') {
			e.preventDefault();
			highlightIdx = (highlightIdx - 1 + options.length) % Math.max(1, options.length);
		} else if (e.key === 'Home') {
			e.preventDefault();
			highlightIdx = 0;
		} else if (e.key === 'End') {
			e.preventDefault();
			highlightIdx = Math.max(0, options.length - 1);
		} else if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			const target = options[highlightIdx];
			if (target) choose(target);
		}
	}

	function onWindowPointerDown(e: PointerEvent): void {
		if (!open || !rootEl) return;
		if (!rootEl.contains(e.target as Node)) {
			open = false;
		}
	}
</script>

<svelte:window onpointerdown={onWindowPointerDown} />

<div
	bind:this={rootEl}
	class="v-fan-root"
	data-open={open ? 'true' : 'false'}
	data-align={align}
	style="--fan-min-w: {minWidthPx}px;"
>
	<div class="v-fan-hull">
		<button
			type="button"
			class="v-fan-trigger"
			aria-haspopup="listbox"
			aria-expanded={open}
			onclick={toggleOpen}
			onkeydown={onKeydown}
		>
			<span class="v-fan-meta">
				<span class="v-fan-diamond" style="background: {toneColor(activeOption?.tone)};"></span>
				<span class="v-fan-eyebrow">{eyebrow}</span>
			</span>
			<span class="v-fan-current">
				<span class="v-fan-label">{activeOption?.label ?? value}</span>
				<span class="v-fan-wedge" aria-hidden="true"></span>
			</span>
		</button>
	</div>

	{#if open}
		<div class="v-fan-stack" role="listbox" aria-label={eyebrow}>
			<!-- Etched 45-degree diagonal guide rail linking stepped blades -->
			<svg
				class="v-fan-guide-svg"
				width={minWidthPx + options.length * 10 + 24}
				height={options.length * 31 + 12}
				aria-hidden="true"
			>
				<polyline
					points="6,0 {6 + options.length * 8},{options.length * 31}"
					fill="none"
					stroke="#DFF140"
					stroke-opacity="0.45"
					stroke-width="1"
				/>
			</svg>

			{#each options as opt, i (opt.value)}
				{@const selected = opt.value === value}
				{@const focused = i === highlightIdx}
				<button
					type="button"
					role="option"
					aria-selected={selected}
					class="v-fan-blade"
					data-selected={selected ? 'true' : 'false'}
					data-focused={focused ? 'true' : 'false'}
					style="--step: {align === 'right' ? -i : i}; --delay: {i * 18}ms; --blade-accent: {toneColor(opt.tone)};"
					onmouseenter={() => (highlightIdx = i)}
					onclick={() => choose(opt)}
				>
					<span class="v-fan-blade-left">
						<span class="v-fan-code">
							{opt.code ?? `0x${(i + 1).toString(16).padStart(2, '0').toUpperCase()}`}
						</span>
						<span class="v-fan-diamond-sm" style="background: {toneColor(opt.tone)};"></span>
						<span class="v-fan-opt-label">{opt.label}</span>
					</span>
					{#if typeof opt.count === 'number'}
						<span class="v-fan-count">{opt.count}</span>
					{/if}
				</button>
			{/each}
		</div>
	{/if}
</div>

<style>
	.v-fan-root {
		position: relative;
		display: inline-block;
		border-radius: 0;
	}

	.v-fan-hull {
		padding: 1px;
		background: #223042;
		clip-path: polygon(10px 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
		transition: background 90ms cubic-bezier(0.4, 1, 0.75, 0.9);
	}

	.v-fan-root[data-open='true'] .v-fan-hull,
	.v-fan-hull:hover {
		background: #dff140;
	}

	.v-fan-trigger {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		min-width: var(--fan-min-w);
		height: 30px;
		padding: 0 16px;
		border: 0;
		border-radius: 0;
		background: #0a0f16;
		color: #f2f5f8;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		clip-path: polygon(10px 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
	}

	.v-fan-meta {
		display: inline-flex;
		align-items: center;
		gap: 6px;
	}

	.v-fan-diamond {
		width: 7px;
		height: 7px;
		flex-shrink: 0;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-fan-diamond-sm {
		width: 6px;
		height: 6px;
		flex-shrink: 0;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-fan-eyebrow {
		font-size: 9px;
		letter-spacing: 0.14em;
		text-transform: uppercase;
		color: #cfd8e3;
	}

	.v-fan-current {
		display: inline-flex;
		align-items: center;
		gap: 8px;
	}

	.v-fan-label {
		font-size: 11px;
		font-weight: 600;
		letter-spacing: 0.06em;
		color: #dff140;
		text-transform: uppercase;
	}

	.v-fan-wedge {
		width: 8px;
		height: 5px;
		background: #dff140;
		clip-path: polygon(0 0, 100% 0, 50% 100%);
		transition: transform 140ms cubic-bezier(0.16, 1, 0.3, 1);
	}

	.v-fan-root[data-open='true'] .v-fan-wedge {
		transform: rotate(180deg);
	}

	.v-fan-stack {
		position: absolute;
		top: calc(100% + 5px);
		left: 0;
		z-index: 80;
		display: flex;
		flex-direction: column;
		gap: 3px;
	}

	.v-fan-root[data-align='right'] .v-fan-stack {
		left: auto;
		right: 0;
	}

	.v-fan-guide-svg {
		position: absolute;
		top: -4px;
		left: 0;
		pointer-events: none;
	}

	.v-fan-blade {
		position: relative;
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		min-width: var(--fan-min-w);
		height: 28px;
		padding: 0 16px 0 13px;
		border: 0;
		border-left: 2px solid var(--blade-accent);
		border-radius: 0;
		background: #0e151f;
		color: #dde4ed;
		cursor: pointer;
		font-family: 'JetBrains Mono', ui-monospace, monospace;
		font-size: 11px;
		clip-path: polygon(8px 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
		transform: translate3d(calc(var(--step) * 8px), 0, 0);
		animation: fanBladeDeploy 150ms cubic-bezier(0.16, 1, 0.3, 1) both;
		animation-delay: var(--delay);
	}

	.v-fan-blade:hover,
	.v-fan-blade[data-focused='true'],
	.v-fan-blade[data-selected='true'] {
		background: #172334;
		color: #dff140;
		border-left-color: #dff140;
		transform: translate3d(calc(var(--step) * 8px + 5px), 0, 0);
	}

	.v-fan-blade-left {
		display: inline-flex;
		align-items: center;
		gap: 7px;
	}

	.v-fan-code {
		font-size: 9px;
		color: #cfd8e3;
		font-variant-numeric: tabular-nums;
	}

	.v-fan-opt-label {
		letter-spacing: 0.05em;
		text-transform: uppercase;
		white-space: nowrap;
	}

	.v-fan-count {
		font-size: 10px;
		color: #66eaff;
		font-variant-numeric: tabular-nums;
	}

	@keyframes fanBladeDeploy {
		from {
			opacity: 0;
			transform: translate3d(0, -7px, 0);
		}
		to {
			opacity: 1;
			transform: translate3d(calc(var(--step) * 8px), 0, 0);
		}
	}
</style>
