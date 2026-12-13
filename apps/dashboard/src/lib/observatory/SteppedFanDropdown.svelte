<script lang="ts">
	export interface FanOption {
		value: string;
		label: string;
		count?: number;
		tone?: 'cyan' | 'emerald' | 'amber' | 'crimson';
	}

	interface Props {
		eyebrow?: string;
		value: string;
		options: FanOption[];
		onSelect: (value: string) => void;
		align?: 'left' | 'right';
		minWidthPx?: number;
	}

	let {
		eyebrow = '',
		value,
		options,
		onSelect,
		align = 'left',
		minWidthPx = 156
	}: Props = $props();

	let open = $state(false);
	let highlightIdx = $state(0);
	let rootEl: HTMLDivElement | null = $state(null);

	const activeOption = $derived(options.find((o) => o.value === value) ?? options[0]);

	function toneColor(tone?: FanOption['tone']): string {
		if (tone === 'crimson') return '#F04438';
		if (tone === 'emerald') return '#28C780';
		if (tone === 'amber') return '#F79009';
		return '#36BFFA';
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
	class="v-menu-root"
	data-open={open ? 'true' : 'false'}
	data-align={align}
	style="--menu-min-w: {minWidthPx}px;"
>
	<button
		type="button"
		class="v-menu-trigger"
		aria-haspopup="listbox"
		aria-expanded={open}
		onclick={toggleOpen}
		onkeydown={onKeydown}
	>
		<span class="v-menu-left">
			<span class="v-diamond" style="background: {toneColor(activeOption?.tone)};"></span>
			{#if eyebrow}
				<span class="v-menu-eyebrow">{eyebrow}</span>
			{/if}
			<span class="v-menu-label">{activeOption?.label ?? value}</span>
		</span>
		<span class="v-menu-caret" aria-hidden="true"></span>
	</button>

	{#if open}
		<div class="v-menu-list" role="listbox" aria-label={eyebrow || 'Workspace menu'}>
			{#each options as opt, i (opt.value)}
				{@const selected = opt.value === value}
				{@const focused = i === highlightIdx}
				<button
					type="button"
					role="option"
					aria-selected={selected}
					class="v-menu-item"
					data-selected={selected ? 'true' : 'false'}
					data-focused={focused ? 'true' : 'false'}
					style="--item-accent: {toneColor(opt.tone)};"
					onmouseenter={() => (highlightIdx = i)}
					onclick={() => choose(opt)}
				>
					<span class="v-menu-item-left">
						<span class="v-diamond-sm" style="background: {toneColor(opt.tone)};"></span>
						<span class="v-menu-opt-label">{opt.label}</span>
					</span>
					{#if typeof opt.count === 'number'}
						<span class="v-menu-count">{opt.count}</span>
					{/if}
				</button>
			{/each}
		</div>
	{/if}
</div>

<style>
	.v-menu-root {
		position: relative;
		display: inline-flex;
		border-radius: 0;
	}

	.v-menu-trigger {
		display: inline-flex;
		align-items: center;
		justify-content: space-between;
		gap: 10px;
		min-width: var(--menu-min-w);
		height: 26px;
		padding: 0 9px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 11px;
		cursor: pointer;
	}

	.v-menu-trigger:hover,
	.v-menu-root[data-open='true'] .v-menu-trigger {
		background: #1A222D;
		border-color: #36BFFA;
	}

	.v-menu-left {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		white-space: nowrap;
	}

	.v-diamond {
		width: 6px;
		height: 6px;
		flex-shrink: 0;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-diamond-sm {
		width: 5px;
		height: 5px;
		flex-shrink: 0;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-menu-eyebrow {
		font-size: 10px;
		color: #6E7E91;
	}

	.v-menu-label {
		font-size: 11px;
		font-weight: 500;
		color: #EDF2F7;
	}

	.v-menu-caret {
		width: 7px;
		height: 4px;
		background: #A3B1C2;
		clip-path: polygon(0 0, 100% 0, 50% 100%);
		transition: transform 120ms ease;
	}

	.v-menu-root[data-open='true'] .v-menu-caret {
		transform: rotate(180deg);
		background: #36BFFA;
	}

	.v-menu-list {
		position: absolute;
		top: calc(100% + 2px);
		left: 0;
		z-index: 90;
		display: flex;
		flex-direction: column;
		min-width: max(var(--menu-min-w), 184px);
		background: #0E1217;
		border: 1px solid #232C38;
		border-radius: 0;
	}

	.v-menu-root[data-align='right'] .v-menu-list {
		left: auto;
		right: 0;
	}

	.v-menu-item {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		height: 28px;
		padding: 0 10px;
		background: #0E1217;
		border: 0;
		border-bottom: 1px solid #19202A;
		border-left: 2px solid transparent;
		border-radius: 0;
		color: #A3B1C2;
		font-family: inherit;
		font-size: 11px;
		cursor: pointer;
		text-align: left;
	}

	.v-menu-item:last-child {
		border-bottom: 0;
	}

	.v-menu-item:hover,
	.v-menu-item[data-focused='true'] {
		background: #141A21;
		color: #EDF2F7;
		border-left-color: var(--item-accent);
	}

	.v-menu-item[data-selected='true'] {
		background: #141A21;
		color: #36BFFA;
		border-left-color: #36BFFA;
	}

	.v-menu-item-left {
		display: inline-flex;
		align-items: center;
		gap: 7px;
		white-space: nowrap;
	}

	.v-menu-opt-label {
		white-space: nowrap;
	}

	.v-menu-count {
		font-size: 10px;
		color: #6E7E91;
		font-variant-numeric: tabular-nums;
	}
</style>
