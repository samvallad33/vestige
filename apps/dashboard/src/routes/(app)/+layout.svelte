<script lang="ts">
	import { base } from '$app/paths';
	import { page } from '$app/stores';

	let { children } = $props();
	let drawerOpen = $state(false);

	const PRIMARY_NAV = [
		{ label: 'Palace', path: '/palace' },
		{ label: 'Guard', path: '/guard' },
		{ label: 'Graph', path: '/graph' },
		{ label: 'Field', path: '/field' },
		{ label: 'Trace', path: '/trace' },
		{ label: 'Ledger', path: '/ledger' },
		{ label: 'Memories', path: '/memories' }
	];

	const ROUTE_GROUPS = [
		{
			title: 'Spatial Core',
			items: [
				{ label: 'Palace', path: '/palace' },
				{ label: 'Observatory', path: '/observatory' },
				{ label: 'Guard', path: '/guard' },
				{ label: 'Field', path: '/field' },
				{ label: 'Graph', path: '/graph' },
				{ label: 'Cinema', path: '/cinema' }
			]
		},
		{
			title: 'Memory & FSRS-7',
			items: [
				{ label: 'Memories', path: '/memories' },
				{ label: 'Memory', path: '/memory' },
				{ label: 'Explore', path: '/explore' },
				{ label: 'Activation', path: '/activation' },
				{ label: 'Importance', path: '/importance' },
				{ label: 'Patterns', path: '/patterns' },
				{ label: 'Dreams', path: '/dreams' },
				{ label: 'Schedule', path: '/schedule' }
			]
		},
		{
			title: 'Causality & Audit',
			items: [
				{ label: 'Trace', path: '/trace' },
				{ label: 'Causal', path: '/causal' },
				{ label: 'Ledger', path: '/ledger' },
				{ label: 'Blackbox', path: '/blackbox' },
				{ label: 'Timeline', path: '/timeline' },
				{ label: 'Reasoning', path: '/reasoning' },
				{ label: 'Memory PRs', path: '/memory-prs' },
				{ label: 'Contradictions', path: '/contradictions' }
			]
		},
		{
			title: 'Operations',
			items: [
				{ label: 'Feed', path: '/feed' },
				{ label: 'Healing', path: '/healing' },
				{ label: 'Duplicates', path: '/duplicates' },
				{ label: 'Intentions', path: '/intentions' },
				{ label: 'Stats', path: '/stats' },
				{ label: 'System', path: '/system' },
				{ label: 'Settings', path: '/settings' }
			]
		}
	];

	function isActive(path: string): boolean {
		const full = `${base}${path}`;
		const cur = $page.url.pathname.replace(/\/$/, '');
		return cur === full || cur === path;
	}

	function onKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && drawerOpen) {
			drawerOpen = false;
		}
	}
</script>

<svelte:window onkeydown={onKeydown} />

<svelte:head>
	<title>Vestige Observatory</title>
	<meta
		name="description"
		content="Vestige Observatory: live WebGPU + Slang + CubeCL telemetry spine for Strata, Guard, and RSB."
	/>
</svelte:head>

<div class="relative h-[100dvh] w-full overflow-hidden bg-[#020307] text-[#e8ecf1] select-none">
	<!-- Orbital Top Navigation Bar (fixed 56px, zero overlap with canvas or rails) -->
	<header
		class="fixed inset-x-0 top-0 z-50 flex h-14 items-center justify-between border-b border-cyan-400/15 bg-[#04070f]/85 px-5 backdrop-blur-xl"
	>
		<!-- Brand Mark -->
		<a
			href={`${base}/palace`}
			class="flex shrink-0 items-center gap-2.5 text-slate-100 transition-opacity hover:opacity-90"
			onclick={() => (drawerOpen = false)}
		>
			<svg
				width="22"
				height="22"
				viewBox="0 0 24 24"
				fill="none"
				aria-hidden="true"
				class="text-cyan-300"
			>
				<circle cx="12" cy="12" r="9.5" stroke="currentColor" stroke-width="1.4" opacity="0.55" />
				<ellipse
					cx="12"
					cy="12"
					rx="9.5"
					ry="3.6"
					transform="rotate(-24 12 12)"
					stroke="#fbbf24"
					stroke-width="1.3"
				/>
				<circle cx="12" cy="12" r="2.6" fill="currentColor" />
			</svg>
			<span class="font-mono text-xs font-semibold tracking-[0.22em] text-slate-100">
				VESTIGE
			</span>
			<span
				class="hidden rounded border border-cyan-400/25 bg-cyan-400/10 px-1.5 py-0.5 font-mono text-[10px] tracking-widest text-cyan-300 sm:inline"
			>
				2100
			</span>
		</a>

		<!-- Primary Spatial Route Rail -->
		<nav aria-label="Observatory Views" class="flex items-center gap-1 overflow-x-auto px-2">
			{#each PRIMARY_NAV as item (item.path)}
				<a
					href={`${base}${item.path}`}
					onclick={() => (drawerOpen = false)}
					class="whitespace-nowrap rounded-full px-3 py-1.5 font-mono text-[11px] tracking-wider uppercase transition-all {isActive(
						item.path
					)
						? 'border border-cyan-400/50 bg-cyan-400/15 text-cyan-200 shadow-[0_0_16px_rgba(34,211,238,0.22)]'
						: 'border border-transparent text-slate-400 hover:border-slate-700/80 hover:bg-slate-800/40 hover:text-slate-100'}"
				>
					{item.label}
				</a>
			{/each}
		</nav>

		<!-- All-Views Drawer Toggle -->
		<div class="flex shrink-0 items-center gap-2">
			<button
				type="button"
				onclick={() => (drawerOpen = !drawerOpen)}
				aria-expanded={drawerOpen}
				aria-label="Toggle all observatory routes"
				class="flex items-center gap-1.5 rounded-full border px-3 py-1.5 font-mono text-[11px] tracking-wider uppercase transition-colors {drawerOpen
					? 'border-amber-400/50 bg-amber-400/15 text-amber-200'
					: 'border-slate-700/80 bg-slate-900/70 text-slate-300 hover:border-cyan-400/40 hover:text-cyan-200'}"
			>
				<span>Views</span>
				<span class="text-[9px] opacity-75">{drawerOpen ? '▲' : '▼'}</span>
			</button>
		</div>
	</header>

	<!-- Collapsible All-Routes Command Drawer (Zero overlap, closes on navigate/Escape) -->
	{#if drawerOpen}
		<button
			type="button"
			aria-label="Close views menu"
			class="fixed inset-0 z-40 bg-black/55 backdrop-blur-xs"
			onclick={() => (drawerOpen = false)}
		></button>
		<div
			role="dialog"
			aria-label="All Observatory Views"
			class="fixed top-16 left-1/2 z-50 w-[min(92vw,780px)] -translate-x-1/2 rounded-2xl border border-cyan-400/20 bg-[#050914]/95 p-5 shadow-[0_24px_80px_rgba(0,0,0,0.8)] backdrop-blur-2xl"
		>
			<div class="mb-3 flex items-center justify-between border-b border-slate-800 pb-2.5">
				<span class="font-mono text-[11px] tracking-[0.2em] text-cyan-300 uppercase">
					Observatory Sector Directory
				</span>
				<span class="font-mono text-[10px] text-slate-500">ESC to close</span>
			</div>
			<div class="grid grid-cols-2 gap-4 sm:grid-cols-4">
				{#each ROUTE_GROUPS as group (group.title)}
					<div class="flex flex-col gap-1">
						<div class="mb-1 font-mono text-[10px] tracking-widest text-slate-500 uppercase">
							{group.title}
						</div>
						{#each group.items as item (item.path)}
							<a
								href={`${base}${item.path}`}
								onclick={() => (drawerOpen = false)}
								class="rounded-lg px-2.5 py-1.5 font-mono text-xs transition-colors {isActive(
									item.path
								)
									? 'bg-cyan-400/15 text-cyan-200'
									: 'text-slate-300 hover:bg-slate-800/70 hover:text-white'}"
							>
								{item.label}
							</a>
						{/each}
					</div>
				{/each}
			</div>
		</div>
	{/if}

	{@render children()}
</div>
