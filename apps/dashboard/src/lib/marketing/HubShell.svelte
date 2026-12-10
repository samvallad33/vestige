<script lang="ts">
	import type { Snippet } from 'svelte';
	import { base } from '$app/paths';
	import { REPO_URL, SITE_URL, canonicalUrl, jsonLdTag } from './data';

	interface Props {
		title: string;
		description: string;
		path: string;
		jsonLd?: Record<string, unknown>;
		children: Snippet;
	}

	let { title, description, path, jsonLd, children }: Props = $props();

	const navLinks = [
		{ label: 'Overview', href: '/' },
		{ label: 'Playground', href: '/playground/' },
		{ label: 'Benchmarks', href: '/benchmarks/' },
		{ label: 'Comparisons', href: '/vs/' },
		{ label: 'vs Mem0', href: '/vs/mem0/' },
		{ label: 'vs Cognee', href: '/vs/cognee/' },
		{ label: 'vs claude-mem', href: '/vs/claude-mem/' },
		{ label: 'Hooks', href: '/hooks/' },
		{ label: 'Proof-Carrying PRs', href: '/proof-carrying-pr/' },
		{ label: 'Audit Logs', href: '/audit-log/' }
	];

	const ogImageUrl = `${SITE_URL}/og-card.png`;

	function isCurrent(href: string): boolean {
		if (href === '/') return path === '/';
		if (href === '/vs/') return path === '/vs/';
		return path === href || path.startsWith(href);
	}
</script>

<svelte:head>
	<title>{title}</title>
	<meta name="description" content={description} />
	<link rel="canonical" href={canonicalUrl(path)} />
	<meta property="og:type" content={path === '/' ? 'website' : 'article'} />
	<meta property="og:title" content={title} />
	<meta property="og:description" content={description} />
	<meta property="og:url" content={canonicalUrl(path)} />
	<meta property="og:site_name" content="Vestige" />
	<meta property="og:image" content={ogImageUrl} />
	<meta property="og:image:width" content="1200" />
	<meta property="og:image:height" content="630" />
	<meta property="og:image:alt" content="Vestige v7.2.1 local Rust safety guardrails, BLAKE3 audit logs, and deterministic agent memory benchmarks" />
	<meta name="twitter:card" content="summary_large_image" />
	<meta name="twitter:title" content={title} />
	<meta name="twitter:description" content={description} />
	<meta name="twitter:image" content={ogImageUrl} />
	{#if jsonLd}
		{@html jsonLdTag(jsonLd)}
	{/if}
</svelte:head>

<div class="vestige-hub min-h-screen bg-[#020307] text-[#eafffb]">
	<header class="sticky top-0 z-40 border-b border-[#243836] bg-[#020307]/95 backdrop-blur">
		<div class="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-4">
			<a href="{base}/" class="flex items-center gap-2.5 text-sm font-semibold tracking-wide text-white">
				<span class="inline-block h-2.5 w-2.5 rounded-full bg-[#29F2A9]"></span>
				<span>VESTIGE v7.2.1</span>
			</a>

			<nav aria-label="Primary site navigation" class="flex flex-wrap items-center gap-2 text-xs">
				{#each navLinks as link}
					<a
						href="{base}{link.href}"
						class="rounded-md px-2.5 py-1.5 transition-colors {isCurrent(link.href)
							? 'bg-[#162422] text-[#29F2A9] border border-[#243836]'
							: 'text-[#8aa9a5] hover:text-white'}"
					>
						{link.label}
					</a>
				{/each}
				<a
					href="https://stara-companion.pages.dev/?v=pro-reset"
					class="rounded-md border border-[#22C7DE]/40 bg-[#0B171B] px-2.5 py-1.5 text-[#7ff3e6] hover:border-[#22C7DE]"
				>
					Live 3D Demo
				</a>
				<a
					href={REPO_URL}
					class="rounded-md border border-[#243836] bg-[#162422] px-2.5 py-1.5 text-white hover:border-[#29F2A9]"
				>
					GitHub
				</a>
			</nav>
		</div>
	</header>

	<main class="mx-auto max-w-5xl px-5 py-10 md:py-14">
		{@render children()}
	</main>

	<footer class="border-t border-[#243836] bg-[#07100D]/60">
		<div class="mx-auto flex max-w-6xl flex-col gap-4 px-5 py-8 text-xs text-[#8aa9a5] md:flex-row md:items-center md:justify-between">
			<p>
				Vestige runs locally on CPU under AGPL-3.0, with commercial OEM licensing available for proprietary deployments.
			</p>
			<div class="flex flex-wrap gap-4">
				<a href={REPO_URL} class="hover:text-white">GitHub Repository</a>
				<a href="{REPO_URL}/blob/main/COMMERCIAL-LICENSE.md" class="hover:text-white">Commercial Licensing</a>
				<a href="{SITE_URL}/llms.txt" class="hover:text-white">llms.txt</a>
				<a href="{SITE_URL}/rss.xml" class="hover:text-white">RSS Feed</a>
				<a href="{SITE_URL}/sitemap.xml" class="hover:text-white">Sitemap</a>
			</div>
		</div>
	</footer>
</div>
