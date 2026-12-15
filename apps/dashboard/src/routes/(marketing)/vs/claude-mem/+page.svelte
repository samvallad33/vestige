<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		CLAUDE_MEM_COMPARISON,
		RELEASE_DATE,
		RELEASE_VERSION,
		SITE_URL,
		baseSoftwareSchema
	} from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Vestige vs claude-mem: Exact Code-Anchored Rust Strata Ledger vs Chroma Vector Compression',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/claude-mem/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'How does Vestige compare to claude-mem for Claude Code and Cursor?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'While claude-mem compresses session observations with an LLM worker into local relational tables and Chroma vectors, Vestige runs in native Rust with exact code handles, 102 PreToolUse destructive-command blocks, BLAKE3 audit logs, and full Cursor, Codex, Windsurf, and Antigravity support.'
						}
					},
					{
						'@type': 'Question',
						name: 'Why avoid lossy LLM session compression for coding agent memory?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Lossy summarization can rewrite exact environment variables, commit SHAs, file paths, and error signatures. Vestige stores exact identifiers verbatim in an append-only Strata ledger and retrieves them deterministically on CPU.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs claude-mem | Native Rust Pre-Execution Authority and Exact Handles vs Vector Compression"
	description="Compare Vestige and claude-mem across exact identifier preservation, Chroma vector overhead, 102 PreToolUse command blocks, Chesterton Fence protection, and multi-editor support."
	path="/vs/claude-mem/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Claude Code and Multi-Editor Memory Comparison
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				Vestige vs claude-mem: exact code-anchored receipts or lossy LLM vector compression?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Developers adopt <code class="text-white">claude-mem</code> to compress past Claude Code sessions into local relational tables and Chroma embeddings. Vestige goes further in a single native Rust binary: it preserves exact file paths, UUIDs, and commit SHAs without lossy rewriting, blocks 102 classes of destructive shell commands in under 10 milliseconds, and works across Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Side-by-side comparison: Vestige vs claude-mem</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v{RELEASE_VERSION}</th>
							<th class="px-4 py-3">claude-mem</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each CLAUDE_MEM_COMPARISON as row}
							<tr>
								<td class="px-4 py-3 font-semibold text-white">{row.dimension}</td>
								<td class="px-4 py-3 text-[#29F2A9]">{row.vestige}</td>
								<td class="px-4 py-3 text-[#c6deda]">{row.competitor}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Active enforcement instead of passive observation</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Passive session memory still lets an agent overwrite a subtle bug fix or run <code class="text-white">git reset --hard</code>. In Vestige v{RELEASE_VERSION}, standing owner directives saved in Strata compile into O(1) active rules enforced automatically on every PreToolUse and Stop hook, paired with offline Ed25519 DSSE Proof-Carrying PRs.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
