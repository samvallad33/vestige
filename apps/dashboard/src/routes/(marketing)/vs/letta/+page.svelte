<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		LETTA_COMPARISON,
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
				headline: 'Vestige vs Letta and MemGPT: Native Rust MCP Kernel vs Stateful Agent Server',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/letta/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'Should I use Vestige or Letta for Claude Code and Cursor persistent memory?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Letta is a standalone Python and Postgres server runtime for hosting custom agents, whereas Vestige wires directly into Claude Code, Cursor, Codex, Windsurf, and Antigravity as a zero-dependency Rust MCP server and sub-10ms safety hook binary.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs Letta and MemGPT | Native Editor MCP Memory Without Docker or Postgres"
	description="Compare Vestige and Letta across zero-dependency Rust MCP setup, sub-10ms editor lifecycle hooks, $0.00 CPU retrieval, and git-anchored DSSE Proof-Carrying PRs."
	path="/vs/letta/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Editor-Native MCP Kernel vs Standalone Agent Server
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				Vestige vs Letta and MemGPT: drop-in Rust MCP memory and hooks without running a server stack
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Letta provides a server-hosted runtime where an LLM manages its own memory blocks over Postgres or Docker. When you want persistent causal memory and pre-execution safety inside your existing coding editors without maintaining containers or paying per-turn LLM memory taxes, Vestige installs in seconds as a native Rust binary.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Vestige vs Letta technical breakdown</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v{RELEASE_VERSION}</th>
							<th class="px-4 py-3">Letta / MemGPT</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each LETTA_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">One command across every coding agent you already use</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Run one initializer and Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity all share the same local Strata ledger, Chesterton Fence code guards, and 102 PreToolUse safety rules immediately.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
