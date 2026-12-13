<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		COGNEE_COMPARISON,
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
				headline: 'Vestige vs Cognee MCP Memory Server: Local Rust Exact Handles vs Python Knowledge-Graph ETL',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/cognee/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'What is the best local Rust alternative to the Cognee MCP memory server?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige replaces Cognee Python ETL, vector, and graph database stacks with a single local Rust binary that runs at $0.00 API cost while adding 102 PreToolUse deterministic execution gates and BLAKE3 hash-chained audit logs.'
						}
					},
					{
						'@type': 'Question',
						name: 'Does Vestige require an LLM cognify pipeline to build causal relationships?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'No. Vestige records deterministic causal edges directly from real git commits, file edits, failing tests, and explicit memory handles in Strata without calling an LLM or embedding model.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs Cognee MCP | Local Rust Memory and Pre-Execution Authority Without Python ETL"
	description="Compare Vestige and the Cognee MCP Memory Server across setup footprint, LLM cognify API costs, CPU retrieval benchmarks, 102 PreToolUse safety hooks, and signed DSSE audit proofs."
	path="/vs/cognee/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				MCP Memory Server Comparison
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				Vestige vs Cognee MCP Memory Server: deterministic Rust ledger or Python knowledge-graph ETL?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Cognee builds semantic knowledge graphs through a Python <code class="text-white">cognify</code> pipeline backed by LLM extraction calls, vector embeddings, and graph databases. Vestige ships as a single native Rust binary that records exact file, commit, and failure lineage directly in an append-only BLAKE3 ledger at zero API cost while protecting your repository with 102 pre-execution safety rules.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">How do Vestige and Cognee MCP compare across architecture and safety?</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v{RELEASE_VERSION}</th>
							<th class="px-4 py-3">Cognee MCP</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each COGNEE_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">Why coding agents need recorded causal edges instead of LLM-guessed triples</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				When an AI coding agent debugs a broken build, an approximate LLM entity graph cannot prove which commit introduced the regression or stop the agent from wiping uncommitted work. Vestige records real causal edges between symptoms, failing tests, tool calls, and git SHAs, enforces Chesterton Fence before guarded files are edited, and installs across Claude Code, Cursor, Codex, Windsurf, and Antigravity in one command.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
