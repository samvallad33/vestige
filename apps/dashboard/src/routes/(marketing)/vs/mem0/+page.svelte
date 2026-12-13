<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import { MEM0_COMPARISON, RELEASE_DATE, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Vestige vs Mem0: Local Rust Agent Memory Without Embeddings or Vector Databases',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/mem0/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'What is the best local Mem0 alternative without OpenAI embeddings or a vector database?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige is an open-source Rust alternative to Mem0 that stores decisions in a local BLAKE3 hash-chained ledger called Strata and retrieves context with exact handles and BM25 at $0.00 API cost.'
						}
					},
					{
						'@type': 'Question',
						name: 'How much higher does Vestige score than Mem0 on implicit recall?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'On the 125-task Keep It InMind benchmark, Vestige v7.1.0 scores 97.6% Implicit Turn R@1 and R@5 compared to Mem0 at 6.4% with text-embedding-3-large.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs Mem0 | Local Rust Alternative With Zero Vector Databases"
	description="Compare Vestige and Mem0 across Keep It InMind, LongMemEval-S, LoCoMo-10, local CPU execution, OpenAI embedding costs, and built-in coding-agent deterministic execution gates."
	path="/vs/mem0/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Architecture and Benchmark Comparison
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				What is the best local Mem0 alternative with zero vector databases?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Vestige replaces Mem0's Python runtime, vector store, and LLM fact-extraction calls with a single local Rust binary that runs at zero API cost and combines deterministic cross-session memory with 102 pre-execution deterministic execution gates.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">How do Vestige and Mem0 differ on benchmarks and infrastructure?</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Instead of embedding text chunks into Qdrant or calling external models on every memory write, Vestige anchors memories directly to files, commit SHAs, and exact tags inside a hash-chained append-only store.
			</p>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v7.1.0</th>
							<th class="px-4 py-3">Mem0</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each MEM0_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">Why do engineering teams switch from Mem0 to Vestige?</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Teams using coding agents hit three recurring problems with embedding-based memory stores: silent stale facts when preferences change, latency and API spend on every prompt turn, and zero protection when an agent tries to run a destructive shell command. Vestige solves all three locally from one installer.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
