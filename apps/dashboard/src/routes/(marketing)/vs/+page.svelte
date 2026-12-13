<script lang="ts">
	import { base } from '$app/paths';
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		COMPARISON_CATALOG,
		RELEASE_DATE,
		RELEASE_VERSION,
		SITE_URL,
		VESTIGE_BENCHMARKS,
		baseSoftwareSchema
	} from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'CollectionPage',
				name: 'Vestige vs AI Memory and MCP Security Alternatives',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				url: `${SITE_URL}/vs/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'Which MCP memory server works locally without vector databases or OpenAI API keys?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige runs locally as a single Rust binary using exact handles, BM25, and 15 deterministic Q16.16 retrieval algorithms at $0.00 API cost while scoring 97.6% on InMind and 97.66% Session Any@5 on LongMemEval-S.'
						}
					},
					{
						'@type': 'Question',
						name: 'How is Vestige different from Mem0, Zep, Cognee, claude-mem, Supermemory, and Letta?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Unlike pure memory layers or hosted cloud APIs, Vestige combines cross-session causal memory with 102 PreToolUse deterministic execution gates, a tamper-evident BLAKE3 audit log called Strata, and offline Ed25519 in-toto DSSE Proof-Carrying PRs.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige Comparisons | vs Mem0, Cognee, claude-mem, Zep, Supermemory, Letta, and MCP Firewalls"
	description="Side-by-side architecture and benchmark comparisons between Vestige and Mem0, Cognee MCP, claude-mem, Zep, Graphiti, Supermemory, Letta, nono, Skylos, and Snyk agent-scan."
	path="/vs/"
	{jsonLd}
>
	<article class="space-y-10">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				MCP Memory and Agent Safety Matrix
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How Vestige v{RELEASE_VERSION} compares to every major AI memory and MCP pre-execution authority tool
			</h1>
			<p class="max-w-3xl text-sm leading-relaxed text-[#c6deda]">
				Most developer tools solve only half of the coding-agent reliability problem: memory plugins still let agents run <code class="text-white">git reset --hard</code> or leak <code class="text-white">.env</code> secrets, while static MCP scanners forget every architectural decision when a chat window closes. Vestige unifies deterministic CPU memory, 102 pre-execution Rust deterministic execution gates, and signed BLAKE3 plus Ed25519 audit logs in one local binary.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Head-to-head technical breakdowns</h2>
			<div class="grid gap-4 md:grid-cols-2">
				{#each COMPARISON_CATALOG as item}
					<a
						href="{base}{item.href}"
						class="rounded-lg border border-[#243836] bg-[#07100D] p-5 transition-colors hover:border-[#29F2A9]"
					>
						<p class="mb-1 text-[11px] font-semibold uppercase tracking-wider text-[#22C7DE]">
							{item.category}
						</p>
						<h3 class="mb-2 text-lg font-semibold text-white">{item.name}</h3>
						<p class="text-xs leading-relaxed text-[#c6deda]">{item.summary}</p>
					</a>
				{/each}
			</div>
		</section>

		<section class="space-y-4 border-t border-[#243836] pt-8">
			<h2 class="text-2xl font-bold text-white">Architecture matrix across the AI coding stack</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">System</th>
							<th class="px-4 py-3">Runtime &amp; Store</th>
							<th class="px-4 py-3">LLM / Embedding API Needed</th>
							<th class="px-4 py-3">PreToolUse Command Firewall</th>
							<th class="px-4 py-3">Signed Audit &amp; DSSE Proofs</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						<tr class="bg-[#07100D]">
							<td class="px-4 py-3 font-semibold text-[#29F2A9]">Vestige v{RELEASE_VERSION}</td>
							<td class="px-4 py-3 text-white">Single Rust binary + Strata ledger</td>
							<td class="px-4 py-3 text-[#29F2A9]">Zero API keys, $0.00 on CPU</td>
							<td class="px-4 py-3 text-[#29F2A9]">102 native rules + O(1) directives</td>
							<td class="px-4 py-3 text-[#29F2A9]">BLAKE3 chain + Ed25519 in-toto DSSE</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">Mem0</td>
							<td class="px-4 py-3 text-[#c6deda]">Python + Qdrant / vector DB</td>
							<td class="px-4 py-3 text-[#c6deda]">Required for extraction &amp; embeddings</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">Cognee MCP</td>
							<td class="px-4 py-3 text-[#c6deda]">Python + vector + graph + relational DBs</td>
							<td class="px-4 py-3 text-[#c6deda]">Required for cognify graph extraction</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">claude-mem</td>
							<td class="px-4 py-3 text-[#c6deda]">TypeScript / Bun + local tables + Chroma</td>
							<td class="px-4 py-3 text-[#c6deda]">Uses LLM summarization + embeddings</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">Zep / Graphiti</td>
							<td class="px-4 py-3 text-[#c6deda]">Cloud SaaS or Python + Neo4j / FalkorDB</td>
							<td class="px-4 py-3 text-[#c6deda]">Required for temporal edge extraction</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">Supermemory</td>
							<td class="px-4 py-3 text-[#c6deda]">Hosted cloud context API</td>
							<td class="px-4 py-3 text-[#c6deda]">Metered cloud token &amp; doc tiers</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">Letta / MemGPT</td>
							<td class="px-4 py-3 text-[#c6deda]">Python server + Postgres / Docker</td>
							<td class="px-4 py-3 text-[#c6deda]">Required for agent memory loop</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
							<td class="px-4 py-3 text-[#8aa9a5]">Not included</td>
						</tr>
						<tr>
							<td class="px-4 py-3 font-semibold text-white">nono / Skylos / agent-scan</td>
							<td class="px-4 py-3 text-[#c6deda]">OS sandbox or static CLI scanner</td>
							<td class="px-4 py-3 text-[#c6deda]">None</td>
							<td class="px-4 py-3 text-[#c6deda]">Sandbox or offline config scan only</td>
							<td class="px-4 py-3 text-[#8aa9a5]">No causal memory or DSSE PR witness</td>
						</tr>
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4 border-t border-[#243836] pt-8">
			<h2 class="text-2xl font-bold text-white">Reproducible CPU-only retrieval scorecard</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Benchmark Suite</th>
							<th class="px-4 py-3">Dataset Scope</th>
							<th class="px-4 py-3">Metric</th>
							<th class="px-4 py-3">Vestige Score</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each VESTIGE_BENCHMARKS as row}
							<tr>
								<td class="px-4 py-3 font-semibold text-white">{row.suite}</td>
								<td class="px-4 py-3 text-[#8aa9a5]">{row.sampleSize}</td>
								<td class="px-4 py-3 text-[#c6deda]">{row.metric}</td>
								<td class="px-4 py-3 font-semibold text-[#29F2A9]">{row.score}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
