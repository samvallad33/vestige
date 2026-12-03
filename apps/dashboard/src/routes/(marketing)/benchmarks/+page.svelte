<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		RELEASE_DATE,
		RELEASE_VERSION,
		REPO_URL,
		SITE_URL,
		VESTIGE_BENCHMARKS,
		baseSoftwareSchema
	} from '$lib/marketing/data';

	const competitorDeltas = [
		{
			benchmark: 'Keep It InMind Target Recall',
			vestige: '97.6% Implicit R@1 / R@5',
			competitors: 'pd-memory 84.8%, A-Mem 12.0%, MemoryOS 7.2%, Mem0 6.4%, HippoRAG 2 2.4%'
		},
		{
			benchmark: 'LongMemEval-S',
			vestige: '97.66% Any@5 / 99.57% Any@10',
			competitors: 'Hindsight 94.6%, ENGRAM 71.4%, Zep 71.2%, Mem0 67.56%, A-MEM 63.4%'
		},
		{
			benchmark: 'LoCoMo-10',
			vestige: '93.95% Sess@5 / 83.35% Turn R@5',
			competitors: 'Hindsight 92.01%, MemMachine 91.69%, Honcho 89.9%, Cognee 80.26%, Mem0 80.0%, Letta 74.0%'
		},
		{
			benchmark: 'BEAM 100K',
			vestige: '80.56% Sess@5 / 88.45% Sess@10',
			competitors: 'Hindsight 73.37%, Honcho 63.0%, LIGHT 35.8%, RAG 32.3%'
		},
		{
			benchmark: 'ConvoMem Multi-Message',
			vestige: '93.0% Turn R@5 / 100.0% Sess@5',
			competitors: 'Mem0 achieves roughly 30% to 45% across multi-message evidence evaluations'
		}
	];

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Vestige v7.1.0 CPU-Only Agent Memory Benchmarks',
				description:
					'Reproducible zero-vector, zero-LLM retrieval scores across InMind, LongMemEval-S, LongMemEval Temporal, LoCoMo-10, BEAM 100K, STATE-Bench, and ConvoMem.',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/benchmarks/`
			},
			{
				'@type': 'Dataset',
				name: 'Vestige v7.1.0 Reproducible Agent Memory Benchmark Results',
				description:
					'Verified CPU-only deterministic retrieval scores across seven agent memory benchmarks with zero embedding API calls.',
				license: 'https://www.gnu.org/licenses/agpl-3.0.html',
				version: RELEASE_VERSION,
				distribution: [
					{
						'@type': 'DataDownload',
						encodingFormat: 'application/json',
						contentUrl: `${SITE_URL}/benchmarks/v7.1.0.json`
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige Benchmarks v7.1.0 | Zero-Vector CPU Results vs Mem0, Zep, and Hindsight"
	description="Full reproducible v7.1.0 benchmark scores for Vestige running locally on CPU at $0.00 API cost across InMind, LongMemEval-S, LoCoMo-10, BEAM 100K, STATE-Bench, and ConvoMem."
	path="/benchmarks/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Reproducible CPU-Only Evaluation
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How fast and accurate is deterministic agent memory without vector databases?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Vestige v7.1.0 scores 97.6% on Keep It InMind Implicit Turn R@1 and R@5, 97.66% Session Any@5 and 99.57% Any@10 on LongMemEval-S, and 93.95% Session R@5 on LoCoMo-10 while running purely on a local CPU with zero vector embeddings or paid API calls.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">What are the official Vestige v7.1.0 benchmark scores?</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				All seven suites below run locally with deterministic Rust kernels and strict anti-leakage checks. You can download the structured dataset at <a href="{SITE_URL}/benchmarks/v7.1.0.json" class="text-[#22C7DE] underline">v7.1.0.json</a> or inspect the benchmark runner inside the repository.
			</p>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Suite</th>
							<th class="px-4 py-3">Sample</th>
							<th class="px-4 py-3">Metric</th>
							<th class="px-4 py-3">Score</th>
							<th class="px-4 py-3">Comparison Note</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each VESTIGE_BENCHMARKS as row}
							<tr>
								<td class="px-4 py-3 font-semibold text-white">{row.suite}</td>
								<td class="px-4 py-3 text-[#8aa9a5]">{row.sampleSize}</td>
								<td class="px-4 py-3 text-[#c6deda]">{row.metric}</td>
								<td class="px-4 py-3 font-semibold text-[#29F2A9]">{row.score}</td>
								<td class="px-4 py-3 text-[#8aa9a5]">{row.highlight}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">How does Vestige compare against published leaderboard baselines?</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Published scores on Keep It InMind and Agent Memory Benchmark rely heavily on dense embeddings and large language model extraction passes, yet still fall behind on implicit association and multi-session contradiction updates.
			</p>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Benchmark</th>
							<th class="px-4 py-3">Vestige v7.1.0</th>
							<th class="px-4 py-3">Published Public Baselines</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each competitorDeltas as item}
							<tr>
								<td class="px-4 py-3 font-semibold text-white">{item.benchmark}</td>
								<td class="px-4 py-3 font-semibold text-[#29F2A9]">{item.vestige}</td>
								<td class="px-4 py-3 text-[#c6deda]">{item.competitors}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">How can you reproduce every number locally?</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Clone the repository and execute the local benchmark runner on CPU without configuring any external keys.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>git clone {REPO_URL}
cd vestige
bash benchmarks/run_all.sh</code></pre>
		</section>
	</article>
</HubShell>
