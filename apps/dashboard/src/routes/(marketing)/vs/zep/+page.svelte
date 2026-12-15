<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import { RELEASE_DATE, SITE_URL, ZEP_COMPARISON, baseSoftwareSchema } from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Vestige vs Zep and Graphiti: Local Rust Temporal Memory Without Neo4j',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/zep/`
			}
		]
	};
</script>

<HubShell
	title="Vestige vs Zep and Graphiti | Local Rust Temporal Memory Without Neo4j"
	description="Compare Vestige against Zep Cloud and Graphiti across LongMemEval-S, temporal reasoning, Neo4j or FalkorDB dependencies, data privacy, and native editor pre-execution authority."
	path="/vs/zep/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Local Deterministic Graph vs Managed Knowledge Graphs
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How does Vestige compare to Zep and Graphiti for coding agents?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Vestige delivers 97.66% Session Any@5 on LongMemEval-S and 97.63% Sess@5 on LongMemEval Temporal in a single local Rust binary, removing the Neo4j database, Python runtime, and cloud egress required by Graphiti and Zep Cloud.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Side-by-side comparison with Zep and Graphiti</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v7.1.0</th>
							<th class="px-4 py-3">Zep and Graphiti</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each ZEP_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">Why deterministic causality beats LLM edge extraction for repositories</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Graphiti relies on language model prompts to extract and retire graph edges, which can drop episodes or retire unrelated facts under concurrent writes. Vestige links memories through explicit code handles, git commit receipts, and deterministic supersession edges inside an append-only BLAKE3 log so every retrieved edge carries a verifiable origin.
			</p>
		</section>
	</article>
</HubShell>
