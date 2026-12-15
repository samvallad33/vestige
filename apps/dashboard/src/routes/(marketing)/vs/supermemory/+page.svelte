<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		RELEASE_DATE,
		RELEASE_VERSION,
		SITE_URL,
		SUPERMEMORY_COMPARISON,
		baseSoftwareSchema
	} from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Vestige vs Supermemory: Unlimited Local Rust Strata Ledger vs Metered Cloud Context API',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/supermemory/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'What is the best self-hosted local alternative to Supermemory for coding agents?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige stores unlimited project memories locally on disk in an append-only BLAKE3 ledger at $0.00 runtime cost, keeping proprietary source code off external cloud servers while adding 102 PreToolUse safety rules.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs Supermemory | Unlimited Local Rust Memory With Zero Cloud Egress"
	description="Compare Vestige and Supermemory across local data residency, uncapped disk storage, $0.00 CPU retrieval, 102 PreToolUse deterministic execution gates, and SOC 2 BLAKE3 audit receipts."
	path="/vs/supermemory/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Local Data Residency vs Cloud Context API
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				Vestige vs Supermemory: keep every architectural decision local, uncapped, and cryptographically signed
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Hosted context APIs send developer prompts and repository context to external servers under monthly token or document quotas. Vestige runs completely on your workstation in native Rust with uncapped local Strata storage, zero runtime API cost, 102 pre-execution deterministic execution gates, and offline verifiable audit trails.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">How do Vestige and Supermemory compare?</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v{RELEASE_VERSION}</th>
							<th class="px-4 py-3">Supermemory</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each SUPERMEMORY_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">Built for regulated repositories and air-gapped workstations</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Because Vestige executes exact-handle lookup, BM25, and causal graph walks directly on your CPU, proprietary code and security findings stay inside your perimeter while generating tamper-evident BLAKE3 and Ed25519 in-toto DSSE evidence for SOC 2 and EU AI Act audits.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
