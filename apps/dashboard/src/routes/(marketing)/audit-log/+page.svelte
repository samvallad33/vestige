<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import { RELEASE_DATE, REPO_URL, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	const auditGaps = [
		{
			requirement: 'Record of tool calls and shell commands proposed by the agent',
			cursorEnterprise: 'Admin audit logs track logins and role changes, not tool calls or prompts',
			vestigeStrata: 'Native PreToolUse GateReceipt appends every tool name, action digest, and verdict'
		},
		{
			requirement: 'Tamper-evident hash chain for local engineering workstations',
			cursorEnterprise: 'No local cryptographic hash chain for agent decisions',
			vestigeStrata: 'Append-only BLAKE3 hash chain with signed Ed25519 trailers in Strata'
		},
		{
			requirement: 'Proof that tests ran cleanly before AI-authored code merged',
			cursorEnterprise: 'Not enforced at pull request verification time',
			vestigeStrata: 'Offline in-toto Statement v1 DSSE verification via vestige verify-proof'
		},
		{
			requirement: 'Zero external cloud data egress for regulated teams',
			cursorEnterprise: 'Cloud telemetry and enterprise tier dependencies',
			vestigeStrata: 'Runs 100% locally on CPU on Windows, macOS, and air-gapped Linux'
		}
	];

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Local Audit Logs for Cursor, Claude Code, and Codex: SOC 2 and EU AI Act Controls',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/audit-log/`
			}
		]
	};
</script>

<HubShell
	title="Cursor, Claude Code, and Codex Audit Log | SOC 2 and EU AI Act Controls"
	description="Fill the prompt, tool-call, and verification audit-log gap across Cursor, Claude Code, and Codex with a local BLAKE3 hash-chained ledger and offline DSSE receipts."
	path="/audit-log/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				SOC 2, ISO 27001, and EU AI Act Compliance Evidence
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How do you get a real audit log for Cursor, Claude Code, and Codex?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Enterprise audit logs on hosted IDE tiers typically record account logins and billing changes while omitting the actual shell commands, file writes, and policy stops made by coding agents. Vestige closes that gap locally by writing every decision, blocked command, commit receipt, and signed test witness to an immutable BLAKE3 log on the developer workstation.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Closing the compliance questionnaire gap</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Audit Control</th>
							<th class="px-4 py-3">Default IDE Audit Log</th>
							<th class="px-4 py-3">Vestige Strata and Hooks</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each auditGaps as row}
							<tr>
								<td class="px-4 py-3 font-semibold text-white">{row.requirement}</td>
								<td class="px-4 py-3 text-[#8aa9a5]">{row.cursorEnterprise}</td>
								<td class="px-4 py-3 text-[#29F2A9]">{row.vestigeStrata}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Built for security teams, vCISOs, and regulated environments</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Because Vestige ships as a local Rust binary with zero cloud dependencies and explicit commercial licensing terms in <a href="{REPO_URL}/blob/main/COMMERCIAL-LICENSE.md" class="text-[#22C7DE] underline">COMMERCIAL-LICENSE.md</a>, security leaders can deploy deterministic coding-agent controls across banking, healthcare, defense, and EU AI Act Article 12 and 14 environments without shipping proprietary source code off-premise.
			</p>
		</section>
	</article>
</HubShell>
