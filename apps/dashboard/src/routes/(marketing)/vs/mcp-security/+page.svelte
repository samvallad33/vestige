<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		MCP_SECURITY_COMPARISON,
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
				headline: 'Vestige vs nono, Skylos, Snyk agent-scan, and Guardrails AI: Runtime PreToolUse Safety Kernel',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/vs/mcp-security/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'How do I stop Claude Code or Cursor from deleting files, force pushing, or leaking secrets?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige wires a sub-10ms native Rust PreToolUse hook into Claude Code, Cursor, Windsurf, Codex, and Antigravity that blocks 102 destructive shell, git, cloud, supply-chain, and secret-exfiltration patterns before execution.'
						}
					},
					{
						'@type': 'Question',
						name: 'How does Vestige compare to static MCP scanners like Snyk agent-scan or Skylos?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Static scanners inspect configuration files before a session starts, whereas Vestige enforces live PreToolUse and Stop gates on every command, compiles owner directives into O(1) rules, and signs Ed25519 in-toto DSSE Proof-Carrying PRs.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige vs nono, Skylos, and Snyk agent-scan | Runtime PreToolUse MCP Firewall"
	description="Compare Vestige against nono, Skylos, Snyk agent-scan, and Guardrails AI for stopping destructive Claude Code and Cursor commands, secret leaks, and unverified pull requests."
	path="/vs/mcp-security/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				MCP Security and Command Guardrail Comparison
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How to stop coding agents from running destructive commands, leaking secrets, or shipping unverified PRs
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Static MCP scanners such as Snyk <code class="text-white">agent-scan</code> and Skylos audit config files offline, while OS sandboxes like <code class="text-white">nono</code> isolate filesystem paths without knowing your git history or past bug fixes. Vestige enforces 102 coding-specific PreToolUse safety rules, Chesterton Fence blame guards, O(1) memory-compiled owner directives, and offline Ed25519 DSSE Proof-Carrying PRs in one local Rust binary.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Runtime safety kernel vs point security tools</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Dimension</th>
							<th class="px-4 py-3">Vestige v{RELEASE_VERSION}</th>
							<th class="px-4 py-3">nono / Skylos / agent-scan / Guardrails AI</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each MCP_SECURITY_COMPARISON as row}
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
			<h2 class="text-2xl font-bold text-white">Zero-latency local enforcement plus cryptographic CI verification</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Every blocked command produces a signed BLAKE3 receipt in Strata so the agent learns why it was stopped instead of retrying bypass flags, and every passing local test suite can be verified offline in GitHub Actions with <code class="text-white">samvallad33/proof-carrying-pr-action@v1</code>.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
