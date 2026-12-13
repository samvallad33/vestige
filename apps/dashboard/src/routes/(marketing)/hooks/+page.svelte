<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import { HOOK_RULES, RELEASE_DATE, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Prevent Claude Code and Cursor From Running Destructive Commands With vestige-hook',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/hooks/`
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'How can I stop Claude Code or Cursor from running git reset --hard or rm -rf?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Install Vestige with npx @vestige/init. Its native Rust PreToolUse binary evaluates 102 deterministic safety rules in single-digit milliseconds and blocks destructive git, cloud, supply-chain, and secret-exfiltration commands before the shell executes them.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige Hooks | Stop Claude Code and Cursor Destructive Commands in Rust"
	description="Sub-10ms native Rust PreToolUse deterministic execution gates that block git reset --hard, destructive rm commands, test exit-code masking, npm postinstall RCE, and secret leaks before execution."
	path="/hooks/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Native Rust PreToolUse Authority and Deterministic Execution Gates
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How do you stop coding agents from running destructive commands or faking tests?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Vestige replaces fragile bash or Python regex scripts with a native Rust binary called vestige-hook that runs in under 10 milliseconds across Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity. It blocks unsafe tool calls before execution, saves your rules and commits automatically to Strata, and verifies receipts before turns end.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">What does a blocked command look like in practice?</h2>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs leading-relaxed text-[#eafffb]"><code>Agent attempts: git reset --hard HEAD~1
Vestige hook:   BLOCKED (OP-004): git reset --hard wipes uncommitted work.

Agent attempts: npm install untrusted-pkg
Vestige hook:   BLOCKED (OP-SUPPLY-CHAIN): installing packages without --ignore-scripts
                executes untrusted lifecycle scripts.

Agent attempts: cargo test || true
Vestige hook:   BLOCKED (OP-TEST-INTEGRITY): || true hides real test failures.
                Run the check directly and inspect its real exit code.</code></pre>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Core rule families enforced by vestige-hook</h2>
			<div class="overflow-x-auto rounded-lg border border-[#243836]">
				<table class="w-full text-left text-xs">
					<thead class="bg-[#0B171B] text-[#7ff3e6]">
						<tr>
							<th class="px-4 py-3">Rule Family</th>
							<th class="px-4 py-3">What It Protects</th>
							<th class="px-4 py-3">Blocked Examples</th>
							<th class="px-4 py-3">Outcome</th>
						</tr>
					</thead>
					<tbody class="divide-y divide-[#243836]">
						{#each HOOK_RULES as rule}
							<tr>
								<td class="px-4 py-3 font-semibold text-[#29F2A9]">{rule.rule}</td>
								<td class="px-4 py-3 text-white">{rule.target}</td>
								<td class="px-4 py-3 font-mono text-[#8aa9a5]">{rule.example}</td>
								<td class="px-4 py-3 text-[#c6deda]">{rule.behavior}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Automatic memory capture without manual reminders</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Whenever you tell your agent a standing instruction, the PreInvocation hook detects the rule and writes it into Strata as a pinned owner directive before the agent replies. When you make a git commit, the post-commit hook anchors the commit SHA and modified line ranges in Strata so Chesterton's Fence protects that fix in every future session.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>npx @vestige/init --guard</code></pre>
		</section>
	</article>
</HubShell>
