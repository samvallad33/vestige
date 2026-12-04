<script lang="ts">
	import { base } from '$app/paths';
	import HubShell from './HubShell.svelte';
	import {
		ACTION_REPO_URL,
		REPO_URL,
		SITE_URL,
		VESTIGE_BENCHMARKS,
		baseSoftwareSchema
	} from './data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'Organization',
				name: 'Vestige',
				url: SITE_URL,
				sameAs: [REPO_URL, ACTION_REPO_URL]
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'What does Vestige do for AI coding agents?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Vestige stops AI coding agents from running destructive shell commands, leaking secrets, or forgetting yesterday architectural decisions. It runs locally in Rust with 102 pre-execution block rules, a tamper-evident BLAKE3 audit log called Strata, and zero-vector cross-session memory.'
						}
					},
					{
						'@type': 'Question',
						name: 'Does Vestige require OpenAI embeddings or a vector database?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'No. Vestige uses deterministic exact handles, exact-token BM25, and structured graph traversal on CPU at $0.00 runtime API cost while achieving 97.6% on InMind and 97.66% Session Any@5 on LongMemEval-S.'
						}
					},
					{
						'@type': 'Question',
						name: 'How does Vestige capture rules and audit logs automatically?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Its native Rust hook binary intercepts PreInvocation, PreToolUse, git post-commit, and Stop events in under 10 milliseconds. Standing rules are saved to Strata automatically, dangerous commands are blocked before execution, and test runs can be signed offline as in-toto DSSE proof-carrying pull requests.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige | Local Rust Guardrails, Signed Audit Logs, and Deterministic Agent Memory"
	description="Stop AI coding agents from breaking your repository, leaking secrets, or forgetting architectural decisions. Runs locally in Rust with 102 pre-execution block rules, BLAKE3 audit logs, and proven zero-vector memory."
	path="/"
	{jsonLd}
>
	<section class="space-y-6 border-b border-[#243836] pb-10">
		<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
			Local Rust Safety Kernel and Deterministic Memory
		</p>
		<h1 class="text-3xl font-bold leading-tight text-white md:text-5xl">
			Stop AI coding agents from breaking your repo or forgetting yesterday's fixes.
		</h1>
		<p class="max-w-3xl text-base leading-relaxed text-[#c6deda]">
			Vestige wires directly into Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity to block destructive shell commands before they execute, save your standing rules and git commits into a signed BLAKE3 audit log automatically, and restore exact project context across sessions at zero API cost.
		</p>

		<div class="rounded-lg border border-[#243836] bg-[#07100D] p-4">
			<p class="mb-2 text-xs text-[#8aa9a5]">Install and wire hooks in one command:</p>
			<pre class="overflow-x-auto text-sm text-[#29F2A9]"><code>npx @vestige/init</code></pre>
			<p class="mt-2 text-xs text-[#8aa9a5]">
				Or install the prebuilt Rust binaries via Homebrew with <code class="text-white">brew install samvallad33/tap/vestige</code>.
			</p>
		</div>

		<div class="flex flex-wrap gap-3 text-xs">
			<a href="{base}/benchmarks/" class="rounded-md bg-[#29F2A9] px-4 py-2 font-semibold text-[#020307]">
				View Benchmark Proofs
			</a>
			<a href="{base}/hooks/" class="rounded-md border border-[#243836] bg-[#162422] px-4 py-2 text-white hover:border-[#29F2A9]">
				See Live Hook Blocks
			</a>
			<a href="{base}/vs/mem0/" class="rounded-md border border-[#243836] px-4 py-2 text-[#c6deda] hover:border-[#22C7DE]">
				Compare vs Mem0
			</a>
			<a href="{base}/audit-log/" class="rounded-md border border-[#243836] px-4 py-2 text-[#c6deda] hover:border-[#22C7DE]">
				Cursor SOC 2 Audit Log
			</a>
		</div>
	</section>

	<section class="space-y-4 border-b border-[#243836] py-10">
		<h2 class="text-2xl font-bold text-white">What happens during a live coding session</h2>
		<p class="text-sm leading-relaxed text-[#c6deda]">
			Most agent memory plugins wait for the language model to remember to call a tool, and most guardrails ask another cloud model to judge a command after the agent has already drifted. Vestige enforces deterministic rules in native Rust across every editor lifecycle step.
		</p>
		<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs leading-relaxed text-[#eafffb]"><code>1. You state a rule once:   "Never bypass pre-commit hooks or force push to main."
   Vestige PreInvocation:   Auto-saved to Strata as a pinned owner directive.

2. Agent tries:             git reset --hard HEAD~1
   Vestige PreToolUse:      BLOCKED (OP-004): git reset --hard wipes uncommitted work.

3. Agent edits guarded code without checking prior bug-fix history:
   Vestige PreToolUse:      BLOCKED (Chesterton Fence): run causal_walk before modifying guarded lines.

4. You make a git commit:
   Vestige post-commit:     Appends a commit receipt to Strata anchored to the SHA and changed files.</code></pre>
	</section>

	<section class="space-y-4 border-b border-[#243836] py-10">
		<div class="flex flex-wrap items-baseline justify-between gap-2">
			<h2 class="text-2xl font-bold text-white">Verified v7.1.0 benchmark results on local CPU</h2>
			<a href="{base}/benchmarks/" class="text-xs text-[#22C7DE] hover:underline">Full tables and methodology</a>
		</div>
		<p class="text-sm leading-relaxed text-[#c6deda]">
			Every score below was measured locally on CPU using deterministic exact-handle lookup, exact-token BM25, and structured causal traversal with zero vector databases or paid embedding APIs.
		</p>
		<div class="overflow-x-auto rounded-lg border border-[#243836]">
			<table class="w-full text-left text-xs">
				<thead class="bg-[#0B171B] text-[#7ff3e6]">
					<tr>
						<th class="px-4 py-3">Suite</th>
						<th class="px-4 py-3">Scope</th>
						<th class="px-4 py-3">Metric</th>
						<th class="px-4 py-3">Vestige v7.1.0</th>
					</tr>
				</thead>
				<tbody class="divide-y divide-[#243836] bg-[#020307]">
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
	</section>

	<section class="space-y-4 pt-10">
		<div class="flex flex-wrap items-baseline justify-between gap-2">
			<h2 class="text-2xl font-bold text-white">Compare Vestige across the AI memory and MCP safety stack</h2>
			<a href="{base}/vs/" class="text-xs text-[#22C7DE] hover:underline">View full 7-tool comparison matrix</a>
		</div>
		<div class="grid gap-4 md:grid-cols-3">
			<a href="{base}/vs/mem0/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs Mem0</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Compare Keep It InMind, LongMemEval-S, LoCoMo-10, vector-database removal, and local CPU cost.
				</p>
			</a>
			<a href="{base}/vs/cognee/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs Cognee MCP</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Compare a single native Rust ledger and exact handles against Python cognify LLM graph ETL stacks.
				</p>
			</a>
			<a href="{base}/vs/claude-mem/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs claude-mem</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Preserve exact code handles and block 102 destructive shell commands without Chroma vectors.
				</p>
			</a>
			<a href="{base}/vs/zep/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs Zep and Graphiti</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Replace Neo4j, FalkorDB, and cloud credit tiers with a single local Rust binary and BLAKE3 ledger.
				</p>
			</a>
			<a href="{base}/vs/supermemory/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs Supermemory</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Keep repository context uncapped on local disk at zero runtime API cost with zero external egress.
				</p>
			</a>
			<a href="{base}/vs/mcp-security/" class="rounded-lg border border-[#243836] bg-[#07100D] p-5 hover:border-[#29F2A9]">
				<h3 class="mb-2 text-base font-semibold text-white">Vestige vs nono, Skylos, and agent-scan</h3>
				<p class="text-xs leading-relaxed text-[#8aa9a5]">
					Combine sub-10ms PreToolUse command blocking, O(1) owner directives, and offline DSSE PR proofs.
				</p>
			</a>
		</div>
	</section>
</HubShell>
