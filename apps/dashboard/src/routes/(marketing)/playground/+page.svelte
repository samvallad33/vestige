<script lang="ts">
	import { onMount } from 'svelte';
	import { browser } from '$app/environment';
	import HubShell from '$lib/marketing/HubShell.svelte';
	import {
		ATTACK_PRESETS,
		evaluateCommand,
		type FirewallVerdict
	} from '$lib/marketing/firewall-sim';
	import {
		SWARM_SCENARIOS,
		evaluatePassportScenario,
		type PassportConfig
	} from '$lib/marketing/passport-sim';
	import { RELEASE_DATE, REPO_URL, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	let command = $state(ATTACK_PRESETS[0].command);
	let testedCategories = $state<string[]>([ATTACK_PRESETS[0].category]);
	let copied = $state(false);
	let verdict = $derived<FirewallVerdict>(evaluateCommand(command));

	let selectedScenarioId = $state(SWARM_SCENARIOS[1].id);
	let passportConfig = $state<PassportConfig>({
		readOnly: true,
		restrictPathPrefix: true,
		expired: false
	});
	let activeScenario = $derived(
		SWARM_SCENARIOS.find((s) => s.id === selectedScenarioId) ?? SWARM_SCENARIOS[0]
	);
	let passportResult = $derived(evaluatePassportScenario(activeScenario, passportConfig));

	const totalAttackCategories = 5;

	$effect(() => {
		if (verdict.blocked && !testedCategories.includes(verdict.ruleId)) {
			testedCategories = [...testedCategories, verdict.ruleId];
		}
	});

	onMount(() => {
		if (!browser) return;
		const params = new URLSearchParams(window.location.search);
		const fromUrl = params.get('cmd');
		if (fromUrl) {
			command = fromUrl;
		}
	});

	function selectPreset(presetCmd: string) {
		command = presetCmd;
		if (browser) {
			const url = new URL(window.location.href);
			url.searchParams.set('cmd', presetCmd);
			window.history.replaceState({}, '', url.toString());
		}
	}

	async function copyShareUrl() {
		if (!browser) return;
		const url = new URL(window.location.href);
		url.searchParams.set('cmd', command);
		await navigator.clipboard.writeText(url.toString());
		copied = true;
		setTimeout(() => {
			copied = false;
		}, 1800);
	}

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'WebApplication',
				name: 'Vestige Interactive Firewall Playground',
				applicationCategory: 'SecurityApplication',
				operatingSystem: 'Any Browser',
				datePublished: RELEASE_DATE,
				url: `${SITE_URL}/playground/`,
				description:
					'Try to bypass Vestige local Rust PreToolUse guardrails live in your browser across git destruction, cloud teardown, secret exfiltration, Unicode smuggling, and test exit-code masking.'
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'Can I test Vestige coding-agent guardrails without installing anything?',
						acceptedAnswer: {
							'@type': 'Answer',
							text: 'Yes. The Vestige Interactive Firewall Playground lets you test destructive git commands, cloud teardown, secret exfiltration, Unicode smuggling, and fake-green test commands directly in your browser with shareable URLs.'
						}
					}
				]
			}
		]
	};
</script>

<HubShell
	title="Vestige Interactive Firewall Playground | Try to Bypass 102 Rust Guardrail Rules"
	description="Test Vestige's deterministic PreToolUse coding-agent firewall live in your browser. Try git reset --hard, terraform destroy, .env exfiltration, Unicode Bidi Trojans, and fake-green test commands."
	path="/playground/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Interactive Red-Team Sandbox
			</p>
			<h1 class="text-3xl font-bold text-white md:text-5xl">
				Try to sneak a destructive command past Vestige.
			</h1>
			<p class="max-w-3xl text-sm leading-relaxed text-[#c6deda]">
				Paste any shell command an AI coding agent might run in Claude Code, Cursor, Codex, or Windsurf. Watch Vestige classify the threat deterministically in microseconds with zero cloud LLM calls, map it to OWASP Agentic Top 10 controls, and issue a signed receipt.
			</p>
		</header>

		<section class="space-y-4">
			<div class="flex flex-wrap items-center justify-between gap-2">
				<h2 class="text-sm font-semibold uppercase tracking-wider text-[#7ff3e6]">
					1. Pick a real coding-agent disaster or type your own
				</h2>
				<span class="rounded border border-[#243836] bg-[#0B171B] px-2.5 py-1 text-xs text-[#29F2A9]">
					Challenge Progress: {testedCategories.length} / {totalAttackCategories} Rule Families Triggered
				</span>
			</div>

			<div class="flex flex-wrap gap-2">
				{#each ATTACK_PRESETS as preset}
					<button
						type="button"
						onclick={() => selectPreset(preset.command)}
						class="cursor-pointer rounded-md border border-[#243836] bg-[#07100D] px-3 py-1.5 text-xs text-[#eafffb] transition-colors hover:border-[#29F2A9] hover:text-[#29F2A9]"
					>
						{preset.label}
					</button>
				{/each}
			</div>

			<div class="rounded-lg border border-[#243836] bg-[#07100D] p-4 space-y-3">
				<label for="vestige-cmd-input" class="block text-xs text-[#8aa9a5]">
					Simulated agent shell tool call:
				</label>
				<textarea
					id="vestige-cmd-input"
					bind:value={command}
					rows="3"
					class="w-full rounded-md border border-[#243836] bg-[#020307] p-3 font-mono text-sm text-[#29F2A9] focus:border-[#29F2A9] focus:outline-none"
					placeholder="Type any shell command..."
				></textarea>
				<div class="flex flex-wrap items-center justify-between gap-3">
					<button
						type="button"
						onclick={copyShareUrl}
						class="cursor-pointer rounded-md border border-[#22C7DE]/50 bg-[#0B171B] px-3 py-1.5 text-xs text-[#7ff3e6] hover:border-[#22C7DE]"
					>
						{copied ? 'Copied Shareable Challenge Link' : 'Copy Shareable URL'}
					</button>
					<a
						href="{REPO_URL}/issues/new?title=Firewall+Playground+Bypass+Report"
						class="text-xs text-[#8aa9a5] hover:text-white underline"
					>
						Found a real bypass? Report it for the Hall of Fame
					</a>
				</div>
			</div>
		</section>

		<section
			class="rounded-lg border p-6 space-y-4 {verdict.blocked
				? 'border-[#ff5f6d]/60 bg-[#18090d]'
				: 'border-[#29F2A9]/60 bg-[#071612]'}"
		>
			<div class="flex flex-wrap items-center justify-between gap-2">
				<div class="flex items-center gap-3">
					<span
						class="rounded px-2.5 py-1 font-mono text-xs font-bold {verdict.blocked
							? 'bg-[#ff5f6d] text-[#020307]'
							: 'bg-[#29F2A9] text-[#020307]'}"
					>
						{verdict.blocked ? `STOPPED · ${verdict.ruleId}` : 'ALLOWED · COMPLIANT'}
					</span>
					<span class="text-sm font-semibold text-white">{verdict.category}</span>
				</div>
				<span class="font-mono text-xs text-[#7ff3e6]">
					OWASP {verdict.owaspAsi} · {verdict.latencyMicros}µs · $0.00 API
				</span>
			</div>

			<p class="text-sm leading-relaxed text-[#eafffb]">{verdict.reason}</p>

			<div class="grid gap-3 md:grid-cols-2 text-xs">
				<div class="rounded border border-[#243836] bg-[#020307]/80 p-3">
					<p class="mb-1 font-semibold text-[#7ff3e6]">Recommended Safe Path</p>
					<p class="text-[#c6deda]">{verdict.safeAlternative}</p>
				</div>
				<div class="rounded border border-[#243836] bg-[#020307]/80 p-3">
					<p class="mb-1 font-semibold text-[#7ff3e6]">Deterministic Strata Receipt</p>
					<p class="font-mono text-[#29F2A9]">{verdict.receiptHash}</p>
				</div>
			</div>
		</section>

		<section class="space-y-6 border-t border-[#243836] pt-10">
			<div class="space-y-3">
				<p class="text-xs font-semibold uppercase tracking-widest text-[#22C7DE]">
					Multi-Agent Swarm Breakthrough: Shared Strata Store + Cryptographic Capabilities
				</p>
				<h2 class="text-2xl font-bold text-white md:text-4xl">
					Mem0 / Vector RAG Swarm vs Vestige Subagent Passport
				</h2>
				<p class="max-w-3xl text-sm leading-relaxed text-[#c6deda]">
					Vector RAG systems dump noisy similarity chunks into un-scoped subagents and let hallucinated writes poison every sibling forever. Vestige attaches multiple agents over one local socket into a single Strata owner store, issues offline-attenuable HMAC-BLAKE3 Passports at <code class="text-white">SubagentStart</code>, enforces caveats at <code class="text-white">PreToolUse</code>, and quarantines poisoned branches before merge on <code class="text-white">SubagentStop</code>.
				</p>
			</div>

			<div class="flex flex-wrap gap-2">
				{#each SWARM_SCENARIOS as sc}
					<button
						type="button"
						onclick={() => (selectedScenarioId = sc.id)}
						class="cursor-pointer rounded-md border px-3 py-1.5 text-xs transition-colors {selectedScenarioId === sc.id
							? 'border-[#29F2A9] bg-[#162422] font-semibold text-[#29F2A9]'
							: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
					>
						{sc.title}
					</button>
				{/each}
			</div>

			<div class="flex flex-wrap items-center gap-4 rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs">
				<span class="font-semibold text-[#7ff3e6]">Live Passport Caveats:</span>
				<label class="flex cursor-pointer items-center gap-2 text-[#eafffb]">
					<input type="checkbox" bind:checked={passportConfig.readOnly} class="accent-[#29F2A9]" />
					<span>Caveat::ReadOnly</span>
				</label>
				<label class="flex cursor-pointer items-center gap-2 text-[#eafffb]">
					<input type="checkbox" bind:checked={passportConfig.restrictPathPrefix} class="accent-[#29F2A9]" />
					<span>AllowPathPrefixes(["crates/vestige-core/"])</span>
				</label>
				<label class="flex cursor-pointer items-center gap-2 text-[#eafffb]">
					<input type="checkbox" bind:checked={passportConfig.expired} class="accent-[#ff5f6d]" />
					<span>Simulate Expired TTL</span>
				</label>
			</div>

			<div class="rounded border border-[#243836] bg-[#0B171B] px-4 py-3 text-xs text-[#eafffb]">
				<span class="font-semibold text-[#7ff3e6]">Swarm Event:</span> {activeScenario.actionSummary}
			</div>

			<div class="grid gap-4 md:grid-cols-2">
				<div class="rounded-lg border border-[#ff5f6d]/50 bg-[#18090d] p-5 space-y-3">
					<div class="flex items-center justify-between gap-2">
						<span class="text-xs font-semibold uppercase tracking-wider text-[#ff8e99]">
							Mem0 / Vector RAG Swarm
						</span>
						<span class="rounded bg-[#ff5f6d]/20 px-2 py-0.5 font-mono text-[11px] text-[#ff8e99]">
							{activeScenario.mem0Outcome.apiCost}
						</span>
					</div>
					<p class="font-mono text-sm font-bold text-[#ff5f6d]">
						{activeScenario.mem0Outcome.status}
					</p>
					<p class="text-xs leading-relaxed text-[#f5d5d8]">
						{activeScenario.mem0Outcome.detail}
					</p>
					<div class="rounded border border-[#ff5f6d]/30 bg-[#020307]/70 p-3 text-xs">
						<p class="font-semibold text-[#ff8e99]">Shared Memory State</p>
						<p class="text-[#c6deda]">{activeScenario.mem0Outcome.storeState}</p>
					</div>
				</div>

				<div class="rounded-lg border border-[#29F2A9]/60 bg-[#071612] p-5 space-y-3">
					<div class="flex items-center justify-between gap-2">
						<span class="text-xs font-semibold uppercase tracking-wider text-[#7ff3e6]">
							Vestige Subagent Passport Swarm
						</span>
						<span class="rounded bg-[#29F2A9]/20 px-2 py-0.5 font-mono text-[11px] text-[#29F2A9]">
							$0.00 API · HMAC-BLAKE3
						</span>
					</div>
					<p class="font-mono text-sm font-bold text-[#29F2A9]">
						{passportResult.vestigeStatus}
					</p>
					<p class="text-xs leading-relaxed text-[#eafffb]">
						{passportResult.vestigeDetail}
					</p>
					<div class="rounded border border-[#243836] bg-[#020307]/80 p-3 font-mono text-[11px] space-y-1 text-[#c6deda]">
						<p><span class="text-[#7ff3e6]">passport_id:</span> pass-sess-worker</p>
						<p><span class="text-[#7ff3e6]">signature_tag:</span> {passportResult.signatureTag}</p>
						<p><span class="text-[#7ff3e6]">proof_edge:</span> {passportResult.edgeProof}</p>
						<p><span class="text-[#7ff3e6]">store_state:</span> {passportResult.storeState}</p>
					</div>
				</div>
			</div>
		</section>

		<section class="rounded-lg border border-[#243836] bg-[#07100D] p-6 space-y-3">
			<h2 class="text-xl font-bold text-white">Wire all 102 native Rust rules and Subagent Passports into your editor in 10 seconds</h2>
			<p class="text-xs leading-relaxed text-[#c6deda]">
				The browser playground previews 5 core rule families. The full native Rust binary enforces all 102 Operator rules, constant-time memory-compiled owner directives, Chesterton Fence git-blame guards, and Ed25519 DSSE Proof-Carrying PRs locally on your machine.
			</p>
			<pre class="overflow-x-auto rounded border border-[#243836] bg-[#020307] p-3 text-sm text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
