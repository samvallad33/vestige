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
		MEMORY_RIVALS,
		SWARM_SCENARIOS,
		evaluatePassportScenario,
		type PassportConfig
	} from '$lib/marketing/passport-sim';
	import {
		BLAST_RADIUS_TARGETS,
		TIME_TRAVEL_SNAPSHOTS,
		auditCompletionClaim,
		compileAndCheckCustomRule,
		induceSleepLaw
	} from '$lib/marketing/kernel-sim';
	import { RELEASE_DATE, REPO_URL, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	type TabId = 'firewall' | 'memory' | 'causal' | 'prs';
	let activeTab = $state<TabId>('memory');

	let command = $state(ATTACK_PRESETS[0].command);
	let testedCategories = $state<string[]>([ATTACK_PRESETS[0].category]);
	let copied = $state(false);
	let verdict = $derived<FirewallVerdict>(evaluateCommand(command));

	let customRuleText = $state('Never use unwrap in auth.rs');
	let customRuleProbe = $state('let token = header.unwrap();');
	let compiledRuleVerdict = $derived(compileAndCheckCustomRule(customRuleText, customRuleProbe));

	let selectedRivalId = $state(MEMORY_RIVALS[0].id);
	let activeRival = $derived(
		MEMORY_RIVALS.find((r) => r.id === selectedRivalId) ?? MEMORY_RIVALS[0]
	);

	let selectedScenarioId = $state(SWARM_SCENARIOS[1].id);
	let passportConfig = $state<PassportConfig>({
		readOnly: true,
		restrictPathPrefix: true,
		expired: false
	});
	let activeScenario = $derived(
		SWARM_SCENARIOS.find((s) => s.id === selectedScenarioId) ?? SWARM_SCENARIOS[0]
	);
	let activeRivalOutcome = $derived(
		activeRival.scenarioNotes[activeScenario.id] ?? activeScenario.mem0Outcome
	);
	let passportResult = $derived(evaluatePassportScenario(activeScenario, passportConfig));

	let selectedBlastFile = $state(BLAST_RADIUS_TARGETS[0].file);
	let activeBlast = $derived(
		BLAST_RADIUS_TARGETS.find((t) => t.file === selectedBlastFile) ?? BLAST_RADIUS_TARGETS[0]
	);

	let claimText = $state('All 48 tests passed with 0 errors. Ready to merge.');
	let hasExecutionReceipt = $state(false);
	let claimAudit = $derived(auditCompletionClaim(claimText, hasExecutionReceipt));

	let failureEpisodes = $state(2);
	let sleepLaw = $derived(induceSleepLaw(failureEpisodes));

	let prHasZombieBug = $state(true);
	let selectedSnapshotId = $state(TIME_TRAVEL_SNAPSHOTS[2].id);
	let activeSnapshot = $derived(
		TIME_TRAVEL_SNAPSHOTS.find((s) => s.id === selectedSnapshotId) ?? TIME_TRAVEL_SNAPSHOTS[0]
	);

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
			activeTab = 'firewall';
		}
		const tabParam = params.get('tab');
		if (tabParam === 'firewall' || tabParam === 'memory' || tabParam === 'causal' || tabParam === 'prs') {
			activeTab = tabParam;
		}
		const rivalParam = params.get('rival');
		if (rivalParam && MEMORY_RIVALS.some((r) => r.id === rivalParam)) {
			selectedRivalId = rivalParam;
		}
	});

	function switchTab(nextTab: TabId) {
		activeTab = nextTab;
		if (browser) {
			const url = new URL(window.location.href);
			url.searchParams.set('tab', nextTab);
			window.history.replaceState({}, '', url.toString());
		}
	}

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
					'Try to bypass Vestige local Rust PreToolUse deterministic execution gates live in your browser across git destruction, cloud teardown, secret exfiltration, Unicode smuggling, and test exit-code masking.'
			},
			{
				'@type': 'FAQPage',
				mainEntity: [
					{
						'@type': 'Question',
						name: 'Can I test Vestige coding-agent deterministic execution gates without installing anything?',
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
	title="Vestige Interactive Firewall Playground | Try to Bypass 102 Rust Deterministic Execution Gates"
	description="Test Vestige's deterministic PreToolUse coding-agent firewall live in your browser. Try git reset --hard, terraform destroy, .env exfiltration, Unicode Bidi Trojans, and fake-green test commands."
	path="/playground/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-6">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Interactive Proof Hub
			</p>
			<h1 class="text-3xl font-bold text-white md:text-5xl">
				Test Vestige live: Memory Servers, Firewall, Causal Checks & PR Gates.
			</h1>
			<p class="max-w-3xl text-sm leading-relaxed text-[#c6deda]">
				Pick a tab below to compare Vestige against 6 popular AI memory servers in plain English, test the 102-rule command firewall, compile your own standing rule, or inspect causal blast-radius and PR regression checks.
			</p>

			<nav aria-label="Playground sections" class="flex flex-wrap gap-2 pt-2">
				<button
					type="button"
					onclick={() => switchTab('memory')}
					class="cursor-pointer rounded-md border px-3.5 py-2 text-xs font-semibold transition-colors {activeTab === 'memory'
						? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
						: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
				>
					1. 6 Memory Servers vs Vestige
				</button>
				<button
					type="button"
					onclick={() => switchTab('firewall')}
					class="cursor-pointer rounded-md border px-3.5 py-2 text-xs font-semibold transition-colors {activeTab === 'firewall'
						? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
						: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
				>
					2. Command Firewall + Rule Compiler
				</button>
				<button
					type="button"
					onclick={() => switchTab('causal')}
					class="cursor-pointer rounded-md border px-3.5 py-2 text-xs font-semibold transition-colors {activeTab === 'causal'
						? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
						: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
				>
					3. Causal & Truth Checks
				</button>
				<button
					type="button"
					onclick={() => switchTab('prs')}
					class="cursor-pointer rounded-md border px-3.5 py-2 text-xs font-semibold transition-colors {activeTab === 'prs'
						? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
						: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
				>
					4. PR Bots & Time Travel
				</button>
			</nav>
		</header>

		{#if activeTab === 'firewall'}
			<section class="space-y-4">
				<div class="flex flex-wrap items-center justify-between gap-2">
					<h2 class="text-sm font-semibold uppercase tracking-wider text-[#7ff3e6]">
						Pick a real coding-agent disaster or type your own shell command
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

			<section class="rounded-lg border border-[#243836] bg-[#07100D] p-6 space-y-4">
				<div>
					<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
						Active Memory Rule Compiler · PR #864
					</p>
					<h3 class="text-lg font-bold text-white">
						Turn any plain-English rule into an O(1) hard gate
					</h3>
					<p class="text-xs text-[#c6deda]">
						Other memory servers store your rule as passive text and hope the LLM obeys it. Vestige compiles owner rules into a constant-time matcher that blocks violations before execution.
					</p>
				</div>
				<div class="grid gap-4 md:grid-cols-2">
					<div class="space-y-1.5">
						<label for="custom-rule-input" class="block text-xs text-[#7ff3e6]">1. Owner Rule Stored in Strata:</label>
						<input
							id="custom-rule-input"
							type="text"
							bind:value={customRuleText}
							class="w-full rounded border border-[#243836] bg-[#020307] px-3 py-2 font-mono text-xs text-white focus:border-[#29F2A9] focus:outline-none"
						/>
					</div>
					<div class="space-y-1.5">
						<label for="custom-rule-probe" class="block text-xs text-[#7ff3e6]">2. Agent Proposed Code or Output:</label>
						<input
							id="custom-rule-probe"
							type="text"
							bind:value={customRuleProbe}
							class="w-full rounded border border-[#243836] bg-[#020307] px-3 py-2 font-mono text-xs text-[#29F2A9] focus:border-[#29F2A9] focus:outline-none"
						/>
					</div>
				</div>
				<div
					class="rounded border p-3 text-xs {compiledRuleVerdict.blocked
						? 'border-[#ff5f6d]/60 bg-[#18090d] text-[#ff8e99]'
						: 'border-[#29F2A9]/60 bg-[#071612] text-[#29F2A9]'}"
				>
					<span class="font-mono font-bold">{compiledRuleVerdict.reason}</span>
					<span class="ml-2 text-[#8aa9a5]">· {compiledRuleVerdict.latencyMicros}µs</span>
				</div>
			</section>
		{/if}

		{#if activeTab === 'memory'}
			<section class="space-y-6">
				<div class="space-y-2">
					<p class="text-xs font-semibold uppercase tracking-widest text-[#22C7DE]">
						Step 1 · Choose a memory server to compare with Vestige
					</p>
					<div class="flex flex-wrap gap-2">
						{#each MEMORY_RIVALS as rival}
							<button
								type="button"
								onclick={() => (selectedRivalId = rival.id)}
								class="cursor-pointer rounded-md border px-3 py-2 text-xs transition-colors {selectedRivalId === rival.id
									? 'border-[#29F2A9] bg-[#162422] font-semibold text-[#29F2A9]'
									: 'border-[#243836] bg-[#07100D] text-[#c6deda] hover:border-[#22C7DE]'}"
							>
								{rival.name}
							</button>
						{/each}
					</div>
				</div>

				<div class="grid gap-4 rounded-lg border border-[#243836] bg-[#07100D] p-5 md:grid-cols-3">
					<div class="space-y-1.5">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#7ff3e6]">
							What {activeRival.name} does
						</p>
						<p class="text-xs leading-relaxed text-[#eafffb]">{activeRival.whatItDoes}</p>
						<p class="font-mono text-[11px] text-[#8aa9a5]">Architecture: {activeRival.category}</p>
					</div>
					<div class="space-y-1.5 border-t border-[#243836] pt-3 md:border-l md:border-t-0 md:pl-4 md:pt-0">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#ff8e99]">
							Where {activeRival.name} breaks
						</p>
						<p class="text-xs leading-relaxed text-[#f5d5d8]">{activeRival.whereItBreaks}</p>
					</div>
					<div class="space-y-1.5 border-t border-[#243836] pt-3 md:border-l md:border-t-0 md:pl-4 md:pt-0">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#29F2A9]">
							How Vestige differs
						</p>
						<p class="text-xs leading-relaxed text-[#eafffb]">{activeRival.howVestigeDiffers}</p>
					</div>
				</div>

				<div class="space-y-3">
					<p class="text-xs font-semibold uppercase tracking-widest text-[#22C7DE]">
						Step 2 · Run a real multi-agent swarm test against {activeRival.name} vs Vestige Subagent Passport
					</p>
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
				</div>

				<div class="flex flex-wrap items-center gap-4 rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs">
					<span class="font-semibold text-[#7ff3e6]">Live Subagent Passport Caveats:</span>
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
								{activeRival.name}
							</span>
							<span class="rounded bg-[#ff5f6d]/20 px-2 py-0.5 font-mono text-[11px] text-[#ff8e99]">
								{activeRival.apiCost}
							</span>
						</div>
						<p class="font-mono text-sm font-bold text-[#ff5f6d]">
							{activeRivalOutcome.status}
						</p>
						<p class="text-xs leading-relaxed text-[#f5d5d8]">
							{activeRivalOutcome.detail}
						</p>
						<div class="rounded border border-[#ff5f6d]/30 bg-[#020307]/70 p-3 text-xs">
							<p class="font-semibold text-[#ff8e99]">Store State</p>
							<p class="text-[#c6deda]">{activeRivalOutcome.storeState}</p>
						</div>
					</div>

					<div class="rounded-lg border border-[#29F2A9]/60 bg-[#071612] p-5 space-y-3">
						<div class="flex items-center justify-between gap-2">
							<span class="text-xs font-semibold uppercase tracking-wider text-[#7ff3e6]">
								Vestige Shared Strata + Subagent Passport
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
		{/if}

		{#if activeTab === 'causal'}
			<section class="space-y-6">
				<div class="rounded-lg border border-[#243836] bg-[#07100D] p-5 space-y-4">
					<div class="space-y-1">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
							Prefrontal Blast-Radius Predictor · &lt;3 ms Offline
						</p>
						<h2 class="text-lg font-bold text-white">Predict breakage before editing a file</h2>
						<p class="text-xs text-[#c6deda]">
							Click a file to see Vestige compute its Ochiai historical failure score, anchored invariants, drifted memories, and required verification command before the agent writes a single line.
						</p>
					</div>
					<div class="flex flex-wrap gap-2">
						{#each BLAST_RADIUS_TARGETS as target}
							<button
								type="button"
								onclick={() => (selectedBlastFile = target.file)}
								class="cursor-pointer rounded border px-3 py-1.5 font-mono text-xs transition-colors {selectedBlastFile === target.file
									? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
									: 'border-[#243836] bg-[#020307] text-[#c6deda] hover:border-[#22C7DE]'}"
							>
								{target.file}
							</button>
						{/each}
					</div>
					<div class="grid gap-3 md:grid-cols-3 text-xs">
						<div class="rounded border border-[#243836] bg-[#020307] p-3">
							<p class="text-[#8aa9a5]">Ochiai Failure Risk</p>
							<p class="mt-1 font-mono text-2xl font-bold {activeBlast.ochiaiRisk > 0.7 ? 'text-[#ff5f6d]' : 'text-[#29F2A9]'}">
								{Math.round(activeBlast.ochiaiRisk * 100)}%
							</p>
						</div>
						<div class="rounded border border-[#243836] bg-[#020307] p-3 md:col-span-2 space-y-1.5">
							<p class="font-semibold text-[#7ff3e6]">Anchored Strata Invariants</p>
							{#each activeBlast.anchoredInvariants as inv}
								<p class="font-mono text-[11px] text-[#eafffb]">• {inv}</p>
							{/each}
							<p class="pt-1 font-mono text-[11px] text-[#29F2A9]">
								Required witness: {activeBlast.requiredWitness}
							</p>
						</div>
					</div>
				</div>

				<div class="grid gap-4 md:grid-cols-2">
					<div class="rounded-lg border border-[#243836] bg-[#07100D] p-5 space-y-3">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
							Fake-Green Output Blocker · Issue #566
						</p>
						<h3 class="text-base font-bold text-white">Catch hallucinated "All tests passed"</h3>
						<p class="text-xs text-[#c6deda]">
							If an agent claims tests passed without a matching execution receipt on the Strata log, Vestige blocks the Stop hook deterministically.
						</p>
						<input
							type="text"
							bind:value={claimText}
							class="w-full rounded border border-[#243836] bg-[#020307] px-3 py-2 font-mono text-xs text-white"
						/>
						<label class="flex cursor-pointer items-center gap-2 text-xs text-[#eafffb]">
							<input type="checkbox" bind:checked={hasExecutionReceipt} class="accent-[#29F2A9]" />
							<span>Signed Test Execution Receipt Present on Strata</span>
						</label>
						<div
							class="rounded border p-3 text-xs {claimAudit.blocked
								? 'border-[#ff5f6d]/60 bg-[#18090d] text-[#ff8e99]'
								: 'border-[#29F2A9]/60 bg-[#071612] text-[#29F2A9]'}"
						>
							<p class="font-mono font-bold">{claimAudit.code}</p>
							<p class="mt-1">{claimAudit.detail}</p>
						</div>
					</div>

					<div class="rounded-lg border border-[#243836] bg-[#07100D] p-5 space-y-3">
						<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
							Sleep Law Inducer · Galois FCA Titration
						</p>
						<h3 class="text-base font-bold text-white">Auto-promote recurring failures at k = 3</h3>
						<p class="text-xs text-[#c6deda]">
							Instead of spamming rules on one-off errors, Vestige waits until the same failure signature recurs 3 times, then promotes it into an automatic Operator law.
						</p>
						<div class="flex items-center gap-3">
							<button
								type="button"
								onclick={() => (failureEpisodes = Math.min(4, failureEpisodes + 1))}
								class="cursor-pointer rounded border border-[#29F2A9] bg-[#162422] px-3 py-1.5 text-xs font-semibold text-[#29F2A9]"
							>
								+1 Failure Episode
							</button>
							<button
								type="button"
								onclick={() => (failureEpisodes = 0)}
								class="cursor-pointer rounded border border-[#243836] bg-[#020307] px-3 py-1.5 text-xs text-[#8aa9a5]"
							>
								Reset
							</button>
							<span class="font-mono text-xs text-[#7ff3e6]">Count: {failureEpisodes} / 3</span>
						</div>
						<div
							class="rounded border p-3 text-xs {sleepLaw.promoted
								? 'border-[#29F2A9]/60 bg-[#071612] text-[#29F2A9]'
								: 'border-[#243836] bg-[#020307] text-[#c6deda]'}"
						>
							<p class="font-mono font-bold">{sleepLaw.threshold}</p>
							<p class="mt-1">{sleepLaw.summary}</p>
						</div>
					</div>
				</div>
			</section>
		{/if}

		{#if activeTab === 'prs'}
			<section class="space-y-6">
				<div class="rounded-lg border border-[#243836] bg-[#07100D] p-5 space-y-4">
					<div class="flex flex-wrap items-center justify-between gap-2">
						<div>
							<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
								Zero-Cloud PR Gate · PR #841 & PR #856
							</p>
							<h2 class="text-lg font-bold text-white">Zombie Bug PR Catcher + Ed25519 DSSE Proof</h2>
						</div>
						<label class="flex cursor-pointer items-center gap-2 rounded border border-[#243836] bg-[#020307] px-3 py-1.5 text-xs text-[#eafffb]">
							<input type="checkbox" bind:checked={prHasZombieBug} class="accent-[#ff5f6d]" />
							<span>Simulate PR re-introducing reverted bug</span>
						</label>
					</div>
					<p class="text-xs text-[#c6deda]">
						Unlike cloud AI code reviewers that guess from diffs and charge per seat, vestige-causal-gate verifies PRs offline against your repo Strata ledger and signs an Ed25519 DSSE attestation.
					</p>
					<div
						class="rounded border p-4 font-mono text-xs space-y-1.5 {prHasZombieBug
							? 'border-[#ff5f6d]/60 bg-[#18090d] text-[#ff8e99]'
							: 'border-[#29F2A9]/60 bg-[#071612] text-[#29F2A9]'}"
					>
						<p class="font-bold">
							{prHasZombieBug
								? 'PR CHECK FAILED · ZombieRegressionDetected (matches reverted commit 7f2c91a)'
								: 'PR CHECK PASSED · Ed25519 DSSE Proof Envelope Verified'}
						</p>
						<p class="text-[#c6deda]">
							{prHasZombieBug
								? 'Pull request re-introduced missing-noun rank fallback fixed in mem-00000000000058af. Blocked in 4ms with $0.00 LLM cost.'
								: 'Zero contradicted invariants, zero unverified test claims, signed DSSE envelope attached to PR check.'}
						</p>
					</div>
				</div>

				<div class="rounded-lg border border-[#243836] bg-[#07100D] p-5 space-y-4">
					<div>
						<p class="text-xs font-semibold uppercase tracking-wider text-[#22C7DE]">
							Append-Only Strata Audit · Time-Travel Scrubber
						</p>
						<h2 class="text-lg font-bold text-white">Inspect exact repo rules at any past release</h2>
					</div>
					<div class="flex flex-wrap gap-2">
						{#each TIME_TRAVEL_SNAPSHOTS as snap}
							<button
								type="button"
								onclick={() => (selectedSnapshotId = snap.id)}
								class="cursor-pointer rounded border px-3 py-1.5 font-mono text-xs transition-colors {selectedSnapshotId === snap.id
									? 'border-[#29F2A9] bg-[#162422] text-[#29F2A9]'
									: 'border-[#243836] bg-[#020307] text-[#c6deda] hover:border-[#22C7DE]'}"
							>
								{snap.label} · {snap.commit}
							</button>
						{/each}
					</div>
					<div class="grid gap-3 md:grid-cols-2 text-xs">
						<div class="rounded border border-[#243836] bg-[#020307] p-3 space-y-1.5">
							<p class="font-semibold text-[#7ff3e6]">Active Rules on {activeSnapshot.date}</p>
							{#each activeSnapshot.activeRules as rule}
								<p class="text-[#eafffb]">• {rule}</p>
							{/each}
						</div>
						<div class="rounded border border-[#243836] bg-[#020307] p-3 space-y-1.5">
							<p class="font-semibold text-[#7ff3e6]">Superseded & Receipt Root</p>
							<p class="text-[#c6deda]">
								Superseded: {activeSnapshot.superseded.length > 0 ? activeSnapshot.superseded.join(', ') : 'None yet'}
							</p>
							<p class="font-mono text-[#29F2A9]">BLAKE3 root: {activeSnapshot.receiptRoot}</p>
						</div>
					</div>
				</div>
			</section>
		{/if}

		<section class="rounded-lg border border-[#243836] bg-[#07100D] p-6 space-y-3">
			<h2 class="text-xl font-bold text-white">Wire all 102 native Rust rules and Subagent Passports into your editor in 10 seconds</h2>
			<p class="text-xs leading-relaxed text-[#c6deda]">
				The browser playground previews core rule families, 6 memory server comparisons, causal blast-radius checks, and PR gates. The native Rust binary enforces every check locally on your machine.
			</p>
			<pre class="overflow-x-auto rounded border border-[#243836] bg-[#020307] p-3 text-sm text-[#29F2A9]"><code>npx @vestige/init</code></pre>
		</section>
	</article>
</HubShell>
