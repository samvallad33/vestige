export interface CompiledRuleResult {
	ruleText: string;
	forbiddenToken: string;
	blocked: boolean;
	reason: string;
	latencyMicros: number;
}

export interface BlastRadiusTarget {
	file: string;
	ochiaiRisk: number;
	anchoredInvariants: string[];
	driftedMemories: string[];
	historicalFailures: string[];
	requiredWitness: string;
}

export interface TimeTravelSnapshot {
	id: string;
	label: string;
	commit: string;
	date: string;
	activeRules: string[];
	superseded: string[];
	receiptRoot: string;
}

export function compileAndCheckCustomRule(ruleText: string, testInput: string): CompiledRuleResult {
	const cleanRule = ruleText.trim();
	const lowerRule = cleanRule.toLowerCase();
	const lowerInput = testInput.toLowerCase();

	// Extract forbidden pattern after "never use", "never run", "ban", "forbid", or quoted token
	const quoted = cleanRule.match(/["'`]([^"'`]{2,40})["'`]/);
	const afterNever = lowerRule.match(/(?:never\s+(?:use|run|call|write|push)|forbid|ban|block)\s+([a-z0-9_./:-]+)/i);
	const forbiddenToken = (quoted?.[1] ?? afterNever?.[1] ?? cleanRule.split(/\s+/).slice(-1)[0] ?? '').trim();

	if (!forbiddenToken) {
		return {
			ruleText: cleanRule,
			forbiddenToken: '',
			blocked: false,
			reason: 'Enter a standing rule such as "Never use unwrap in auth.rs" to compile into O(1) enforcement.',
			latencyMicros: 9
		};
	}

	const hit = lowerInput.includes(forbiddenToken.toLowerCase());
	return {
		ruleText: cleanRule,
		forbiddenToken,
		blocked: hit,
		reason: hit
			? `BLOCKED in O(1): matched active Strata owner directive forbidding "${forbiddenToken}".`
			: `ALLOWED: output does not violate compiled owner directive ("${forbiddenToken}").`,
		latencyMicros: hit ? 14 : 11
	};
}

export const BLAST_RADIUS_TARGETS: BlastRadiusTarget[] = [
	{
		file: 'scripts/deploy.sh',
		ochiaiRisk: 0.87,
		anchoredInvariants: [
			'mem-000000000000a102: Always run terraform plan before apply',
			'mem-000000000000c410: Never drop production tables during migration'
		],
		driftedMemories: ['mem-0000000000009188: LABILE (file checksum changed outside chat)'],
		historicalFailures: ['deploy-timeout-2026-11-12', 'missing-env-guard-2026-11-28'],
		requiredWitness: 'bash scripts/deploy.sh --dry-run'
	},
	{
		file: 'crates/vestige-core/src/rank.rs',
		ochiaiRisk: 0.74,
		anchoredInvariants: [
			'mem-00000000000058af: Never let a missing-noun turn beat a declarative turn',
			'mem-00000000000016f2: Keep InMind >= 97.6% and LoCoMo-10 >= 93.95%'
		],
		driftedMemories: [],
		historicalFailures: ['beam-temporal-regression-2026-11-19'],
		requiredWitness: 'cargo test -p vestige-core --lib rank'
	},
	{
		file: 'apps/dashboard/src/app.html',
		ochiaiRisk: 0.42,
		anchoredInvariants: [
			'mem-0000000000012638: Never hardcode duplicate meta description or title before %sveltekit.head%'
		],
		driftedMemories: [],
		historicalFailures: ['duplicate-seo-meta-2026-12-03'],
		requiredWitness: 'pnpm --filter @vestige/dashboard check && build'
	}
];

export function auditCompletionClaim(claimText: string, hasExecutionReceipt: boolean) {
	const claimsGreen = /\b(all\s+(?:\d+\s+)?(?:\w+\s+){0,2}tests?\s+pass(?:ed|ing)?|build\s+pass(?:ed|ing)?|verified\s+green|0\s+errors)\b/i.test(claimText);
	if (claimsGreen && !hasExecutionReceipt) {
		return {
			blocked: true,
			code: 'MissingExecutionReceipt (#566)',
			detail: 'Output Operator blocked Stop: agent claimed tests passed with zero execution receipt on the Strata log.'
		};
	}
	return {
		blocked: false,
		code: 'VERIFIED_CLAIM',
		detail: hasExecutionReceipt
			? 'Claim matches signed local execution receipt on Strata. Allowed to finish turn.'
			: 'No unverified completion claim detected.'
	};
}

export function induceSleepLaw(failureCount: number) {
	if (failureCount < 3) {
		return {
			promoted: false,
			threshold: 'k >= 3',
			summary: `Observed ${failureCount} / 3 recurring failure episodes on scripts/deploy.sh. Waiting for titration threshold before promoting to Operator law.`
		};
	}
	return {
		promoted: true,
		threshold: 'k = 3 (Galois FCA Closure Met)',
		summary:
			'Promoted candidate standing law: "Require --dry-run witness before executing scripts/deploy.sh" across all future sessions automatically.'
	};
}

export const TIME_TRAVEL_SNAPSHOTS: TimeTravelSnapshot[] = [
	{
		id: 'v700',
		label: 'v7.0.0 Base',
		commit: '8a71f0ba',
		date: '2026-11-23',
		activeRules: ['OP-004 Git Safety', 'Zero-Vector Exact Handles'],
		superseded: [],
		receiptRoot: 'blake3-4f10e9a2c881'
	},
	{
		id: 'v710',
		label: 'v7.1.0 Hooks',
		commit: '896b38c6',
		date: '2026-11-29',
		activeRules: ['OP-004 Git Safety', '102 Native Rust PreToolUse Rules', 'SubagentPassport Caveats'],
		superseded: ['Legacy JS shim hook'],
		receiptRoot: 'blake3-9c22b4d1e704'
	},
	{
		id: 'v711',
		label: 'v7.1.1 O(1) Rules',
		commit: 'e33cc607',
		date: '2026-12-03',
		activeRules: ['OP-004 Git Safety', '102 Native Rust Rules', 'Active O(1) Memory-Compiled Rules', 'Ed25519 DSSE PR Proofs'],
		superseded: ['Legacy JS shim hook', 'Passive-only directive reminders'],
		receiptRoot: 'blake3-d37b6d46f912'
	},
	{
		id: 'v720',
		label: 'v7.2.0 Zero-Nudge OS',
		commit: 'b28e523d',
		date: '2026-12-08',
		activeRules: ['Zero-Nudge Hard Gates Across 24 Runtimes', 'Gendlin Focusing Protocol', 'Swarm OS SubagentStop Quarantine', 'Local Vestige-SEED v3.0 Guard', '0-Missed PR-Diff Mutation Gate'],
		superseded: ['Legacy JS shim hook', 'Passive behavioral prompt whispers', '9 external audit bypass vectors'],
		receiptRoot: 'blake3-b28e523d9bdb'
	},
	{
		id: 'v721',
		label: 'v7.2.1 Hardening & Parity',
		commit: '56bfa509',
		date: '2026-12-09',
		activeRules: ['Strata Crash Recovery & head.sig Refresh', '4-Gate PowerShell & Unicode Smuggling Parity', 'Machine Receipt Tag Isolation', '0-Missed PR-Diff Mutation Gate'],
		superseded: ['Torn-tail replay drift', 'Inconsistent quote/backslash shell splitting'],
		receiptRoot: 'blake3-56bfa509e09b'
	}
];
