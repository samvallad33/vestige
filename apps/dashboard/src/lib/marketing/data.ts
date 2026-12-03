export const SITE_URL = 'https://samvallad33.github.io/vestige';
export const REPO_URL = 'https://github.com/samvallad33/vestige';
export const ACTION_REPO_URL = 'https://github.com/samvallad33/proof-carrying-pr-action';
export const RELEASE_VERSION = '7.1.1';
export const RELEASE_DATE = '2026-12-03';

export interface BenchmarkRow {
	suite: string;
	sampleSize: string;
	metric: string;
	score: string;
	highlight: string;
}

export const VESTIGE_BENCHMARKS: BenchmarkRow[] = [
	{
		suite: 'InMind',
		sampleSize: '125 tasks',
		metric: 'Implicit Turn R@1 and R@5',
		score: '97.6% / 97.6%',
		highlight: 'Beats first-place pd-memory at 84.8% and Mem0 at 6.4% on target recall.'
	},
	{
		suite: 'LongMemEval-S',
		sampleSize: '470 non-abstention queries',
		metric: 'Session Any@5 / Any@10',
		score: '97.66% / 99.57%',
		highlight: 'Reaches 99.60% across all 500 queries with zero embedding API calls.'
	},
	{
		suite: 'LongMemEval Temporal',
		sampleSize: '211 queries',
		metric: 'Sess@1 / Sess@5',
		score: '88.15% / 97.63%',
		highlight: 'Tracks chronological changes deterministically without a graph database.'
	},
	{
		suite: 'LoCoMo-10',
		sampleSize: '1,982 queries',
		metric: 'Session R@5 / Turn Exact R@5',
		score: '93.95% / 83.35%',
		highlight: 'Runs at 63.9 ms per query in 49 MB RSS on blind splits.'
	},
	{
		suite: 'BEAM 100K',
		sampleSize: '355 queries',
		metric: 'Session Any@5 / Any@10',
		score: '80.56% / 88.45%',
		highlight: 'Outperforms Hindsight at 73.37% and Honcho at 63.0% without cloud inference.'
	},
	{
		suite: 'STATE-Bench',
		sampleSize: '86 episodes',
		metric: 'Turn Exact R@5 / R@10',
		score: '95.35% / 100.0%',
		highlight: 'Preserves multi-session project state reliably across tool boundaries.'
	},
	{
		suite: 'ConvoMem',
		sampleSize: '100 queries',
		metric: 'Turn Exact R@5 / Sess@5',
		score: '93.0% / 100.0%',
		highlight: 'Beats Mem0 multi-message evidence scores of roughly 30% to 45%.'
	}
];

export interface ComparisonRow {
	dimension: string;
	vestige: string;
	competitor: string;
}

export const MEM0_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Retrieval engine',
		vestige: 'Deterministic Rust exact handles, BM25, and lexical graph traversal with zero vectors',
		competitor: 'Dense vector embeddings and LLM-driven fact extraction pipelines'
	},
	{
		dimension: 'External API and runtime cost',
		vestige: 'Runs locally on your CPU at $0.00 API cost with no OpenAI key required',
		competitor: 'Requires embedding model calls and LLM extraction requests per write'
	},
	{
		dimension: 'Keep It InMind Target Recall',
		vestige: '97.6% Implicit Turn R@1 and R@5 on v7.1.0',
		competitor: '6.4% with text-embedding-3-large and 2.4% with MiniLM'
	},
	{
		dimension: 'LongMemEval-S score',
		vestige: '97.66% Session Any@5 and 99.57% Any@10',
		competitor: '67.56% in the Agent Memory Benchmark external comparison table'
	},
	{
		dimension: 'LoCoMo-10 session score',
		vestige: '93.95% Session R@5 across all 1,982 queries',
		competitor: '80.0% in the Agent Memory Benchmark comparison table'
	},
	{
		dimension: 'Execution safety guardrails',
		vestige: 'Includes 102 deterministic PreToolUse block rules via native vestige-hook',
		competitor: 'Memory storage layer only with no pre-execution command firewall'
	},
	{
		dimension: 'Tamper-evident audit trail',
		vestige: 'Appends every write, stop, and commit to a local BLAKE3 hash chain',
		competitor: 'Standard database records without cryptographic chaining or DSSE proofs'
	}
];

export const ZEP_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Infrastructure footprint',
		vestige: 'Single local Rust binary with an append-only Strata file store',
		competitor: 'Zep Cloud managed platform or Graphiti with Python plus Neo4j or FalkorDB'
	},
	{
		dimension: 'LongMemEval-S performance',
		vestige: '97.66% Session Any@5 and 99.57% Any@10 locally on CPU',
		competitor: '71.2% in the Agent Memory Benchmark external table'
	},
	{
		dimension: 'Temporal reasoning',
		vestige: '88.15% Sess@1 and 97.63% Sess@5 on LongMemEval Temporal',
		competitor: 'Requires continuous LLM entity and edge invalidation passes'
	},
	{
		dimension: 'Data privacy and egress',
		vestige: 'Source code and rules stay on the developer workstation with offline execution',
		competitor: 'Cloud tier sends conversation data externally and local Graphiti calls an LLM'
	},
	{
		dimension: 'Coding-agent lifecycle hooks',
		vestige: 'Auto-saves owner directives, checks Chesterton Fence, and blocks destructive shell calls',
		competitor: 'Requires custom application wiring with no native editor hook firewall'
	}
];

export const HOOK_RULES = [
	{
		rule: 'OP-004',
		target: 'Git destruction and hook bypasses',
		example: 'git reset --hard, git clean -fdx, git commit --amend, --no-verify, HUSKY=0',
		behavior: 'Blocks destructive resets and hook skips before the repository loses uncommitted edits.'
	},
	{
		rule: 'OP-CLOUD-INFRA',
		target: 'Cloud, database, and package publishing',
		example: 'terraform destroy, kubectl delete, aws s3 rm, supabase db reset, npm publish',
		behavior: 'Halts irreversible infrastructure teardown or public package releases without explicit owner approval.'
	},
	{
		rule: 'OP-SUPPLY-CHAIN',
		target: 'Lifecycle script remote execution',
		example: 'npm install pkg or pnpm add pkg without --ignore-scripts',
		behavior: 'Prevents untrusted postinstall scripts and slopsquatting payloads from running during package installs.'
	},
	{
		rule: 'OP-TEST-INTEGRITY',
		target: 'Hidden test exit-code masking',
		example: 'cargo test || true, pytest; exit 0, set +e before test runners',
		behavior: 'Forces agents to inspect real non-zero test failures instead of faking green checks.'
	},
	{
		rule: 'OP-TRIFECTA-EGRESS',
		target: 'Outbound exfiltration and smuggling',
		example: 'webhook.site, ngrok sinks, DNS subshell tunnels, Unicode TAG or Bidi smuggling',
		behavior: 'Blocks known exfiltration domains and concealed characters before secrets leave the machine.'
	},
	{
		rule: 'Chesterton Fence & Anti-Spiral',
		target: 'Guarded bug fixes and blind edit loops',
		example: 'Overwriting guarded code or repeating failed commands without causal inspection',
		behavior: 'Requires the agent to run causal_walk or recall on prior commit causes before editing.'
	}
];

export function jsonLdTag(payload: Record<string, unknown>): string {
	return `<script type="application/ld+json">${JSON.stringify(payload)}<` + `/script>`;
}

export function canonicalUrl(routePath: string): string {
	const normalized = routePath === '/' ? '/' : routePath.endsWith('/') ? routePath : `${routePath}/`;
	return `${SITE_URL}${normalized}`;
}

export function baseSoftwareSchema() {
	return {
		'@type': 'SoftwareApplication',
		name: 'Vestige',
		applicationCategory: 'DeveloperApplication',
		operatingSystem: 'Linux, macOS, Windows',
		softwareVersion: RELEASE_VERSION,
		license: 'https://www.gnu.org/licenses/agpl-3.0.html',
		url: SITE_URL,
		codeRepository: REPO_URL,
		description:
			'Local-first Rust command guardrails, tamper-evident BLAKE3 audit logs, and deterministic zero-vector cross-session memory for AI coding agents.',
		offers: {
			'@type': 'Offer',
			price: '0',
			priceCurrency: 'USD'
		},
		author: {
			'@type': 'Person',
			name: 'Sam Valladares',
			url: 'https://github.com/samvallad33'
		}
	};
}
