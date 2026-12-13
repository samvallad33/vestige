export const SITE_URL = 'https://samvallad33.github.io/vestige';
export const REPO_URL = 'https://github.com/samvallad33/vestige';
export const ACTION_REPO_URL = 'https://github.com/samvallad33/proof-carrying-pr-action';
export const RELEASE_VERSION = '7.2.1';
export const RELEASE_DATE = '2026-12-09';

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
		dimension: 'Deterministic execution gates',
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

export const COGNEE_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Runtime and deployment stack',
		vestige: 'Single native Rust binary with an append-only local Strata file ledger',
		competitor: 'Python ETL knowledge-graph pipeline backed by relational, vector, and graph stores'
	},
	{
		dimension: 'Memory ingestion and query cost',
		vestige: 'Runs 100% locally on CPU at $0.00 API spend using exact handles, BM25, and 15 Q16.16 algorithms',
		competitor: 'Runs cognify LLM entity extraction and dense embedding passes during ingestion and search'
	},
	{
		dimension: 'Verified retrieval benchmarks',
		vestige: '97.6% on InMind, 97.66% Session Any@5 on LongMemEval-S, and 93.95% Session R@5 on LoCoMo-10',
		competitor: 'Depends on chosen external LLM and embedding model quality across graph extraction steps'
	},
	{
		dimension: 'Pre-execution command firewall',
		vestige: 'Blocks 102 destructive shell, cloud, secret-leak, and supply-chain patterns in under 10 ms',
		competitor: 'Memory and knowledge-graph server only without PreToolUse shell execution blocking'
	},
	{
		dimension: 'Cryptographic provenance and CI proofs',
		vestige: 'BLAKE3 hash-chained Strata receipts plus offline Ed25519 in-toto DSSE Proof-Carrying PRs',
		competitor: 'Mutable graph nodes and vector indexes without cryptographic commit or test attestations'
	}
];

export const CLAUDE_MEM_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Core engine and storage model',
		vestige: 'Native Rust binary writing an append-only BLAKE3 hash-chained Strata ledger on disk',
		competitor: 'TypeScript worker service combining local relational tables with a Chroma vector database'
	},
	{
		dimension: 'Compression vs exact provenance',
		vestige: 'Preserves exact code identifiers, file paths, SHAs, and handles without lossy LLM rewriting',
		competitor: 'Summarizes tool observations through an LLM worker and retrieves via semantic vector search'
	},
	{
		dimension: 'Destructive command protection',
		vestige: 'Enforces 102 deterministic PreToolUse safety stops plus O(1) active memory-compiled rules',
		competitor: 'Captures session observations without blocking destructive git, rm, or cloud commands'
	},
	{
		dimension: 'Root-cause debugging workflow',
		vestige: 'Includes causal_walk backward graph traversal, Chesterton Fence guards, and Anti-Spiral gates',
		competitor: 'Provides progressive timeline search without git blame fences or deterministic bisect proofs'
	},
	{
		dimension: 'Cross-editor and OS parity',
		vestige: 'Supports Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity across Linux, macOS, and Windows Named Pipes',
		competitor: 'Built primarily around Claude Code session compression hooks and Bun worker processes'
	}
];

export const SUPERMEMORY_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Hosting and data residency',
		vestige: 'Local-first Rust binary keeping source code, prompts, and rules strictly on your machine',
		competitor: 'Cloud API platform with hosted token/document tiers and external network egress'
	},
	{
		dimension: 'Scale limits and ongoing cost',
		vestige: 'Uncapped local Strata records on your disk at $0.00 runtime API cost',
		competitor: 'Metered monthly token and document allowances across free and paid cloud plans'
	},
	{
		dimension: 'Coding-agent safety kernel',
		vestige: 'Blocks dangerous shell commands, secret exfiltration, and guarded-file regressions before execution',
		competitor: 'Hosted context and connector API without local PreToolUse command enforcement'
	},
	{
		dimension: 'Auditability for SOC 2 and EU AI Act',
		vestige: 'Tamper-evident local BLAKE3 chain and offline verifiable Ed25519 in-toto DSSE bundles',
		competitor: 'Hosted SaaS logs without offline cryptographic git-tree witness verification'
	}
];

export const LETTA_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Integration model for coding editors',
		vestige: 'One-command MCP server and native lifecycle hook binary inside Claude Code, Cursor, Codex, and Windsurf',
		competitor: 'Standalone stateful Python agent server and runtime requiring Docker or Letta Cloud'
	},
	{
		dimension: 'Runtime dependencies',
		vestige: 'Zero Python, Postgres, Docker, or external LLM API keys required',
		competitor: 'Runs an LLM-driven self-editing memory loop backed by server database infrastructure'
	},
	{
		dimension: 'Latency on every tool call',
		vestige: 'Sub-10ms native Rust PreToolUse and Stop hook execution on local CPU',
		competitor: 'Multi-step LLM tool calls to edit core and archival memory blocks'
	},
	{
		dimension: 'Repository safety and commit proofs',
		vestige: 'Anchors memories to git commits, enforces Chesterton Fence, and signs DSSE Proof-Carrying PRs',
		competitor: 'General stateful agent framework without git-tree DSSE receipts or shell command firewalling'
	}
];

export const MCP_SECURITY_COMPARISON: ComparisonRow[] = [
	{
		dimension: 'Protection timing',
		vestige: 'Blocks dangerous commands, secret leaks, and Unicode smuggling inline at PreToolUse in under 10 ms',
		competitor: 'Static config scanners inspect MCP files offline while OS sandboxes lack git and causal context'
	},
	{
		dimension: 'Rule coverage for coding agents',
		vestige: '102 purpose-built rules covering git destruction, cloud teardown, postinstall scripts, and test exit masking',
		competitor: 'Point tools cover either filesystem sandboxing, static SAST, or cloud prompt-guard APIs separately'
	},
	{
		dimension: 'Memory-compiled custom rules',
		vestige: 'Compiles natural-language owner directives from Strata into O(1) PreToolUse and Stop enforcement',
		competitor: 'Requires hand-written YAML policies or separate Python validator services'
	},
	{
		dimension: 'Cryptographic audit trail and CI gate',
		vestige: 'Writes signed BLAKE3 stop receipts and verifies Ed25519 in-toto DSSE bundles offline in GitHub Actions',
		competitor: 'Ephemeral terminal warnings without hash-chained causal memory or proof-carrying PR attestations'
	}
];

export interface ComparisonCard {
	slug: string;
	href: string;
	name: string;
	category: string;
	summary: string;
}

export const COMPARISON_CATALOG: ComparisonCard[] = [
	{
		slug: 'mem0',
		href: '/vs/mem0/',
		name: 'Vestige vs Mem0',
		category: 'AI Memory',
		summary: '97.6% vs 6.4% on InMind and 97.66% vs 67.56% on LongMemEval-S on local CPU without vector databases or OpenAI keys.'
	},
	{
		slug: 'cognee',
		href: '/vs/cognee/',
		name: 'Vestige vs Cognee MCP',
		category: 'MCP Memory Graph',
		summary: 'Single native Rust binary and exact handles vs Python knowledge-graph LLM cognify pipelines and vector stores.'
	},
	{
		slug: 'claude-mem',
		href: '/vs/claude-mem/',
		name: 'Vestige vs claude-mem',
		category: 'Coding Agent Memory',
		summary: 'Exact code-anchored BLAKE3 ledger plus 102 PreToolUse safety stops vs Chroma vectors and lossy LLM summarization.'
	},
	{
		slug: 'zep',
		href: '/vs/zep/',
		name: 'Vestige vs Zep and Graphiti',
		category: 'Temporal Graph Memory',
		summary: 'Zero-dependency local Strata file store scoring 97.63% Sess@5 on LongMemEval Temporal without Neo4j or FalkorDB.'
	},
	{
		slug: 'supermemory',
		href: '/vs/supermemory/',
		name: 'Vestige vs Supermemory',
		category: 'Cloud Context API',
		summary: 'Uncapped local disk storage with zero code egress and $0.00 runtime cost vs metered hosted cloud tiers.'
	},
	{
		slug: 'letta',
		href: '/vs/letta/',
		name: 'Vestige vs Letta and MemGPT',
		category: 'Stateful Agent Runtime',
		summary: 'Drop-in MCP server and sub-10ms Rust editor hooks vs running a standalone Python/Docker stateful server.'
	},
	{
		slug: 'mcp-security',
		href: '/vs/mcp-security/',
		name: 'Vestige vs nono, Skylos, and Snyk agent-scan',
		category: 'MCP Security & Pre-Execution Authority',
		summary: 'Unifies 102 PreToolUse command blocks, O(1) owner directives, BLAKE3 audit logs, and offline DSSE PR proofs.'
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
			'Local-first Rust pre-execution authority, deterministic execution gates, tamper-evident BLAKE3 audit logs, and zero-vector cross-session memory for AI coding agents.',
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
