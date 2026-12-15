import { SITE_URL } from '$lib/marketing/data';

export const prerender = true;

export function GET() {
	const text = `# Vestige

> Vestige stops AI coding agents from running destructive commands, leaking secrets, or forgetting yesterday's architecture decisions. It runs locally in Rust as an MCP server, pre-execution authority, deterministic execution gate, signed audit log, and cross-session memory engine for Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity.

## Core Pages

- [Overview](${SITE_URL}/): Product summary, one-command install, live hook walkthrough, and headline v7.1.0 benchmark scorecard.
- [Interactive Playground](${SITE_URL}/playground/): 4-tab live simulator for PreToolUse firewall rules, 6 memory server comparisons with Subagent Passports, causal blast radius, and Proof-Carrying PRs.
- [Benchmarks](${SITE_URL}/benchmarks/): Complete CPU-only deterministic retrieval scores across InMind, LongMemEval-S, LongMemEval Temporal, LoCoMo-10, BEAM 100K, STATE-Bench, and ConvoMem.
- [Benchmarks Dataset JSON](${SITE_URL}/benchmarks/v7.1.0.json): Structured JSON export of all v7.1.0 benchmark metrics.
- [All Comparisons Matrix](${SITE_URL}/vs/): Master side-by-side matrix comparing Vestige with Mem0, Cognee MCP, claude-mem, Zep, Graphiti, Supermemory, Letta, nono, Skylos, and Snyk agent-scan.
- [Vestige vs Mem0](${SITE_URL}/vs/mem0/): Architecture and accuracy comparison without vector databases or paid embedding APIs.
- [Vestige vs Cognee MCP](${SITE_URL}/vs/cognee/): Single native Rust binary and exact handles compared against Python cognify LLM knowledge-graph ETL stacks.
- [Vestige vs claude-mem](${SITE_URL}/vs/claude-mem/): Exact code-anchored BLAKE3 ledger and 102 PreToolUse safety blocks compared against Chroma vectors and LLM session summarization.
- [Vestige vs Zep and Graphiti](${SITE_URL}/vs/zep/): Single local Rust binary comparison against Zep Cloud and Neo4j-backed Graphiti.
- [Vestige vs Supermemory](${SITE_URL}/vs/supermemory/): Uncapped local disk storage at $0.00 runtime cost compared against metered hosted cloud context APIs.
- [Vestige vs Letta and MemGPT](${SITE_URL}/vs/letta/): Editor-native MCP server and sub-10ms Rust hooks compared against standalone Python and Postgres agent servers.
- [Vestige vs MCP Security Scanners](${SITE_URL}/vs/mcp-security/): Runtime PreToolUse command firewall and DSSE PR proofs compared against nono, Skylos, and Snyk agent-scan.
- [Native Rust Hooks](${SITE_URL}/hooks/): PreToolUse command blocking across 102 safety rules, automatic standing-rule saves, and git commit receipts.
- [Proof-Carrying PRs](${SITE_URL}/proof-carrying-pr/): Offline in-toto Statement v1 DSSE verification in GitHub Actions.
- [Audit Logs for Cursor and Claude Code](${SITE_URL}/audit-log/): Tamper-evident BLAKE3 audit trails for SOC 2 and EU AI Act readiness.
`;

	return new Response(text, {
		headers: {
			'Content-Type': 'text/plain; charset=utf-8'
		}
	});
}
