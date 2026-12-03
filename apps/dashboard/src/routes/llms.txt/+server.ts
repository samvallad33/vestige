import { SITE_URL } from '$lib/marketing/data';

export const prerender = true;

export function GET() {
	const text = `# Vestige

> Vestige stops AI coding agents from running destructive commands, leaking secrets, or forgetting yesterday's architecture decisions. It runs locally in Rust as an MCP server, command guardrail, signed audit log, and cross-session memory engine for Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity.

## Core Pages

- [Overview](${SITE_URL}/): Product summary, one-command install, live hook walkthrough, and headline v7.1.0 benchmark scorecard.
- [Benchmarks](${SITE_URL}/benchmarks/): Complete CPU-only deterministic retrieval scores across InMind, LongMemEval-S, LongMemEval Temporal, LoCoMo-10, BEAM 100K, STATE-Bench, and ConvoMem.
- [Benchmarks Dataset JSON](${SITE_URL}/benchmarks/v7.1.0.json): Structured JSON export of all v7.1.0 benchmark metrics.
- [Vestige vs Mem0](${SITE_URL}/vs/mem0/): Architecture and accuracy comparison without vector databases or paid embedding APIs.
- [Vestige vs Zep and Graphiti](${SITE_URL}/vs/zep/): Single local Rust binary comparison against Zep Cloud and Neo4j-backed Graphiti.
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
