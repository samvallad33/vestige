import { RELEASE_DATE, REPO_URL, SITE_URL } from '$lib/marketing/data';

export const prerender = true;

function escapeXml(value: string): string {
	return value
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;')
		.replace(/"/g, '&quot;')
		.replace(/'/g, '&apos;');
}

const ITEMS = [
	{
		title: 'Vestige v7.2.1: Forensic Security Hardening, Crash Recovery & 4-Gate Parity',
		link: `${SITE_URL}/playground/`,
		pubDate: 'Wed, 09 Dec 2026 21:00:00 PST',
		description:
			'Vestige v7.2.1 hardens Strata crash recovery and head.sig verification, unifies 4-gate quote, Unicode smuggling, and PowerShell -EncodedCommand parity across all native and JS runtimes, isolates machine commit receipts, and achieves 0 missed PR-diff mutants across all gates.'
	},
	{
		title: 'Vestige v7.2.0: Zero-Nudge Hard-Gate OS, 4-Gate Security Hardening, Gendlin Focusing & Local Vestige-SEED Guard',
		link: `${SITE_URL}/playground/`,
		pubDate: 'Tue, 08 Dec 2026 17:30:00 GMT',
		description:
			'Vestige v7.2.0 ships single-source zero-nudge hard gates across 24 coding-agent runtimes, closes 9 external audit bypass vectors at 0 missed PR-diff mutants, adds Swarm OS SubagentStop quarantine, Gendlin Focusing protocol, optional local loopback Vestige-SEED v3.0 guard provider, RocketRide tool_vestige node, and the interactive Firewall Playground.'
	},
	{
		title: 'Vestige v7.1.1: Active Memory-Compiled Rule Enforcement, Lightspeed O(1) Engine & Linux Build Fix',
		link: `${SITE_URL}/hooks/`,
		pubDate: 'Thu, 03 Dec 2026 19:45:00 GMT',
		description:
			'Vestige v7.1.1 adds O(1) active memory-compiled rule enforcement in PreToolUse and Stop hooks via vestige-rules, advances local retrieval pipelines, hardens Iron Wall lint checks, and updates Ubuntu 22.04 release builds to stock toolchain packages.'
	},
	{
		title: 'Vestige vs Cognee, claude-mem, Supermemory, Letta, and MCP Security Scanners',
		link: `${SITE_URL}/vs/`,
		pubDate: 'Thu, 03 Dec 2026 19:30:00 GMT',
		description:
			'Side-by-side architecture and benchmark breakdown comparing Vestige against Mem0, Zep, Graphiti, Cognee MCP, claude-mem, Supermemory, Letta, nono, Skylos, and Snyk agent-scan.'
	},
	{
		title: 'Vestige v7.1.0: Native Rust Hooks, Windows Named Pipes, and CPU-Only Benchmarks',
		link: `${SITE_URL}/benchmarks/`,
		pubDate: 'Sun, 29 Nov 2026 07:36:33 GMT',
		description:
			'Vestige v7.1.0 ships the sub-10ms native Rust vestige-hook binary alongside verified CPU-only scores of 97.6% on InMind, 97.66% Any@5 on LongMemEval-S, and 93.95% Sess@5 on LoCoMo-10.'
	},
	{
		title: 'Comparing Vestige and Mem0 Without Vector Databases or Embedding Costs',
		link: `${SITE_URL}/vs/mem0/`,
		pubDate: 'Sun, 29 Nov 2026 07:00:00 GMT',
		description:
			'How deterministic exact handles, BM25, and BLAKE3 Strata receipts replace OpenAI embeddings, Qdrant, and LLM extraction loops.'
	},
	{
		title: 'Stopping Claude Code and Cursor Destructive Commands With vestige-hook',
		link: `${SITE_URL}/hooks/`,
		pubDate: 'Sat, 28 Nov 2026 12:00:00 GMT',
		description:
			'How 102 deterministic pre-execution rules block git reset --hard, supply-chain script execution, test exit-code masking, and secret leaks before commands run.'
	},
	{
		title: 'Offline in-toto DSSE Proof-Carrying Pull Requests for Coding Agents',
		link: `${SITE_URL}/proof-carrying-pr/`,
		pubDate: 'Fri, 27 Nov 2026 12:00:00 GMT',
		description:
			'Bind local test runs and safety stops to git tree hashes in signed Ed25519 in-toto Statement v1 bundles verified offline in GitHub Actions.'
	}
];

export function GET() {
	const itemsXml = ITEMS.map(
		(item) => `    <item>
      <title>${escapeXml(item.title)}</title>
      <link>${escapeXml(item.link)}</link>
      <guid isPermaLink="true">${escapeXml(item.link)}</guid>
      <pubDate>${escapeXml(item.pubDate)}</pubDate>
      <description>${escapeXml(item.description)}</description>
    </item>`
	).join('\n');

	const channelDesc = escapeXml(
		`Local Rust pre-execution authority, deterministic execution gates, tamper-evident BLAKE3 audit logs, and deterministic agent memory benchmarks from ${RELEASE_DATE} at ${REPO_URL}.`
	);

	const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Vestige Releases, Benchmarks, and Security Notes</title>
    <link>${escapeXml(`${SITE_URL}/`)}</link>
    <atom:link href="${escapeXml(`${SITE_URL}/rss.xml`)}" rel="self" type="application/rss+xml" />
    <description>${channelDesc}</description>
    <language>en-us</language>
${itemsXml}
  </channel>
</rss>
`;

	return new Response(xml, {
		headers: {
			'Content-Type': 'application/rss+xml; charset=utf-8'
		}
	});
}
