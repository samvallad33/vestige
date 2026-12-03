import { RELEASE_DATE, REPO_URL, SITE_URL } from '$lib/marketing/data';

export const prerender = true;

const ITEMS = [
	{
		title: 'Vestige v7.1.1: Active Memory-Compiled Rule Enforcement, Lightspeed O(1) Engine & Linux Build Fix',
		link: `${SITE_URL}/hooks/`,
		pubDate: 'Thu, 03 Dec 2026 19:45:00 GMT',
		description:
			'Vestige v7.1.1 adds O(1) active memory-compiled rule enforcement in PreToolUse and Stop hooks via vestige-rules, advances local retrieval pipelines, hardens Iron Wall lint checks, and updates Ubuntu 22.04 release builds to stock toolchain packages.'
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
      <title>${item.title}</title>
      <link>${item.link}</link>
      <guid isPermaLink="true">${item.link}</guid>
      <pubDate>${item.pubDate}</pubDate>
      <description>${item.description}</description>
    </item>`
	).join('\n');

	const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Vestige Releases, Benchmarks, and Security Notes</title>
    <link>${SITE_URL}/</link>
    <atom:link href="${SITE_URL}/rss.xml" rel="self" type="application/rss+xml" />
    <description>Local Rust safety guardrails, tamper-evident BLAKE3 audit logs, and deterministic agent memory benchmarks (${RELEASE_DATE}, ${REPO_URL}).</description>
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
