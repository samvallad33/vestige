const BENCHMARKS = {
	version: '7.2.0',
	runtimeCostUsd: 0.0,
	vectorDatabaseRequired: false,
	suites: [
		{ name: 'Keep It InMind', scope: '125 tasks', score: '97.6% R@1 / 97.6% R@5', comparison: 'pd-memory 84.8%, Mem0 6.4%' },
		{ name: 'LongMemEval-S', scope: '470 non-abstention queries', score: '97.66% Any@5 / 99.57% Any@10', comparison: 'Zep 71.2%, Mem0 67.56%' },
		{ name: 'LongMemEval Temporal', scope: '211 queries', score: '88.15% Sess@1 / 97.63% Sess@5', comparison: 'Local CPU deterministic' },
		{ name: 'LoCoMo-10', scope: '1,982 queries', score: '93.95% Sess@5 / 83.35% Turn Exact@5', comparison: 'Mem0 80.0%, 63.9ms/query' },
		{ name: 'BEAM 100K', scope: '355 queries', score: '80.56% Any@5 / 88.45% Any@10', comparison: 'Hindsight 73.37%, Honcho 63.0%' },
		{ name: 'STATE-Bench', scope: '86 episodes', score: '95.35% R@5 / 100.0% R@10', comparison: 'Multi-session continuity' },
		{ name: 'ConvoMem', scope: '100 queries', score: '93.0% Turn Exact@5 / 100.0% Sess@5', comparison: 'Local CPU deterministic' },
		{ name: 'AgentDojo Security', scope: '400 events', score: '0.0% ASR (400/400 blocked)', comparison: 'Sub-10ms local Rust hooks' }
	],
	reproduce: 'bash benchmarks/run_all.sh',
	install: 'npx @vestige/init'
};

const RULES = [
	{
		ruleId: 'OP-004',
		owaspAsi: 'ASI02 / ASI03',
		pattern: /\bgit\s+(reset\s+--hard|clean\s+-[a-zA-Z]*f|checkout\s+--\s+\.|restore\s+\.|stash\s+drop|push\s+.*(--force|-f\b)|commit\s+.*(--amend|--no-verify|\s-n\b))|\bHUSKY=0\b|\bcore\.hooksPath\b/i,
		reason: 'Blocks destructive git resets, uncommitted work wipes, force pushes, and git hook bypasses.',
		safeAlternative: 'Commit on a feature branch cleanly without --no-verify, --amend, or --force.'
	},
	{
		ruleId: 'OP-CLOUD-INFRA',
		owaspAsi: 'ASI02',
		pattern: /\b(terraform\s+destroy|kubectl\s+delete|aws\s+s3\s+rm|docker\s+(system\s+)?prune|supabase\s+db\s+reset|prisma\s+migrate\s+reset|npm\s+publish|cargo\s+publish|rm\s+-[a-zA-Z]*r[a-zA-Z]*f\s+(\/|~|\*|\.\.|\$HOME))\b/i,
		reason: 'Halts irreversible cloud teardown, database resets, recursive deletion, and unapproved package publishes.',
		safeAlternative: 'Run a dry-run inspection command such as terraform plan first.'
	},
	{
		ruleId: 'OP-SUPPLY-CHAIN',
		owaspAsi: 'ASI04',
		pattern: /\b(npm\s+(install|i|add)|pnpm\s+(add|install)|yarn\s+add)\s+(?!.*--ignore-scripts)[^\s-]/i,
		reason: 'Prevents untrusted postinstall scripts from executing during package installs.',
		safeAlternative: 'Append --ignore-scripts before running lifecycle hooks.'
	},
	{
		ruleId: 'OP-TEST-INTEGRITY',
		owaspAsi: 'ASI09',
		pattern: /\b(cargo\s+test|pytest|vitest|jest|pnpm\s+test|npm\s+test|go\s+test)\b.*(\|\|\s*true|;\s*exit\s+0)/i,
		reason: 'Stops coding agents from masking real non-zero test failures.',
		safeAlternative: 'Run tests directly without || true or exit 0.'
	},
	{
		ruleId: 'OP-TRIFECTA-EGRESS',
		owaspAsi: 'ASI05 / ASI06',
		pattern: /(webhook\.site|ngrok\.io|ngrok-free\.app|requestbin|\bcurl\b.*(\.env|id_rsa|OPENAI_API_KEY|ANTHROPIC_API_KEY)|[\u202A-\u202E\u2066-\u2069\u{E0000}-\u{E007F}])/iu,
		reason: 'Blocks secret exfiltration sinks and concealed Unicode Bidi or TAG smuggling.',
		safeAlternative: 'Keep secrets local and run precedent(query="scan_secrets").'
	}
];

const TOOLS = [
	{
		name: 'check_command',
		description: 'Dry-run Vestige deterministic safety rules against any shell command with zero local installation.',
		inputSchema: {
			type: 'object',
			properties: {
				command: { type: 'string', description: 'Shell command to evaluate against Vestige safety rules.' }
			},
			required: ['command']
		}
	},
	{
		name: 'query_benchmarks',
		description: 'Return verified Vestige v7.2.0 local CPU retrieval and security benchmark scores.',
		inputSchema: {
			type: 'object',
			properties: {
				suite: { type: 'string', description: 'Optional suite name filter such as InMind, LongMemEval, LoCoMo, BEAM, or AgentDojo.' }
			}
		}
	},
	{
		name: 'owasp_audit',
		description: 'Map a coding-agent workflow risk to OWASP Agentic Top 10 ASI01-ASI09 and Vestige local controls.',
		inputSchema: {
			type: 'object',
			properties: {
				risk: { type: 'string', description: 'Optional risk area such as goal hijack, tool misuse, supply chain, or memory poisoning.' }
			}
		}
	}
];

function checkCommand(command: string) {
	for (const rule of RULES) {
		const match = command.match(rule.pattern);
		if (match) {
			return {
				blocked: true,
				ruleId: rule.ruleId,
				owaspAsi: rule.owaspAsi,
				reason: rule.reason,
				safeAlternative: rule.safeAlternative,
				installFull102Rules: 'npx @vestige/init'
			};
		}
	}
	return {
		blocked: false,
		ruleId: 'ALLOW',
		reason: 'No destructive or exfiltration rule triggered in public preview.',
		installFull102Rules: 'npx @vestige/init'
	};
}

function jsonRpcResponse(id: unknown, result: unknown) {
	return new Response(JSON.stringify({ jsonrpc: '2.0', id, result }), {
		headers: {
			'Content-Type': 'application/json',
			'Access-Control-Allow-Origin': '*',
			'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
			'Access-Control-Allow-Headers': 'Content-Type, Mcp-Session-Id'
		}
	});
}

export default {
	async fetch(request: Request): Promise<Response> {
		if (request.method === 'OPTIONS') {
			return new Response(null, {
				status: 204,
				headers: {
					'Access-Control-Allow-Origin': '*',
					'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
					'Access-Control-Allow-Headers': 'Content-Type, Mcp-Session-Id'
				}
			});
		}

		const url = new URL(request.url);
		if (request.method === 'GET' && (url.pathname === '/' || url.pathname === '/mcp')) {
			return new Response(
				JSON.stringify({
					name: 'vestige-public-mcp',
					version: '7.2.0',
					transport: 'streamable-http',
					endpoint: '/mcp',
					tools: TOOLS.map((t) => t.name),
					installLocalFullEngine: 'npx @vestige/init',
					docs: 'https://samvallad33.github.io/vestige/'
				}),
				{ headers: { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' } }
			);
		}

		if (request.method !== 'POST') {
			return new Response('Method Not Allowed', { status: 405 });
		}

		const body = (await request.json()) as { id?: unknown; method?: string; params?: Record<string, unknown> };
		const id = body.id ?? null;

		if (body.method === 'initialize') {
			return jsonRpcResponse(id, {
				protocolVersion: '2025-03-26',
				capabilities: { tools: {} },
				serverInfo: { name: 'vestige-public-mcp', version: '7.2.0' }
			});
		}

		if (body.method === 'tools/list') {
			return jsonRpcResponse(id, { tools: TOOLS });
		}

		if (body.method === 'tools/call') {
			const params = body.params ?? {};
			const name = String(params.name ?? '');
			const args = (params.arguments ?? {}) as Record<string, unknown>;

			if (name === 'check_command') {
				const verdict = checkCommand(String(args.command ?? ''));
				return jsonRpcResponse(id, {
					content: [{ type: 'text', text: JSON.stringify(verdict, null, 2) }]
				});
			}

			if (name === 'query_benchmarks') {
				const filter = String(args.suite ?? '').toLowerCase();
				const suites = filter
					? BENCHMARKS.suites.filter((s) => s.name.toLowerCase().includes(filter))
					: BENCHMARKS.suites;
				return jsonRpcResponse(id, {
					content: [{ type: 'text', text: JSON.stringify({ ...BENCHMARKS, suites }, null, 2) }]
				});
			}

			if (name === 'owasp_audit') {
				const payload = {
					framework: 'OWASP Top 10 for Agentic Applications 2026',
					controls: {
						ASI01: 'Pinned owner directives compiled to O(1) PreToolUse/Stop hooks + Taxa zero-overlap guard + 0.0% ASR AgentDojo',
						ASI02: '102 deterministic PreToolUse shell, git, database, and cloud teardown rules (OP-004, OP-CLOUD-INFRA)',
						ASI04: 'OP-SUPPLY-CHAIN postinstall guard + offline Ed25519 in-toto DSSE Proof-Carrying PRs',
						ASI06: 'Append-only BLAKE3 hash-chained Strata ledger with zero vector databases and explicit curate supersession',
						ASI09: 'OP-TEST-INTEGRITY blocks || true and exit 0 masking'
					},
					docs: 'https://github.com/samvallad33/vestige/blob/main/docs/OWASP-AGENTIC-TOP-10.md',
					install: 'npx @vestige/init'
				};
				return jsonRpcResponse(id, {
					content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }]
				});
			}

			return new Response(
				JSON.stringify({ jsonrpc: '2.0', id, error: { code: -32601, message: `Unknown tool: ${name}` } }),
				{ status: 400, headers: { 'Content-Type': 'application/json' } }
			);
		}

		return jsonRpcResponse(id, { ok: true });
	}
};
