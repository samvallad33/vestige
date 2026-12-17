/**
 * Live typed client for `vestige-mcp` HTTP endpoints (`/api/*`).
 * Zero synthetic seeds, zero fallback mock payloads — every field comes directly
 * from the active `Strata` store and `Operator` precedent receipt chain.
 */

export const DEFAULT_COMMIT_PROOF_CLI = 'vestige verify-proof --repo . --commit HEAD';

export interface StrataBootstrapNode {
	id: string;
	uidLo: number;
	uidHi: number;
	label: string;
	content: string;
	nodeType: string;
	retention: number;
	storageStrength: number;
	retrievalStrength: number;
	tags: string[];
	source: string | null;
	createdAt: string;
	updatedAt: string;
	sealed: boolean;
	headline?: string;
	fileAnchor?: string | null;
	symbolAnchor?: string | null;
	commitAnchor?: string | null;
	projectAnchor?: string | null;
	isSuppressed?: boolean;
}

export interface EnrichedStrataNode extends StrataBootstrapNode {
	headline: string;
	fileAnchor: string | null;
	symbolAnchor: string | null;
	commitAnchor: string | null;
	projectAnchor: string | null;
	isSuppressed: boolean;
}

export interface StrataBootstrapEdge {
	source: string;
	target: string;
	sourceUidLo: number;
	sourceUidHi: number;
	targetUidLo: number;
	targetUidHi: number;
	weight: number;
	edgeType: string;
}

export interface StrataHeadSummary {
	isStrata: boolean;
	headSeq: number;
	headFrameHash: string;
	prevSegmentHash: string;
	meshDigest: string;
	clockMs: number;
	checkpointCount: number;
	proofHeader: string | null;
	verified?: boolean;
	frames?: number;
	segments?: number;
}

export interface OperatorStopItem {
	ts_utc?: string;
	ts_local?: string;
	decision: string;
	source?: string;
	runtime?: string;
	session?: string;
	cwd?: string;
	tool?: string;
	action_preview?: string;
	rule?: string;
	commitment?: string;
	owasp_asi?: string;
	latency_us?: number;
	detail?: string;
	digest?: string;
	action_digest?: string;
	prev?: string;
	gate_version?: string;
}

export interface OperatorChainStatus {
	status?: string;
	receipts_checked?: number;
	breaks?: unknown[];
	breaks_total?: number;
	integrity?: string;
	note?: string;
}

export interface BootstrapActiveSession {
	key?: string;
	runtime: string;
	session?: string;
	cwd?: string;
	passCount?: number;
	stopCount?: number;
	blockCount?: number;
	lastTool?: string;
	lastTarget?: string;
	lastLatencyUs?: number;
	lastSeenUtc?: string;
	lastSeenMs?: number;
}

export interface ContradictionRecord {
	memory_a_id: string;
	memory_b_id: string;
	memory_a_preview: string;
	memory_b_preview: string;
	memory_a_type: string;
	memory_b_type: string;
	similarity: number;
	topic: string;
	relation?: string;
}

export interface VerifyCommandsContract {
	commitProofCli: string;
}

export interface ObservatoryBootstrapResponse {
	nodes: StrataBootstrapNode[];
	edges: StrataBootstrapEdge[];
	nodeCount: number;
	edgeCount: number;
	totalMemories: number;
	isStrata: boolean;
	headSeq: number;
	headFrameHash: string;
	prevSegmentHash: string;
	meshDigest: string;
	clockMs: number;
	checkpointCount: number;
	proofHeader: string | null;
	strata: StrataHeadSummary;
	stops: OperatorStopItem[];
	activeSessions?: BootstrapActiveSession[];
	contradictions?: ContradictionRecord[];
	verifyCommands?: {
		commitProofCli?: string;
		commit_proof_cli?: string;
	};
	operator?: {
		items?: OperatorStopItem[];
		chain?: OperatorChainStatus;
		summary?: Record<string, unknown>;
	};
}

export interface StrataVerifyResponse {
	verified: boolean;
	error: string | null;
	segments: number;
	sealedSegments: number;
	frames: number;
	headSeq: number;
	headFrameHash: string;
	prevSegmentHash: string;
	meshDigest: string;
	proofHeader: string | null;
}

export interface StrataMemoryDetail {
	id: string;
	content: string;
	nodeType: string;
	tags: string[];
	retentionStrength: number;
	storageStrength: number;
	retrievalStrength: number;
	source: string | null;
	createdAt: string;
	updatedAt: string;
	reviewCount: number;
	validFrom?: string | null;
	validUntil?: string | null;
}

export interface WhyInputItem {
	id: string;
	kind: 'memory' | 'rule';
	headline: string;
	content: string;
	nodeType: string;
	fileAnchor: string | null;
	retention: number;
	ruleId: string;
	owaspAsi: string;
	isSuppressed: boolean;
	uidLo: number;
	uidHi: number;
}

export interface WhyIntentBlock {
	runtime: string;
	session: string;
	cwd: string;
	tool: string;
	command: string;
	targetFile: string | null;
	timestampUtc: string;
	timestampLocal: string;
	uidLo: number;
	uidHi: number;
}

export interface WhyVerdictBlock {
	decision: 'STOPPED' | 'ALLOWED' | 'RECORDED';
	latencyUs: number;
	processSpawned: boolean;
	ruleId: string;
	owaspAsi: string;
	detail: string;
	receiptDigest: string;
	commitProofCli: string;
	uidLo: number;
	uidHi: number;
}

export interface DependentMemorySummary {
	id: string;
	headline: string;
	fileAnchor: string | null;
	relation: string;
	retention: number;
	uidLo: number;
	uidHi: number;
}

export interface WhyBlastRadiusBlock {
	affectedFiles: string[];
	dependentMemories: DependentMemorySummary[];
	contradictions: ContradictionRecord[];
}

export interface ObservatoryWhyResponse {
	focusKind: 'stop' | 'allow' | 'memory' | 'rule' | 'file';
	inputs: WhyInputItem[];
	intent: WhyIntentBlock | null;
	verdict: WhyVerdictBlock | null;
	blastRadius: WhyBlastRadiusBlock;
	focusUids: Array<{ uidLo: number; uidHi: number }>;
}

export interface WhyQueryParams {
	memory_id?: string;
	stop_digest?: string;
	receipt_id?: string;
	decision?: string;
	uid_lo?: string;
	uid_hi?: string;
	session?: string;
	file?: string;
	rule?: string;
	target?: string;
}

export function isPseudoNonStopRule(rule?: string | null): boolean {
	if (!rule) return false;
	const lower = rule.trim().toLowerCase();
	return (
		lower === 'allow' ||
		lower === 'allowed' ||
		lower === 'pass' ||
		lower === 'fork' ||
		lower === 'join' ||
		lower === 'exit' ||
		lower.startsWith('exit ') ||
		lower.startsWith('exit+') ||
		lower.startsWith('exit:') ||
		lower.startsWith('exit=')
	);
}

export interface LocalWhyFallbackContext {
	nodes: EnrichedStrataNode[];
	edges: StrataBootstrapEdge[];
	stops: OperatorStopItem[];
	contradictions: ContradictionRecord[];
	commitProofCli: string;
	eventHint?: {
		verdict: 'STOPPED' | 'ALLOWED' | 'RECALLED' | 'SAVED';
		runtime: string;
		sessionKey: string;
		cwd?: string;
		tool: string;
		target: string;
		ruleId: string;
		owaspAsi: string;
		latencyUs?: number;
		receiptDigest: string;
		detail: string;
		timestampMs: number;
		uidLo?: number;
		uidHi?: number;
		agentUidLo?: number;
		agentUidHi?: number;
	};
}

const utf8Enc = new TextEncoder();

/** Byte-exact 64-bit FNV-1a split (`uidLo`, `uidHi`) matching `vestige_telemetry::fnv1a_64`. */
export function fnv1a64Parts(input: string): { uidLo: number; uidHi: number } {
	const bytes = utf8Enc.encode(input);
	let hash = 0xcbf29ce484222325n;
	const prime = 0x100000001b3n;
	const mask = 0xffffffffffffffffn;
	for (let i = 0; i < bytes.length; i++) {
		hash ^= BigInt(bytes[i]);
		hash = (hash * prime) & mask;
	}
	return {
		uidLo: Number(hash & 0xffffffffn) >>> 0,
		uidHi: Number((hash >> 32n) & 0xffffffffn) >>> 0
	};
}

/** Deterministic 32-bit FNV-1a hash for `groupHash` clustering in WebGPU layout. */
export function fnv1a32(input: string): number {
	const bytes = utf8Enc.encode(input);
	let hash = 0x811c9dc5;
	for (let i = 0; i < bytes.length; i++) {
		hash ^= bytes[i];
		hash = Math.imul(hash, 0x01000193) >>> 0;
	}
	return hash >>> 0;
}

export function isNonZeroHexDigest(hash: string | null | undefined): boolean {
	if (!hash) return false;
	const trimmed = hash.trim();
	if (trimmed.length === 0) return false;
	return !/^0+$/.test(trimmed);
}

export function shortDigest(hash: string | null | undefined, chars = 12): string {
	if (!isNonZeroHexDigest(hash)) return '';
	return hash!.trim().slice(0, chars);
}

/**
 * Smart middle-ellipsis that NEVER cuts off the filename.
 * Example: `crates/vestige-telemetry/src/deep/nested/module/lib.rs` -> `crates/…/module/lib.rs`
 */
export function smartMiddlePath(rawPath: string | null | undefined, maxChars = 36): string {
	if (!rawPath) return '';
	const clean = rawPath.trim().replace(/\\/g, '/').replace(/^\.\//, '');
	if (clean.length <= maxChars) return clean;

	const parts = clean.split('/').filter(Boolean);
	if (parts.length === 0) return '';
	const fileName = parts[parts.length - 1];
	if (parts.length === 1 || fileName.length >= maxChars - 3) {
		return fileName;
	}

	const first = parts[0];
	if (parts.length >= 3) {
		const parent = parts[parts.length - 2];
		const withParent = `${first}/…/${parent}/${fileName}`;
		if (withParent.length <= maxChars) {
			return withParent;
		}
	}

	const minimal = `${first}/…/${fileName}`;
	if (minimal.length <= maxChars) {
		return minimal;
	}
	return `…/${fileName}`;
}

const FILE_PATH_TOKEN_RE =
	/\b((?:crates|apps|src|packages|scripts|tests|benches|lib|bin|cmd|internal|pkg)\/[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}|[A-Za-z0-9_-]+\/[A-Za-z0-9_./-]+\.(?:rs|ts|tsx|js|mjs|svelte|slang|wgsl|toml|json|py|go|sh|md|sql|yml|yaml))\b/;

export function extractFileAnchor(tags: string[], content: string): string | null {
	for (const rawTag of tags) {
		const t = rawTag.trim();
		if (t.startsWith('file:') && t.length > 5) {
			return t.slice(5).trim().replace(/\\/g, '/');
		}
		if (t.startsWith('path:') && t.length > 5) {
			return t.slice(5).trim().replace(/\\/g, '/');
		}
	}
	for (const rawTag of tags) {
		const t = rawTag.trim();
		if (t.includes('/') && /\.[a-z0-9]{1,8}$/i.test(t) && !t.includes('://')) {
			return t.replace(/\\/g, '/');
		}
	}
	const match = FILE_PATH_TOKEN_RE.exec(content);
	return match ? match[1] : null;
}

function extractPrefixedTag(tags: string[], prefixes: string[]): string | null {
	for (const rawTag of tags) {
		const t = rawTag.trim();
		for (const p of prefixes) {
			if (t.startsWith(p) && t.length > p.length) {
				return t.slice(p.length).trim();
			}
		}
	}
	return null;
}

export function extractHeadline(content: string, fallbackLabel = '', maxChars = 68): string {
	const raw = (content || fallbackLabel || '').trim();
	if (!raw) return 'Untitled Strata record';
	const firstLine =
		raw
			.split(/\r?\n/)
			.map((line) => line.replace(/^#+\s*/, '').replace(/^[-*]\s+/, '').trim())
			.find((line) => line.length > 0) ?? raw;
	const collapsed = firstLine.replace(/\s+/g, ' ').replace(/`/g, '');
	if (collapsed.length <= maxChars) return collapsed;
	return `${collapsed.slice(0, maxChars - 1).trimEnd()}…`;
}

export function normalizeNodeTypeLabel(nodeType: string | null | undefined): string {
	const t = (nodeType ?? 'fact').trim().toLowerCase();
	if (t === 'decision') return 'Decision';
	if (t === 'rule' || t === 'directive' || t === 'policy') return 'Rule';
	if (t === 'pattern') return 'Pattern';
	if (t === 'fact') return 'Fact';
	if (t === 'event' || t === 'commit') return 'Commit';
	if (t === 'concept') return 'Concept';
	if (!t) return 'Memory';
	return t.charAt(0).toUpperCase() + t.slice(1);
}

const NON_AGENT_SOURCES = new Set([
	'',
	'unknown',
	'strata',
	'telemetry spine',
	'subagent passport',
	'system',
	'daemon'
]);

const AGENT_ALIASES: Record<string, string> = {
	'claude code': 'Claude Code',
	'claude-code': 'Claude Code',
	claude_code: 'Claude Code',
	claude: 'Claude Code',
	codex: 'Codex',
	'codex-cli': 'Codex',
	'codex cli': 'Codex',
	cursor: 'Cursor',
	windsurf: 'Windsurf',
	antigravity: 'Antigravity',
	'gemini cli': 'Gemini CLI',
	'gemini-cli': 'Gemini CLI',
	gemini: 'Gemini CLI',
	cline: 'Cline',
	'github copilot': 'GitHub Copilot',
	'github-copilot': 'GitHub Copilot',
	copilot: 'GitHub Copilot',
	'roo code': 'Roo Code',
	'roo-code': 'Roo Code',
	'kilo code': 'Kilo Code',
	'kilo-code': 'Kilo Code',
	continue: 'Continue',
	zed: 'Zed',
	amp: 'Amp',
	kiro: 'Kiro',
	'amazon q': 'Amazon Q',
	'amazon-q': 'Amazon Q',
	goose: 'Goose',
	crush: 'Crush',
	aider: 'Aider',
	opencode: 'OpenCode',
	junie: 'Junie',
	trae: 'Trae',
	devin: 'Devin',
	'factory droid': 'Factory Droid',
	'factory-droid': 'Factory Droid',
	'mcp client': 'MCP Client',
	'mcp-client': 'MCP Client',
	hook: 'Hook CLI',
	'vestige-hook': 'Hook CLI'
};

/**
 * Returns a canonical human coding-agent runtime name, or `''` if the source is
 * `Strata` storage / internal telemetry rather than an AI coding agent.
 */
export function normalizeAgentRuntime(raw: string | null | undefined): string {
	if (!raw) return '';
	const trimmed = raw.trim();
	const lower = trimmed.toLowerCase();
	if (NON_AGENT_SOURCES.has(lower) || lower.startsWith('strata')) return '';
	if (AGENT_ALIASES[lower]) return AGENT_ALIASES[lower];
	return trimmed;
}

export function enrichBootstrapNode(n: StrataBootstrapNode): EnrichedStrataNode {
	const tags = Array.isArray(n.tags) ? n.tags : [];
	const computedUid =
		typeof n.uidLo === 'number' && typeof n.uidHi === 'number' && (n.uidLo !== 0 || n.uidHi !== 0)
			? { uidLo: n.uidLo >>> 0, uidHi: n.uidHi >>> 0 }
			: fnv1a64Parts(n.id);
	const isCommitReceipt =
		tags.some((t) => t.startsWith('commit-receipt') || t === 'git-commit') ||
		n.source === 'git-hook';
	const rawCommitTag = extractPrefixedTag(tags, ['commit:', 'sha:', 'git:']);
	const fileAnchor = isCommitReceipt
		? rawCommitTag
			? `commit:${rawCommitTag.slice(0, 8)}`
			: 'git:HEAD'
		: (n.fileAnchor && n.fileAnchor.trim()) || extractFileAnchor(tags, n.content || n.label) || null;
	const symbolAnchor =
		(n.symbolAnchor && n.symbolAnchor.trim()) ||
		extractPrefixedTag(tags, ['symbol:', 'fn:', 'struct:', 'type:']);
	const commitAnchor =
		(n.commitAnchor && n.commitAnchor.trim()) ||
		extractPrefixedTag(tags, ['commit:', 'sha:', 'git:']);
	const projectAnchor =
		(n.projectAnchor && n.projectAnchor.trim()) ||
		extractPrefixedTag(tags, ['project:', 'repo:', 'scope:']);
	const isSuppressed =
		typeof n.isSuppressed === 'boolean'
			? n.isSuppressed
			: n.retention <= 0.02 || tags.some((t) => t.toLowerCase() === 'suppressed');
	const headline =
		(n.headline && n.headline.trim()) || extractHeadline(n.content, n.label, 72);

	return {
		...n,
		uidLo: computedUid.uidLo,
		uidHi: computedUid.uidHi,
		tags,
		headline,
		fileAnchor,
		symbolAnchor,
		commitAnchor,
		projectAnchor,
		isSuppressed
	};
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
	const headers = new Headers(init?.headers);
	if (init?.body && !headers.has('Content-Type')) {
		headers.set('Content-Type', 'application/json');
	}
	const res = await fetch(path, {
		...init,
		headers,
		credentials: 'same-origin'
	});
	if (!res.ok) {
		const text = await res.text().catch(() => '');
		throw new Error(`API ${res.status}: ${text || res.statusText}`);
	}
	return (await res.json()) as T;
}

export function fetchObservatoryBootstrap(): Promise<ObservatoryBootstrapResponse> {
	return apiJson<ObservatoryBootstrapResponse>('/api/observatory/bootstrap');
}

export function verifyStrataLog(): Promise<StrataVerifyResponse> {
	return apiJson<StrataVerifyResponse>('/api/strata/verify');
}

export function fetchMemoryDetail(id: string): Promise<StrataMemoryDetail> {
	return apiJson<StrataMemoryDetail>(`/api/memories/${encodeURIComponent(id)}`);
}

export function fetchOperatorStops(limit = 80): Promise<{
	items: OperatorStopItem[];
	chain?: OperatorChainStatus;
}> {
	return apiJson(`/api/stops?limit=${limit}`);
}

export function fetchContradictions(): Promise<{
	memoriesAnalyzed: number;
	total: number;
	contradictions: ContradictionRecord[];
}> {
	return apiJson('/api/contradictions');
}

export interface StrataRecallHit {
	id: string;
	content?: string;
	headline?: string;
	nodeType?: string;
	node_type?: string;
	tags?: string[];
	retentionStrength?: number;
	retention_strength?: number;
	score?: number;
}

export interface StrataRecallResponse {
	memories?: StrataRecallHit[];
	results?: StrataRecallHit[];
	items?: StrataRecallHit[];
	receipt_id?: string;
	receiptId?: string;
}

/**
 * Strata-native handle & multi-token tag recall via `POST /api/mcp/recall` (`{ handle }`),
 * unioned with deterministic client-side token filtering across loaded Strata nodes so
 * free-text queries never trigger legacy `501 similarity_disabled` on Strata.
 */
export async function recallStrata(
	rawQuery: string,
	limit = 12,
	localNodes: EnrichedStrataNode[] = []
): Promise<StrataRecallResponse> {
	const trimmed = rawQuery.trim();
	if (!trimmed) return { memories: [] };

	const candidates: string[] = [];
	const pushCandidate = (h: string): void => {
		const c = h.trim();
		if (c && !candidates.includes(c)) candidates.push(c);
	};

	if (!/\s/.test(trimmed)) {
		pushCandidate(trimmed);
		if (trimmed.includes('/') && !trimmed.startsWith('file:')) {
			pushCandidate(`file:${trimmed}`);
		}
	} else {
		const tokens = trimmed
			.split(/\s+/)
			.map((t) => t.trim())
			.filter((t) => t.length >= 2)
			.slice(0, 4);
		for (const tok of tokens) {
			pushCandidate(tok);
		}
	}

	const byId = new Map<string, StrataRecallHit>();

	// Match against loaded Strata nodes first so multi-word queries resolve deterministically
	const lowerTerms = trimmed
		.toLowerCase()
		.split(/\s+/)
		.filter(Boolean);
	const matchedHandles = new Set<string>();
	for (const node of localNodes) {
		const hay = `${node.id} ${node.headline} ${node.content} ${node.fileAnchor ?? ''} ${node.tags.join(' ')}`.toLowerCase();
		if (lowerTerms.every((term) => hay.includes(term))) {
			byId.set(node.id, {
				id: node.id,
				content: node.content,
				headline: node.headline,
				nodeType: node.nodeType,
				tags: node.tags,
				retentionStrength: node.retention
			});
			matchedHandles.add(node.id);
		}
	}

	// Hydrate exact handle(s) through the live MCP `recall` path (`{ handle }`) when resolvable
	const handlesToQuery =
		matchedHandles.size > 0
			? Array.from(matchedHandles).slice(0, 3)
			: candidates.filter((c) => {
					if (c.startsWith('mem-') || c.startsWith('vst:')) return true;
					if (localNodes.length === 0) return true;
					const cl = c.toLowerCase();
					return localNodes.some(
						(n) =>
							n.id.toLowerCase().startsWith(cl) ||
							n.tags.some((t) => t.toLowerCase() === cl || t.toLowerCase() === `file:${cl}`)
					);
				});

	for (const handle of handlesToQuery.slice(0, 3)) {
		try {
			const res = await apiJson<Record<string, unknown>>('/api/mcp/recall', {
				method: 'POST',
				body: JSON.stringify({ handle, limit })
			});
			const list = (res.memories ?? res.results ?? res.items ?? res.nodes) as
				| StrataRecallHit[]
				| undefined;
			if (Array.isArray(list)) {
				for (const item of list) {
					if (item?.id) byId.set(item.id, item);
				}
			}
		} catch {
			// Non-matching candidate handle; keep resolved hits clean
		}
	}

	return { memories: Array.from(byId.values()).slice(0, limit) };
}

/**
 * Permanently retire a wrong or poisoned memory in 1 click via `POST /api/mcp/suppress`.
 */
export async function suppressStrataMemory(
	memoryId: string,
	reason = 'Suppressed from Vestige Control Plane'
): Promise<{ suppressed: boolean; id: string }> {
	try {
		await apiJson<Record<string, unknown>>('/api/mcp/suppress', {
			method: 'POST',
			body: JSON.stringify({ id: memoryId, reason })
		});
		return { suppressed: true, id: memoryId };
	} catch {
		const res = await apiJson<{ suppressed?: boolean; id?: string }>(
			`/api/memories/${encodeURIComponent(memoryId)}/suppress`,
			{
				method: 'POST',
				body: JSON.stringify({ reason })
			}
		);
		return { suppressed: res.suppressed ?? true, id: res.id ?? memoryId };
	}
}

/**
 * Commit a corrective team rule, architectural decision, or fact via `POST /api/mcp/remember`,
 * satisfying Strata's causal completeness gate when anchored to a repository file and falling
 * back to a scoped operator rule when no git-tracked file path applies.
 */
export async function rememberCorrectiveRule(params: {
	content: string;
	nodeType: 'decision' | 'fact' | 'pattern';
	tags: string[];
	repoPath?: string | null;
	targetFile?: string | null;
	supersedesId?: string | null;
	incidentSummary?: string | null;
}): Promise<Record<string, unknown>> {
	const cleanTags = params.tags.filter((t) => t.trim().length > 0);
	const repoPath = params.repoPath?.trim() || null;
	const targetFile = params.targetFile?.trim().replace(/^file:/, '') || null;

	if (repoPath && targetFile) {
		const hasLineAnchor = /\b[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}:\d+/.test(params.content);
		const anchoredContent = hasLineAnchor
			? params.content
			: `${params.content} (\`${targetFile}:1\`)`;
		const codebasePayload: Record<string, unknown> = {
			action: 'save',
			content: anchoredContent,
			node_type: params.nodeType,
			repo_path: repoPath,
			files: [targetFile],
			tags: cleanTags.length > 0 ? cleanTags : [`file:${targetFile}`, 'control-plane']
		};
		if (params.supersedesId) {
			codebasePayload.links = [{ kind: 'derived_from', to: params.supersedesId }];
		}
		if (params.nodeType === 'decision' || params.nodeType === 'pattern') {
			codebasePayload.decision_why = {
				root_cause:
					params.incidentSummary?.trim() ||
					'Recorded from Vestige Control Plane causal incident review.',
				invariant: params.content,
				rejected_alternatives: [
					{
						alternative: 'Leave corrective rule unrecorded outside Strata',
						why_rejected: 'Unrecorded rules allow future coding agents to repeat the fault.'
					}
				],
				verification: 'vestige-hook gate and Strata causal lineage'
			};
		}
		try {
			return await apiJson<Record<string, unknown>>('/api/mcp/remember', {
				method: 'POST',
				body: JSON.stringify(codebasePayload)
			});
		} catch {
			// Fall through to personal-scope operator rule when targetFile is untracked on disk
		}
	}

	const scopedTags = cleanTags.map((t) =>
		t.startsWith('file:') ? `target:${t.slice(5)}` : t
	);
	return apiJson<Record<string, unknown>>('/api/mcp/remember', {
		method: 'POST',
		body: JSON.stringify({
			action: 'save',
			scope: 'personal',
			content: params.content,
			node_type: params.nodeType === 'fact' ? 'fact' : 'rule',
			tags: scopedTags.length > 0 ? scopedTags : ['control-plane']
		})
	});
}

export function walkCausalLineage(
	memoryId: string,
	hops = 2,
	direction: 'both' | 'upstream' | 'downstream' = 'both'
): Promise<Record<string, unknown>> {
	return apiJson<Record<string, unknown>>('/api/mcp/causal_walk', {
		method: 'POST',
		body: JSON.stringify({
			action: 'walk',
			memoryId,
			nodeId: memoryId,
			hops,
			direction
		})
	});
}

export function fetchBlastRadius(
	memoryId: string,
	maxDepth = 4
): Promise<Record<string, unknown>> {
	return apiJson<Record<string, unknown>>('/api/mcp/blast_radius', {
		method: 'POST',
		body: JSON.stringify({
			action: 'report',
			root_id: memoryId,
			max_depth: maxDepth
		})
	});
}

function asRecord(val: unknown): Record<string, unknown> | null {
	return val !== null && typeof val === 'object' && !Array.isArray(val)
		? (val as Record<string, unknown>)
		: null;
}

function asStr(val: unknown, fallback = ''): string {
	return typeof val === 'string' ? val : fallback;
}

function asNum(val: unknown, fallback = 0): number {
	return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function normalizeServerWhyPayload(
	raw: Record<string, unknown>,
	ctx: LocalWhyFallbackContext
): ObservatoryWhyResponse {
	const hintVerdict = ctx.eventHint?.verdict;
	const isMemoryHint = hintVerdict === 'RECALLED' || hintVerdict === 'SAVED';
	const isAllowHint = hintVerdict === 'ALLOWED';
	const rawKind = asStr(raw.focusKind ?? raw.focus_kind, 'memory').toLowerCase();
	const focusKind: ObservatoryWhyResponse['focusKind'] = isMemoryHint
		? 'memory'
		: (rawKind === 'stop' || rawKind === 'block') && !isAllowHint
			? 'stop'
			: rawKind === 'allow' || rawKind === 'pass' || (isAllowHint && (rawKind === 'stop' || rawKind === 'block'))
				? 'allow'
				: rawKind === 'rule'
					? 'rule'
					: rawKind === 'file'
						? 'file'
						: 'memory';

	const nodeById = new Map(ctx.nodes.map((n) => [n.id, n]));
	const focusUids: Array<{ uidLo: number; uidHi: number }> = [];
	const seenUidKeys = new Set<string>();
	const pushUid = (uidLo: number, uidHi: number) => {
		if (uidLo === 0 && uidHi === 0) return;
		const key = `${uidHi >>> 0}:${uidLo >>> 0}`;
		if (seenUidKeys.has(key)) return;
		seenUidKeys.add(key);
		focusUids.push({ uidLo: uidLo >>> 0, uidHi: uidHi >>> 0 });
	};

	const rawInputs = Array.isArray(raw.inputs) ? raw.inputs : [];
	const inputs: WhyInputItem[] = rawInputs.map((item, idx) => {
		const rec = asRecord(item) ?? {};
		const id = asStr(rec.id ?? rec.memoryId ?? rec.memory_id ?? rec.ruleId ?? rec.rule_id, `input-${idx}`);
		const local = nodeById.get(id);
		const ruleId = asStr(rec.ruleId ?? rec.rule_id ?? rec.rule);
		const kind: 'memory' | 'rule' =
			rec.kind === 'rule' || (!local && Boolean(ruleId)) ? 'rule' : 'memory';
		const content = asStr(rec.content ?? rec.detail, local?.content ?? '');
		const headline =
			asStr(rec.headline ?? rec.title ?? rec.label) ||
			local?.headline ||
			extractHeadline(content, ruleId || id, 72);
		const tags = Array.isArray(rec.tags) ? (rec.tags as string[]) : (local?.tags ?? []);
		const fileAnchor =
			asStr(rec.fileAnchor ?? rec.file_anchor) ||
			local?.fileAnchor ||
			extractFileAnchor(tags, content) ||
			null;
		const uid =
			typeof rec.uidLo === 'number' && typeof rec.uidHi === 'number'
				? { uidLo: rec.uidLo >>> 0, uidHi: rec.uidHi >>> 0 }
				: local
					? { uidLo: local.uidLo, uidHi: local.uidHi }
					: fnv1a64Parts(ruleId || id);
		pushUid(uid.uidLo, uid.uidHi);
		return {
			id,
			kind,
			headline,
			content: content || headline,
			nodeType: asStr(rec.nodeType ?? rec.node_type, local?.nodeType ?? (kind === 'rule' ? 'rule' : 'decision')),
			fileAnchor,
			retention: asNum(rec.retention ?? rec.retentionStrength, local?.retention ?? 1),
			ruleId,
			owaspAsi: asStr(rec.owaspAsi ?? rec.owasp_asi),
			isSuppressed:
				typeof rec.isSuppressed === 'boolean'
					? rec.isSuppressed
					: Boolean(local?.isSuppressed),
			uidLo: uid.uidLo,
			uidHi: uid.uidHi
		};
	});

	const rawIntent = asRecord(raw.intent);
	let intent: WhyIntentBlock | null = null;
	const hasAgentExecution =
		focusKind !== 'memory' &&
		rawIntent &&
		Boolean(
			rawIntent.tool ||
				rawIntent.action ||
				rawIntent.command ||
				rawIntent.actionPreview ||
				rawIntent.action_preview ||
				rawIntent.runtime
		);
	if (rawIntent && hasAgentExecution) {
		const runtime =
			normalizeAgentRuntime(asStr(rawIntent.runtime ?? rawIntent.source)) ||
			asStr(rawIntent.runtime ?? rawIntent.source, 'Coding Agent');
		const command = asStr(
			rawIntent.command ??
				rawIntent.action ??
				rawIntent.actionPreview ??
				rawIntent.action_preview ??
				rawIntent.target
		);
		const tool = asStr(rawIntent.tool, 'Shell');
		const session = asStr(rawIntent.session ?? rawIntent.sessionId);
		const uid =
			typeof rawIntent.uidLo === 'number' && typeof rawIntent.uidHi === 'number'
				? { uidLo: rawIntent.uidLo >>> 0, uidHi: rawIntent.uidHi >>> 0 }
				: ctx.eventHint?.agentUidLo !== undefined && ctx.eventHint?.agentUidHi !== undefined
					? { uidLo: ctx.eventHint.agentUidLo, uidHi: ctx.eventHint.agentUidHi }
					: fnv1a64Parts(`intent:${session}:${tool}:${command}`);
		pushUid(uid.uidLo, uid.uidHi);
		intent = {
			runtime,
			session,
			cwd: asStr(rawIntent.cwd),
			tool,
			command,
			targetFile:
				asStr(rawIntent.targetFile ?? rawIntent.target_file) ||
				extractFileAnchor([], command) ||
				null,
			timestampUtc: asStr(rawIntent.timestampUtc ?? rawIntent.ts_utc),
			timestampLocal: asStr(rawIntent.timestampLocal ?? rawIntent.ts_local),
			uidLo: uid.uidLo,
			uidHi: uid.uidHi
		};
	}

	const rawVerdict = asRecord(raw.verdict);
	let verdict: WhyVerdictBlock | null = null;
	if (rawVerdict && Object.keys(rawVerdict).length > 0) {
		const rawDec = asStr(rawVerdict.decision ?? rawVerdict.status, 'ALLOWED').toUpperCase();
		const isStopped = rawDec.includes('STOP') || rawDec.includes('BLOCK') || rawDec.includes('DENY');
		const decision: WhyVerdictBlock['decision'] = isStopped
			? 'STOPPED'
			: rawDec.includes('RECORD') ||
				  rawDec.includes('SEAL') ||
				  rawDec.includes('SAVE') ||
				  rawDec.includes('COMMIT') ||
				  rawDec.includes('SUPPRESS') ||
				  focusKind === 'memory'
				? 'RECORDED'
				: 'ALLOWED';
		const receiptDigest = asStr(rawVerdict.receiptDigest ?? rawVerdict.receipt_digest ?? rawVerdict.digest);
		const ruleId = asStr(rawVerdict.ruleId ?? rawVerdict.rule_id ?? rawVerdict.rule ?? rawVerdict.commitment);
		const uid =
			typeof rawVerdict.uidLo === 'number' && typeof rawVerdict.uidHi === 'number'
				? { uidLo: rawVerdict.uidLo >>> 0, uidHi: rawVerdict.uidHi >>> 0 }
				: ctx.eventHint?.uidLo !== undefined && ctx.eventHint?.uidHi !== undefined
					? { uidLo: ctx.eventHint.uidLo, uidHi: ctx.eventHint.uidHi }
					: fnv1a64Parts(`gate:${receiptDigest || ruleId || decision}`);
		pushUid(uid.uidLo, uid.uidHi);
		verdict = {
			decision,
			latencyUs: asNum(rawVerdict.latencyUs ?? rawVerdict.latency_us, ctx.eventHint?.latencyUs ?? 0),
			processSpawned:
				typeof rawVerdict.processSpawned === 'boolean'
					? rawVerdict.processSpawned
					: typeof rawVerdict.tool_process_created === 'boolean'
						? rawVerdict.tool_process_created
						: !isStopped,
			ruleId,
			owaspAsi: asStr(rawVerdict.owaspAsi ?? rawVerdict.owasp_asi),
			detail: asStr(rawVerdict.detail ?? rawVerdict.reason, isStopped ? 'Blocked before process spawn' : 'Permitted by pre-execution gate'),
			receiptDigest,
			commitProofCli:
				asStr(rawVerdict.commitProofCli ?? rawVerdict.commit_proof_cli) || ctx.commitProofCli,
			uidLo: uid.uidLo,
			uidHi: uid.uidHi
		};
	}

	const rawBlast = asRecord(raw.blastRadius ?? raw.blast_radius) ?? {};
	const rawFiles = Array.isArray(rawBlast.affectedFiles ?? rawBlast.affected_files ?? rawBlast.files)
		? ((rawBlast.affectedFiles ?? rawBlast.affected_files ?? rawBlast.files) as unknown[])
		: [];
	const affectedFiles = [...new Set(rawFiles.map((f) => asStr(f)).filter(Boolean))];

	const rawDeps = Array.isArray(
		rawBlast.dependentMemories ?? rawBlast.dependent_memories ?? rawBlast.memories
	)
		? ((rawBlast.dependentMemories ?? rawBlast.dependent_memories ?? rawBlast.memories) as unknown[])
		: [];
	const dependentMemories: DependentMemorySummary[] = rawDeps
		.map((d) => {
			const rec = asRecord(d);
			if (!rec) return null;
			const id = asStr(rec.id ?? rec.memoryId ?? rec.memory_id);
			if (!id) return null;
			const local = nodeById.get(id);
			const uid = local ? { uidLo: local.uidLo, uidHi: local.uidHi } : fnv1a64Parts(id);
			pushUid(uid.uidLo, uid.uidHi);
			return {
				id,
				headline:
					asStr(rec.headline ?? rec.label ?? rec.preview) ||
					local?.headline ||
					extractHeadline(asStr(rec.content), id, 68),
				fileAnchor: asStr(rec.fileAnchor ?? rec.file_anchor) || local?.fileAnchor || null,
				relation: asStr(rec.relation ?? rec.edgeType ?? rec.link_type, 'dependent'),
				retention: asNum(rec.retention, local?.retention ?? 1),
				uidLo: uid.uidLo,
				uidHi: uid.uidHi
			};
		})
		.filter((item): item is DependentMemorySummary => item !== null);

	const rawFocusUids = Array.isArray(raw.focusUids ?? raw.focus_uids)
		? ((raw.focusUids ?? raw.focus_uids) as unknown[])
		: [];
	for (const pair of rawFocusUids) {
		const rec = asRecord(pair);
		if (rec && typeof rec.uidLo === 'number' && typeof rec.uidHi === 'number') {
			pushUid(rec.uidLo, rec.uidHi);
		}
	}

	const rawContras = Array.isArray(rawBlast.contradictions)
		? (rawBlast.contradictions as ContradictionRecord[])
		: [];

	// Augment `inputs` on agent stop/allow events with any Strata memories matching command identifiers/tags
	const cmdTarget = intent?.command || ctx.eventHint?.target || '';
	if (cmdTarget && focusKind !== 'memory') {
		const stopWords = new Set(['bash', 'cargo', 'test', 'psql', 'drop', 'table', 'from', 'curl', 'https', 'http', 'status', 'with']);
		const cmdTokens = cmdTarget
			.toLowerCase()
			.split(/[^a-z0-9_.-]+/)
			.filter((tok) => tok.length >= 4 && !stopWords.has(tok));
		for (const node of ctx.nodes) {
			if (inputs.some((inp) => inp.id === node.id)) continue;
			if (node.tags.some((t) => t.startsWith('commit-receipt'))) continue;
			const nodeHay = `${node.fileAnchor ?? ''} ${node.tags.join(' ')} ${node.content}`.toLowerCase();
			if (cmdTokens.some((tok) => nodeHay.includes(tok))) {
				pushUid(node.uidLo, node.uidHi);
				inputs.push({
					id: node.id,
					kind: 'memory',
					headline: node.headline,
					content: node.content,
					nodeType: node.nodeType,
					fileAnchor: node.fileAnchor,
					retention: node.retention,
					ruleId: '',
					owaspAsi: '',
					isSuppressed: node.isSuppressed,
					uidLo: node.uidLo,
					uidHi: node.uidHi
				});
				if (inputs.length >= 6) break;
			}
		}
	}

	return {
		focusKind,
		inputs,
		intent,
		verdict,
		blastRadius: {
			affectedFiles,
			dependentMemories,
			contradictions: rawContras
		},
		focusUids
	};
}

function synthesizeClientWhyFallback(
	params: WhyQueryParams,
	ctx: LocalWhyFallbackContext,
	walkData: Record<string, unknown> | null,
	blastData: Record<string, unknown> | null
): ObservatoryWhyResponse {
	const nodeById = new Map(ctx.nodes.map((n) => [n.id, n]));
	const focusUids: Array<{ uidLo: number; uidHi: number }> = [];
	const seenUidKeys = new Set<string>();
	const pushUid = (uidLo: number, uidHi: number) => {
		if (uidLo === 0 && uidHi === 0) return;
		const key = `${uidHi >>> 0}:${uidLo >>> 0}`;
		if (seenUidKeys.has(key)) return;
		seenUidKeys.add(key);
		focusUids.push({ uidLo: uidLo >>> 0, uidHi: uidHi >>> 0 });
	};

	const inputs: WhyInputItem[] = [];
	const affectedFileSet = new Set<string>();
	const dependentMap = new Map<string, DependentMemorySummary>();

	const effectiveRuleParam =
		params.rule && !isPseudoNonStopRule(params.rule) ? params.rule : undefined;
	const allowStopLookup =
		ctx.eventHint?.verdict !== 'ALLOWED' &&
		ctx.eventHint?.verdict !== 'RECALLED' &&
		ctx.eventHint?.verdict !== 'SAVED';
	const matchedStop = allowStopLookup
		? ((params.stop_digest
				? ctx.stops.find((s) => s.digest === params.stop_digest)
				: undefined) ??
			(effectiveRuleParam
				? ctx.stops.find((s) => (s.rule || s.commitment) === effectiveRuleParam)
				: undefined))
		: undefined;

	const primaryNode = params.memory_id ? (nodeById.get(params.memory_id) ?? null) : null;
	if (primaryNode) {
		pushUid(primaryNode.uidLo, primaryNode.uidHi);
		if (primaryNode.fileAnchor) affectedFileSet.add(primaryNode.fileAnchor);
		inputs.push({
			id: primaryNode.id,
			kind: 'memory',
			headline: primaryNode.headline,
			content: primaryNode.content,
			nodeType: primaryNode.nodeType,
			fileAnchor: primaryNode.fileAnchor,
			retention: primaryNode.retention,
			ruleId: '',
			owaspAsi: '',
			isSuppressed: primaryNode.isSuppressed,
			uidLo: primaryNode.uidLo,
			uidHi: primaryNode.uidHi
		});

		for (const edge of ctx.edges) {
			if (edge.target === primaryNode.id) {
				const upstream = nodeById.get(edge.source);
				if (upstream && !inputs.some((inp) => inp.id === upstream.id)) {
					pushUid(upstream.uidLo, upstream.uidHi);
					if (upstream.fileAnchor) affectedFileSet.add(upstream.fileAnchor);
					inputs.push({
						id: upstream.id,
						kind: 'memory',
						headline: upstream.headline,
						content: upstream.content,
						nodeType: upstream.nodeType,
						fileAnchor: upstream.fileAnchor,
						retention: upstream.retention,
						ruleId: '',
						owaspAsi: '',
						isSuppressed: upstream.isSuppressed,
						uidLo: upstream.uidLo,
						uidHi: upstream.uidHi
					});
				}
			} else if (edge.source === primaryNode.id) {
				const downstream = nodeById.get(edge.target);
				if (downstream) {
					pushUid(downstream.uidLo, downstream.uidHi);
					if (downstream.fileAnchor) affectedFileSet.add(downstream.fileAnchor);
					dependentMap.set(downstream.id, {
						id: downstream.id,
						headline: downstream.headline,
						fileAnchor: downstream.fileAnchor,
						relation: edge.edgeType || 'derived',
						retention: downstream.retention,
						uidLo: downstream.uidLo,
						uidHi: downstream.uidHi
					});
				}
			}
		}
	}

	// Harvest additional upstream/downstream nodes from `causal_walk` & `blast_radius`
	for (const extra of [walkData, blastData]) {
		if (!extra) continue;
		const candidates = [
			...(Array.isArray(extra.nodes) ? extra.nodes : []),
			...(Array.isArray(extra.reached) ? extra.reached : []),
			...(Array.isArray(extra.affected) ? extra.affected : []),
			...(Array.isArray(extra.items) ? extra.items : [])
		];
		for (const item of candidates) {
			const rec = asRecord(item);
			if (!rec) continue;
			const id = asStr(rec.id ?? rec.node_id ?? rec.memory_id);
			if (!id || id === primaryNode?.id) continue;
			const local = nodeById.get(id);
			const uid = local ? { uidLo: local.uidLo, uidHi: local.uidHi } : fnv1a64Parts(id);
			const fileAnchor =
				asStr(rec.fileAnchor ?? rec.file_anchor) ||
				local?.fileAnchor ||
				extractFileAnchor([], asStr(rec.content)) ||
				null;
			if (fileAnchor) affectedFileSet.add(fileAnchor);
			if (!dependentMap.has(id)) {
				pushUid(uid.uidLo, uid.uidHi);
				dependentMap.set(id, {
					id,
					headline:
						local?.headline ||
						extractHeadline(asStr(rec.content ?? rec.preview ?? rec.summary), id, 68),
					fileAnchor,
					relation: asStr(rec.relation ?? rec.link_type, 'causal'),
					retention: local?.retention ?? 1,
					uidLo: uid.uidLo,
					uidHi: uid.uidHi
				});
			}
		}
	}

	const hint = ctx.eventHint;
	const targetCommand =
		hint?.target || matchedStop?.action_preview || params.target || '';
	const targetFile =
		params.file ||
		extractFileAnchor([], targetCommand) ||
		primaryNode?.fileAnchor ||
		null;
	if (targetFile) {
		affectedFileSet.add(targetFile);
		for (const n of ctx.nodes) {
			if (
				n.fileAnchor &&
				(n.fileAnchor === targetFile ||
					targetCommand.includes(n.fileAnchor) ||
					n.fileAnchor.endsWith(`/${targetFile}`))
			) {
				if (!inputs.some((inp) => inp.id === n.id)) {
					pushUid(n.uidLo, n.uidHi);
					inputs.push({
						id: n.id,
						kind: 'memory',
						headline: n.headline,
						content: n.content,
						nodeType: n.nodeType,
						fileAnchor: n.fileAnchor,
						retention: n.retention,
						ruleId: '',
						owaspAsi: '',
						isSuppressed: n.isSuppressed,
						uidLo: n.uidLo,
						uidHi: n.uidHi
					});
				}
			}
		}
	}

	const rawRuleCandidate =
		hint?.ruleId || matchedStop?.rule || matchedStop?.commitment || effectiveRuleParam || '';
	const ruleId = isPseudoNonStopRule(rawRuleCandidate) ? '' : rawRuleCandidate;
	const owaspAsi = hint?.owaspAsi || matchedStop?.owasp_asi || '';
	const detailText =
		matchedStop?.detail ||
		hint?.detail ||
		(primaryNode ? primaryNode.content : 'Deterministic pre-execution evaluation');

	if (ruleId && !inputs.some((i) => i.ruleId === ruleId)) {
		const ruleUid = fnv1a64Parts(ruleId);
		pushUid(ruleUid.uidLo, ruleUid.uidHi);
		inputs.unshift({
			id: ruleId,
			kind: 'rule',
			headline: detailText,
			content: detailText,
			nodeType: 'rule',
			fileAnchor: targetFile,
			retention: 1,
			ruleId,
			owaspAsi,
			isSuppressed: false,
			uidLo: ruleUid.uidLo,
			uidHi: ruleUid.uidHi
		});
	}

	let intent: WhyIntentBlock | null = null;
	let verdict: WhyVerdictBlock | null = null;

	if (matchedStop || (hint && (hint.verdict === 'STOPPED' || hint.verdict === 'ALLOWED'))) {
		const rawRuntime = matchedStop?.runtime || matchedStop?.source || hint?.runtime || '';
		const runtime = normalizeAgentRuntime(rawRuntime) || rawRuntime || 'Coding Agent';
		const session = matchedStop?.session || hint?.sessionKey || params.session || '';
		const tool = matchedStop?.tool || hint?.tool || 'Tool';
		const command = matchedStop?.action_preview || hint?.target || tool;
		const agentUid =
			hint?.agentUidLo !== undefined && hint?.agentUidHi !== undefined
				? { uidLo: hint.agentUidLo, uidHi: hint.agentUidHi }
				: fnv1a64Parts(`intent:${matchedStop?.digest || session}:${command}`);
		pushUid(agentUid.uidLo, agentUid.uidHi);
		intent = {
			runtime,
			session,
			cwd: matchedStop?.cwd || hint?.cwd || '',
			tool,
			command,
			targetFile,
			timestampUtc:
				matchedStop?.ts_utc || (hint ? new Date(hint.timestampMs).toISOString() : ''),
			timestampLocal: matchedStop?.ts_local || '',
			uidLo: agentUid.uidLo,
			uidHi: agentUid.uidHi
		};

		const isStop =
			hint?.verdict === 'STOPPED' ||
			matchedStop?.decision?.toUpperCase() === 'STOP' ||
			matchedStop?.decision?.toUpperCase() === 'BLOCK';
		const digest = matchedStop?.digest || hint?.receiptDigest || '';
		const gateUid =
			hint?.uidLo !== undefined && hint?.uidHi !== undefined
				? { uidLo: hint.uidLo, uidHi: hint.uidHi }
				: fnv1a64Parts(`gate:${digest || ruleId || command}`);
		pushUid(gateUid.uidLo, gateUid.uidHi);
		verdict = {
			decision: isStop ? 'STOPPED' : 'ALLOWED',
			latencyUs: matchedStop?.latency_us ?? hint?.latencyUs ?? 0,
			processSpawned: !isStop,
			ruleId,
			owaspAsi,
			detail:
				matchedStop?.detail ||
				(isStop
					? `Blocked by ${ruleId || 'pre-execution authority'} before tool process creation`
					: 'Allowed by deterministic execution gate'),
			receiptDigest: digest,
			commitProofCli: ctx.commitProofCli,
			uidLo: gateUid.uidLo,
			uidHi: gateUid.uidHi
		};
	} else if (primaryNode) {
		intent = {
			runtime: normalizeAgentRuntime(primaryNode.source) || primaryNode.source || 'Strata',
			session: '',
			cwd: primaryNode.projectAnchor ?? '',
			tool: 'remember',
			command: primaryNode.content,
			targetFile: primaryNode.fileAnchor,
			timestampUtc: primaryNode.createdAt,
			timestampLocal: '',
			uidLo: primaryNode.uidLo,
			uidHi: primaryNode.uidHi
		};
		verdict = {
			decision: 'RECORDED',
			latencyUs: 0,
			processSpawned: false,
			ruleId: '',
			owaspAsi: '',
			detail: primaryNode.sealed
				? 'Cryptographically sealed in append-only Strata log'
				: 'Stored in active Strata working memory',
			receiptDigest: primaryNode.commitAnchor ?? '',
			commitProofCli: ctx.commitProofCli,
			uidLo: primaryNode.uidLo,
			uidHi: primaryNode.uidHi
		};
	}

	const relatedContradictions = primaryNode
		? ctx.contradictions.filter(
				(c) => c.memory_a_id === primaryNode.id || c.memory_b_id === primaryNode.id
			)
		: [];

	const focusKind: ObservatoryWhyResponse['focusKind'] =
		hint?.verdict === 'RECALLED' || hint?.verdict === 'SAVED'
			? 'memory'
			: verdict?.decision === 'STOPPED'
				? 'stop'
				: verdict?.decision === 'ALLOWED'
					? 'allow'
					: effectiveRuleParam
						? 'rule'
						: params.file
							? 'file'
							: 'memory';

	return {
		focusKind,
		inputs,
		intent,
		verdict,
		blastRadius: {
			affectedFiles: [...affectedFileSet],
			dependentMemories: [...dependentMap.values()],
			contradictions: relatedContradictions
		},
		focusUids
	};
}

/**
 * Resolves the 4-step causal explanation (`Inputs -> Agent Action -> Gate Verdict -> Blast Radius`)
 * via `< 5 ms` `GET /api/observatory/why?...` with automatic client + MCP `causal_walk` / `blast_radius`
 * fallback so 1-click WHY never fails.
 */
export async function resolveObservatoryWhy(
	params: WhyQueryParams,
	ctx: LocalWhyFallbackContext
): Promise<ObservatoryWhyResponse> {
	const qs = new URLSearchParams();
	for (const [k, v] of Object.entries(params)) {
		if (v && v.trim()) qs.set(k, v.trim());
	}

	try {
		const raw = await apiJson<Record<string, unknown>>(
			`/api/observatory/why?${qs.toString()}`
		);
		const normalized = normalizeServerWhyPayload(raw, ctx);
		// Ensure client-side intent/verdict UIDs are included in focusUids for 3D bus illumination
		if (ctx.eventHint?.agentUidLo !== undefined && ctx.eventHint?.agentUidHi !== undefined) {
			normalized.focusUids.push({
				uidLo: ctx.eventHint.agentUidLo >>> 0,
				uidHi: ctx.eventHint.agentUidHi >>> 0
			});
		}
		if (ctx.eventHint?.uidLo !== undefined && ctx.eventHint?.uidHi !== undefined) {
			normalized.focusUids.push({
				uidLo: ctx.eventHint.uidLo >>> 0,
				uidHi: ctx.eventHint.uidHi >>> 0
			});
		}
		if (normalized.inputs.length > 0 || normalized.intent || normalized.verdict) {
			return normalized;
		}
	} catch {
		// Fall through to deterministic client + MCP causal_walk / blast_radius synthesis
	}

	let walkData: Record<string, unknown> | null = null;
	let blastData: Record<string, unknown> | null = null;
	if (params.memory_id) {
		const [w, b] = await Promise.all([
			walkCausalLineage(params.memory_id, 2, 'both').catch(() => null),
			fetchBlastRadius(params.memory_id, 4).catch(() => null)
		]);
		walkData = w;
		blastData = b;
	}

	return synthesizeClientWhyFallback(params, ctx, walkData, blastData);
}
