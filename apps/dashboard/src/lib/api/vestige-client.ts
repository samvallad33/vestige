/**
 * Live typed client for `vestige-mcp` HTTP endpoints (`/api/*`).
 * Zero synthetic seeds, zero fallback mock payloads — every field comes directly
 * from the active `Strata` log and `Operator` precedent receipt chain.
 */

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
}

export interface OperatorStopItem {
	ts_utc?: string;
	ts_local?: string;
	decision: string;
	source?: string;
	session?: string;
	cwd?: string;
	tool?: string;
	action_preview?: string;
	rule?: string;
	detail?: string;
	digest?: string;
	action_digest?: string;
	commitment?: string;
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

export type GovernanceMode = 'fast' | 'risk_gated' | 'paranoid';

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
	operator?: {
		items?: OperatorStopItem[];
		chain?: OperatorChainStatus;
		summary?: Record<string, unknown>;
	};
	mode: GovernanceMode;
	pendingCount: number;
	governance: {
		mode: GovernanceMode;
		pendingCount: number;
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

export interface StrataMemoryAuditEvent {
	action: string;
	timestamp: string;
	reason: string;
	triggered_by: string;
}

export interface MemoryPrRecord {
	id: string;
	kind: string;
	status: string;
	title: string;
	diff: unknown;
	signals: unknown;
	subject_id?: string | null;
	run_id?: string | null;
	created_at: string;
	decided_at?: string | null;
	decision?: string | null;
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

export interface SearchMemoriesResponse {
	query: string;
	total: number;
	durationMs: number;
	results: Array<{
		id: string;
		content: string;
		nodeType: string;
		tags: string[];
		retentionStrength: number;
		combinedScore: number;
		createdAt: string;
	}>;
}

export function isNonZeroHexDigest(hash: string | null | undefined): boolean {
	if (!hash) return false;
	const trimmed = hash.trim();
	if (trimmed.length === 0) return false;
	return !/^0+$/.test(trimmed);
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

export function fetchMemoryAudit(
	id: string
): Promise<{ memoryId: string; events: StrataMemoryAuditEvent[] }> {
	return apiJson<{ memoryId: string; events: StrataMemoryAuditEvent[] }>(
		`/api/memories/${encodeURIComponent(id)}/audit`
	);
}

export function promoteMemory(id: string): Promise<{ promoted: boolean; id: string; retentionStrength: number }> {
	return apiJson(`/api/memories/${encodeURIComponent(id)}/promote`, { method: 'POST' });
}

export function demoteMemory(id: string): Promise<{ demoted: boolean; id: string; retentionStrength: number }> {
	return apiJson(`/api/memories/${encodeURIComponent(id)}/demote`, { method: 'POST' });
}

export function suppressMemory(
	id: string,
	reason = 'Operator manual inhibition from Tactical Control Plane'
): Promise<{ suppressed: boolean; id: string; retentionStrength: number }> {
	return apiJson(`/api/memories/${encodeURIComponent(id)}/suppress`, {
		method: 'POST',
		body: JSON.stringify({ reason })
	});
}

export function unsuppressMemory(id: string): Promise<{ unsuppressed: boolean; id: string }> {
	return apiJson(`/api/memories/${encodeURIComponent(id)}/unsuppress`, { method: 'POST' });
}

export function searchStrataMemories(query: string, limit = 20): Promise<SearchMemoriesResponse> {
	const qs = new URLSearchParams({ q: query, limit: String(limit) });
	return apiJson<SearchMemoriesResponse>(`/api/search?${qs.toString()}`);
}

export function fetchOperatorStops(limit = 80): Promise<{
	items: OperatorStopItem[];
	chain?: OperatorChainStatus;
}> {
	return apiJson(`/api/stops?limit=${limit}`);
}

export function fetchMemoryPrs(): Promise<{
	total: number;
	pendingCount: number;
	mode: GovernanceMode;
	prs: MemoryPrRecord[];
}> {
	return apiJson('/api/memory-prs');
}

export function setGovernanceMode(
	mode: GovernanceMode
): Promise<{ mode: GovernanceMode }> {
	return apiJson('/api/memory-prs/mode', {
		method: 'POST',
		body: JSON.stringify({ mode })
	});
}

export function decideMemoryPr(
	id: string,
	action: 'approve' | 'reject'
): Promise<Record<string, unknown>> {
	return apiJson(`/api/memory-prs/${encodeURIComponent(id)}/${action}`, {
		method: 'POST',
		body: JSON.stringify({})
	});
}

export function fetchContradictions(): Promise<{
	memoriesAnalyzed: number;
	total: number;
	contradictions: ContradictionRecord[];
}> {
	return apiJson('/api/contradictions');
}

export function fetchReceiptDetail(receiptId: string): Promise<Record<string, unknown>> {
	return apiJson(`/api/receipts/${encodeURIComponent(receiptId)}`);
}

export interface StrataHandleRecallResponse {
	memories?: Array<{ id: string; content?: string; nodeType?: string }>;
	results?: Array<{ id: string; content?: string; nodeType?: string }>;
	receipt_id?: string;
	receiptId?: string;
}

export function recallStrataHandle(handle: string, limit = 12): Promise<StrataHandleRecallResponse> {
	return apiJson<StrataHandleRecallResponse>('/api/mcp/recall', {
		method: 'POST',
		body: JSON.stringify({ handle, limit })
	});
}
