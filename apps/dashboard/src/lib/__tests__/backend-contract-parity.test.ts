import { describe, it, expect, vi, afterEach } from 'vitest';
import { api } from '../stores/api';
import { EVENT_TYPE_COLORS } from '../types';

const BACKEND_WS_EVENTS = [
	'MemoryCreated',
	'MemoryUpdated',
	'MemoryDeleted',
	'MemoryPromoted',
	'MemoryDemoted',
	'MemorySuppressed',
	'MemoryUnsuppressed',
	'Rac1CascadeSwept',
	'SearchPerformed',
	'DeepReferenceCompleted',
	'HookVerdictRecorded',
	'DreamStarted',
	'DreamProgress',
	'DreamCompleted',
	'ConsolidationStarted',
	'ConsolidationCompleted',
	'RetentionDecayed',
	'ConnectionDiscovered',
	'ActivationSpread',
	'ImportanceScored',
	'Heartbeat',
	'BackfillFired',
	'TraceEvent',
	'MemoryPrOpened',
	'MemoryPrDecided',
	'MemoryShown',
	'EventsDropped'
] as const;

describe('dashboard backend contract parity', () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it('URL-encodes reserved characters in memory IDs across all mutation and lookup endpoints', async () => {
		const seenUrls: string[] = [];
		vi.stubGlobal(
			'fetch',
			vi.fn(async (input: RequestInfo | URL) => {
				seenUrls.push(String(input));
				return new Response(JSON.stringify({ ok: true, deleted: true }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			})
		);

		const trickyId = 'mem/alpha?beta=1#gamma%25';
		const encoded = encodeURIComponent(trickyId);

		await api.memories.get(trickyId);
		await api.memories.delete(trickyId);
		await api.memories.promote(trickyId);
		await api.memories.demote(trickyId);
		await api.memories.suppress(trickyId, 'stale');
		await api.memories.unsuppress(trickyId);

		expect(seenUrls).toEqual([
			`/api/memories/${encoded}`,
			`/api/memories/${encoded}`,
			`/api/memories/${encoded}/promote`,
			`/api/memories/${encoded}/demote`,
			`/api/memories/${encoded}/suppress`,
			`/api/memories/${encoded}/unsuppress`
		]);
	});

	it('defines a hex color for every WsEvent variant emitted by vestige-mcp', () => {
		for (const variant of BACKEND_WS_EVENTS) {
			expect(EVENT_TYPE_COLORS[variant]).toMatch(/^#[0-9A-Fa-f]{6}$/);
		}
	});
});
