import { describe, it, expect, vi, afterEach } from 'vitest';
import {
	fetchMemoryDetail,
	suppressStrataMemory,
	fetchOperatorStops,
	fetchObservatoryBootstrap,
	verifyStrataLog,
	fetchContradictions
} from '../api/vestige-client';

describe('dashboard backend contract parity', () => {
	afterEach(() => {
		vi.restoreAllMocks();
		vi.unstubAllGlobals();
	});

	it('URL-encodes reserved characters in memory IDs across lookup and suppress fallback endpoints', async () => {
		const calls: Array<{ url: string; method: string; body: string | null }> = [];
		vi.stubGlobal(
			'fetch',
			vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
				const url = String(input);
				const method = init?.method ?? 'GET';
				const body = typeof init?.body === 'string' ? init.body : null;
				calls.push({ url, method, body });
				if (url === '/api/mcp/suppress' && calls.filter((c) => c.url === '/api/mcp/suppress').length === 2) {
					return new Response('mcp suppress unavailable', { status: 500 });
				}
				return new Response(JSON.stringify({ ok: true, suppressed: true, id: 'mem-1' }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			})
		);

		const trickyId = 'mem/alpha?beta=1#gamma%25';
		const encoded = encodeURIComponent(trickyId);

		await fetchMemoryDetail(trickyId);
		const mcpRes = await suppressStrataMemory(trickyId, 'stale');
		const fallbackRes = await suppressStrataMemory(trickyId, 'fallback-reason');

		expect(mcpRes).toEqual({ suppressed: true, id: trickyId });
		expect(fallbackRes).toEqual({ suppressed: true, id: 'mem-1' });
		expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
			`GET /api/memories/${encoded}`,
			'POST /api/mcp/suppress',
			'POST /api/mcp/suppress',
			`POST /api/memories/${encoded}/suppress`
		]);
		expect(calls[1].body).toBe(JSON.stringify({ id: trickyId, reason: 'stale' }));
		expect(calls[3].body).toBe(JSON.stringify({ reason: 'fallback-reason' }));
	});

	it('requests live Observatory bootstrap, verify, stops, and contradictions endpoints', async () => {
		const seenUrls: string[] = [];
		vi.stubGlobal(
			'fetch',
			vi.fn(async (input: RequestInfo | URL) => {
				seenUrls.push(String(input));
				return new Response(JSON.stringify({ ok: true, items: [], contradictions: [] }), {
					status: 200,
					headers: { 'Content-Type': 'application/json' }
				});
			})
		);

		await fetchObservatoryBootstrap();
		await verifyStrataLog();
		await fetchOperatorStops(40);
		await fetchContradictions();

		expect(seenUrls).toEqual([
			'/api/observatory/bootstrap',
			'/api/strata/verify',
			'/api/stops?limit=40',
			'/api/contradictions'
		]);
		expect(seenUrls).toHaveLength(4);
	});
});
