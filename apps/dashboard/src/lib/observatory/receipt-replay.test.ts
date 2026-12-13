import { describe, expect, it } from 'vitest';
import { ReceiptReplayBuffer, TELEMETRY_FRAME_BYTES } from './receipt-replay';
import { modeToSectorId } from '$lib/wasm/observatory-bridge';

function makeFrame(kind: number, seq: bigint): Uint8Array {
	const buf = new Uint8Array(TELEMETRY_FRAME_BYTES);
	const view = new DataView(buf.buffer);
	buf[0] = 0x56; // V
	buf[1] = 0x45; // E
	buf[2] = 0x53; // S
	buf[3] = 0x54; // T
	buf[4] = 1;
	buf[5] = kind;
	view.setBigUint64(8, seq, true);
	view.setBigUint64(16, 1_700_000_000_000n + seq, true);
	return buf;
}

describe('ReceiptReplayBuffer & Sector Routing', () => {
	it('records valid 256-byte VEST frames and enforces ring capacity', () => {
		const ring = new ReceiptReplayBuffer(3);
		expect(ring.push(new Uint8Array(12))).toBeNull();
		expect(ring.push(makeFrame(1, 10n))?.kindName).toBe('RsbHydration');
		expect(ring.push(makeFrame(2, 11n))?.kindName).toBe('OperatorPreToolUse');
		expect(ring.push(makeFrame(4, 12n))?.kindName).toBe('StrataCommit');
		expect(ring.push(makeFrame(5, 13n))?.kindName).toBe('PassportLifecycle');

		expect(ring.length).toBe(3);
		expect(ring.at(0)?.seq).toBe(11n);
		expect(ring.at(2)?.seq).toBe(13n);
		expect(ring.sliceUpTo(1).map((f) => f.seq)).toEqual([11n, 12n]);
	});

	it('maps all observatory routes to deterministic 3D GPU sector worlds', () => {
		expect(modeToSectorId('Palace')).toBe(0);
		expect(modeToSectorId('Guard')).toBe(1);
		expect(modeToSectorId('Graph')).toBe(2);
		expect(modeToSectorId('Field')).toBe(3);
		expect(modeToSectorId('Trace')).toBe(4);
		expect(modeToSectorId('Ledger')).toBe(5);
		expect(modeToSectorId('Memories')).toBe(6);
	});
});
