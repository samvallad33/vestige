import { describe, expect, it } from 'vitest';
import { ReceiptReplayBuffer, TELEMETRY_FRAME_BYTES } from './receipt-replay';
import {
	RUNTIME_NAMES,
	decodePreToolUseFrame,
	modeToSectorId
} from '$lib/wasm/observatory-bridge';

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

describe('ReceiptReplayBuffer, 24-Runtime Wire Decoder & Sector Routing', () => {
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

	it('decodes full 232-byte OperatorPreToolUsePayload with 24 runtimes, rule_id, receipt_digest, and target_preview', () => {
		expect(RUNTIME_NAMES.length).toBe(25);
		const frame = makeFrame(2, 99n);
		const view = new DataView(frame.buffer);
		const enc = new TextEncoder();

		frame[24] = 4; // Cursor
		frame[25] = 2; // Block
		frame[26] = 1; // VestigeRules
		const toolBytes = enc.encode('Bash');
		frame[27] = toolBytes.length;
		view.setUint32(28, 312, true); // 312 us
		frame.set(toolBytes, 48);
		view.setBigUint64(80, 0x1234_5678_9abc_def0n, true);

		const ruleBytes = enc.encode('OP-004');
		frame.set(ruleBytes, 88);
		const asiBytes = enc.encode('ASI04');
		frame.set(asiBytes, 112);

		// Non-zero 32-byte receipt digest
		for (let i = 0; i < 32; i++) frame[120 + i] = i + 1;

		const previewBytes = enc.encode('git push --force origin main');
		frame[152] = previewBytes.length;
		frame[153] = ruleBytes.length;
		frame[154] = asiBytes.length;
		frame.set(previewBytes, 160);

		const decoded = decodePreToolUseFrame(frame);
		expect(decoded).not.toBeNull();
		expect(decoded?.runtimeName).toBe('Cursor');
		expect(decoded?.verdict).toBe(2);
		expect(decoded?.latencyUs).toBe(312);
		expect(decoded?.toolLabel).toBe('Bash');
		expect(decoded?.ruleId).toBe('OP-004');
		expect(decoded?.owaspAsi).toBe('ASI04');
		expect(decoded?.sessionHashHex).toBe('123456789abcdef0');
		expect(decoded?.targetPreview).toBe('git push --force origin main');
		expect(decoded?.receiptDigest.startsWith('01020304')).toBe(true);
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
