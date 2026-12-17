import { describe, expect, it } from 'vitest';
import {
	enrichBootstrapNode,
	normalizeAgentRuntime,
	smartMiddlePath
} from '$lib/api/vestige-client';
import {
	RUNTIME_NAMES,
	computeLivePreToolUseUids,
	cullCalloutOverlaps,
	decodePassportLifecycleFrame,
	decodePreToolUseFrame,
	modeToSectorId,
	type CalloutPlacementCandidate
} from '$lib/wasm/observatory-bridge';
import { ReceiptReplayBuffer, TELEMETRY_FRAME_BYTES } from './receipt-replay';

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

describe('ReceiptReplayBuffer, Human Engineering Verbs, Wire Decoder & Causal Bus Helpers', () => {
	it('maps wire event kinds to clean human engineering verbs and enforces ring capacity', () => {
		const ring = new ReceiptReplayBuffer(4);
		expect(ring.push(new Uint8Array(12))).toBeNull();
		expect(ring.push(makeFrame(1, 10n))?.kindName).toBe('Memory Hydrated');
		expect(ring.push(makeFrame(2, 11n))?.kindName).toBe('Pre-Execution Check');
		expect(ring.push(makeFrame(3, 12n))?.kindName).toBe('Tool Completed');
		expect(ring.push(makeFrame(4, 13n))?.kindName).toBe('Memory Committed');
		expect(ring.push(makeFrame(5, 14n))?.kindName).toBe('Subagent Passport');

		expect(ring.length).toBe(4);
		expect(ring.at(0)?.seq).toBe(11n);
		expect(ring.at(3)?.seq).toBe(14n);
		expect(ring.sliceUpTo(1).map((f) => f.seq)).toEqual([11n, 12n]);
	});

	it('decodes full 232-byte PreToolUse payload with 24 runtimes, rule_id, receipt_digest, and target_preview', () => {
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

	it('maps all workspace views and legacy route modes to deterministic GPU sector worlds', () => {
		expect(modeToSectorId('CausalBus')).toBe(0);
		expect(modeToSectorId('ExecutionStops')).toBe(1);
		expect(modeToSectorId('Guard')).toBe(1);
		expect(modeToSectorId('Graph')).toBe(2);
		expect(modeToSectorId('Field')).toBe(3);
		expect(modeToSectorId('Trace')).toBe(4);
		expect(modeToSectorId('IntegrityProof')).toBe(5);
		expect(modeToSectorId('Ledger')).toBe(5);
		expect(modeToSectorId('Memories')).toBe(6);
	});

	it('preserves full filename in smartMiddlePath and rejects Strata storage as a coding-agent runtime', () => {
		expect(smartMiddlePath('crates/vestige-telemetry/src/lib.rs', 36)).toBe(
			'crates/vestige-telemetry/src/lib.rs'
		);
		const compressed = smartMiddlePath(
			'crates/vestige-observatory/src/shaders/deep/pipeline/causal_bus.slang',
			34
		);
		expect(compressed.endsWith('causal_bus.slang')).toBe(true);
		expect(compressed.length).toBeLessThanOrEqual(34);

		expect(normalizeAgentRuntime('claude-code')).toBe('Claude Code');
		expect(normalizeAgentRuntime('codex')).toBe('Codex');
		expect(normalizeAgentRuntime('Strata Log')).toBe('');
		expect(normalizeAgentRuntime('Strata Kernel')).toBe('');
		expect(normalizeAgentRuntime('Unknown')).toBe('');
	});

	it('enriches Strata nodes with fileAnchor fallback and culls overlapping 2D callout bounding boxes', () => {
		const enriched = enrichBootstrapNode({
			id: 'mem-1',
			uidLo: 11,
			uidHi: 22,
			label: 'RuntimeKind encodes all 24 coding-agent runtimes',
			content: '# RuntimeKind encodes all 24 coding-agent runtimes\nDetails in crates/vestige-telemetry/src/lib.rs',
			nodeType: 'decision',
			retention: 1,
			storageStrength: 2,
			retrievalStrength: 1,
			tags: ['file:crates/vestige-telemetry/src/lib.rs'],
			source: 'Claude Code',
			createdAt: '2026-12-13T00:00:00Z',
			updatedAt: '2026-12-13T00:00:00Z',
			sealed: true
		});
		expect(enriched.fileAnchor).toBe('crates/vestige-telemetry/src/lib.rs');
		expect(enriched.headline).toBe('RuntimeKind encodes all 24 coding-agent runtimes');

		// Stack 8 candidates on the exact same pixel to prove 2D AABB overlap rejection never collides
		const stacked: CalloutPlacementCandidate[] = Array.from({ length: 8 }, (_, idx) => ({
			key: `c-${idx}`,
			entityKey: `mem:${idx}`,
			gpuIdx: idx,
			column: 0,
			entityKind: 'memory',
			tx: 300,
			ty: 220,
			eyebrow: 'crates/vestige-telemetry/src/lib.rs · Decision · 100%',
			primary: `Architectural decision #${idx}`,
			tone: 'cyan',
			focused: idx === 0,
			suppressed: false,
			priority: 500 - idx * 10
		}));

		const placed = cullCalloutOverlaps(stacked, 1280, 520, 10);
		expect(placed.length).toBeGreaterThan(1);
		for (let i = 0; i < placed.length; i++) {
			for (let j = i + 1; j < placed.length; j++) {
				const a = placed[i];
				const b = placed[j];
				const disjoint =
					a.boxX + a.boxW <= b.boxX ||
					b.boxX + b.boxW <= a.boxX ||
					a.boxY + a.boxH <= b.boxY ||
					b.boxY + b.boxH <= a.boxY;
				expect(disjoint).toBe(true);
			}
		}
	});

	it('decodes PassportLifecycle status_code, parent_branch_id, and non-UTF8 binary ITC bytes as hex without U+FFFD', () => {
		const frame = makeFrame(5, 42n);
		const view = new DataView(frame.buffer);
		frame[24] = 0; // FORK
		view.setUint32(28, 204, true); // status_code at [28..32]
		view.setBigUint64(32, 0xdeadbeefcafebaben, true); // branch_id at [32..40]
		view.setBigUint64(40, 0x0102030405060708n, true); // parent_branch_id at [40..48]
		for (let i = 0; i < 32; i++) {
			frame[48 + i] = (0xff - i * 3) & 0xff; // non-UTF8 binary ITC clock bytes at [48..80]
		}
		const decoded = decodePassportLifecycleFrame(frame);
		expect(decoded).not.toBeNull();
		expect(decoded?.tag).toBe('FORK');
		expect(decoded?.statusCode).toBe(204);
		expect(decoded?.branchId).toBe(0xdeadbeefcafebaben);
		expect(decoded?.parentBranchId).toBe(0x0102030405060708n);
		expect(decoded?.itcHex).toHaveLength(64);
		expect(decoded?.itcHex.startsWith('fffcf9f6')).toBe(true);
		expect(decoded?.itcHex.includes('\uFFFD')).toBe(false);

		const preFrame = makeFrame(2, 7n);
		preFrame[24] = 1;
		const uids = computeLivePreToolUseUids(preFrame);
		expect(uids.agentUid.uidLo | uids.agentUid.uidHi).not.toBe(0);
		expect(uids.gateUid.uidLo | uids.gateUid.uidHi).not.toBe(0);
	});
});
