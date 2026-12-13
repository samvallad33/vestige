/**
 * Black-box telemetry frame recorder & millisecond-accurate scrubber.
 * Persists raw 256-byte `#[repr(C)]` `TelemetryFrame`s from `/ws` so any live
 * session can be scrubbed backward frame-by-frame to the exact millisecond
 * `Operator` blocked a command or `RSB` surfaced a memory.
 */

export const TELEMETRY_FRAME_BYTES = 256;

export const EVENT_KIND_NAMES: Record<number, string> = {
	1: 'RsbHydration',
	2: 'OperatorPreToolUse',
	3: 'OperatorPostToolUse',
	4: 'StrataCommit',
	5: 'PassportLifecycle',
	6: 'EventsDropped',
	7: 'Heartbeat'
};

export interface RecordedTelemetryFrame {
	seq: bigint;
	timestampUs: bigint;
	kind: number;
	kindName: string;
	bytes: Uint8Array;
}

export class ReceiptReplayBuffer {
	private readonly capacity: number;
	private frames: RecordedTelemetryFrame[] = [];

	constructor(capacity = 2048) {
		this.capacity = capacity;
	}

	/** Validate 4-byte `VEST` magic + version 1 and append a 256-byte binary frame. */
	push(raw: Uint8Array): RecordedTelemetryFrame | null {
		if (raw.byteLength !== TELEMETRY_FRAME_BYTES) return null;
		// Check magic "VEST" (0x56, 0x45, 0x53, 0x54) and version 1
		if (
			raw[0] !== 0x56 ||
			raw[1] !== 0x45 ||
			raw[2] !== 0x53 ||
			raw[3] !== 0x54 ||
			raw[4] !== 1
		) {
			return null;
		}
		const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
		const kind = view.getUint8(5);
		const seq = view.getBigUint64(8, true);
		const timestampUs = view.getBigUint64(16, true);
		const copy = new Uint8Array(TELEMETRY_FRAME_BYTES);
		copy.set(raw);

		const entry: RecordedTelemetryFrame = {
			seq,
			timestampUs,
			kind,
			kindName: EVENT_KIND_NAMES[kind] ?? 'Unknown',
			bytes: copy
		};
		if (this.frames.length >= this.capacity) {
			this.frames.shift();
		}
		this.frames.push(entry);
		return entry;
	}

	get length(): number {
		return this.frames.length;
	}

	at(index: number): RecordedTelemetryFrame | undefined {
		return this.frames[index];
	}

	sliceUpTo(index: number): RecordedTelemetryFrame[] {
		const end = Math.max(0, Math.min(index + 1, this.frames.length));
		return this.frames.slice(0, end);
	}

	clear(): void {
		this.frames = [];
	}
}
