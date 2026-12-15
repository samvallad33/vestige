// AudioWorkletProcessor hosting zero-allocation no_std `vestige_audio.wasm`
// Reads VoiceTrigger structs from a SharedArrayBuffer SPSC ring (or fallback port).

class VestigeAudioWorklet extends AudioWorkletProcessor {
	constructor(options) {
		super();
		this.ready = false;
		this.wasm = null;
		this.outLPtr = 0;
		this.outRPtr = 0;
		this.sabCtrl = null;
		this.sabData = null;

		const { wasmBytes, sabControl, sabPayload } = options.processorOptions || {};
		if (sabControl && sabPayload) {
			this.sabCtrl = new Int32Array(sabControl);
			this.sabData = new Float32Array(sabPayload);
		}

		this.port.onmessage = (ev) => {
			const msg = ev.data;
			if (msg && msg.type === 'trigger' && this.ready && this.wasm) {
				this.wasm.vestige_audio_push_trigger(
					msg.voiceKind >>> 0,
					msg.azimuth || 0,
					msg.elevation || 0,
					msg.distance || 1,
					msg.paramA ?? 0.5,
					msg.paramB || 0
				);
			}
		};

		if (wasmBytes) {
			WebAssembly.instantiate(wasmBytes, {}).then(({ instance }) => {
				this.wasm = instance.exports;
				this.wasm.vestige_audio_init(sampleRate);
				// Reserve 2x 128-float scratch slices near top of linear memory
				const memBytes = this.wasm.memory.buffer.byteLength;
				this.outLPtr = memBytes - 2048;
				this.outRPtr = memBytes - 1024;
				this.ready = true;
			});
		}
	}

	drainSabRing() {
		if (!this.sabCtrl || !this.sabData || !this.wasm) return;
		const cap = 64;
		let tail = Atomics.load(this.sabCtrl, 1);
		const head = Atomics.load(this.sabCtrl, 0);
		while (tail !== head) {
			const off = tail * 6;
			this.wasm.vestige_audio_push_trigger(
				this.sabData[off] >>> 0,
				this.sabData[off + 1],
				this.sabData[off + 2],
				this.sabData[off + 3],
				this.sabData[off + 4],
				this.sabData[off + 5]
			);
			tail = (tail + 1) % cap;
			Atomics.store(this.sabCtrl, 1, tail);
		}
	}

	process(_inputs, outputs) {
		const output = outputs[0];
		if (!this.ready || !this.wasm || !output || output.length < 2) {
			return true;
		}
		this.drainSabRing();
		const frames = Math.min(output[0].length, 128);
		this.wasm.vestige_audio_process(this.outLPtr, this.outRPtr, frames);
		const mem = new Float32Array(this.wasm.memory.buffer);
		output[0].set(mem.subarray(this.outLPtr >> 2, (this.outLPtr >> 2) + frames));
		output[1].set(mem.subarray(this.outRPtr >> 2, (this.outRPtr >> 2) + frames));
		return true;
	}
}

registerProcessor('vestige-audio-worklet', VestigeAudioWorklet);
