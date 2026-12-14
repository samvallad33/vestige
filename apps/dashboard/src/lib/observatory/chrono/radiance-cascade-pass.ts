import type { FramePass, ObservatoryEngine } from '$lib/observatory/engine';
import type { NodeRenderer } from '$lib/observatory/node-renderer';

const MAX_EMITTERS = 64;
const EMITTER_FLOATS = 12;
const CONFIG_BYTES = 32;
const CONFIG_SLOTS = 4;
const CONFIG_STRIDE = 256;
const LIGHT_FORMAT: GPUTextureFormat = 'rgba8unorm';
const MAX_FIELD_PIXELS = 96_000;
const IDLE_COMPUTE_INTERVAL = 5;

export type FossilLightQuality = 'half-res-transport' | 'disabled';

type Resources = {
	width: number;
	height: number;
	emitterBuffer: GPUBuffer;
	sourceIndexBuffer: GPUBuffer;
	configBuffer: GPUBuffer;
	fieldA: GPUTexture;
	fieldB: GPUTexture;
	seedBindGroup: GPUBindGroup;
	propagateABindGroup: GPUBindGroup;
	propagateBBindGroup: GPUBindGroup;
	compositeBindGroup: GPUBindGroup;
	projectionBindGroup: GPUBindGroup;
	nodeBuffer: GPUBuffer;
	cameraBuffer: GPUBuffer;
};

const FOSSIL_LIGHT_WGSL = /* wgsl */ `
struct CascadeConfig {
	resolution: vec2u,
	emitter_count: u32,
	step_pixels: u32,
	exposure: f32,
	enabled: f32,
	_padding: vec2f,
};

struct Emitter {
	position_radius: vec4f,
	color_energy: vec4f,
	flags: vec4f,
};

struct NodeState {
	pos_radius: vec4f,
	vel_retention: vec4f,
	color_flags: vec4f,
	demo: vec4f,
};

struct Camera {
	view_proj: mat4x4f,
	right: vec4f,
	up: vec4f,
};

@group(0) @binding(0) var<uniform> cascade: CascadeConfig;
@group(0) @binding(1) var<storage, read> emitters: array<Emitter>;
@group(0) @binding(2) var light_out: texture_storage_2d<rgba8unorm, write>;

const MAX_EMITTERS = ${MAX_EMITTERS}u;

fn fossil_tone(raw: vec3f, retention: f32) -> vec3f {
	let physical = mix(vec3f(0.62, 0.28, 0.10), vec3f(0.28, 0.68, 0.48), smoothstep(0.14, 0.90, retention));
	let c = clamp(raw, vec3f(0.0), vec3f(1.0));
	return mix(physical, vec3f(c.r, max(c.g, c.b * 0.70), min(c.b, c.g + 0.08)), 0.16);
}

@group(3) @binding(0) var<uniform> project_config: CascadeConfig;
@group(3) @binding(1) var<storage, read> source_indices: array<u32>;
@group(3) @binding(2) var<storage, read> nodes: array<NodeState>;
@group(3) @binding(3) var<uniform> camera: Camera;
@group(3) @binding(4) var<storage, read_write> projected_emitters: array<Emitter>;

@compute @workgroup_size(64)
fn cs_project_sources(@builtin(global_invocation_id) gid: vec3u) {
	let i = gid.x;
	if (i >= project_config.emitter_count) { return; }
	var out = Emitter(vec4f(0.5, 0.5, 0.012, 0.0), vec4f(0.0), vec4f(1.0, 0.0, 0.0, 0.0));
	let source_index = source_indices[i];
	if (source_index < arrayLength(&nodes)) {
		let node = nodes[source_index];
		let clip = camera.view_proj * vec4f(node.pos_radius.xyz, 1.0);
		let retention = clamp(node.vel_retention.w, 0.0, 1.0);
		let uv = clip.xy / max(clip.w, 0.0001) * vec2f(0.5, -0.5) + vec2f(0.5);
		let in_view = clip.w > 0.0001 && all(uv >= vec2f(-0.08)) && all(uv <= vec2f(1.08));
		let suppressed = (u32(round(node.color_flags.w)) & 2u) != 0u;
		let projected_radius = clamp(node.pos_radius.w * 0.012 / max(abs(clip.w), 0.01), 0.008, 0.055);
		if (in_view && retention > 0.0005) {
			out.position_radius = vec4f(uv, projected_radius, 0.0);
			out.color_energy = vec4f(fossil_tone(node.color_flags.rgb, retention), retention);
			out.flags = vec4f(select(0.0, 1.0, suppressed), 0.0, 0.0, 0.0);
		}
	}
	projected_emitters[i] = out;
}

@compute @workgroup_size(8, 8)
fn cs_seed(@builtin(global_invocation_id) gid: vec3u) {
	let pixel = gid.xy;
	if (pixel.x >= cascade.resolution.x || pixel.y >= cascade.resolution.y) { return; }
	let uv = (vec2f(pixel) + vec2f(0.5)) / vec2f(cascade.resolution);
	var radiance = vec3f(0.0);
	for (var i = 0u; i < MAX_EMITTERS; i = i + 1u) {
		if (i >= cascade.emitter_count) { break; }
		let source = emitters[i];
		let delta = uv - source.position_radius.xy;
		let radius = max(source.position_radius.z, 0.008);
		let falloff = exp(-dot(delta, delta) / (radius * radius * 1.72));
		let visible = source.color_energy.w * (1.0 - clamp(source.flags.x, 0.0, 1.0));
		radiance += source.color_energy.rgb * visible * falloff;
	}
	textureStore(light_out, vec2i(pixel), vec4f(clamp(radiance, vec3f(0.0), vec3f(1.0)), 1.0));
}

@group(1) @binding(0) var<uniform> transport: CascadeConfig;
@group(1) @binding(1) var light_in: texture_2d<f32>;
@group(1) @binding(2) var transported_out: texture_storage_2d<rgba8unorm, write>;

const DIRECTIONS = array<vec2i, 8>(
	vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
	vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1)
);

@compute @workgroup_size(8, 8)
fn cs_transport(@builtin(global_invocation_id) gid: vec3u) {
	let pixel_u = gid.xy;
	if (pixel_u.x >= transport.resolution.x || pixel_u.y >= transport.resolution.y) { return; }
	let pixel = vec2i(pixel_u);
	let hi = vec2i(transport.resolution) - vec2i(1);
	var radiance = textureLoad(light_in, pixel, 0).rgb * 0.52;
	let step = i32(max(transport.step_pixels, 1u));
	for (var i = 0u; i < 8u; i = i + 1u) {
		radiance += textureLoad(light_in, clamp(pixel + DIRECTIONS[i] * step, vec2i(0), hi), 0).rgb * 0.06;
	}
	textureStore(transported_out, pixel, vec4f(clamp(radiance, vec3f(0.0), vec3f(1.0)), 1.0));
}

@group(2) @binding(0) var<uniform> composite: CascadeConfig;
@group(2) @binding(1) var light_field: texture_2d<f32>;

struct CompositeOut {
	@builtin(position) clip: vec4f,
	@location(0) uv: vec2f,
};

@vertex
fn vs_composite(@builtin(vertex_index) vertex_index: u32) -> CompositeOut {
	let quad = array<vec2f, 6>(
		vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
		vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
	);
	let position = quad[vertex_index];
	return CompositeOut(vec4f(position, 0.0, 1.0), position * vec2f(0.5, -0.5) + vec2f(0.5));
}

fn sample_field(uv: vec2f) -> vec3f {
	let p = uv * vec2f(composite.resolution) - vec2f(0.5);
	let base = vec2i(floor(p));
	let fraction = fract(p);
	let hi = vec2i(composite.resolution) - vec2i(1);
	let a = textureLoad(light_field, clamp(base, vec2i(0), hi), 0).rgb;
	let b = textureLoad(light_field, clamp(base + vec2i(1, 0), vec2i(0), hi), 0).rgb;
	let c = textureLoad(light_field, clamp(base + vec2i(0, 1), vec2i(0), hi), 0).rgb;
	let d = textureLoad(light_field, clamp(base + vec2i(1, 1), vec2i(0), hi), 0).rgb;
	return mix(mix(a, b, fraction.x), mix(c, d, fraction.x), fraction.y);
}

@fragment
fn fs_composite(in: CompositeOut) -> @location(0) vec4f {
	let radiance = sample_field(in.uv);
	let luminance = dot(radiance, vec3f(0.2126, 0.7152, 0.0722));
	let signal = smoothstep(0.012, 0.18, luminance) * composite.enabled;
	let vignette = 1.0 - 0.22 * dot(in.uv - vec2f(0.5), in.uv - vec2f(0.5));
	return vec4f(radiance * composite.exposure * max(vignette, 0.72), signal * 0.54);
}
`;

export class FossilLightTransportPass implements FramePass {
	private readonly engine: ObservatoryEngine;
	private readonly renderer: NodeRenderer;
	private readonly sourceIndices: Uint32Array;
	private resources: Resources | null = null;
	private projectionPipeline: GPUComputePipeline | null = null;
	private seedPipeline: GPUComputePipeline | null = null;
	private transportPipeline: GPUComputePipeline | null = null;
	private compositePipeline: GPURenderPipeline | null = null;
	private projectionLayout: GPUBindGroupLayout | null = null;
	private seedLayout: GPUBindGroupLayout | null = null;
	private transportLayout: GPUBindGroupLayout | null = null;
	private compositeLayout: GPUBindGroupLayout | null = null;
	private readonly emitterCount: number;
	private active = false;
	private dirty = true;
	private lastComputedFrame = -IDLE_COMPUTE_INTERVAL;
	private disposed = false;
	private disabledReason: string | null = null;
	private exposure = 0.42;
	private readonly configBytes = new ArrayBuffer(CONFIG_BYTES);
	private readonly configUints = new Uint32Array(this.configBytes);
	private readonly configFloats = new Float32Array(this.configBytes);

	constructor(engine: ObservatoryEngine, renderer: NodeRenderer, sourceIndices: Uint32Array) {
		this.engine = engine;
		this.renderer = renderer;
		const unique = [...new Set([...sourceIndices].filter((i) => Number.isFinite(i) && i >= 0))]
			.sort((a, b) => a - b)
			.slice(0, MAX_EMITTERS);
		this.sourceIndices = new Uint32Array(unique);
		this.emitterCount = this.sourceIndices.length;
	}

	get quality(): FossilLightQuality {
		return this.disabledReason === null ? 'half-res-transport' : 'disabled';
	}

	get fallbackReason(): string | null {
		return this.disabledReason;
	}

	setScrubbing(active: boolean): void {
		this.active = active;
		this.dirty = true;
		this.engine.requestRender();
	}

	setExposure(exposure: number): void {
		this.exposure = Math.max(0, Math.min(0.72, Number.isFinite(exposure) ? exposure : 0.42));
		this.dirty = true;
		this.engine.requestRender();
	}

	targetFrameRate(): number {
		return this.active ? 60 : 10;
	}

	compute(encoder: GPUCommandEncoder, frame = 0): void {
		if (this.disposed || this.disabledReason !== null || this.emitterCount === 0) return;
		const device = this.engine.gpuDevice;
		const sources = this.renderer.getFossilLightSources();
		const dimensions = this.fieldDimensions();
		if (!device || !this.engine.paramsBuffer || !sources || !dimensions) return;

		const elapsed = frame - this.lastComputedFrame;
		if (!this.active && !this.dirty && elapsed >= 0 && elapsed < IDLE_COMPUTE_INTERVAL) return;

		try {
			this.ensurePipelines(device);
			this.ensureResources(device, dimensions.width, dimensions.height, sources);
		} catch {
			this.destroyResources();
			this.disabledReason = 'GPU light field unavailable on this adapter';
			this.engine.requestRender();
			return;
		}
		if (!this.resources || !this.projectionPipeline || !this.seedPipeline || !this.transportPipeline) return;

		this.writeConfig(device, 0, this.resources.width, this.resources.height, 0);
		const workgroupsX = Math.ceil(this.resources.width / 8);
		const workgroupsY = Math.ceil(this.resources.height / 8);
		const compute = encoder.beginComputePass({ label: 'fossil-light-half-res-transport' });
		compute.setPipeline(this.projectionPipeline);
		compute.setBindGroup(3, this.resources.projectionBindGroup, [0]);
		compute.dispatchWorkgroups(Math.ceil(this.emitterCount / 64));
		compute.setPipeline(this.seedPipeline);
		compute.setBindGroup(0, this.resources.seedBindGroup, [0]);
		compute.dispatchWorkgroups(workgroupsX, workgroupsY);

		for (const [slot, step, bindGroup] of [
			[1, 4, this.resources.propagateABindGroup],
			[2, 13, this.resources.propagateBBindGroup],
			[3, 37, this.resources.propagateABindGroup]
		] as const) {
			this.writeConfig(device, slot, this.resources.width, this.resources.height, step);
			compute.setPipeline(this.transportPipeline);
			compute.setBindGroup(1, bindGroup, [slot * CONFIG_STRIDE]);
			compute.dispatchWorkgroups(workgroupsX, workgroupsY);
		}
		compute.end();
		this.dirty = false;
		this.lastComputedFrame = frame;
	}

	render(pass: GPURenderPassEncoder): void {
		if (this.disabledReason !== null || !this.resources || !this.compositePipeline || this.emitterCount === 0) return;
		pass.setPipeline(this.compositePipeline);
		pass.setBindGroup(2, this.resources.compositeBindGroup, [3 * CONFIG_STRIDE]);
		pass.draw(6);
	}

	dispose(): void {
		if (this.disposed) return;
		this.disposed = true;
		this.destroyResources();
		this.projectionPipeline = null;
		this.seedPipeline = null;
		this.transportPipeline = null;
		this.compositePipeline = null;
		this.seedLayout = null;
		this.projectionLayout = null;
		this.transportLayout = null;
		this.compositeLayout = null;
	}

	private fieldDimensions(): { width: number; height: number } | null {
		const vw = Math.floor(this.engine.params[6]);
		const vh = Math.floor(this.engine.params[7]);
		if (vw < 2 || vh < 2) return null;
		const halfScale = 0.5 * Math.min(1, Math.sqrt(MAX_FIELD_PIXELS / Math.max(1, vw * vh * 0.25)));
		return { width: Math.max(1, Math.floor(vw * halfScale)), height: Math.max(1, Math.floor(vh * halfScale)) };
	}

	private ensurePipelines(device: GPUDevice): void {
		if (this.projectionPipeline && this.seedPipeline && this.transportPipeline && this.compositePipeline) return;
		const module = device.createShaderModule({ label: 'fossil-light-radiance-cascade-wgsl', code: FOSSIL_LIGHT_WGSL });
		const emptyLayout = device.createBindGroupLayout({ label: 'fossil-light-empty-layout', entries: [] });
		const dynUniform = (visibility: GPUShaderStageFlags): GPUBindGroupLayoutEntry => ({
			binding: 0,
			visibility,
			buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: CONFIG_BYTES }
		});
		this.projectionLayout = device.createBindGroupLayout({
			label: 'fossil-light-source-projection-layout',
			entries: [
				dynUniform(GPUShaderStage.COMPUTE),
				{ binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
				{ binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
				{ binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
				{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
			]
		});
		this.seedLayout = device.createBindGroupLayout({
			label: 'fossil-light-seed-layout',
			entries: [
				dynUniform(GPUShaderStage.COMPUTE),
				{ binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
				{ binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: LIGHT_FORMAT } }
			]
		});
		this.transportLayout = device.createBindGroupLayout({
			label: 'fossil-light-transport-layout',
			entries: [
				dynUniform(GPUShaderStage.COMPUTE),
				{ binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
				{ binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: LIGHT_FORMAT } }
			]
		});
		this.compositeLayout = device.createBindGroupLayout({
			label: 'fossil-light-composite-layout',
			entries: [
				dynUniform(GPUShaderStage.FRAGMENT),
				{ binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } }
			]
		});
		const csPipe = (label: string, entryPoint: string, bindGroupLayouts: GPUBindGroupLayout[]) =>
			device.createComputePipeline({
				label,
				layout: device.createPipelineLayout({ label: `${label}-pipeline-layout`, bindGroupLayouts }),
				compute: { module, entryPoint }
			});
		this.seedPipeline = csPipe('fossil-light-seed', 'cs_seed', [this.seedLayout]);
		this.projectionPipeline = csPipe('fossil-light-source-projection', 'cs_project_sources', [
			emptyLayout, emptyLayout, emptyLayout, this.projectionLayout
		]);
		this.transportPipeline = csPipe('fossil-light-transport', 'cs_transport', [emptyLayout, this.transportLayout]);
		this.compositePipeline = device.createRenderPipeline({
			label: 'fossil-light-composite',
			layout: device.createPipelineLayout({
				label: 'fossil-light-composite-pipeline-layout',
				bindGroupLayouts: [emptyLayout, emptyLayout, this.compositeLayout]
			}),
			vertex: { module, entryPoint: 'vs_composite' },
			fragment: {
				module,
				entryPoint: 'fs_composite',
				targets: [{
					format: this.engine.sceneFormat,
					blend: {
						color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
						alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
					}
				}]
			}
		});
	}

	private ensureResources(
		device: GPUDevice,
		width: number,
		height: number,
		sources: { nodeBuffer: GPUBuffer; cameraBuffer: GPUBuffer; nodeCount: number }
	): void {
		if (
			this.resources?.width === width &&
			this.resources.height === height &&
			this.resources.nodeBuffer === sources.nodeBuffer &&
			this.resources.cameraBuffer === sources.cameraBuffer
		) return;
		this.destroyResources();
		if (!this.projectionLayout || !this.seedLayout || !this.transportLayout || !this.compositeLayout) return;

		const emitterBuffer = device.createBuffer({
			label: 'fossil-light-projected-memory-emitters',
			size: MAX_EMITTERS * EMITTER_FLOATS * Float32Array.BYTES_PER_ELEMENT,
			usage: GPUBufferUsage.STORAGE
		});
		const sourceIndexBuffer = device.createBuffer({
			label: 'fossil-light-source-indices',
			size: Math.max(4, this.sourceIndices.byteLength),
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(sourceIndexBuffer, 0, this.sourceIndices.buffer as ArrayBuffer, this.sourceIndices.byteOffset, this.sourceIndices.byteLength);
		const configBuffer = device.createBuffer({
			label: 'fossil-light-cascade-config',
			size: CONFIG_STRIDE * CONFIG_SLOTS,
			usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
		});
		const createField = (label: string) =>
			device.createTexture({
				label,
				size: [width, height],
				format: LIGHT_FORMAT,
				usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING
			});
		const fieldA = createField('fossil-light-field-a');
		const fieldB = createField('fossil-light-field-b');
		const aView = fieldA.createView();
		const bView = fieldB.createView();
		const cfgEntry = { binding: 0, resource: { buffer: configBuffer, size: CONFIG_BYTES } };
		const transportLayout = this.transportLayout;
		const propGroup = (label: string, src: GPUTextureView, dst: GPUTextureView) =>
			device.createBindGroup({
				label,
				layout: transportLayout,
				entries: [cfgEntry, { binding: 1, resource: src }, { binding: 2, resource: dst }]
			});

		this.resources = {
			width,
			height,
			emitterBuffer,
			sourceIndexBuffer,
			configBuffer,
			fieldA,
			fieldB,
			seedBindGroup: device.createBindGroup({
				label: 'fossil-light-seed-bind-group',
				layout: this.seedLayout,
				entries: [cfgEntry, { binding: 1, resource: { buffer: emitterBuffer } }, { binding: 2, resource: aView }]
			}),
			propagateABindGroup: propGroup('fossil-light-transport-a-to-b', aView, bView),
			propagateBBindGroup: propGroup('fossil-light-transport-b-to-a', bView, aView),
			projectionBindGroup: device.createBindGroup({
				label: 'fossil-light-source-projection-bind-group',
				layout: this.projectionLayout,
				entries: [
					cfgEntry,
					{ binding: 1, resource: { buffer: sourceIndexBuffer } },
					{ binding: 2, resource: { buffer: sources.nodeBuffer } },
					{ binding: 3, resource: { buffer: sources.cameraBuffer } },
					{ binding: 4, resource: { buffer: emitterBuffer } }
				]
			}),
			compositeBindGroup: device.createBindGroup({
				label: 'fossil-light-composite-bind-group',
				layout: this.compositeLayout,
				entries: [cfgEntry, { binding: 1, resource: bView }]
			}),
			nodeBuffer: sources.nodeBuffer,
			cameraBuffer: sources.cameraBuffer
		};
		this.dirty = true;
	}

	private writeConfig(device: GPUDevice, slot: number, width: number, height: number, stepPixels: number): void {
		if (!this.resources) return;
		this.configUints[0] = width;
		this.configUints[1] = height;
		this.configUints[2] = this.emitterCount;
		this.configUints[3] = stepPixels;
		this.configFloats[4] = this.exposure;
		this.configFloats[5] = 1;
		device.queue.writeBuffer(this.resources.configBuffer, slot * CONFIG_STRIDE, this.configBytes);
	}

	private destroyResources(): void {
		this.resources?.emitterBuffer.destroy();
		this.resources?.sourceIndexBuffer.destroy();
		this.resources?.configBuffer.destroy();
		this.resources?.fieldA.destroy();
		this.resources?.fieldB.destroy();
		this.resources = null;
	}
}
