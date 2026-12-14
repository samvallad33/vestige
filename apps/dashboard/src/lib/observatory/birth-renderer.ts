import type { ObservatoryEngine, FramePass } from './engine';
import { NodeRenderer } from './node-renderer';
import { buildBirthPlan, type BirthPlan, type TimelineBeat } from './birth-plan';
import { birthParticlesWGSL } from './shaders/birth-particles.wgsl';
import { renderPathWGSL } from './shaders/render-path.wgsl';

const PARTICLE_FLOATS = 16;
const QUAD_VERTS = 6;
const FLASH_START = 330;
const FLASH_END = 359;
const ENGRAVE_START = 360;

export interface BirthRendererOptions {
	engine: ObservatoryEngine;
	nodeRenderer: NodeRenderer;
	seed: string;
}

const BIRTH_HEADER_WGSL = /* wgsl */ `
struct Params {
	frame: f32, loop_phase: f32, node_count: f32, edge_count: f32,
	path_count: f32, pulse: f32, viewport_w: f32, viewport_h: f32,
	brightness: f32, demo_id: f32, time: f32, _pad: f32,
};
struct Camera { view_proj: mat4x4<f32>, right: vec4<f32>, up: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> camera: Camera;
`;

const PARTICLE_RENDER_WGSL = /* wgsl */ `${BIRTH_HEADER_WGSL}
struct BirthParticle {
	start_life: vec4<f32>,
	target_size: vec4<f32>,
	color_phase: vec4<f32>,
	state: vec4<f32>,
};
@group(0) @binding(2) var<storage, read> particles: array<BirthParticle>;

struct VSOut {
	@builtin(position) clip: vec4<f32>,
	@location(0) uv: vec2<f32>,
	@location(1) @interpolate(flat) color: vec3<f32>,
	@location(2) @interpolate(flat) misc: vec4<f32>,
};

const CORNERS = array<vec2<f32>, 6>(
	vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
	vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
	var out: VSOut;
	if (ii >= arrayLength(&particles)) {
		out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
		return out;
	}
	let particle = particles[ii];
	let corner = CORNERS[vi];
	let baseSize = particle.target_size.w;
	let frame = params.frame;
	var flashBoost = 1.0;
	if (frame >= 330.0 && frame <= 359.0) {
		flashBoost = 1.0 + 3.0 * (1.0 - smoothstep(330.0, 345.0, frame)) + 2.0 * smoothstep(345.0, 359.0, frame);
	}
	let halfSize = baseSize * 4.0 * (1.0 + 0.06 * params.pulse) * flashBoost;
	let world = particle.state.xyz + camera.right.xyz * corner.x * halfSize + camera.up.xyz * corner.y * halfSize;
	out.clip = camera.view_proj * vec4<f32>(world, 1.0);
	out.uv = corner;

	let stops = array<vec3<f32>, 4>(
		vec3<f32>(0.91, 1.00, 0.72),
		vec3<f32>(0.16, 0.95, 0.66),
		vec3<f32>(0.13, 0.84, 1.00),
		vec3<f32>(0.91, 1.00, 0.72)
	);
	let f = fract(params.loop_phase + particle.color_phase.w) * 4.0;
	let i = u32(floor(f)) % 4u;
	out.color = mix(stops[i], stops[(i + 1u) % 4u], f - floor(f));
	out.misc = vec4<f32>(baseSize, 0.0, 0.0, particle.state.w);
	return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
	let d = length(in.uv);
	if (d > 1.0) { discard; }
	let intensity = smoothstep(0.25, 0.0, d) * 1.5 + pow(max(1.0 - d, 0.0), 2.0) * 0.6;
	var flash = 0.0;
	if (params.frame >= 330.0 && params.frame <= 359.0) {
		flash = smoothstep(330.0, 345.0, params.frame) * 2.0;
	}
	return vec4<f32>(in.color * (intensity + flash) * params.brightness, 1.0);
}
`;

const HALO_WGSL = /* wgsl */ `${BIRTH_HEADER_WGSL}
struct Node {
	pos_radius: vec4<f32>,
	vel_retention: vec4<f32>,
	color_flags: vec4<f32>,
	demo: vec4<f32>,
};
@group(0) @binding(2) var<storage, read> nodes: array<Node>;

struct VSOut {
	@builtin(position) clip: vec4<f32>,
	@location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
	var out: VSOut;
	let frame = params.frame;
	if (ii >= u32(params.node_count) || frame < 330.0 || frame > 359.0) {
		out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
		return out;
	}
	let node = nodes[ii];
	if ((u32(node.color_flags.w) & 4u) == 0u) {
		out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
		return out;
	}
	let ringRadius = 0.3 + ((frame - 330.0) / 29.0) * 0.5;
	let cornerX = f32(vi) / 3.0 - 1.0;
	let cornerY = f32(vi % 3u) / 1.5 - 1.0;
	let cx = cornerX * ringRadius;
	let cy = cornerY * ringRadius;
	let world = node.pos_radius.xyz + camera.right.xyz * cx + camera.up.xyz * cy;
	out.clip = camera.view_proj * vec4<f32>(world, 1.0);
	out.uv = vec2<f32>(cornerX, cornerY);
	return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
	let d = length(in.uv);
	if (d > 0.7) { discard; }
	let color = vec3<f32>(0.91, 1.00, 0.72) * (1.0 - smoothstep(0.0, 0.7, d)) * 2.0;
	let fadeOut = 1.0 - smoothstep(345.0, 359.0, params.frame);
	return vec4<f32>(color * params.brightness * fadeOut, 1.0);
}
`;

export class BirthRenderer implements FramePass {
	private engine: ObservatoryEngine;
	private nodeRenderer: NodeRenderer;
	private active = false;

	private computePipeline: GPUComputePipeline | null = null;
	private computeBindGroup: GPUBindGroup | null = null;
	private particleBuffer: GPUBuffer | null = null;
	private particleCount = 0;

	private renderPipeline: GPURenderPipeline | null = null;
	private renderBindGroup: GPUBindGroup | null = null;
	private haloPipeline: GPURenderPipeline | null = null;
	private haloBindGroup: GPUBindGroup | null = null;
	private engravePipeline: GPURenderPipeline | null = null;
	private engraveBindGroup: GPUBindGroup | null = null;
	private engraveBuffer: GPUBuffer | null = null;
	private engraveStepCount = 0;

	timeline: TimelineBeat[] = [];
	private birthPlan: BirthPlan | null = null;

	get engraveSteps(): Uint32Array<ArrayBuffer> {
		return (this.birthPlan?.edgeSteps ?? new Uint32Array(0)) as Uint32Array<ArrayBuffer>;
	}

	constructor(opts: BirthRendererOptions) {
		this.engine = opts.engine;
		this.nodeRenderer = opts.nodeRenderer;
		this.engine.addPass(this);
	}

	upload(seed: string): void {
		const device = this.engine.gpuDevice;
		const nodeBuf = this.nodeRenderer.nodeStateBuffer;
		const camBuf = this.nodeRenderer.cameraUniformBuffer;
		const paramsBuf = this.engine.paramsBuffer;
		const graph = this.nodeRenderer.graph;
		if (!device || !nodeBuf || !camBuf || !paramsBuf || !graph) return;

		this.birthPlan = buildBirthPlan(graph, seed);
		this.timeline = this.birthPlan.timeline;
		this.particleCount = this.birthPlan.particles.length / PARTICLE_FLOATS;

		this.particleBuffer?.destroy();
		this.particleBuffer = device.createBuffer({
			label: 'observatory-birth-particles',
			size: this.birthPlan.particles.byteLength,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.particleBuffer, 0, this.birthPlan.particles.buffer as ArrayBuffer);

		this.engraveBuffer?.destroy();
		this.engraveStepCount = this.birthPlan.edgeSteps.length / 4;
		if (this.engraveStepCount > 0) {
			this.engraveBuffer = device.createBuffer({
				label: 'observatory-birth-engrave',
				size: this.birthPlan.edgeSteps.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
			});
			device.queue.writeBuffer(this.engraveBuffer, 0, this.birthPlan.edgeSteps.buffer as ArrayBuffer);
		}

		const csModule = device.createShaderModule({ label: 'observatory-birth-compute', code: birthParticlesWGSL });
		this.computePipeline = device.createComputePipeline({
			label: 'observatory-birth-compute-pipeline',
			layout: 'auto',
			compute: { module: csModule, entryPoint: 'birth_compute' }
		});
		this.computeBindGroup = device.createBindGroup({
			label: 'observatory-birth-compute-bind',
			layout: this.computePipeline.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: paramsBuf } },
				{ binding: 1, resource: { buffer: this.particleBuffer } }
			]
		});

		const render = this.createAdditivePass(device, 'observatory-birth-render', PARTICLE_RENDER_WGSL, [
			paramsBuf, camBuf, this.particleBuffer
		]);
		this.renderPipeline = render.pipeline;
		this.renderBindGroup = render.bindGroup;

		const halo = this.createAdditivePass(device, 'observatory-birth-halo', HALO_WGSL, [
			paramsBuf, camBuf, nodeBuf
		]);
		this.haloPipeline = halo.pipeline;
		this.haloBindGroup = halo.bindGroup;

		if (this.engraveStepCount > 0 && this.engraveBuffer) {
			const engrave = this.createAdditivePass(device, 'observatory-birth-engrave', renderPathWGSL, [
				paramsBuf, camBuf, nodeBuf, this.engraveBuffer
			]);
			this.engravePipeline = engrave.pipeline;
			this.engraveBindGroup = engrave.bindGroup;
		}
	}

	private createAdditivePass(device: GPUDevice, label: string, code: string, buffers: GPUBuffer[]) {
		const module = device.createShaderModule({ label, code });
		const pipeline = device.createRenderPipeline({
			label,
			layout: 'auto',
			vertex: { module, entryPoint: 'vs_main' },
			fragment: {
				module,
				entryPoint: 'fs_main',
				targets: [{
					format: this.engine.sceneFormat,
					blend: {
						color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
						alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
					}
				}]
			},
			primitive: { topology: 'triangle-list' }
		});
		const bindGroup = device.createBindGroup({
			label: `${label}-bind`,
			layout: pipeline.getBindGroupLayout(0),
			entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
		});
		return { pipeline, bindGroup };
	}

	compute(encoder: GPUCommandEncoder): void {
		this.active = this.engine.params[9] === 1;
		if (!this.active || !this.computePipeline || !this.computeBindGroup) return;

		const pass = encoder.beginComputePass({ label: 'observatory-birth-compute' });
		pass.setPipeline(this.computePipeline);
		pass.setBindGroup(0, this.computeBindGroup);
		pass.dispatchWorkgroups(Math.ceil(this.particleCount / 64));
		pass.end();
	}

	render(pass: GPURenderPassEncoder, frame: number): void {
		if (!this.active) return;

		if (this.renderPipeline && this.renderBindGroup && this.particleCount > 0) {
			pass.setPipeline(this.renderPipeline);
			pass.setBindGroup(0, this.renderBindGroup);
			pass.draw(QUAD_VERTS, this.particleCount);
		}
		if (this.haloPipeline && this.haloBindGroup && frame >= FLASH_START && frame <= FLASH_END) {
			pass.setPipeline(this.haloPipeline);
			pass.setBindGroup(0, this.haloBindGroup);
			pass.draw(4, this.nodeRenderer.nodeCountValue);
		}
		if (this.engravePipeline && this.engraveBindGroup && this.engraveStepCount > 0 && frame >= ENGRAVE_START) {
			pass.setPipeline(this.engravePipeline);
			pass.setBindGroup(0, this.engraveBindGroup);
			pass.draw(6, this.engraveStepCount);
		}
	}

	dispose(): void {
		this.particleBuffer?.destroy();
		this.particleBuffer = null;
		this.engraveBuffer?.destroy();
		this.engraveBuffer = null;
		this.computePipeline = null;
		this.computeBindGroup = null;
		this.renderPipeline = null;
		this.renderBindGroup = null;
		this.haloPipeline = null;
		this.haloBindGroup = null;
		this.engravePipeline = null;
		this.engraveBindGroup = null;
	}
}
