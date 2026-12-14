import type { GraphResponse } from '$types';
import type { ObservatoryEngine, FramePass } from './engine';
import { DemoClock } from './demo-clock';
import { IDENTITY_RIG, orbitWithRig, type CameraRigState } from './camera-rig';
import { buildObservatoryGraph, buildNodeStateArray, buildEdgeIndexArray } from './graph-upload';
import { FLOATS_PER_NODE, NODE_LANE, UINTS_PER_PATHSTEP, type ObservatoryGraph, type ObservatoryEdge } from './types';
import { renderNodesWGSL } from './shaders/render-nodes.wgsl';
import { simulateWGSL } from './shaders/simulate.wgsl';
import { renderPathWGSL } from './shaders/render-path.wgsl';
import { renderEdgesWGSL } from './shaders/render-edges.wgsl';
import { buildRecallPath, type PathStepMeta } from './path-builder';

const CAMERA_FLOATS = 24;
const ORBIT_DISTANCE = 300;
const MAX_PATH_STEPS = 128;

export class NodeRenderer implements FramePass {
	private engine: ObservatoryEngine;
	private pipeline: GPURenderPipeline | null = null;
	private bindGroup: GPUBindGroup | null = null;
	private cameraBuffer: GPUBuffer | null = null;
	private nodeBuffer: GPUBuffer | null = null;
	private edgeBuffer: GPUBuffer | null = null;
	private cameraData = new Float32Array(CAMERA_FLOATS);
	private nodeCount = 0;

	private simPipeline: GPUComputePipeline | null = null;
	private simBindGroup: GPUBindGroup | null = null;
	private pathBuffer: GPUBuffer | null = null;
	private liveRetentionBuffer: GPUBuffer | null = null;
	private pickReadback: Promise<Float32Array | null> | null = null;
	private disposed = false;
	private edgeCapacityBytes = 0;
	private edgeCount = 0;
	private cameraRig: CameraRigState = { ...IDENTITY_RIG };
	private frame = { scale: 1, x: 0, y: 0 };
	private hoveredIndex = -1;

	private pathPipeline: GPURenderPipeline | null = null;
	private pathBindGroup: GPUBindGroup | null = null;
	private pathStepCount = 0;
	private axonPipeline: GPURenderPipeline | null = null;
	private axonBindGroup: GPUBindGroup | null = null;

	graph: ObservatoryGraph | null = null;
	pathSteps: PathStepMeta[] = [];

	constructor(engine: ObservatoryEngine) {
		this.engine = engine;
		engine.addPass(this);
	}

	upload(response: GraphResponse, seed: string, opts?: { recallPath?: boolean }): void {
		const device = this.engine.gpuDevice;
		if (!device) return;
		const includeRecallPath = opts?.recallPath ?? true;

		const graph = buildObservatoryGraph(response);
		this.graph = graph;

		const layoutClock = new DemoClock({ seed });
		const { data, nodeCount } = buildNodeStateArray(graph, layoutClock.state.rng);
		this.nodeCount = nodeCount;

		this.nodeBuffer?.destroy();
		this.nodeBuffer = device.createBuffer({
			label: 'observatory-node-state',
			size: Math.max(data.byteLength, 64),
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | GPUBufferUsage.VERTEX
		});
		device.queue.writeBuffer(this.nodeBuffer, 0, data.buffer as ArrayBuffer);

		const edgeData = buildEdgeIndexArray(graph);
		this.edgeCount = graph.edges.length;
		this.edgeBuffer?.destroy();
		this.edgeCapacityBytes = Math.max(edgeData.byteLength * 2, 64);
		this.edgeBuffer = device.createBuffer({
			label: 'observatory-edge-index',
			size: this.edgeCapacityBytes,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.edgeBuffer, 0, edgeData.buffer as ArrayBuffer);

		const liveRet = new Float32Array(Math.max(nodeCount, 4));
		for (let i = 0; i < nodeCount; i++) liveRet[i] = Math.max(0.001, graph.nodes[i].retention);
		this.liveRetentionBuffer?.destroy();
		this.liveRetentionBuffer = device.createBuffer({
			label: 'observatory-live-retention',
			size: liveRet.byteLength,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.liveRetentionBuffer, 0, liveRet.buffer as ArrayBuffer);

		const recall = includeRecallPath ? buildRecallPath(response, graph) : { steps: [], data: new Uint32Array(4) };
		this.pathSteps = recall.steps;
		const capBytes = MAX_PATH_STEPS * UINTS_PER_PATHSTEP * 4;
		this.pathBuffer?.destroy();
		this.pathBuffer = device.createBuffer({
			label: 'observatory-path-steps',
			size: capBytes,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.pathBuffer, 0, recall.data.buffer as ArrayBuffer, 0, Math.min(recall.data.byteLength, capBytes));
		this.pathStepCount = Math.min(this.pathSteps.length, MAX_PATH_STEPS);

		this.engine.params[2] = nodeCount;
		this.engine.params[3] = graph.edges.length;
		this.engine.params[4] = this.pathSteps.length;

		if (!this.cameraBuffer) {
			this.cameraBuffer = device.createBuffer({
				label: 'observatory-camera',
				size: this.cameraData.byteLength,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
			});
		}
		this.createPipeline(device);
	}

	setPathSteps(data: Uint32Array<ArrayBuffer>, steps: PathStepMeta[]): void {
		const device = this.engine.gpuDevice;
		if (!device) return;
		this.pathSteps = steps;
		const capBytes = MAX_PATH_STEPS * UINTS_PER_PATHSTEP * 4;
		this.pathStepCount = Math.min(steps.length, MAX_PATH_STEPS);

		if (this.pathBuffer && data.byteLength <= capBytes) {
			device.queue.writeBuffer(this.pathBuffer, 0, data.buffer as ArrayBuffer, 0, data.byteLength);
			this.engine.params[4] = this.pathStepCount;
			return;
		}

		this.pathBuffer?.destroy();
		this.pathBuffer = device.createBuffer({
			label: 'observatory-path-steps',
			size: capBytes,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
		});
		device.queue.writeBuffer(this.pathBuffer, 0, data.buffer as ArrayBuffer, 0, Math.min(data.byteLength, capBytes));
		this.engine.params[4] = this.pathStepCount;
		this.createPipeline(device);
	}

	setCameraRig(rig: CameraRigState): void {
		this.cameraRig = rig;
	}

	setFrame(frame: { scale: number; x: number; y: number }): void {
		this.frame = frame;
	}

	setHovered(index: number): void {
		this.hoveredIndex = index;
	}

	private currentOrbit() {
		const w = this.engine.params[6] || 1;
		const h = this.engine.params[7] || 1;
		const f = this.frame;
		const orbit = orbitWithRig(this.engine.params[1], w / h, ORBIT_DISTANCE / f.scale, this.cameraRig);
		if (f.x === 0 && f.y === 0) return orbit;
		const m = Float32Array.from(orbit.viewProj);
		for (let c = 0; c < 4; c++) {
			m[c * 4 + 0] += f.x * m[c * 4 + 3];
			m[c * 4 + 1] += f.y * m[c * 4 + 3];
		}
		return { ...orbit, viewProj: m as unknown as typeof orbit.viewProj };
	}

	setEdges(edges: ObservatoryEdge[]): void {
		const device = this.engine.gpuDevice;
		if (!device || !this.graph) return;
		this.graph.edges = edges;
		this.edgeCount = edges.length;
		const edgeData = buildEdgeIndexArray(this.graph);
		const need = Math.max(edgeData.byteLength, 8);
		let grew = false;
		if (!this.edgeBuffer || need > this.edgeCapacityBytes) {
			this.edgeBuffer?.destroy();
			this.edgeCapacityBytes = Math.max(need * 2, 64);
			this.edgeBuffer = device.createBuffer({
				label: 'observatory-edge-index',
				size: this.edgeCapacityBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
			});
			grew = true;
		}
		device.queue.writeBuffer(this.edgeBuffer, 0, edgeData.buffer as ArrayBuffer);
		this.engine.params[3] = edges.length;
		if (grew) this.createPipeline(device);
	}

	uploadLiveRetention(data: Float32Array): void {
		const device = this.engine.gpuDevice;
		if (!device || !this.liveRetentionBuffer) return;
		const n = Math.min(data.length, this.nodeCount);
		if (n > 0) device.queue.writeBuffer(this.liveRetentionBuffer, 0, data.buffer as ArrayBuffer, 0, n * 4);
	}

	getFossilLightSources(): { nodeBuffer: GPUBuffer; cameraBuffer: GPUBuffer; nodeCount: number } | null {
		if (!this.nodeBuffer || !this.cameraBuffer || this.nodeCount <= 0) return null;
		return { nodeBuffer: this.nodeBuffer, cameraBuffer: this.cameraBuffer, nodeCount: this.nodeCount };
	}

	private createAdditivePass(
		device: GPUDevice,
		label: string,
		code: string,
		topology: GPUPrimitiveTopology,
		buffers: GPUBuffer[]
	): { pipeline: GPURenderPipeline; bindGroup: GPUBindGroup } {
		const module = device.createShaderModule({ label: `${label}-wgsl`, code });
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
			primitive: { topology }
		});
		const bindGroup = device.createBindGroup({
			label: `${label}-bind`,
			layout: pipeline.getBindGroupLayout(0),
			entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
		});
		return { pipeline, bindGroup };
	}

	private createPipeline(device: GPUDevice): void {
		const paramsBuf = this.engine.paramsBuffer;
		if (!paramsBuf || !this.cameraBuffer || !this.nodeBuffer) return;

		if (this.pathBuffer) {
			const simModule = device.createShaderModule({ label: 'observatory-simulate', code: simulateWGSL });
			this.simPipeline = device.createComputePipeline({
				label: 'observatory-recall-sim',
				layout: 'auto',
				compute: { module: simModule, entryPoint: 'recall_sim' }
			});
			const simEntries: GPUBindGroupEntry[] = [
				{ binding: 0, resource: { buffer: paramsBuf } },
				{ binding: 1, resource: { buffer: this.nodeBuffer } },
				{ binding: 2, resource: { buffer: this.pathBuffer } }
			];
			if (this.edgeBuffer) simEntries.push({ binding: 3, resource: { buffer: this.edgeBuffer } });
			if (this.liveRetentionBuffer) simEntries.push({ binding: 4, resource: { buffer: this.liveRetentionBuffer } });
			this.simBindGroup = device.createBindGroup({
				label: 'observatory-recall-sim-bind',
				layout: this.simPipeline.getBindGroupLayout(0),
				entries: simEntries
			});
		}

		const nodes = this.createAdditivePass(device, 'observatory-nodes', renderNodesWGSL, 'triangle-list', [
			paramsBuf,
			this.cameraBuffer,
			this.nodeBuffer
		]);
		this.pipeline = nodes.pipeline;
		this.bindGroup = nodes.bindGroup;

		if (this.pathBuffer) {
			const path = this.createAdditivePass(device, 'observatory-path', renderPathWGSL, 'triangle-list', [
				paramsBuf,
				this.cameraBuffer,
				this.nodeBuffer,
				this.pathBuffer
			]);
			this.pathPipeline = path.pipeline;
			this.pathBindGroup = path.bindGroup;
		}

		if (this.edgeBuffer && this.pathBuffer && this.nodeBuffer) {
			const axons = this.createAdditivePass(device, 'observatory-axons', renderEdgesWGSL, 'line-list', [
				paramsBuf,
				this.cameraBuffer,
				this.edgeBuffer,
				this.pathBuffer,
				this.nodeBuffer
			]);
			this.axonPipeline = axons.pipeline;
			this.axonBindGroup = axons.bindGroup;
		}
	}

	compute(encoder: GPUCommandEncoder): void {
		const device = this.engine.gpuDevice;
		if (!device || !this.cameraBuffer) return;

		const cam = this.currentOrbit();
		this.cameraData.set(cam.viewProj, 0);
		this.cameraData[16] = cam.right[0];
		this.cameraData[17] = cam.right[1];
		this.cameraData[18] = cam.right[2];
		this.cameraData[19] = 0;
		this.cameraData[20] = cam.up[0];
		this.cameraData[21] = cam.up[1];
		this.cameraData[22] = cam.up[2];
		this.cameraData[23] = 0;
		device.queue.writeBuffer(this.cameraBuffer, 0, this.cameraData);

		if (this.simPipeline && this.simBindGroup && this.nodeCount > 0) {
			const pass = encoder.beginComputePass({ label: 'observatory-recall-sim' });
			pass.setPipeline(this.simPipeline);
			pass.setBindGroup(0, this.simBindGroup);
			pass.dispatchWorkgroups(Math.ceil(this.nodeCount / 64));
			pass.end();
		}
	}

	render(pass: GPURenderPassEncoder): void {
		if (this.axonPipeline && this.axonBindGroup && this.edgeCount > 0) {
			pass.setPipeline(this.axonPipeline);
			pass.setBindGroup(0, this.axonBindGroup);
			pass.draw(2, this.edgeCount);
		}
		if (!this.pipeline || !this.bindGroup || this.nodeCount === 0) return;
		pass.setPipeline(this.pipeline);
		pass.setBindGroup(0, this.bindGroup);
		pass.draw(6, this.nodeCount);

		if (this.pathPipeline && this.pathBindGroup && this.pathStepCount > 0) {
			pass.setPipeline(this.pathPipeline);
			pass.setBindGroup(0, this.pathBindGroup);
			pass.draw(6, this.pathStepCount);
		}
	}

	get nodeStateBuffer(): GPUBuffer | null { return this.nodeBuffer; }
	get cameraUniformBuffer(): GPUBuffer | null { return this.cameraBuffer; }
	get nodeCountValue(): number { return this.nodeCount; }
	get pathStepMeta(): PathStepMeta[] { return this.pathSteps; }

	async pickAt(ndcX: number, ndcY: number): Promise<{ index: number; id: string } | null> {
		if (this.disposed) return null;
		const device = this.engine.gpuDevice;
		if (!device || !this.nodeBuffer || !this.graph || this.nodeCount === 0) return null;

		if (!this.pickReadback) {
			this.pickReadback = this.readNodePositions(device).finally(() => {
				this.pickReadback = null;
			});
		}
		const data = await this.pickReadback;
		if (!data || this.disposed || !this.graph) return null;

		const m = this.currentOrbit().viewProj;
		const f = 1 / Math.tan((50 * Math.PI) / 360);
		let best = -1;
		let bestScore = Infinity;
		for (let i = 0; i < this.nodeCount; i++) {
			const b = i * FLOATS_PER_NODE + NODE_LANE.posRadius;
			const x = data[b];
			const y = data[b + 1];
			const z = data[b + 2];
			const r = data[b + 3];
			const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
			if (cw <= 0) continue;
			const cx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / cw;
			const cy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw;
			const projR = Math.max((r * f) / cw, 0.012);
			const score = Math.hypot(cx - ndcX, cy - ndcY) / projR;
			const hoverBias = i === this.hoveredIndex ? 0.85 : 1;
			if (score < 1.6 * hoverBias && score < bestScore) {
				bestScore = score;
				best = i;
			}
		}
		return best < 0 ? null : { index: best, id: this.graph.nodes[best].id };
	}

	private async readNodePositions(device: GPUDevice): Promise<Float32Array | null> {
		if (!this.nodeBuffer) return null;
		const byteSize = this.nodeCount * FLOATS_PER_NODE * 4;
		const staging = device.createBuffer({
			label: 'observatory-pick-staging',
			size: byteSize,
			usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
		});
		try {
			const encoder = device.createCommandEncoder({ label: 'observatory-pick-copy' });
			encoder.copyBufferToBuffer(this.nodeBuffer, 0, staging, 0, byteSize);
			device.queue.submit([encoder.finish()]);
			await staging.mapAsync(GPUMapMode.READ);
			const data = new Float32Array(staging.getMappedRange().slice(0));
			staging.unmap();
			return data;
		} catch {
			return null;
		} finally {
			staging.destroy();
		}
	}

	dispose(): void {
		this.disposed = true;
		this.nodeBuffer?.destroy();
		this.edgeBuffer?.destroy();
		this.cameraBuffer?.destroy();
		this.pathBuffer?.destroy();
		this.liveRetentionBuffer?.destroy();
		this.nodeBuffer = null;
		this.edgeBuffer = null;
		this.cameraBuffer = null;
		this.pathBuffer = null;
		this.liveRetentionBuffer = null;
		this.pipeline = null;
		this.bindGroup = null;
		this.simPipeline = null;
		this.simBindGroup = null;
		this.pathPipeline = null;
		this.pathBindGroup = null;
		this.axonPipeline = null;
		this.axonBindGroup = null;
		this.edgeCapacityBytes = 0;
		this.edgeCount = 0;
	}
}
