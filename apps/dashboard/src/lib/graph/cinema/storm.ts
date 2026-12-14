import * as THREE from 'three';
import { StorageBufferAttribute, SpriteNodeMaterial } from 'three/webgpu';
import {
	Fn,
	storage,
	instanceIndex,
	vec3,
	uniform,
	select,
	float,
	sin,
	cos,
	length,
	clamp,
	min,
	mix,
	fract,
	abs,
	floor,
	smoothstep,
	oneMinus,
	cross,
	sqrt,
	pow,
	mx_noise_vec3,
	vec2,
	atan,
	positionView
} from 'three/tsl';

export type SemanticRole = 'anchor' | 'connection' | 'contradiction';

const ROLE_MODE: Record<SemanticRole, number> = {
	anchor: 0,
	connection: 1,
	contradiction: 2
};

export interface StormOptions {
	count?: number;
	spawnRadius?: number;
}

type ComputeDispatch = object;
type TslFloat = ReturnType<typeof length>;
type TslVec3 = ReturnType<typeof cross>;
type TslVec2 = ReturnType<typeof vec2>;

export class SemanticComputeStorm {
	readonly count: number;
	private scene: THREE.Scene;
	private renderer: { computeAsync: (node: ComputeDispatch) => Promise<void> };

	private bufferPos: StorageBufferAttribute | null;
	private bufferVel: StorageBufferAttribute | null;
	private bufferPhase: StorageBufferAttribute | null;

	private computeNode!: ComputeDispatch;
	private mesh: THREE.InstancedMesh | null = null;
	private material: THREE.Material | null = null;
	private computeInFlight: Promise<void> | null = null;

	private uTarget = uniform(new THREE.Vector3(0, 0, 0));
	private uTime = uniform(0);
	private uIgnition = uniform(0.2);
	private uMode = uniform(0);
	private uContainRadius = uniform(48);
	private uHueShift = uniform(0);
	private uModeTintAmt = uniform(0.25);
	private uBurst = uniform(0);
	private uActDim = uniform(0.12);
	private uWorld = uniform(0);
	private uPrevWorld = uniform(0);
	private uBlend = uniform(0);
	private readonly worldCount = 7;
	private uBlast = uniform(0);
	private uBlastTime = uniform(0);
	private uMorphSeed = uniform(0);
	private uChaos = uniform(0);
	private uClash = uniform(0);
	private uFadeNear = uniform(2.0);
	private uFadeBand = uniform(7.0);
	private uFogDensity = uniform(0.012);
	private uFocus = uniform(28.0);
	private uFocusRange = uniform(20.0);
	private uDofDim = uniform(0.3);
	private uZoomPeriod = uniform(9.0);
	private uLambda = uniform(1.923);
	private uZoomOn = uniform(0);
	private uCamVelView = uniform(new THREE.Vector3(0, 0, 0));
	private uStreak = uniform(0);
	private uMaxStretch = uniform(7.0);
	private dreamCount = 0;

	constructor(
		renderer: { computeAsync: (node: ComputeDispatch) => Promise<void> },
		scene: THREE.Scene,
		opts: StormOptions = {}
	) {
		this.renderer = renderer;
		this.scene = scene;
		this.count = opts.count ?? 150_000;
		const spawn = opts.spawnRadius ?? 34;

		const positions = new Float32Array(this.count * 3);
		const velocities = new Float32Array(this.count * 3);
		const phases = new Float32Array(this.count);
		for (let i = 0; i < this.count; i++) {
			const theta = Math.random() * Math.PI * 2;
			const z = Math.random() * 2 - 1;
			const r = Math.sqrt(Math.max(0, 1 - z * z));
			const rad = spawn * (0.55 + Math.random() * 0.45);
			positions[i * 3] = Math.cos(theta) * r * rad;
			positions[i * 3 + 1] = z * rad;
			positions[i * 3 + 2] = Math.sin(theta) * r * rad;
			phases[i] = Math.random() * Math.PI * 2;
		}
		this.bufferPos = new StorageBufferAttribute(positions, 3);
		this.bufferVel = new StorageBufferAttribute(velocities, 3);
		this.bufferPhase = new StorageBufferAttribute(phases, 1);

		this.buildCompute(this.bufferPos, this.bufferVel, this.bufferPhase);
		this.buildRender(this.bufferPos, this.bufferPhase);
	}

	private buildCompute(
		bufferPos: StorageBufferAttribute,
		bufferVel: StorageBufferAttribute,
		bufferPhase: StorageBufferAttribute
	): void {
		const posStore = storage(bufferPos, 'vec3', this.count);
		const velStore = storage(bufferVel, 'vec3', this.count);
		const phaseStore = storage(bufferPhase, 'float', this.count);

		this.computeNode = Fn(() => {
			const pos = posStore.element(instanceIndex);
			const vel = velStore.element(instanceIndex);
			const phase = phaseStore.element(instanceIndex);

			const u = fract(phase.mul(12.9898).sin().mul(43758.5453));
			const v = fract(phase.mul(78.233).sin().mul(12543.531));
			const w2 = fract(phase.mul(39.346).sin().mul(24634.633));
			const theta = u.mul(6.28318);
			const phi = v.mul(3.14159);
			const R = this.uContainRadius;
			const shellT = fract(phase.mul(3.7));
			const homeFrac = float(0.62).add(shellT.mul(shellT).mul(0.38));
			const fi = float(instanceIndex);

			const curl = Fn(([p]: [TslVec3]) => {
				const e = float(0.6);
				const dx = mx_noise_vec3(p.add(vec3(e, 0, 0))).sub(mx_noise_vec3(p.sub(vec3(e, 0, 0))));
				const dy = mx_noise_vec3(p.add(vec3(0, e, 0))).sub(mx_noise_vec3(p.sub(vec3(0, e, 0))));
				const dz = mx_noise_vec3(p.add(vec3(0, 0, e))).sub(mx_noise_vec3(p.sub(vec3(0, 0, e))));
				return vec3(dy.z.sub(dz.y), dz.x.sub(dx.z), dx.y.sub(dy.x)).normalize();
			});

			const sphereShell = vec3(sin(phi).mul(cos(theta)), cos(phi), sin(phi).mul(sin(theta)));
			const wNebula = sphereShell.mul(R.mul(homeFrac));
			const wAnchor = sphereShell.mul(R.mul(float(0.5).add(shellT.mul(0.3))));
			const bT = float(0.19);
			const thomas = vec3(
				sin(pos.y).sub(pos.x.mul(bT)),
				sin(pos.z).sub(pos.y.mul(bT)),
				sin(pos.x).sub(pos.z.mul(bT))
			);
			const wAttractor = pos.add(thomas.mul(R.mul(0.12)));
			const wCrystal = vec3(
				u.sub(0.5).mul(2).mul(R.mul(0.8)),
				v.sub(0.5).mul(2).mul(R.mul(0.8)),
				w2.sub(0.5).mul(2).mul(R.mul(0.8))
			);
			const armAng = u.mul(6.28318).mul(3).add(w2.mul(0.6));
			const gr = R.mul(0.2).add(R.mul(0.8).mul(w2));
			const wGalaxy = vec3(gr.mul(cos(armAng)), R.mul(0.06).mul(sin(phase.mul(20))), gr.mul(sin(armAng)));
			const pAng = fi.mul(float(2.39996323));
			const pRad = sqrt(fi).mul(R.mul(0.0042));
			const wPhyllo = vec3(pAng.cos().mul(pRad), R.mul(0.04).mul(sin(phase.mul(9))), pAng.sin().mul(pRad));

			const seed = this.uMorphSeed;
			const chaos = this.uChaos;
			const s1 = fract(seed.mul(0.731).add(0.13));
			const s2 = fract(seed.mul(1.323).add(0.51));
			const s3 = fract(seed.mul(2.117).add(0.27));

			const GW = float(387);
			const ug = fract(fi.div(GW));
			const vg = floor(fi.div(GW)).div(GW);

			const sinhT = (x: TslFloat) => x.exp().sub(x.mul(-1).exp()).mul(0.5);
			const coshT = (x: TslFloat) => x.exp().add(x.mul(-1).exp()).mul(0.5);
			const cMul = (a: TslVec2, b: TslVec2) => vec2(a.x.mul(b.x).sub(a.y.mul(b.y)), a.x.mul(b.y).add(a.y.mul(b.x)));
			const cExp = (a: TslVec2) => {
				const e = a.x.exp();
				return vec2(e.mul(cos(a.y)), e.mul(sin(a.y)));
			};
			const cLog = (a: TslVec2) => vec2(a.x.mul(a.x).add(a.y.mul(a.y)).max(1e-12).log().mul(0.5), atan(a.y, a.x));
			const cPow = (a: TslVec2, p: TslFloat) => cExp(cMul(vec2(p, float(0)), cLog(a)));
			const cCosh = (z: TslVec2) => vec2(coshT(z.x).mul(cos(z.y)), sinhT(z.x).mul(sin(z.y)));
			const cSinh = (z: TslVec2) => vec2(sinhT(z.x).mul(cos(z.y)), coshT(z.x).mul(sin(z.y)));
			const cInv = (a: TslVec2) => {
				const dd = a.x.mul(a.x).add(a.y.mul(a.y)).max(1e-6);
				return vec2(a.x.div(dd), a.y.mul(-1).div(dd));
			};

			const m1 = float(2).add(floor(s1.mul(14)));
			const sfR1 = pow(abs(cos(m1.mul(theta).div(4))), float(2).add(s2.mul(8)))
				.add(pow(abs(sin(m1.mul(theta).div(4))), float(2).add(s3.mul(8))))
				.add(0.0001)
				.pow(float(-0.5));
			const sfR2 = pow(abs(cos(m1.mul(phi).div(4))), float(3))
				.add(pow(abs(sin(m1.mul(phi).div(4))), float(3)))
				.add(0.0001)
				.pow(float(-0.5));
			const sfRad = R.mul(0.85).mul(clamp(sfR1.mul(sfR2).mul(0.5), 0.1, 1.4));
			const wSuper = sphereShell.mul(sfRad);

			const nCY = float(5);
			const patch = floor(fract(seed.mul(0.013).add(fi.mul(0.00667))).mul(25));
			const k1 = floor(patch.div(5));
			const k2 = patch.sub(k1.mul(5));
			const zc = vec2(ug.mul(2).sub(1), vg.mul(1.5708));
			const z1 = cMul(cExp(vec2(float(0), k1.mul(6.28318).div(nCY))), cPow(cCosh(zc), float(0.4)));
			const z2 = cMul(cExp(vec2(float(0), k2.mul(6.28318).div(nCY))), cPow(cSinh(zc), float(0.4)));
			const alpha = this.uTime.mul(0.25).add(seed).add(chaos.mul(1.5));
			const wKnot = vec3(z1.x, z2.x, cos(alpha).mul(z1.y).add(sin(alpha).mul(z2.y))).mul(R.mul(0.55));

			const br = sqrt(ug);
			const bth = vg.mul(6.28318);
			const zb = vec2(br.mul(cos(bth)), br.mul(sin(bth)));
			const zb2 = cMul(zb, zb);
			const zb3 = cMul(zb2, zb);
			const zi2 = cInv(zb2);
			const zi3 = cInv(zb3);
			const aZ = cInv(vec2(zb3.x.sub(zi3.x).add(2.2360679), zb3.y.sub(zi3.y)));
			const Mx = cMul(aZ, cMul(vec2(float(0), float(1)), vec2(zb2.x.sub(zi2.x), zb2.y.sub(zi2.y)))).x;
			const My = cMul(aZ, vec2(zb2.x.add(zi2.x), zb2.y.add(zi2.y))).x;
			const Mz = cMul(aZ, cMul(vec2(float(0), float(0.6667)), vec2(zb3.x.add(zi3.x), zb3.y.add(zi3.y)))).x.add(0.5);
			const m2 = Mx.mul(Mx).add(My.mul(My)).add(Mz.mul(Mz)).max(1e-4);
			const wLissa = vec3(Mx.div(m2), My.div(m2), Mz.div(m2).sub(0.86)).mul(R.mul(0.5));

			const az = vg.mul(2).sub(1);
			const ar = sqrt(float(1).sub(az.mul(az)).max(0)).mul(0.9).add(0.25);
			const aang = ug.mul(6.28318).add(az.mul(6).mul(chaos.add(0.4)));
			const wHelix = vec3(ar.mul(cos(aang)), az.mul(1.4), ar.mul(sin(aang))).mul(R.mul(0.5));

			const period = float(2.2).add(chaos.mul(2.0));
			const gx = ug.mul(6.28318).mul(period);
			const gy = vg.mul(6.28318).mul(period);
			const gz = this.uTime.mul(0.3).add(seed.mul(6.28318));
			const gyroid = sin(gx).mul(cos(gy)).add(sin(gy).mul(cos(gz))).add(sin(gz).mul(cos(gx)));
			const schwD = cos(gx).mul(cos(gy)).mul(cos(gz)).sub(sin(gx).mul(sin(gy)).mul(sin(gz)));
			const bonnet = this.uTime.mul(0.15);
			const fTPMS = cos(bonnet).mul(gyroid).add(sin(bonnet).mul(schwD));
			const tpmsBase = vec3(
				sin(vg.mul(3.14159)).mul(cos(ug.mul(6.28318))),
				cos(vg.mul(3.14159)),
				sin(vg.mul(3.14159)).mul(sin(ug.mul(6.28318)))
			);
			const wFoam = tpmsBase.mul(R.mul(0.5).add(fTPMS.mul(R.mul(0.12))));

			const homeFor = (idx: TslFloat) =>
				select(idx.equal(0), wNebula,
				select(idx.equal(1), wAnchor,
				select(idx.equal(2), wAttractor,
				select(idx.equal(3), wNebula,
				select(idx.equal(4), wCrystal,
				select(idx.equal(5), wGalaxy,
				select(idx.equal(6), wPhyllo,
				select(idx.equal(7), wSuper,
				select(idx.equal(8), wKnot,
				select(idx.equal(9), wLissa,
				select(idx.equal(10), wHelix, wFoam)))))))))));
			const outerHome = mix(
				homeFor(float(this.uPrevWorld)),
				homeFor(float(this.uWorld)),
				smoothstep(float(0), float(1), oneMinus(this.uBlend))
			);

			const isInner = fract(fi.mul(0.001).add(0.5)).greaterThan(0.66);
			const innerSum = float(this.uWorld).add(5);
			const innerRaw = homeFor(select(innerSum.greaterThan(11), innerSum.sub(12), innerSum));
			const ia = this.uTime.mul(0.4);
			const ic = cos(ia);
			const is = sin(ia);
			const innerHome = vec3(
				innerRaw.x.mul(ic).sub(innerRaw.z.mul(is)),
				innerRaw.y,
				innerRaw.x.mul(is).add(innerRaw.z.mul(ic))
			).mul(0.52);

			const zPhaseO = this.uTime.div(this.uZoomPeriod).fract();
			const zPhaseI = this.uTime.div(this.uZoomPeriod).add(0.5).fract();
			const zoomO = mix(float(1.0), this.uLambda.pow(zPhaseO), this.uZoomOn);
			const zoomI = mix(float(1.0), this.uLambda.pow(zPhaseI), this.uZoomOn);
			const home = mix(outerHome.mul(zoomO), innerHome.mul(zoomI.mul(this.uLambda)), isInner.select(float(1), float(0)));

			const stagger = oneMinus(fract(phase.mul(7.3)).mul(0.4));
			vel.addAssign(pos.normalize().mul(this.uBurst.mul(0.95).mul(stagger)));
			vel.addAssign(home.sub(pos).mul(0.045));

			const curlV = curl(pos.mul(0.045).add(vec3(0, this.uTime.mul(0.2), 0)));
			const curlAmt = select(this.uWorld.equal(0), float(0.05), select(this.uWorld.equal(5), float(0.06), float(0.0)));
			vel.addAssign(curlV.mul(curlAmt));
			vel.addAssign(cross(vec3(0, 1, 0), pos).mul(0.0009).mul(select(this.uWorld.equal(1), float(1), float(0))));
			vel.addAssign(thomas.mul(0.012).mul(select(this.uWorld.equal(2), float(1), float(0))));
			const azx = pos.x.div(R.mul(0.5));
			const azy = pos.y.div(R.mul(0.5));
			const azz = pos.z.div(R.mul(0.5));
			const aizawa = vec3(
				azz.sub(0.7).mul(azx).sub(azy.mul(3.5)),
				azx.mul(3.5).add(azz.sub(0.7).mul(azy)),
				float(0.6).add(azz.mul(0.95)).sub(azz.mul(azz).mul(azz).div(3)).sub(azx.mul(azx).add(azy.mul(azy)))
			);
			vel.addAssign(aizawa.mul(0.008).mul(select(this.uWorld.equal(10), float(1), float(0))));
			vel.addAssign(cross(vec3(0, 1, 0), pos).mul(0.0016).mul(select(this.uWorld.equal(5), float(1), float(0))));
			vel.addAssign(home.normalize().mul(sin(this.uTime.mul(1.3).add(phase.mul(6.1))).mul(0.015)));

			const speed = length(vel);
			vel.assign(vel.mul(min(float(1.3), speed).div(speed.max(0.0001))));
			pos.addAssign(vel);
			vel.mulAssign(0.9);

			const crystalBoost = select(this.uWorld.equal(4), float(1.6), float(1.0));
			const cell = mix(float(0.55), float(6.0), clamp(this.uBurst, 0, 1));
			const quantized = floor(pos.div(cell)).add(0.5).mul(cell);
			const pixelAmt = clamp(oneMinus(this.uBurst.mul(1.4)), 0, 0.9).mul(crystalBoost).min(0.9);
			pos.assign(mix(pos, quantized, pixelAmt));

			const finalDist = length(pos);
			pos.assign(mix(pos, pos.normalize().mul(R), finalDist.greaterThan(R).select(float(1), float(0))));
		})().compute(this.count);
	}

	private buildRender(bufferPos: StorageBufferAttribute, bufferPhase: StorageBufferAttribute): void {
		const mat = new SpriteNodeMaterial({
			transparent: true,
			blending: THREE.AdditiveBlending,
			depthWrite: false
		}) as SpriteNodeMaterial & {
			positionNode: unknown;
			colorNode: unknown;
			emissiveNode: unknown;
			scaleNode: unknown;
			rotationNode: unknown;
		};

		const phaseStore = storage(bufferPhase, 'float', this.count);
		const instancePos = storage(bufferPos, 'vec3', this.count).element(instanceIndex);
		mat.positionNode = instancePos;

		const velView = vec3(this.uCamVelView);
		const vScreen = vec2(velView.x, velView.y);
		const speed = length(vScreen).max(1e-4);
		const jit = fract(phaseStore.element(instanceIndex).mul(13.17)).mul(0.5).add(0.75);
		mat.rotationNode = atan(vScreen.y, vScreen.x);
		const stretch = clamp(speed.mul(this.uStreak).mul(jit).mul(0.6).add(1.0), float(1.0), this.uMaxStretch);
		mat.scaleNode = vec2(stretch, float(1.0));

		const palette = Fn(([t, a, b, c, d]: [TslFloat, TslVec3, TslVec3, TslVec3, TslVec3]) =>
			a.add(b.mul(cos(c.mul(t).add(d).mul(6.28318))))
		);

		const blackbody = Fn(([kelvin]: [TslFloat]) => {
			const k = kelvin.div(100.0);
			const rHot = pow(k.sub(60.0).max(0.0001), float(-0.1332047592)).mul(329.698727446);
			const r = k.lessThanEqual(66.0).select(float(255.0), rHot);
			const gCool = k.max(0.0001).log().mul(99.4708025861).sub(161.1195681661);
			const gHot = pow(k.sub(60.0).max(0.0001), float(-0.0755148492)).mul(288.1221695283);
			const g = k.lessThanEqual(66.0).select(gCool, gHot);
			const bMid = k.sub(10.0).max(0.0001).log().mul(138.5177312231).sub(305.0447927307);
			const b = k.greaterThanEqual(66.0).select(float(255.0), k.lessThanEqual(19.0).select(float(0.0), bMid));
			return clamp(vec3(r, g, b).div(255.0), 0, 1);
		});

		const isInnerParticle = () => fract(float(instanceIndex).mul(0.001).add(0.5)).greaterThan(0.66);

		const rainbowColor = Fn(() => {
			const pos = instancePos;
			const ph = phaseStore.element(instanceIndex);
			const radius = length(pos.sub(vec3(this.uTarget)));
			const spatialBand = pos.x.mul(0.03).add(pos.y.mul(0.021)).add(pos.z.mul(0.027));
			const flow = fract(ph.mul(0.41).add(radius.mul(0.06)).add(spatialBand).add(this.uTime.mul(0.1)).add(this.uHueShift));

			const cl = this.uClash;
			const outA = select(cl.equal(0), vec3(0.0, 0.85, 1.0),
				select(cl.equal(1), vec3(0.55, 1.0, 0.0),
				select(cl.equal(2), vec3(1.0, 0.82, 0.0),
				select(cl.equal(3), vec3(0.0, 1.0, 0.6), vec3(0.1, 0.5, 1.0)))));
			const outB = select(cl.equal(0), vec3(0.3, 0.2, 1.0),
				select(cl.equal(1), vec3(0.0, 0.7, 0.5),
				select(cl.equal(2), vec3(1.0, 0.4, 0.0),
				select(cl.equal(3), vec3(0.0, 0.6, 1.0), vec3(0.5, 0.0, 1.0)))));
			const inA = select(cl.equal(0), vec3(1.0, 0.25, 0.0),
				select(cl.equal(1), vec3(1.0, 0.0, 0.55),
				select(cl.equal(2), vec3(0.6, 0.0, 1.0),
				select(cl.equal(3), vec3(1.0, 0.1, 0.3), vec3(1.0, 0.7, 0.0)))));
			const inB = select(cl.equal(0), vec3(1.0, 0.0, 0.3),
				select(cl.equal(1), vec3(1.0, 0.45, 0.0),
				select(cl.equal(2), vec3(1.0, 0.0, 0.7),
				select(cl.equal(3), vec3(1.0, 0.5, 0.0), vec3(1.0, 0.2, 0.4)))));

			const grad = smoothstep(float(0.0), float(1.0), flow);
			const rainbow = mix(mix(outA, outB, grad), mix(inA, inB, grad), isInnerParticle().select(float(1), float(0)));
			const modeTint = select(
				this.uMode.equal(2),
				vec3(1.0, 0.08, 0.32),
				select(this.uMode.equal(3), vec3(1.0, 0.78, 0.1), vec3(0.1, 0.9, 1.0))
			);
			return mix(rainbow, modeTint, this.uModeTintAmt.mul(0.4));
		});

		const rimFactor = Fn(() => {
			const pos = instancePos;
			const rNorm = clamp(length(pos).div(this.uContainRadius.max(0.0001)), 0, 1);
			const fres = pow(oneMinus(abs(pos.normalize().z)), float(4.0));
			const isInnerC = isInnerParticle();
			const baseRim = isInnerC.select(float(0.07).add(fres.mul(0.3)), float(0.12).add(rNorm.mul(rNorm).mul(0.6)).add(fres.mul(0.5)));

			const pO = this.uTime.div(this.uZoomPeriod).fract();
			const pI = this.uTime.div(this.uZoomPeriod).add(0.5).fract();
			const wO = sin(pO.mul(3.14159));
			const wI = sin(pI.mul(3.14159));
			const wSum = wO.add(wI).max(0.0001);
			const seamO = mix(float(1.0), wO.div(wSum).mul(2.0).min(1.0), this.uZoomOn);
			const seamI = mix(float(1.0), wI.div(wSum).mul(2.0).min(1.0), this.uZoomOn);
			return baseRim.mul(isInnerC.select(seamI, seamO));
		});

		const depthFade = Fn(() => {
			const d = positionView.z.negate();
			const near = smoothstep(this.uFadeNear, this.uFadeNear.add(this.uFadeBand), d);
			const fog = clamp(this.uFogDensity.mul(d).negate().exp(), 0.45, 1.0);
			const coc = clamp(d.sub(this.uFocus).abs().div(this.uFocusRange), 0, 1);
			return near.mul(fog).mul(oneMinus(coc.mul(this.uDofDim)));
		});

		const blastColor = Fn(() => {
			const pos = instancePos;
			const b = clamp(this.uBlast, 0, 1);
			const rNorm = clamp(length(pos).div(this.uContainRadius.max(0.0001)), 0, 1);
			const fire = blackbody(mix(float(1600.0), float(5200.0), b)).mul(clamp(b.mul(1.1).add(0.4), 0, 1.3));
			const specT = fract(rNorm.mul(1.6).sub(this.uBlastTime.mul(1.5)));
			const spectrum = palette(specT, vec3(0.55), vec3(0.55), vec3(3.0), vec3(0.0, 0.33, 0.67));
			return mix(fire, spectrum, float(0.78));
		});

		mat.colorNode = Fn(() => {
			const glow = clamp(this.uIgnition.mul(0.05).add(0.72), 0, 1.25);
			const rim = rimFactor().mul(this.uActDim);
			const blastMix = smoothstep(float(0.0), float(0.85), clamp(this.uBlast, 0, 1)).mul(0.6);
			return mix(rainbowColor().mul(glow).mul(rim), blastColor().mul(rim), blastMix).mul(depthFade());
		})();

		mat.emissiveNode = Fn(() => {
			const emGain = clamp(this.uIgnition.mul(0.04).add(0.85), 0, 1.35);
			const rim = rimFactor().mul(this.uActDim);
			const blastMix = smoothstep(float(0.0), float(0.85), clamp(this.uBlast, 0, 1)).mul(0.6);
			return mix(rainbowColor().mul(emGain).mul(rim), blastColor().mul(0.85).mul(rim), blastMix).mul(depthFade());
		})();

		const geometry = new THREE.PlaneGeometry(0.1, 0.1);
		const mesh = new THREE.InstancedMesh(geometry, mat as unknown as THREE.Material, this.count);
		mesh.frustumCulled = false;
		this.material = mat;
		this.mesh = mesh;
		this.scene.add(this.mesh);
	}

	async update(deltaSeconds: number): Promise<void> {
		const dt = Math.max(0, Math.min(deltaSeconds, 0.05));
		this.uTime.value += dt;
		this.uHueShift.value = (this.uHueShift.value + dt * 0.06) % 1;
		this.uBlend.value = Math.max(0, this.uBlend.value - dt);
		this.uIgnition.value = Math.max(0, this.uIgnition.value - dt * 2.0);
		this.uBurst.value = Math.max(0, this.uBurst.value - dt * 0.85);
		this.uBlast.value = Math.max(0, this.uBlast.value - dt * 0.35);
		this.uBlastTime.value += dt;
		const zp = (this.uTime.value / this.uZoomPeriod.value) % 1;
		const focusTarget = this.uZoomOn.value > 0.5 ? 40 - zp * 16 : 26 + Math.sin(this.uTime.value * 0.18) * 9;
		this.uFocus.value += (focusTarget - this.uFocus.value) * Math.min(1, dt * 3);

		if (this.computeInFlight) await this.computeInFlight;
		this.computeInFlight = this.renderer.computeAsync(this.computeNode).finally(() => {
			this.computeInFlight = null;
		});
		await this.computeInFlight;
	}

	transitionTo(
		role: SemanticRole,
		worldPos: THREE.Vector3,
		act: 'I' | 'II' | 'III' = 'II',
		beatIndex = 99
	): void {
		this.uTarget.value.copy(worldPos);
		const mode = ROLE_MODE[role] ?? 1;
		this.uMode.value = mode;
		this.uPrevWorld.value = this.uWorld.value;
		this.uWorld.value = beatIndex % this.worldCount;
		this.uBlend.value = 1;
		this.uClash.value = beatIndex % 5;
		this.uZoomOn.value = beatIndex >= 2 ? 1 : 0;

		const warmup = beatIndex === 0 ? 0.12 : beatIndex === 1 ? 0.2 : null;
		this.uActDim.value = warmup ?? (act === 'I' ? 0.26 : 1.0);
		this.uIgnition.value = beatIndex <= 1 ? 0.4 : act === 'I' ? 1.6 : 4.5;
		this.uBurst.value = mode === 2 || this.uWorld.value === 3 ? 1.0 : 0.8;
		this.uBlast.value = beatIndex <= 1 ? 0.25 : 1.0;
		this.uBlastTime.value = 0;
		this.uModeTintAmt.value = mode >= 2 ? 0.7 : 0.22;
	}

	dreamBeat(): void {
		this.dreamCount += 1;
		this.uPrevWorld.value = this.uWorld.value;
		this.uWorld.value = 7 + Math.floor(Math.random() * 5);
		this.uBlend.value = 1;
		this.uMorphSeed.value = Math.random() * 1000;
		this.uClash.value = Math.floor(Math.random() * 5);
		this.uChaos.value = Math.min(1, 0.25 + this.dreamCount * 0.1);
		this.uZoomOn.value = 1;
		this.uActDim.value = 0.85;
		this.uIgnition.value = 3.0;
		this.uBurst.value = 1.0;
		this.uBlast.value = 1.0;
		this.uBlastTime.value = 0;
		const modes = [1, 2, 3];
		this.uMode.value = modes[Math.floor(Math.random() * modes.length)];
		this.uModeTintAmt.value = 0.3 + Math.random() * 0.5;
	}

	setContainRadius(radius: number): void {
		this.uContainRadius.value = Math.max(8, radius);
	}

	setZoom(on: boolean): void {
		this.uZoomOn.value = on ? 1 : 0;
	}

	setCameraVel(v: THREE.Vector3): void {
		this.uCamVelView.value.copy(v);
	}

	setStreak(s: number): void {
		this.uStreak.value = s;
	}

	dispose(): void {
		if (this.mesh) {
			this.scene.remove(this.mesh);
			this.mesh.geometry?.dispose();
			this.mesh.dispose?.();
			this.mesh = null;
		}
		this.material?.dispose();
		this.material = null;
		this.bufferPos = null;
		this.bufferVel = null;
		this.bufferPhase = null;
	}
}
