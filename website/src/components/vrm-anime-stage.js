// Lazy-loaded Three.js + @pixiv/three-vrm WebGL stage for Scene 12 (Anime Hair & Skirt).
// Disables VRM's built-in SpringBone completely and drives ALL 15 real hair chains (Cosserat rods)
// and ALL 6 real skirt panels (circumferentially coupled cloth ring) live via Baryx WASM
// `baryx-softbody` at 60 Hz with 0-bit deterministic BLAKE3 snapshot rollback.

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const MODEL_URL = '/baryx/models/sendagaya-shino-cc0.vrm';
const DT = 1 / 60;
const TAU = Math.PI * 2;
const SKIRT_SIM_LEN = 0.17;
const MAX_STAGING_FLOATS = 2048;

const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);

function hexWord(w) {
  return (w >>> 0).toString(16).padStart(8, '0');
}

function chainFromRoot(root) {
  const nodes = [root];
  let cur = root;
  while (cur.children && cur.children.length > 0) {
    // Follow primary linear bone child.
    const next = cur.children[0];
    nodes.push(next);
    cur = next;
  }
  return nodes;
}

export class VrmAnimeStage {
  constructor(viewport, api, { zh = false } = {}) {
    this.viewport = viewport;
    this.api = api;
    this.zh = zh;
    this.ready = false;
    this.failed = false;
    this.active = false;
    this.disposed = false;

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'vrm-canvas';
    this.canvas.hidden = true;
    this.viewport.appendChild(this.canvas);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 16 / 9, 0.08, 60);

    // Studio anime lighting (warm key + cool aqua rim + soft hemisphere fill).
    const hemi = new THREE.HemisphereLight(0xe4f5ff, 0x20354a, 1.45);
    this.scene.add(hemi);
    const key = new THREE.DirectionalLight(0xfff6ee, 1.85);
    key.position.set(2.2, 4.0, 3.6);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x7beeff, 1.25);
    rim.position.set(-2.4, 2.8, -2.4);
    this.scene.add(rim);

    // Sleek circular stage floor & grid matching Baryx's dark cyber-slate theme.
    this.stageGroup = new THREE.Group();
    const grid = new THREE.GridHelper(10, 20, 0x325a6b, 0x17313f);
    grid.position.y = 0.002;
    this.stageGroup.add(grid);

    const ringGeo = new THREE.RingGeometry(1.38, 1.43, 64);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x4ad8ea,
      transparent: true,
      opacity: 0.42,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.y = 0.004;
    this.stageGroup.add(ring);
    this.scene.add(this.stageGroup);

    // Character root (vrm.scene sits inside with rotation.y = PI so +Z is forward).
    this.characterRoot = new THREE.Group();
    this.scene.add(this.characterRoot);

    // Physics debug overlay group (shown in X-Ray / Wire / overlay modes).
    this.debugGroup = new THREE.Group();
    this.debugGroup.visible = false;
    this.scene.add(this.debugGroup);

    // Swirling translucent cyan wind streamlines (visible during Wind Gust / Spin Gust).
    this.windGroup = new THREE.Group();
    this.windGroup.visible = false;
    this._buildWindStreamlines();
    this.scene.add(this.windGroup);

    this.vrm = null;
    this.hairChains = [];
    this.skirtChains = [];
    this.hairTotalVerts = 0;
    this.skirtTotalVerts = 0;
    this.totalVerts = 0;
    this.meshes = [];
    this.xrayMaterial = new THREE.MeshBasicMaterial({
      color: 0x57c4ff,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.debugHairLines = null;
    this.debugSkirtLines = null;
    this.debugColliderMeshes = [];

    // Scratch math objects to keep the 60 Hz loop allocation-free.
    this._v0 = new THREE.Vector3();
    this._v1 = new THREE.Vector3();
    this._v2 = new THREE.Vector3();
    this._v3 = new THREE.Vector3();
    this._q0 = new THREE.Quaternion();
    this._q1 = new THREE.Quaternion();
    this._q2 = new THREE.Quaternion();
    this._q3 = new THREE.Quaternion();
    this._headPos = new THREE.Vector3();
    this._headQuat = new THREE.Quaternion();
    this._headInvQuat = new THREE.Quaternion();
    this._hipsPos = new THREE.Vector3();
    this._hipsQuat = new THREE.Quaternion();
    this._hipsInvQuat = new THREE.Quaternion();
    this._staging = new Float32Array(MAX_STAGING_FLOATS);
    this._lastHairCols = [];
    this._lastSkirtCols = [];
    this._savedViewMode = -1;
    this._savedShowBodies = true;

    this._loadPromise = this._loadVrm();
  }

  _buildWindStreamlines() {
    const mat = new THREE.LineBasicMaterial({
      color: 0x72eaf4,
      transparent: true,
      opacity: 0.72,
    });
    for (let ring = 0; ring < 3; ring++) {
      const y = 0.42 + ring * 0.44;
      const r = 0.68 + ring * 0.14;
      const pts = [];
      for (let i = 0; i <= 16; i++) {
        const a = ring * 2.1 + (i / 16) * 2.4;
        pts.push(new THREE.Vector3(Math.cos(a) * r, y + (i / 16) * 0.08, Math.sin(a) * r));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      this.windGroup.add(new THREE.Line(geo, mat));
    }
  }

  async _loadVrm() {
    try {
      const loader = new GLTFLoader();
      loader.register(parser => new VRMLoaderPlugin(parser));
      const gltf = await loader.loadAsync(MODEL_URL);
      if (this.disposed) return false;
      const vrm = gltf.userData.vrm;
      if (!vrm) throw new Error('Missing VRM userData');

      // Rotate VRM 0.x model 180 deg around Y so +Z is forward in characterRoot space.
      VRMUtils.rotateVRM0(vrm);
      vrm.scene.traverse(obj => {
        if (obj.isMesh) {
          obj.frustumCulled = false;
          this.meshes.push({ mesh: obj, origMaterial: obj.material });
        }
      });

      this.vrm = vrm;
      this.characterRoot.add(vrm.scene);
      this._discoverChains();
      this._buildDebugMeshes();
      this.resetPhysics();
      this.ready = true;
      return true;
    } catch (err) {
      console.error('VRM stage failed to load:', err);
      this.failed = true;
      return false;
    }
  }

  waitReady() {
    return this._loadPromise;
  }

  _discoverChains() {
    this.hairChains = [];
    this.skirtChains = [];
    const seen = new Set();

    // Ensure clean rest-pose world matrices before capturing bind transforms.
    this.characterRoot.position.set(0, 0, 0);
    this.characterRoot.rotation.set(0, 0, 0);
    this.vrm.humanoid?.resetNormalizedPose();
    this.vrm.humanoid?.update();
    this.characterRoot.updateMatrixWorld(true);

    const headNode = this.vrm.humanoid.getRawBoneNode('head');
    const hipsNode = this.vrm.humanoid.getRawBoneNode('hips');
    headNode.getWorldPosition(this._headPos);
    headNode.getWorldQuaternion(this._headQuat);
    this._headInvQuat.copy(this._headQuat).invert();
    hipsNode.getWorldPosition(this._hipsPos);
    hipsNode.getWorldQuaternion(this._hipsQuat);
    this._hipsInvQuat.copy(this._hipsQuat).invert();

    const toLocal = (worldPt, origin, invQ) =>
      worldPt.clone().sub(origin).applyQuaternion(invQ);

    this.vrm.scene.traverse(node => {
      const name = node.name || '';
      if (name.startsWith('HairJoint-') && !seen.has(node)) {
        const parName = node.parent?.name || '';
        if (parName.startsWith('HairJoint-')) return;
        const nodes = chainFromRoot(node);
        if (nodes.length < 2) return;
        for (const n of nodes) {
          seen.add(n);
          // `@pixiv/three-vrm`'s VRMSpringBoneLoaderPlugin sets `matrixAutoUpdate = false` on all
          // VRM SpringBone joints. Re-enable it so Baryx-driven quaternions update skinning matrices!
          n.matrixAutoUpdate = true;
        }
        const restLocalPts = [];
        const restLocalQuats = [];
        const boneAxes = [];
        for (let k = 0; k < nodes.length; k++) {
          const wp = new THREE.Vector3();
          nodes[k].getWorldPosition(wp);
          restLocalPts.push(toLocal(wp, this._headPos, this._headInvQuat));
          if (k + 1 < nodes.length) {
            restLocalQuats.push(nodes[k].quaternion.clone());
            const ax = nodes[k + 1].position.clone();
            if (ax.lengthSq() > 1e-10) ax.normalize();
            else ax.set(0, -1, 0);
            boneAxes.push(ax);
          }
        }
        this.hairChains.push({
          nodes,
          restLocalPts,
          restLocalQuats,
          boneAxes,
          vertStart: 0,
        });
      } else if (/^J_Sec_[LR]_Skirt(Front|Back|Side)$/.test(name) && !seen.has(node)) {
        const nodes = chainFromRoot(node);
        if (nodes.length < 2) return;
        for (const n of nodes) {
          seen.add(n);
          n.matrixAutoUpdate = true;
        }
        const p0w = new THREE.Vector3();
        const p1w = new THREE.Vector3();
        nodes[0].getWorldPosition(p0w);
        nodes[1].getWorldPosition(p1w);
        const r0 = toLocal(p0w, this._hipsPos, this._hipsInvQuat);
        const r1Raw = toLocal(p1w, this._hipsPos, this._hipsInvQuat);
        const dir = r1Raw.clone().sub(r0);
        if (dir.lengthSq() > 1e-10) dir.normalize();
        else dir.set(0, -1, 0);
        // Extend simulated Baryx skirt panel down to the actual visual pleated hem (~0.29 m)
        // so thigh tapered-capsule colliders push the entire skirt outward with zero clipping!
        const restLocalPts = [
          r0.clone(),
          r0.clone().addScaledVector(dir, SKIRT_SIM_LEN * 0.5),
          r0.clone().addScaledVector(dir, SKIRT_SIM_LEN),
        ];
        const ax = nodes[1].position.clone();
        if (ax.lengthSq() > 1e-10) ax.normalize();
        else ax.set(0, -1, 0);
        this.skirtChains.push({
          nodes,
          restLocalPts,
          restLocalQuats: [nodes[0].quaternion.clone()],
          boneAxes: [ax],
          vertStart: 0,
        });
      }
    });

    let cursor = 0;
    for (const ch of this.hairChains) {
      ch.vertStart = cursor;
      cursor += ch.restLocalPts.length;
    }
    this.hairTotalVerts = cursor;
    for (const ch of this.skirtChains) {
      ch.vertStart = cursor;
      cursor += ch.restLocalPts.length;
    }
    this.skirtTotalVerts = cursor - this.hairTotalVerts;
    this.totalVerts = cursor;
  }

  _buildDebugMeshes() {
    // Hair Cosserat rod line overlay (electric cyan).
    let hairSegs = 0;
    for (const ch of this.hairChains) hairSegs += ch.restLocalPts.length - 1;
    const hairGeo = new THREE.BufferGeometry();
    hairGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(hairSegs * 6), 3));
    this.debugHairLines = new THREE.LineSegments(
      hairGeo,
      new THREE.LineBasicMaterial({ color: 0x45eff5, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    this.debugHairLines.renderOrder = 20;
    this.debugGroup.add(this.debugHairLines);

    // Skirt coupled cloth ring overlay (sakura pink: vertical warps + circumferential weft rings).
    const skirtSegs = this.skirtChains.length * 2 + (this.skirtChains.length >= 3 ? this.skirtChains.length * 2 : 0);
    const skirtGeo = new THREE.BufferGeometry();
    skirtGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(skirtSegs * 6), 3));
    this.debugSkirtLines = new THREE.LineSegments(
      skirtGeo,
      new THREE.LineBasicMaterial({ color: 0xff7aa8, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    this.debugSkirtLines.renderOrder = 21;
    this.debugGroup.add(this.debugSkirtLines);

    // Wireframe collider capsules & spheres (amber-mint) matching live LocalCollider3d proxies.
    const colMat = new THREE.MeshBasicMaterial({
      color: 0x62f2c4,
      wireframe: true,
      transparent: true,
      opacity: 0.52,
      depthTest: false,
    });
    const sphereGeo = new THREE.SphereGeometry(1, 10, 8);
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, true);
    for (let i = 0; i < 10; i++) {
      const m = new THREE.Mesh(i < 2 ? sphereGeo : cylGeo, colMat);
      m.visible = false;
      m.renderOrder = 19;
      this.debugGroup.add(m);
      this.debugColliderMeshes.push(m);
    }
  }

  _writeStaging(count) {
    const ptr = this.api.vrm_staging_f32_ptr(count);
    const view = new Float32Array(this.api.memory.buffer, ptr, count);
    view.set(this._staging.subarray(0, count));
  }

  resetPhysics() {
    if (!this.vrm) return false;
    this.api.vrm_begin_init();

    // Register all hair chains (kind = 0) and skirt chains (kind = 1).
    for (const ch of this.hairChains) {
      let o = 0;
      for (const p of ch.restLocalPts) {
        this._staging[o++] = p.x;
        this._staging[o++] = p.y;
        this._staging[o++] = p.z;
      }
      this._writeStaging(o);
      this.api.vrm_add_chain(0, ch.restLocalPts.length);
    }
    for (const ch of this.skirtChains) {
      let o = 0;
      for (const p of ch.restLocalPts) {
        this._staging[o++] = p.x;
        this._staging[o++] = p.y;
        this._staging[o++] = p.z;
      }
      this._writeStaging(o);
      this.api.vrm_add_chain(1, ch.restLocalPts.length);
    }

    // Pose character cleanly at tick 0 before finalizing WASM world.
    this._applyHumanoidPose(0, 0);
    const headNode = this.vrm.humanoid.getRawBoneNode('head');
    const hipsNode = this.vrm.humanoid.getRawBoneNode('hips');
    headNode.getWorldPosition(this._headPos);
    headNode.getWorldQuaternion(this._headQuat);
    hipsNode.getWorldPosition(this._hipsPos);
    hipsNode.getWorldQuaternion(this._hipsQuat);

    this._staging.set([
      this._headPos.x, this._headPos.y, this._headPos.z,
      this._headQuat.x, this._headQuat.y, this._headQuat.z, this._headQuat.w,
      this._hipsPos.x, this._hipsPos.y, this._hipsPos.z,
      this._hipsQuat.x, this._hipsQuat.y, this._hipsQuat.z, this._hipsQuat.w,
    ], 0);
    this._writeStaging(14);
    const ok = this.api.vrm_finalize_init() === 1;
    if (ok) {
      this._syncVrmBonesFromWasm();
    }
    return ok;
  }

  _applyHumanoidPose(tick, spinAngle) {
    const t = tick * DT;
    const h = this.vrm.humanoid;

    // 6.6 s physical showcase loop (zero fake wind in default mode):
    //   0.00..1.00 s: Calm idle pause — hair hangs straight down under 1.0g gravity.
    //   1.00..2.05 s: Brisk LEFT turn (+72 deg) & hold — hair whips right, then settles down!
    //   2.05..3.30 s: Brisk RIGHT turn (+72 -> -72 deg) & hold — hair whips left, then settles down!
    //   3.30..4.40 s: Return to center + playful side-step stride.
    //   4.40..5.55 s: Smooth 360 deg idol twirl — centrifugal flare of long hair & pleated skirt.
    //   5.55..6.60 s: Crisp stop & natural gravity cascade back down.
    const smooth = (u) => {
      const c = Math.max(0, Math.min(1, u));
      return c * c * (3 - 2 * c);
    };
    const cycle = 6.6;
    const phaseT = t % cycle;

    let x = 0;
    let z = 0;
    let bodyYaw = 0;
    let headTurn = 0;
    let walkWeight = 0;
    let twirlWeight = 0;

    if (phaseT < 1.0) {
      // Calm standing pose so gravity hang is immediately visible.
      bodyYaw = 0;
    } else if (phaseT < 2.05) {
      // Brisk turn left (+1.25 rad in 0.42 s) then hold 0.63 s so hair visibly whips & falls back.
      const s = smooth((phaseT - 1.0) / 0.42);
      bodyYaw = 1.25 * s;
      headTurn = 0.28 * s;
      x = 0.14 * s;
    } else if (phaseT < 3.30) {
      // Brisk turn right (+1.25 -> -1.25 rad in 0.56 s) then hold 0.69 s so hair whips opposite side!
      const s = smooth((phaseT - 2.05) / 0.56);
      bodyYaw = 1.25 - 2.50 * s;
      headTurn = 0.28 - 0.56 * s;
      x = 0.14 - 0.28 * s;
    } else if (phaseT < 4.40) {
      // Return to front center with lively runway stride.
      const u = (phaseT - 3.30) / 1.10;
      const s = smooth(u);
      bodyYaw = -1.25 * (1 - s);
      headTurn = -0.28 * (1 - s);
      x = -0.14 * (1 - s) + 0.18 * Math.sin(u * Math.PI);
      z = 0.22 * Math.sin(u * Math.PI);
      walkWeight = Math.sin(u * Math.PI);
    } else if (phaseT < 5.55) {
      // Graceful 360 deg idol twirl.
      const u = (phaseT - 4.40) / 1.15;
      bodyYaw = TAU * smooth(u);
      twirlWeight = Math.sin(u * Math.PI);
    } else {
      // Crisp stop & settle back into calm standing pose.
      bodyYaw = 0;
    }

    const stride = 6.8 * t;
    const bounce = 0.026 * walkWeight * Math.abs(Math.sin(stride));
    const legPitch = 0.46 * walkWeight * Math.sin(stride);

    this.characterRoot.position.set(x, bounce, z);
    this.characterRoot.rotation.set(0, bodyYaw + spinAngle, 0);

    // Normalized VRM 0.x bone space inside vrm.scene faces -Z, left = -X, right = +X:
    // +X rotation swings downward limbs toward -Z (character forward); -X bends knees backward (+Z).
    const setEuler = (name, rx, ry, rz) => {
      const node = h.getNormalizedBoneNode(name);
      if (node) node.rotation.set(rx, ry, rz, 'YXZ');
    };

    setEuler('hips', 0.02, 0.07 * walkWeight * Math.sin(stride), 0.03 * walkWeight * Math.cos(stride));
    setEuler('spine', 0.02, -0.04 * walkWeight * Math.sin(stride), -0.02 * walkWeight * Math.cos(stride));
    setEuler('chest', 0.02, 0.12 * headTurn, 0);
    setEuler('neck', 0.02 * Math.sin(t * 1.4), 0.35 * headTurn, 0.03 * headTurn);
    setEuler('head', -0.02 + 0.025 * Math.sin(t * 1.6), 0.65 * headTurn, 0.05 * headTurn);

    // Legs: smooth natural stride during walk phase, poised stance during pauses & turns.
    const poseLeg = (sidePrefix, pitch) => {
      const kneeBend = Math.max(0.05, pitch > 0 ? pitch * 0.58 : -pitch * 0.78);
      setEuler(`${sidePrefix}UpperLeg`, pitch, 0, sidePrefix === 'left' ? -0.03 : 0.03);
      setEuler(`${sidePrefix}LowerLeg`, -kneeBend, 0, 0);
      setEuler(`${sidePrefix}Foot`, kneeBend * 0.35 - pitch * 0.15, 0, 0);
    };
    poseLeg('left', legPitch);
    poseLeg('right', -legPitch);

    // Arms: gracefully lowered with relaxed feminine elbow curve (soft lift on twirls, never stiff A-pose).
    const poseArm = (sidePrefix, side, swing) => {
      const upper = h.getNormalizedBoneNode(`${sidePrefix}UpperArm`);
      const lower = h.getNormalizedBoneNode(`${sidePrefix}LowerArm`);
      if (upper) {
        const lowerAngle = (1.28 - 0.24 * twirlWeight) * side;
        this._q0.setFromAxisAngle(AXIS_Z, lowerAngle);
        this._q1.setFromAxisAngle(AXIS_X, swing);
        upper.quaternion.copy(this._q1).multiply(this._q0);
      }
      if (lower) {
        const elbowBend = 0.42 + 0.34 * twirlWeight + Math.max(0, swing) * 0.35;
        lower.quaternion.setFromAxisAngle(AXIS_Y, -elbowBend * side);
      }
    };
    const armSwing = 0.40 * walkWeight * Math.sin(stride);
    poseArm('left', 1, -armSwing);
    poseArm('right', -1, armSwing);

    // Subtle expressive anime face: natural blink + cheerful smile during twirls / wind gusts.
    const expr = this.vrm.expressionManager;
    if (expr) {
      const blinkCycle = t % 3.6;
      const blink = blinkCycle > 3.42
        ? Math.sin(((blinkCycle - 3.42) / 0.18) * Math.PI)
        : 0;
      expr.setValue('blink', blink);
      const gusting = this.api.vrm_spin_active() || this.api.vrm_gust_ticks() > 0;
      const smile = Math.min(0.65, 0.22 + 0.35 * twirlWeight + (gusting ? 0.25 : 0));
      expr.setValue('happy', smile);
      expr.update();
    }

    h.update();
    this.characterRoot.updateMatrixWorld(true);
  }

  _packStepInputs() {
    const h = this.vrm.humanoid;
    const headNode = h.getRawBoneNode('head');
    const hipsNode = h.getRawBoneNode('hips');
    headNode.getWorldPosition(this._headPos);
    headNode.getWorldQuaternion(this._headQuat);
    this._headInvQuat.copy(this._headQuat).invert();
    hipsNode.getWorldPosition(this._hipsPos);
    hipsNode.getWorldQuaternion(this._hipsQuat);
    this._hipsInvQuat.copy(this._hipsQuat).invert();

    let o = 0;
    const pushPose = (p, q) => {
      this._staging[o++] = p.x;
      this._staging[o++] = p.y;
      this._staging[o++] = p.z;
      this._staging[o++] = q.x;
      this._staging[o++] = q.y;
      this._staging[o++] = q.z;
      this._staging[o++] = q.w;
    };
    pushPose(this._headPos, this._headQuat);
    pushPose(this._hipsPos, this._hipsQuat);

    // Live world positions of each skirt panel's root bone (parented to UpperLeg in VRM).
    for (const ch of this.skirtChains) {
      ch.nodes[0].getWorldPosition(this._v0);
      this._staging[o++] = this._v0.x;
      this._staging[o++] = this._v0.y;
      this._staging[o++] = this._v0.z;
    }

    const boneWorld = name => {
      const n = h.getRawBoneNode(name);
      const p = new THREE.Vector3();
      if (n) n.getWorldPosition(p);
      return p;
    };
    const pHead = this._headPos.clone();
    const pNeck = boneWorld('neck');
    const pChest = boneWorld('chest');
    const pUpperChest = boneWorld('upperChest');
    const pSpine = boneWorld('spine');
    const pHips = this._hipsPos.clone();
    const pLUpLeg = boneWorld('leftUpperLeg');
    const pLLoLeg = boneWorld('leftLowerLeg');
    const pLFoot = boneWorld('leftFoot');
    const pRUpLeg = boneWorld('rightUpperLeg');
    const pRLoLeg = boneWorld('rightLowerLeg');
    const pRFoot = boneWorld('rightFoot');
    const pLUpArm = boneWorld('leftUpperArm');
    const pLLoArm = boneWorld('leftLowerArm');
    const pRUpArm = boneWorld('rightUpperArm');
    const pRLoArm = boneWorld('rightLowerArm');

    const toLocalVec = (wp, origin, invQ, out) =>
      out.copy(wp).sub(origin).applyQuaternion(invQ);

    const pushSphere = (wp, r, origin, invQ, list) => {
      toLocalVec(wp, origin, invQ, this._v0);
      this._staging[o++] = 0;
      this._staging[o++] = this._v0.x;
      this._staging[o++] = this._v0.y;
      this._staging[o++] = this._v0.z;
      this._staging[o++] = 0;
      this._staging[o++] = 0;
      this._staging[o++] = 0;
      this._staging[o++] = r;
      this._staging[o++] = 0;
      list.push({ type: 0, a: wp.clone(), r });
    };
    const pushCap = (wa, wb, ra, rb, origin, invQ, list) => {
      toLocalVec(wa, origin, invQ, this._v0);
      toLocalVec(wb, origin, invQ, this._v1);
      this._staging[o++] = 1;
      this._staging[o++] = this._v0.x;
      this._staging[o++] = this._v0.y;
      this._staging[o++] = this._v0.z;
      this._staging[o++] = this._v1.x;
      this._staging[o++] = this._v1.y;
      this._staging[o++] = this._v1.z;
      this._staging[o++] = ra;
      this._staging[o++] = rb;
      list.push({ type: 1, a: wa.clone(), b: wb.clone(), ra, rb });
    };

    // Hair colliders (head local space): matched to Shino's VRM head/neck/chest proportions so
    // hair glides naturally over her shoulders and back with zero clipping and no awkward halo gap.
    this._lastHairCols = [];
    const headDome = pHead.clone().add(new THREE.Vector3(0, 0.095, -0.008).applyQuaternion(this._headQuat));
    pushSphere(headDome, 0.100, this._headPos, this._headInvQuat, this._lastHairCols);
    pushCap(pNeck, pUpperChest, 0.056, 0.104, this._headPos, this._headInvQuat, this._lastHairCols);
    pushCap(pChest, pSpine, 0.108, 0.102, this._headPos, this._headInvQuat, this._lastHairCols);
    pushCap(pLUpArm, pLLoArm, 0.052, 0.042, this._headPos, this._headInvQuat, this._lastHairCols);
    pushCap(pRUpArm, pRLoArm, 0.052, 0.042, this._headPos, this._headInvQuat, this._lastHairCols);

    // Skirt colliders (hips local space): pelvis shield + generous thighs + shins!
    this._lastSkirtCols = [];
    const pelvisCenter = pHips.clone().add(new THREE.Vector3(0, -0.04, 0));
    pushSphere(pelvisCenter, 0.118, this._hipsPos, this._hipsInvQuat, this._lastSkirtCols);
    pushCap(pLUpLeg, pLLoLeg, 0.092, 0.070, this._hipsPos, this._hipsInvQuat, this._lastSkirtCols);
    pushCap(pRUpLeg, pRLoLeg, 0.092, 0.070, this._hipsPos, this._hipsInvQuat, this._lastSkirtCols);
    pushCap(pLLoLeg, pLFoot, 0.068, 0.050, this._hipsPos, this._hipsInvQuat, this._lastSkirtCols);
    pushCap(pRLoLeg, pRFoot, 0.068, 0.050, this._hipsPos, this._hipsInvQuat, this._lastSkirtCols);

    this._writeStaging(o);
    return {
      hairColCount: this._lastHairCols.length,
      skirtColCount: this._lastSkirtCols.length,
    };
  }

  _syncVrmBonesFromWasm() {
    const len = this.api.vrm_out_positions_len();
    if (len < this.totalVerts * 3) return;
    const ptr = this.api.vrm_out_positions_ptr();
    const pos = new Float32Array(this.api.memory.buffer, ptr, len);

    const readV = (idx, out) => {
      const b = idx * 3;
      out.set(pos[b], pos[b + 1], pos[b + 2]);
    };

    const aimBone = (node, restLocalQ, boneAxis, fromIdx, toIdx, maxAngle = 0) => {
      readV(fromIdx, this._v0);
      readV(toIdx, this._v1);
      this._v2.copy(this._v1).sub(this._v0);
      if (this._v2.lengthSq() < 1e-10) return;
      this._v2.normalize();

      node.parent.getWorldQuaternion(this._q0);
      this._q1.copy(this._q0).multiply(restLocalQ);
      this._v3.copy(boneAxis).applyQuaternion(this._q1).normalize();

      this._q2.setFromUnitVectors(this._v3, this._v2);
      if (maxAngle > 0) {
        const dot = Math.max(-1, Math.min(1, this._v3.dot(this._v2)));
        const angle = Math.acos(dot);
        if (angle > maxAngle) {
          this._q2.slerp(new THREE.Quaternion(), 1 - maxAngle / angle);
        }
      }
      this._q3.copy(this._q2).multiply(this._q1);
      node.quaternion.copy(this._q0).invert().multiply(this._q3);
      node.updateMatrix();
      node.updateMatrixWorld(true);
    };

    // 1. Write solved Baryx Cosserat hair positions back onto all 15 VRM hair bone chains.
    for (const ch of this.hairChains) {
      const segs = ch.nodes.length - 1;
      for (let k = 0; k < segs; k++) {
        aimBone(ch.nodes[k], ch.restLocalQuats[k], ch.boneAxes[k], ch.vertStart + k, ch.vertStart + k + 1);
      }
    }

    // 2. Write solved Baryx coupled skirt panel hem directions back onto all 6 VRM skirt bones
    //    (tasteful 38 deg anime cone limit keeps pleated hem dynamic without over-flipping).
    for (const ch of this.skirtChains) {
      aimBone(ch.nodes[0], ch.restLocalQuats[0], ch.boneAxes[0], ch.vertStart, ch.vertStart + 2, 0.66);
    }

    // 3. Update physics debug overlay geometry when visible.
    if (this.debugGroup.visible) {
      this._updateDebugGeometry(pos);
    }
  }

  _updateDebugGeometry(pos) {
    // Hair Cosserat segments.
    const hAttr = this.debugHairLines.geometry.getAttribute('position');
    const hArr = hAttr.array;
    let ho = 0;
    for (const ch of this.hairChains) {
      for (let k = 0; k + 1 < ch.restLocalPts.length; k++) {
        const a = (ch.vertStart + k) * 3;
        const b = (ch.vertStart + k + 1) * 3;
        hArr[ho++] = pos[a]; hArr[ho++] = pos[a + 1]; hArr[ho++] = pos[a + 2];
        hArr[ho++] = pos[b]; hArr[ho++] = pos[b + 1]; hArr[ho++] = pos[b + 2];
      }
    }
    hAttr.needsUpdate = true;

    // Skirt coupled cloth segments (warps + circumferential rings).
    const sAttr = this.debugSkirtLines.geometry.getAttribute('position');
    const sArr = sAttr.array;
    let so = 0;
    for (const ch of this.skirtChains) {
      for (let k = 0; k < 2; k++) {
        const a = (ch.vertStart + k) * 3;
        const b = (ch.vertStart + k + 1) * 3;
        sArr[so++] = pos[a]; sArr[so++] = pos[a + 1]; sArr[so++] = pos[a + 2];
        sArr[so++] = pos[b]; sArr[so++] = pos[b + 1]; sArr[so++] = pos[b + 2];
      }
    }
    if (this.skirtChains.length >= 3) {
      // Connect skirt panels in angular ring order (Front -> Side -> Back -> ...).
      const ordered = [...this.skirtChains].sort((a, b) => {
        const pa = a.restLocalPts[2], pb = b.restLocalPts[2];
        return Math.atan2(pa.x, pa.z) - Math.atan2(pb.x, pb.z);
      });
      for (let i = 0; i < ordered.length; i++) {
        const ca = ordered[i];
        const cb = ordered[(i + 1) % ordered.length];
        for (let r = 1; r <= 2; r++) {
          const a = (ca.vertStart + r) * 3;
          const b = (cb.vertStart + r) * 3;
          sArr[so++] = pos[a]; sArr[so++] = pos[a + 1]; sArr[so++] = pos[a + 2];
          sArr[so++] = pos[b]; sArr[so++] = pos[b + 1]; sArr[so++] = pos[b + 2];
        }
      }
    }
    sAttr.needsUpdate = true;

    // Collider meshes (2 spheres + 8 capsules).
    const spheres = [
      ...this._lastHairCols.filter(c => c.type === 0),
      ...this._lastSkirtCols.filter(c => c.type === 0),
    ];
    const caps = [
      ...this._lastHairCols.filter(c => c.type === 1),
      ...this._lastSkirtCols.filter(c => c.type === 1),
    ];
    for (let i = 0; i < 2; i++) {
      const m = this.debugColliderMeshes[i];
      const s = spheres[i];
      if (s) {
        m.visible = true;
        m.position.copy(s.a);
        m.scale.setScalar(s.r);
      } else {
        m.visible = false;
      }
    }
    for (let i = 0; i < 8; i++) {
      const m = this.debugColliderMeshes[2 + i];
      const c = caps[i];
      if (c) {
        this._v0.copy(c.b).sub(c.a);
        const len = Math.max(0.01, this._v0.length());
        m.visible = true;
        m.position.copy(c.a).addScaledVector(this._v0, 0.5);
        m.quaternion.setFromUnitVectors(AXIS_Y, this._v0.normalize());
        const r = (c.ra + c.rb) * 0.5;
        m.scale.set(r, len + r * 0.6, r);
      } else {
        m.visible = false;
      }
    }
  }

  step() {
    if (!this.ready || !this.vrm) return true;
    const nextTick = this.api.vrm_tick() + 1;
    const gustActive = this.api.vrm_spin_active() || this.api.vrm_gust_ticks() > 0;
    let nextSpin = this.api.vrm_spin_angle();
    if (gustActive) {
      nextSpin += (this.api.vrm_spin_active() ? 5.6 : 7.6) * DT;
      if (nextSpin > TAU) nextSpin -= TAU;
    }
    this._applyHumanoidPose(nextTick, nextSpin);
    const { hairColCount, skirtColCount } = this._packStepInputs();
    const ok = this.api.vrm_step(hairColCount, skirtColCount) === 1;
    if (ok) {
      this._syncVrmBonesFromWasm();
    }
    return ok;
  }

  toggleSpinGust() {
    return this.ready ? this.api.vrm_toggle_spin_gust() === 1 : false;
  }

  triggerWindGust() {
    return this.ready ? this.api.vrm_trigger_wind_gust() === 1 : false;
  }

  spinActive() {
    return this.ready ? this.api.vrm_spin_active() === 1 : false;
  }

  captureSnapshot() {
    return this.ready ? this.api.vrm_capture_snapshot() === 1 : false;
  }

  restoreSnapshot() {
    if (!this.ready) return false;
    const ok = this.api.vrm_restore_snapshot() === 1;
    if (ok) {
      this._applyHumanoidPose(this.api.vrm_tick(), this.api.vrm_spin_angle());
      this._syncVrmBonesFromWasm();
    }
    return ok;
  }

  getTick() {
    return this.ready ? this.api.vrm_tick() : 0;
  }

  getVertCount() {
    return this.ready ? this.api.vrm_vert_count() : 0;
  }

  digestHex() {
    if (!this.ready) return '0000000000000000';
    return hexWord(this.api.vrm_digest_word(0)) + hexWord(this.api.vrm_digest_word(1));
  }

  setActive(on) {
    this.active = on;
    this.canvas.hidden = !(on && this.ready);
  }

  render(yaw, pitch, distance, targetY, viewMode, showBodies, hasOverlays) {
    if (!this.ready || !this.active) return;
    this.canvas.hidden = false;

    const rect = this.viewport.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }

    // Sync view mode: Solid (1) -> opaque MToon; X-Ray (2) -> crisp aqua glass + Baryx physics overlay;
    // Wire (0) -> pure Baryx physics rods/skirt/colliders.
    if (viewMode !== this._savedViewMode || showBodies !== this._savedShowBodies) {
      this._savedViewMode = viewMode;
      this._savedShowBodies = showBodies;
      const showMesh = showBodies && viewMode !== 0;
      const xray = viewMode === 2;
      this.vrm.scene.visible = showMesh;
      for (const entry of this.meshes) {
        entry.mesh.material = xray ? this.xrayMaterial : entry.origMaterial;
      }
    }

    const showDebug = viewMode === 0 || viewMode === 2 || hasOverlays;
    this.debugGroup.visible = showDebug;
    if (showDebug) {
      const len = this.api.vrm_out_positions_len();
      if (len >= this.totalVerts * 3) {
        const ptr = this.api.vrm_out_positions_ptr();
        this._updateDebugGeometry(new Float32Array(this.api.memory.buffer, ptr, len));
      }
    }

    // Swirling wind streamlines follow the character during gusts.
    const gusting = this.api.vrm_spin_active() || this.api.vrm_gust_ticks() > 0;
    this.windGroup.visible = gusting;
    if (gusting) {
      this.windGroup.position.set(this.characterRoot.position.x, 0, this.characterRoot.position.z);
      this.windGroup.rotation.y = this.api.vrm_tick() * 0.14;
    }

    // Match Playground orbit camera exactly (centered smoothly on character height).
    const sy = Math.sin(yaw), cy = Math.cos(yaw);
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    const focusY = targetY;
    const focusX = this.characterRoot.position.x * 0.35;
    const focusZ = this.characterRoot.position.z * 0.35;
    this.camera.position.set(
      focusX + sy * cp * distance,
      focusY + sp * distance,
      focusZ + cy * cp * distance,
    );
    this.camera.lookAt(focusX, focusY, focusZ);
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.disposed = true;
    this.xrayMaterial.dispose();
    this.renderer.dispose();
    if (this.vrm) {
      VRMUtils.deepDispose(this.vrm.scene);
    }
    this.canvas.remove();
  }
}
