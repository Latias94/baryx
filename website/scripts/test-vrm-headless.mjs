// Headless End-to-End VRM + Baryx WASM Integration Contract Test.
//
// Bridges pure Rust unit tests and visual browser inspection in CI without needing a GPU or eyes:
// 1. Loads the real `sendagaya-shino-cc0.vrm` via `three` + `@pixiv/three-vrm` (`VRMLoaderPlugin`).
// 2. Asserts `@pixiv/three-vrm` leaves SpringBone joints with `matrixAutoUpdate === false`
//    (reproducing the exact host-engine contract trap that silently froze skinning matrices!).
// 3. Instantiates `baryx_demo.wasm`, initializes all 15 hair chains + 6 skirt chains, drives
//    deterministic translation + rotation + abrupt stop + Spin Gust, and executes the exact
//    matrix sync + `SkinnedMesh.skeleton.update()` path used by `vrm-anime-stage.js`.
// 4. Directly asserts:
//    - `skeleton.boneMatrices` changed non-trivially and finitely on BOTH hair & skirt meshes;
//    - Real skinned hair vertices (Bone 0 upper zone AND tip zone) moved smoothly without root kink;
//    - Real skinned skirt hem vertices flared non-trivially with zero NaN/explosion;
//    - 0-bit BLAKE3 snapshot capture/restore matches exact skinned vertex positions!

import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

// Minimal DOM/ImageBitmap shims so GLTFLoader parses glTF buffers/skeletons headlessly in Node.
globalThis.self = globalThis;
globalThis.document = { createElementNS: () => ({}) };
globalThis.ImageBitmap = class {};
globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });

const DT = 1 / 60;
const SKIRT_SIM_LEN = 0.17;

function chainFromRoot(root) {
  const nodes = [root];
  let cur = root;
  while (cur.children && cur.children.length > 0) {
    cur = cur.children[0];
    nodes.push(cur);
  }
  return nodes;
}

const glb = fs.readFileSync(new URL('../public/models/sendagaya-shino-cc0.vrm', import.meta.url));
const ab = glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.byteLength);
const loader = new GLTFLoader();
loader.register(parser => new VRMLoaderPlugin(parser));
const gltf = await new Promise((resolve, reject) => loader.parse(ab, '', resolve, reject));
const vrm = gltf.userData.vrm;
assert.ok(vrm, 'VRM userData missing');
VRMUtils.rotateVRM0(vrm);

const characterRoot = new THREE.Group();
characterRoot.add(vrm.scene);
vrm.humanoid.resetNormalizedPose();
vrm.humanoid.update();
characterRoot.updateMatrixWorld(true);

const headNode = vrm.humanoid.getRawBoneNode('head');
const hipsNode = vrm.humanoid.getRawBoneNode('hips');
const headPos = new THREE.Vector3();
const headQuat = new THREE.Quaternion();
const headInvQuat = new THREE.Quaternion();
const hipsPos = new THREE.Vector3();
const hipsQuat = new THREE.Quaternion();
const hipsInvQuat = new THREE.Quaternion();
headNode.getWorldPosition(headPos);
headNode.getWorldQuaternion(headQuat);
headInvQuat.copy(headQuat).invert();
hipsNode.getWorldPosition(hipsPos);
hipsNode.getWorldQuaternion(hipsQuat);
hipsInvQuat.copy(hipsQuat).invert();

const toLocal = (wp, origin, invQ) => wp.clone().sub(origin).applyQuaternion(invQ);

// Discover chains and verify @pixiv/three-vrm indeed set `matrixAutoUpdate === false` by default!
const hairChains = [];
const skirtChains = [];
const seen = new Set();
let initiallyFrozenBones = 0;

vrm.scene.traverse(node => {
  const name = node.name || '';
  if (name.startsWith('HairJoint-') && !seen.has(node)) {
    if ((node.parent?.name || '').startsWith('HairJoint-')) return;
    const nodes = chainFromRoot(node);
    if (nodes.length < 2) return;
    for (const n of nodes) {
      seen.add(n);
      if (n.matrixAutoUpdate === false) initiallyFrozenBones++;
      // Apply the exact fix from vrm-anime-stage.js!
      n.matrixAutoUpdate = true;
    }
    const restLocalPts = [];
    const restLocalQuats = [];
    const boneAxes = [];
    for (let k = 0; k < nodes.length; k++) {
      const wp = new THREE.Vector3();
      nodes[k].getWorldPosition(wp);
      restLocalPts.push(toLocal(wp, headPos, headInvQuat));
      if (k + 1 < nodes.length) {
        restLocalQuats.push(nodes[k].quaternion.clone());
        boneAxes.push(nodes[k + 1].position.clone().normalize());
      }
    }
    hairChains.push({ nodes, restLocalPts, restLocalQuats, boneAxes, vertStart: 0 });
  } else if (/^J_Sec_[LR]_Skirt(Front|Back|Side)$/.test(name) && !seen.has(node)) {
    const nodes = chainFromRoot(node);
    if (nodes.length < 2) return;
    for (const n of nodes) {
      seen.add(n);
      if (n.matrixAutoUpdate === false) initiallyFrozenBones++;
      n.matrixAutoUpdate = true;
    }
    const p0w = new THREE.Vector3();
    const p1w = new THREE.Vector3();
    nodes[0].getWorldPosition(p0w);
    nodes[1].getWorldPosition(p1w);
    const r0 = toLocal(p0w, hipsPos, hipsInvQuat);
    const r1Raw = toLocal(p1w, hipsPos, hipsInvQuat);
    const dir = r1Raw.clone().sub(r0).normalize();
    skirtChains.push({
      nodes,
      restLocalPts: [
        r0.clone(),
        r0.clone().addScaledVector(dir, SKIRT_SIM_LEN * 0.5),
        r0.clone().addScaledVector(dir, SKIRT_SIM_LEN),
      ],
      restLocalQuats: [nodes[0].quaternion.clone()],
      boneAxes: [nodes[1].position.clone().normalize()],
      vertStart: 0,
    });
  }
});

assert.equal(hairChains.length, 15, 'expected 15 VRM hair chains');
assert.equal(skirtChains.length, 6, 'expected 6 VRM skirt chains');
assert.ok(
  initiallyFrozenBones >= 60,
  `expected @pixiv/three-vrm to freeze SpringBone matrixAutoUpdate by default, saw ${initiallyFrozenBones}`,
);

let cursor = 0;
for (const ch of hairChains) {
  ch.vertStart = cursor;
  cursor += ch.restLocalPts.length;
}
for (const ch of skirtChains) {
  ch.vertStart = cursor;
  cursor += ch.restLocalPts.length;
}
const totalVerts = cursor;

// Locate real Hair & Body SkinnedMeshes + representative skinned vertices.
const hairMeshes = [];
const bodyMeshes = [];
vrm.scene.traverse(o => {
  if (!o.isSkinnedMesh) return;
  if (o.name.includes('Hair') || o.parent?.name?.includes('Hair')) hairMeshes.push(o);
  else if (o.name.includes('Body') || o.parent?.name?.includes('Body')) bodyMeshes.push(o);
});
assert.ok(hairMeshes.length > 0 && bodyMeshes.length > 0, 'expected Hair and Body SkinnedMeshes');

const longHairChain = hairChains.find(c => c.nodes[0].name.startsWith('HairJoint-b47a78b7'));
assert.ok(longHairChain, 'expected long back hair chain HairJoint-b47a78b7');

function findWeightedVertex(meshes, boneSet, maxY) {
  for (const m of meshes) {
    const pos = m.geometry.attributes.position;
    const si = m.geometry.attributes.skinIndex;
    const sw = m.geometry.attributes.skinWeight;
    for (let v = 0; v < pos.count; v++) {
      if (pos.getY(v) > maxY) continue;
      for (let k = 0; k < 4; k++) {
        if (sw.getComponent(v, k) > 0.6 && boneSet.has(m.skeleton.bones[si.getComponent(v, k)])) {
          return { mesh: m, index: v, restLocal: new THREE.Vector3().fromBufferAttribute(pos, v) };
        }
      }
    }
  }
  return null;
}

const hairTipSample = findWeightedVertex(hairMeshes, new Set(longHairChain.nodes.slice(-2)), 1.25);
const hairRootSample = findWeightedVertex(hairMeshes, new Set([longHairChain.nodes[0]]), 1.45);
const skirtSample = findWeightedVertex(
  bodyMeshes,
  new Set(skirtChains.map(c => c.nodes[0])),
  0.90,
);
assert.ok(hairTipSample, 'missing hair tip skinned vertex');
assert.ok(hairRootSample, 'missing hair Bone-0 skinned vertex');
assert.ok(skirtSample, 'missing skirt skinned vertex');

function evalSkinnedInFrame(sample, framePos, frameInvQ) {
  sample.mesh.skeleton.update();
  const p = sample.restLocal.clone();
  sample.mesh.applyBoneTransform(sample.index, p);
  p.applyMatrix4(sample.mesh.matrixWorld);
  return p.sub(framePos).applyQuaternion(frameInvQ);
}

// Instantiate real baryx_demo.wasm.
const wasmBytes = fs.readFileSync(new URL('../public/wasm/baryx_demo.wasm', import.meta.url));
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const api = instance.exports;

function writeStaging(vals) {
  const ptr = api.vrm_staging_f32_ptr(vals.length);
  new Float32Array(api.memory.buffer, ptr, vals.length).set(vals);
}

assert.equal(api.vrm_begin_init(), 1);
for (const ch of hairChains) {
  const flat = [];
  for (const p of ch.restLocalPts) flat.push(p.x, p.y, p.z);
  writeStaging(flat);
  assert.equal(api.vrm_add_chain(0, ch.restLocalPts.length), 1);
}
for (const ch of skirtChains) {
  const flat = [];
  for (const p of ch.restLocalPts) flat.push(p.x, p.y, p.z);
  writeStaging(flat);
  assert.equal(api.vrm_add_chain(1, ch.restLocalPts.length), 1);
}
writeStaging([
  headPos.x, headPos.y, headPos.z, headQuat.x, headQuat.y, headQuat.z, headQuat.w,
  hipsPos.x, hipsPos.y, hipsPos.z, hipsQuat.x, hipsQuat.y, hipsQuat.z, hipsQuat.w,
]);
assert.equal(api.vrm_finalize_init(), 1);
assert.equal(api.vrm_vert_count(), totalVerts);

const v0 = new THREE.Vector3();
const v1 = new THREE.Vector3();
const v2 = new THREE.Vector3();
const v3 = new THREE.Vector3();
const q0 = new THREE.Quaternion();
const q1 = new THREE.Quaternion();
const q2 = new THREE.Quaternion();
const q3 = new THREE.Quaternion();

function syncBonesFromWasm() {
  const len = api.vrm_out_positions_len();
  assert.ok(len >= totalVerts * 3);
  const pos = new Float32Array(api.memory.buffer, api.vrm_out_positions_ptr(), len);
  const readV = (idx, out) => out.set(pos[idx * 3], pos[idx * 3 + 1], pos[idx * 3 + 2]);
  const aimBone = (node, restLocalQ, boneAxis, fromIdx, toIdx, maxAngle = 0) => {
    readV(fromIdx, v0);
    readV(toIdx, v1);
    v2.copy(v1).sub(v0);
    if (v2.lengthSq() < 1e-10) return;
    v2.normalize();
    node.parent.getWorldQuaternion(q0);
    q1.copy(q0).multiply(restLocalQ);
    v3.copy(boneAxis).applyQuaternion(q1).normalize();
    q2.setFromUnitVectors(v3, v2);
    if (maxAngle > 0) {
      const dot = Math.max(-1, Math.min(1, v3.dot(v2)));
      const angle = Math.acos(dot);
      if (angle > maxAngle) q2.slerp(new THREE.Quaternion(), 1 - maxAngle / angle);
    }
    q3.copy(q2).multiply(q1);
    node.quaternion.copy(q0).invert().multiply(q3);
    node.updateMatrix();
    node.updateMatrixWorld(true);
  };
  for (const ch of hairChains) {
    for (let k = 0; k < ch.nodes.length - 1; k++) {
      aimBone(ch.nodes[k], ch.restLocalQuats[k], ch.boneAxes[k], ch.vertStart + k, ch.vertStart + k + 1);
    }
  }
  for (const ch of skirtChains) {
    aimBone(ch.nodes[0], ch.restLocalQuats[0], ch.boneAxes[0], ch.vertStart, ch.vertStart + 2, 0.66);
  }
}

// Baseline frame-0 bone matrices & skinned vertex positions.
syncBonesFromWasm();
hairTipSample.mesh.skeleton.update();
skirtSample.mesh.skeleton.update();
const hairBoneMatrices0 = new Float32Array(hairTipSample.mesh.skeleton.boneMatrices);
const bodyBoneMatrices0 = new Float32Array(skirtSample.mesh.skeleton.boneMatrices);
const hairTip0 = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
const hairRoot0 = evalSkinnedInFrame(hairRootSample, headPos, headInvQuat);
const skirt0 = evalSkinnedInFrame(skirtSample, hipsPos, hipsInvQuat);

const boneWorld = name => {
  const n = vrm.humanoid.getRawBoneNode(name);
  const p = new THREE.Vector3();
  if (n) n.getWorldPosition(p);
  return p;
};

function stepPose(x, y, z, yaw) {
  characterRoot.position.set(x, y, z);
  characterRoot.rotation.set(0, yaw, 0);
  vrm.humanoid.update();
  characterRoot.updateMatrixWorld(true);

  headNode.getWorldPosition(headPos);
  headNode.getWorldQuaternion(headQuat);
  headInvQuat.copy(headQuat).invert();
  hipsNode.getWorldPosition(hipsPos);
  hipsNode.getWorldQuaternion(hipsQuat);
  hipsInvQuat.copy(hipsQuat).invert();

  const buf = [
    headPos.x, headPos.y, headPos.z, headQuat.x, headQuat.y, headQuat.z, headQuat.w,
    hipsPos.x, hipsPos.y, hipsPos.z, hipsQuat.x, hipsQuat.y, hipsQuat.z, hipsQuat.w,
  ];
  for (const ch of skirtChains) {
    ch.nodes[0].getWorldPosition(v0);
    buf.push(v0.x, v0.y, v0.z);
  }
  const pushSph = (wp, r, o, invQ) => {
    const loc = toLocal(wp, o, invQ);
    buf.push(0, loc.x, loc.y, loc.z, 0, 0, 0, r, 0);
  };
  const pushCap = (wa, wb, ra, rb, o, invQ) => {
    const la = toLocal(wa, o, invQ);
    const lb = toLocal(wb, o, invQ);
    buf.push(1, la.x, la.y, la.z, lb.x, lb.y, lb.z, ra, rb);
  };
  const headDome = headPos.clone().add(new THREE.Vector3(0, 0.095, -0.008).applyQuaternion(headQuat));
  pushSph(headDome, 0.100, headPos, headInvQuat);
  pushCap(boneWorld('neck'), boneWorld('upperChest'), 0.056, 0.104, headPos, headInvQuat);
  pushCap(boneWorld('chest'), boneWorld('spine'), 0.108, 0.102, headPos, headInvQuat);

  const pelvis = hipsPos.clone().add(new THREE.Vector3(0, -0.04, 0));
  pushSph(pelvis, 0.118, hipsPos, hipsInvQuat);
  pushCap(boneWorld('leftUpperLeg'), boneWorld('leftLowerLeg'), 0.092, 0.070, hipsPos, hipsInvQuat);
  pushCap(boneWorld('rightUpperLeg'), boneWorld('rightLowerLeg'), 0.092, 0.070, hipsPos, hipsInvQuat);

  writeStaging(buf);
  assert.equal(api.vrm_step(3, 3), 1, 'vrm_step failed');
  syncBonesFromWasm();
}

// Phase 1 (Anti-Goodhart): Calm still-air gravity hang — hair MUST hang down naturally (never float!).
for (let i = 0; i < 90; i++) {
  stepPose(0, 0, 0, 0);
}
const stillTip = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
stepPose(0, 0, 0, 0);
const stillTipNext = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
const stillSpeed = stillTipNext.distanceTo(stillTip) / DT;
assert.ok(
  stillTip.y <= hairTip0.y + 0.025,
  `hair floated upward instead of hanging under gravity: restY=${hairTip0.y.toFixed(4)}, stillY=${stillTip.y.toFixed(4)}`,
);
assert.ok(
  Math.abs(stillTip.x - hairTip0.x) < 0.04,
  `hair drifted sideways with zero wind: restX=${hairTip0.x.toFixed(4)}, stillX=${stillTip.x.toFixed(4)}`,
);
assert.ok(stillSpeed < 0.12, `hair failed to settle in calm air: speed=${stillSpeed.toFixed(4)} m/s`);

// Phase 2 (Anti-Goodhart): Bidirectional left/right turning inertia sway with ZERO wind!
// Turn LEFT (+yaw): hair lags to -X on turn start, whips to +X on abrupt stop, then falls back!
// Turn RIGHT (-yaw): hair lags to +X on turn start, whips to -X on abrupt stop, then falls back!
let leftLagDx = 0;
let leftStopWhipDx = 0;
let yawCur = 0;
for (let i = 0; i < 20; i++) {
  yawCur += 4.5 * DT;
  stepPose(0, 0, 0, yawCur);
  const dx = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat).x - stillTip.x;
  if (dx < leftLagDx) leftLagDx = dx;
}
for (let i = 0; i < 75; i++) {
  stepPose(0, 0, 0, yawCur);
  const dx = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat).x - stillTip.x;
  if (i < 20 && dx > leftStopWhipDx) leftStopWhipDx = dx;
}
const settledAfterLeft = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
assert.ok(
  settledAfterLeft.y <= stillTip.y + 0.03,
  `hair did not fall back down after stopping left turn: settledY=${settledAfterLeft.y.toFixed(4)}, stillY=${stillTip.y.toFixed(4)}`,
);

let rightLagDx = 0;
let rightStopWhipDx = 0;
for (let i = 0; i < 20; i++) {
  yawCur -= 4.5 * DT;
  stepPose(0, 0, 0, yawCur);
  const dx = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat).x - stillTip.x;
  if (dx > rightLagDx) rightLagDx = dx;
}
for (let i = 0; i < 20; i++) {
  stepPose(0, 0, 0, yawCur);
  const dx = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat).x - stillTip.x;
  if (dx < rightStopWhipDx) rightStopWhipDx = dx;
}
assert.ok(
  leftLagDx < -0.035 && rightLagDx > 0.035,
  `hair lag on left/right turn start too weak or wrong sign: leftLagDx=${leftLagDx.toFixed(4)}, rightLagDx=${rightLagDx.toFixed(4)}`,
);
assert.ok(
  leftStopWhipDx > 0.05 && rightStopWhipDx < -0.05,
  `hair whip-through on abrupt stop too weak or wrong sign: leftStopWhipDx=${leftStopWhipDx.toFixed(4)}, rightStopWhipDx=${rightStopWhipDx.toFixed(4)}`,
);

// Phase 3: Spin Gust + full translation/rotation + abrupt stop + GPU skinning boneMatrices + 0-bit rollback.
function stepOne(tick) {
  const t = tick * DT;
  const moveT = Math.min(t, 70 * DT);
  const x = 0.75 * Math.sin(1.4 * moveT);
  const z = 0.35 * Math.sin(2.8 * moveT);
  const yaw = yawCur + 1.6 * moveT + api.vrm_spin_angle();
  stepPose(x, 0.02 * Math.abs(Math.sin(6 * t)), z, yaw);
}

assert.equal(api.vrm_toggle_spin_gust(), 1);
let maxHairTipDisp = 0;
let maxHairRootDisp = 0;
let maxSkirtDisp = 0;
let maxSeg0Deg = 0;
let maxSegMidDeg = 0;

for (let tick = 1; tick <= 120; tick++) {
  stepOne(tick);
  const tipLocal = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
  const rootLocal = evalSkinnedInFrame(hairRootSample, headPos, headInvQuat);
  const skirtLocal = evalSkinnedInFrame(skirtSample, hipsPos, hipsInvQuat);

  assert.ok(Number.isFinite(tipLocal.x) && Number.isFinite(tipLocal.y) && Number.isFinite(tipLocal.z));
  assert.ok(Number.isFinite(skirtLocal.x) && Number.isFinite(skirtLocal.y) && Number.isFinite(skirtLocal.z));

  maxHairTipDisp = Math.max(maxHairTipDisp, tipLocal.distanceTo(hairTip0));
  maxHairRootDisp = Math.max(maxHairRootDisp, rootLocal.distanceTo(hairRoot0));
  maxSkirtDisp = Math.max(maxSkirtDisp, skirtLocal.distanceTo(skirt0));

  // Measure actual Three.js world-matrix bone deflections along HairJoint-b47a78b7 (catches Bone-0 weld!).
  const p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), p2 = new THREE.Vector3(), p3 = new THREE.Vector3();
  longHairChain.nodes[0].getWorldPosition(p0);
  longHairChain.nodes[1].getWorldPosition(p1);
  longHairChain.nodes[2].getWorldPosition(p2);
  longHairChain.nodes[3].getWorldPosition(p3);
  const d0Sim = toLocal(p1, headPos, headInvQuat).sub(toLocal(p0, headPos, headInvQuat)).normalize();
  const d0Rest = longHairChain.restLocalPts[1].clone().sub(longHairChain.restLocalPts[0]).normalize();
  const d2Sim = toLocal(p3, headPos, headInvQuat).sub(toLocal(p2, headPos, headInvQuat)).normalize();
  const d2Rest = longHairChain.restLocalPts[3].clone().sub(longHairChain.restLocalPts[2]).normalize();
  maxSeg0Deg = Math.max(maxSeg0Deg, Math.acos(Math.max(-1, Math.min(1, d0Sim.dot(d0Rest)))) * 180 / Math.PI);
  maxSegMidDeg = Math.max(maxSegMidDeg, Math.acos(Math.max(-1, Math.min(1, d2Sim.dot(d2Rest)))) * 180 / Math.PI);
}

// Verify GPU skinning boneMatrices actually mutated!
const diffNorm = (a, b) => {
  let maxD = 0;
  for (let i = 0; i < a.length; i++) {
    assert.ok(Number.isFinite(b[i]), `non-finite boneMatrix entry at ${i}`);
    maxD = Math.max(maxD, Math.abs(a[i] - b[i]));
  }
  return maxD;
};
const hairMatDelta = diffNorm(hairBoneMatrices0, hairTipSample.mesh.skeleton.boneMatrices);
const bodyMatDelta = diffNorm(bodyBoneMatrices0, skirtSample.mesh.skeleton.boneMatrices);

assert.ok(hairMatDelta > 0.05, `Hair skeleton.boneMatrices barely changed (${hairMatDelta}) — matrixAutoUpdate bug?`);
assert.ok(bodyMatDelta > 0.05, `Body/Skirt skeleton.boneMatrices barely changed (${bodyMatDelta}) — matrixAutoUpdate bug?`);
assert.ok(maxHairTipDisp > 0.08, `Skinned hair tip barely moved (${maxHairTipDisp.toFixed(4)} m)`);
assert.ok(maxHairRootDisp > 0.008, `Skinned Bone-0 upper hair barely moved (${maxHairRootDisp.toFixed(4)} m)`);
assert.ok(maxSeg0Deg > 10.0, `Bone-0 hair segment appears welded rigid (${maxSeg0Deg.toFixed(1)} deg)`);
assert.ok(maxSkirtDisp > 0.02, `Skinned skirt hem barely moved (${maxSkirtDisp.toFixed(4)} m)`);

// Verify 0-bit BLAKE3 snapshot capture -> diverge -> restore -> exact replay!
assert.equal(api.vrm_capture_snapshot(), 1);
const digestWords = () => [0, 1, 2, 3, 4, 5, 6, 7].map(i => api.vrm_digest_word(i));
const savedDigest = digestWords();
for (let tick = 121; tick <= 150; tick++) stepOne(tick);
const forwardDigest = digestWords();
const forwardTip = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
assert.notDeepEqual(forwardDigest, savedDigest);

assert.equal(api.vrm_restore_snapshot(), 1);
assert.deepEqual(digestWords(), savedDigest);
for (let tick = 121; tick <= 150; tick++) stepOne(tick);
assert.deepEqual(digestWords(), forwardDigest);
const replayedTip = evalSkinnedInFrame(hairTipSample, headPos, headInvQuat);
assert.ok(
  replayedTip.distanceTo(forwardTip) < 1e-5,
  `replayed skinned hair tip drifted: ${replayedTip.distanceTo(forwardTip)}`,
);

console.log('HEADLESS VRM + BARYX SKINNED-MATRIX CONTRACT PASSED:', {
  initiallyFrozenBones,
  stillSpeed: +stillSpeed.toFixed(4),
  stillTipYDelta: +(stillTip.y - hairTip0.y).toFixed(4),
  leftLagDx: +leftLagDx.toFixed(4),
  leftStopWhipDx: +leftStopWhipDx.toFixed(4),
  rightLagDx: +rightLagDx.toFixed(4),
  rightStopWhipDx: +rightStopWhipDx.toFixed(4),
  hairMatDelta: +hairMatDelta.toFixed(4),
  bodyMatDelta: +bodyMatDelta.toFixed(4),
  maxHairRootDisp: +maxHairRootDisp.toFixed(4),
  maxHairTipDisp: +maxHairTipDisp.toFixed(4),
  maxSeg0Deg: +maxSeg0Deg.toFixed(1),
  maxSegMidDeg: +maxSegMidDeg.toFixed(1),
  maxSkirtDisp: +maxSkirtDisp.toFixed(4),
  rollback: '0-bit exact',
});
