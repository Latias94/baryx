import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import {
  paintLiveInspectorFrame,
  parseLiveInspectorFrame,
  validateLiveUrl,
} from '../src/components/live-inspector.js';

const bytes = await readFile(new URL('../public/wasm/baryx_demo.wasm', import.meta.url));
for (const path of [homedir(), fileURLToPath(new URL('../../', import.meta.url))]) {
  assert(!bytes.includes(path), 'absolute path in WASM');
}
const { module, instance: { exports: api } } = await WebAssembly.instantiate(bytes, {});
assert.deepEqual(WebAssembly.Module.imports(module), []);

function digest() {
  const words = Array.from({ length: 8 }, (_, i) => api.get_digest_word(i) >>> 0);
  assert(words.some(Boolean), 'missing digest');
  assert.deepEqual(words.slice(0, 2), [api.get_digest_hi() >>> 0, api.get_digest_lo() >>> 0]);
  return words;
}

function step(n) {
  for (let i = 0; i < n; i++) assert.equal(api.step_scene(), 1, 'step ' + api.get_tick());
}

const WAVE4B_ALL_LAYERS = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256;
const VIEW_SOLID = 1 << 11;
const VIEW_XRAY = 2 << 11;
const HIDE_BODIES = 1 << 13;

function geometry(flags = 1) {
  api.render_debug(flags, 0.35, 0.22, 15);
  checkLinesAndPoints();
}

function checkLinesAndPoints() {
  for (const [kind, stride] of [['line', 7], ['point', 5]]) {
    const count = api[kind + '_count']();
    assert(count > 0);
    const data = new Float32Array(api.memory.buffer, api[kind + '_buf_ptr'](), count * stride);
    // The last word is packed RGBA, not an f32 coordinate or point size.
    assert(data.every((v, i) => i % stride === stride - 1 || Number.isFinite(v)),
      `non-finite ${kind} vertex at tick ${api.get_tick()}`);
  }
}

function checkTriangles(flags, spec, label) {
  api.render_debug(flags, 0.35, 0.22, 15);
  const count = api.tri_count();
  assert(count > 0, `${spec.name} (${label}): expected tri_count > 0`);
  const ptr = api.tri_buf_ptr();
  const floats = new Float32Array(api.memory.buffer, ptr, count * 11);
  const words = new Uint32Array(api.memory.buffer, ptr, count * 11);
  for (let i = 0; i < count; i++) {
    const base = i * 11;
    for (let k = 0; k < 9; k++) {
      assert(Number.isFinite(floats[base + k]), `${spec.name} (${label}): non-finite tri vertex`);
    }
    const mask = words[base + 10];
    assert.equal(mask & ~31, 0, `${spec.name} (${label}): unfinalized edge_mask=${mask}`);
  }
  return count;
}

function checkWave4bDebug(spec) {
  const bodies = api.get_body_count();
  const awake = api.get_awake_count();
  const sleeping = api.get_sleeping_count();
  const islands = api.get_island_count();
  const contacts = api.get_contact_count();
  for (const [name, value] of [
    ['awake', awake],
    ['sleeping', sleeping],
    ['islands', islands],
    ['contacts', contacts],
  ]) {
    assert(Number.isInteger(value) && value >= 0, `${spec.name}: invalid ${name}=${value}`);
  }
  assert(
    awake + sleeping <= bodies,
    `${spec.name}: invalid awake(${awake}) + sleeping(${sleeping}) for bodies(${bodies})`,
  );
  if (spec.id === 3 || spec.id === 12) {
    assert.equal(awake + sleeping, 0, `${spec.name}: virtual/softbody scene has no dynamic bodies`);
    assert.equal(islands, 0, `${spec.name}: virtual/softbody scene has no dynamic islands`);
  } else {
    assert(awake + sleeping >= 1, `${spec.name}: expected >= 1 dynamic body`);
    assert(islands >= 1, `${spec.name}: expected >= 1 island, got ${islands}`);
  }

  geometry(0);
  assert.equal(api.tri_count(), 0, `${spec.name}: Wire mode should emit 0 triangles`);
  const baseLines = api.line_count();
  for (let mode = 0; mode <= 3; mode++) {
    geometry(WAVE4B_ALL_LAYERS | (mode << 9));
    assert(
      api.line_count() > baseLines,
      `${spec.name} color mode ${mode}: Wave 4B layers did not add debug geometry`,
    );
  }

  const solidTris = checkTriangles(VIEW_SOLID, spec, 'Solid');
  const xrayTris = checkTriangles(VIEW_XRAY, spec, 'X-Ray');
  assert.equal(xrayTris, solidTris, `${spec.name}: X-Ray triangle count should match Solid`);
  assert(api.line_count() > 0, `${spec.name}: X-Ray should emit wireframe lines`);

  api.render_debug(VIEW_SOLID | HIDE_BODIES, 0.35, 0.22, 15);
  if (spec.id !== 15) {
    assert.equal(api.tri_count(), 0, `${spec.name}: hide_bodies should suppress body triangles`);
  }
  api.render_debug(VIEW_SOLID | HIDE_BODIES | 2, 0.35, 0.22, 15);
  if (spec.id !== 15) {
    assert.equal(api.tri_count(), 0, `${spec.name}: hide_bodies + AABBs should emit 0 body tris`);
  }
  assert(api.line_count() > 0, `${spec.name}: hide_bodies + AABBs should keep overlay lines`);

  return { awake, sleeping, islands, contacts, solidTris };
}

function dynamicY(count) {
  return Array.from({ length: count }, (_, i) => {
    const y = api.get_dynamic_body_y(i);
    assert(Number.isFinite(y), 'missing dynamic body height ' + i);
    return y;
  });
}

function clothVertices() {
  const clothLines = 220;
  const count = api.line_count();
  assert(count >= clothLines, 'missing cloth debug lines');
  const data = new Float32Array(api.memory.buffer, api.line_buf_ptr(), count * 7);
  const vertices = [];
  for (let i = count - clothLines; i < count; i++) {
    const base = i * 7 + 3;
    vertices.push(data[base], data[base + 1], data[base + 2]);
  }
  assert(vertices.every(Number.isFinite), 'non-finite cloth vertex');
  return vertices;
}

function maxDisplacement(before, after) {
  let max = 0;
  for (let i = 0; i < before.length; i += 3) {
    max = Math.max(max, Math.hypot(
      after[i] - before[i], after[i + 1] - before[i + 1], after[i + 2] - before[i + 2],
    ));
  }
  return max;
}

// Per-scene telemetry gate specification: 300..1800 ticks verifying finite transforms/velocities,
// zero floor/arena escapes, and bounded kinetic/angular energy across all non-VRM WASM scenes.
// (Scene 12 is pure VRM and verified end-to-end below + in test-vrm-headless.mjs.)
const SCENES = [
  { id: 0,  name: 'pyramid-3d',       bodies: 46,  ticks: 360,  minY: 0.15,  maxY: 11.5, maxRadius: 12.0, maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  { id: 1,  name: 'tower-50',         bodies: 51,  ticks: 600,  minY: -0.05, maxY: 22.5, maxRadius: 12.0, maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  { id: 2,  name: 'tumbler-2d',       bodies: 49,  ticks: 480,  minY: -5.65, maxY: 5.65, maxRadius: 5.8,  maxLinSpeed: 25.0, maxAngSpeed: 35.0 },
  { id: 3,  name: 'character-stairs', bodies: 8,   ticks: 480,  minY: -0.2,  maxY: 6.0,  maxRadius: 10.0, maxLinSpeed: 20.0, maxAngSpeed: 25.0 },
  { id: 4,  name: 'ragdoll-active',   bodies: 15,  ticks: 360,  minY: -0.25, maxY: 6.0,  maxRadius: 8.0,  maxLinSpeed: 25.0, maxAngSpeed: 100.0 },
  { id: 5,  name: 'rollback-3d',      bodies: 16,  ticks: 360,  minY: 0.15,  maxY: 8.0,  maxRadius: 10.0, maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  { id: 6,  name: 'vehicle-3d',       bodies: 6,   ticks: 1800, minY: 0.25,  maxY: 3.0,  maxRadius: 9.0,  maxLinSpeed: 25.0, maxAngSpeed: 20.0 },
  { id: 7,  name: 'joints-bridge',    bodies: 14,  ticks: 420,  minY: 0.0,   maxY: 6.0,  maxRadius: 10.0, maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  { id: 8,  name: 'softbody-cloth',   bodies: 2,   ticks: 360,  minY: 0.0,   maxY: 7.5,  maxRadius: 8.0,  maxLinSpeed: 30.0, maxAngSpeed: 30.0 },
  { id: 9,  name: 'buoyancy-3d',      bodies: 6,   ticks: 480,  minY: -3.1,  maxY: 4.5,  maxRadius: 10.0, maxLinSpeed: 20.0, maxAngSpeed: 25.0 },
  { id: 10, name: 'breakable-bridge', bodies: 14,  ticks: 480,  minY: 0.0,   maxY: 6.0,  maxRadius: 10.0, maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  { id: 11, name: 'voxel-world',      bodies: 13,  ticks: 480,  minY: 0.2,   maxY: 7.0,  maxRadius: 9.0,  maxLinSpeed: 25.0, maxAngSpeed: 30.0 },
  // Boost rim speed 0.44m * 21.5 rad/s = 9.46 m/s gives ~45.1 rad/s rolling spin on 0.21m props.
  { id: 13, name: 'wheel-car-2d',     bodies: 10,  ticks: 480,  minY: -1.5,  maxY: 9.0,  maxRadius: 12.0, maxLinSpeed: 35.0, maxAngSpeed: 60.0 },
  { id: 14, name: 'stress-citadel',   bodies: 181, ticks: 240,  minY: 0.0,   maxY: 16.0, maxRadius: 16.0, maxLinSpeed: 40.0, maxAngSpeed: 40.0 },
  { id: 15, name: 'gravity-areas',    bodies: 25,  ticks: 360,  minY: 0.0,   maxY: 14.0, maxRadius: 12.0, maxLinSpeed: 35.0, maxAngSpeed: 35.0 },
  { id: 16, name: 'cable-crane',      bodies: 17,  ticks: 360,  minY: 0.0,   maxY: 10.0, maxRadius: 15.0, maxLinSpeed: 30.0, maxAngSpeed: 35.0 },
  { id: 17, name: 'tracked-ramp',     bodies: 5,   ticks: 600,  minY: 0.25,  maxY: 4.0,  maxRadius: 12.0, maxLinSpeed: 25.0, maxAngSpeed: 25.0 },
];

// Whole-run limits in meters, including first impact. Scene 14 includes the
// four alternating-yaw watchtowers and a mixed-shape central pyramid.
const STACK_LIMITS = new Map([
  [0, 0.0015], [1, 0.0075], [5, 0.0007], [14, 0.0095],
]);

function penetration(name) {
  const depth = api.telemetry_max_penetration();
  assert(Number.isFinite(depth) && depth >= 0,
    `${name} tick ${api.get_tick()}: invalid penetration ${depth}`);
  return depth;
}

function runTelemetryGate(spec, opts = {}) {
  assert.equal(api.reset_scene(), 1, `reset before telemetry for ${spec.name}`);
  let observedMinY = Infinity;
  let observedMaxY = -Infinity;
  let observedMaxR = 0;
  let observedMaxV = 0;
  let observedMaxW = 0;
  let maxPenetration = 0;
  const limit = STACK_LIMITS.get(spec.id);

  for (let t = 0; t < spec.ticks; t++) {
    if ((spec.id === 4 || spec.id === 12 || spec.id === 13) && t === 150) {
      assert.equal(api.toggle_pose(), 1, `toggle pose during telemetry for ${spec.name}`);
    }
    if (opts.scene13BlastStress && spec.id === 13) {
      if (t === 30) assert.equal(api.toggle_pose(), 1, 'enable boost for scene 13 blast stress');
      if (t === 40 || t === 120 || t === 210 || t === 300 || t === 380) {
        assert.equal(api.trigger_toolbar_spawn(), 1, `toolbar blast at tick ${t}`);
      }
      if (t === 80 || t === 260) {
        assert.equal(api.spawn_object(0, 0), 1, `canvas-center blast at tick ${t}`);
      }
    }
    assert.equal(api.step_scene(), 1, `${spec.name} failed step at tick ${t}`);

    const depth = penetration(spec.name);
    maxPenetration = Math.max(maxPenetration, depth);
    if (limit !== undefined) {
      assert(depth <= limit, `${spec.name} tick ${t + 1}: penetration ${depth} > ${limit} m`);
    }
    const nonfinite = api.telemetry_nonfinite_count();
    assert.equal(nonfinite, 0, `${spec.name} tick ${t}: ${nonfinite} non-finite values`);

    const minY = api.telemetry_min_body_y();
    const maxY = api.telemetry_max_body_y();
    const maxR = api.telemetry_max_radius_xz();
    const maxV = api.telemetry_max_lin_speed();
    const maxW = api.telemetry_max_ang_speed();

    for (const [label, v] of [['minY', minY], ['maxY', maxY], ['maxR', maxR], ['maxV', maxV], ['maxW', maxW]]) {
      assert(Number.isFinite(v), `${spec.name} tick ${t}: non-finite telemetry ${label}=${v}`);
    }
    assert(minY >= spec.minY, `${spec.name} tick ${t}: floor escape minY=${minY.toFixed(3)} < ${spec.minY}`);
    assert(maxY <= spec.maxY, `${spec.name} tick ${t}: ceiling escape maxY=${maxY.toFixed(3)} > ${spec.maxY}`);
    assert(maxR <= spec.maxRadius, `${spec.name} tick ${t}: arena escape maxR=${maxR.toFixed(3)} > ${spec.maxRadius}`);
    assert(maxV <= spec.maxLinSpeed, `${spec.name} tick ${t}: linear blowup maxV=${maxV.toFixed(3)} > ${spec.maxLinSpeed}`);
    assert(maxW <= spec.maxAngSpeed, `${spec.name} tick ${t}: angular blowup maxW=${maxW.toFixed(3)} > ${spec.maxAngSpeed}`);

    observedMinY = Math.min(observedMinY, minY);
    observedMaxY = Math.max(observedMaxY, maxY);
    observedMaxR = Math.max(observedMaxR, maxR);
    observedMaxV = Math.max(observedMaxV, maxV);
    observedMaxW = Math.max(observedMaxW, maxW);
  }
  if (limit !== undefined) {
    assert(maxPenetration > 0, `${spec.name}: missing rigid contacts`);
    assert(api.get_sleeping_count() > 0, `${spec.name}: no sleeping bodies`);
    if (spec.id !== 14) assert.equal(api.get_awake_count(), 0, spec.name);
  }
  if (api.get_sleeping_count() > 0) {
    // Inspect all three buffers from the same draw, including empty BVH subtrees.
    checkTriangles(WAVE4B_ALL_LAYERS | VIEW_XRAY, spec, 'sleeping');
    checkLinesAndPoints();
  }
  geometry();
  return {
    ticks: spec.ticks,
    maxPenetration,
    minY: Number(observedMinY.toFixed(3)),
    maxY: Number(observedMaxY.toFixed(3)),
    maxR: Number(observedMaxR.toFixed(3)),
    maxV: Number(observedMaxV.toFixed(3)),
    maxW: Number(observedMaxW.toFixed(3)),
  };
}

for (const spec of SCENES) {
  const i = spec.id;
  assert.equal(api.init_scene(i), 1, 'scene ' + i);
  assert.equal(api.restore_snapshot(), 0);
  const count = api.get_body_count();
  assert.equal(count, spec.bodies);
  const initial = digest();
  geometry(7);
  const clothInitial = i === 8 ? clothVertices() : null;
  const waterHistory = i === 9 ? dynamicY(4).map((y) => ({ min: y, max: y })) : null;
  step(20);
  checkWave4bDebug(spec);
  geometry();
  const lines = api.line_count();
  const saved = digest();
  assert.notDeepEqual(saved, initial);
  assert.equal(api.capture_snapshot(), 1);
  if (i === 8) {
    geometry(7);
    assert(maxDisplacement(clothInitial, clothVertices()) > 0.005, 'cloth did not sway');
  }
  if (i === 9) {
    for (let t = 0; t < 360; t++) {
      step(1);
      const ys = dynamicY(4);
      for (let j = 0; j < ys.length; j++) {
        waterHistory[j].min = Math.min(waterHistory[j].min, ys[j]);
        waterHistory[j].max = Math.max(waterHistory[j].max, ys[j]);
      }
    }
    for (const { min, max } of waterHistory) {
      assert(max - min > 0.02, 'water body did not move ' + min + '..' + max);
      assert(min > -1.0 && max < 3.5, 'water body left the surface band ' + min + '..' + max);
    }
    assert.equal(api.restore_snapshot(), 1);
  }
  if (i === 10) {
    step(460);
    const beforeImpact = dynamicY(8);
    assert.equal(api.spawn_object(0, 0), 1);
    step(100);
    const bridgeFinal = dynamicY(8);
    const drop = Math.max(...beforeImpact.map((y, j) => y - bridgeFinal[j]));
    assert(drop > 0.5, 'bridge did not collapse, max drop ' + drop);
    assert.equal(api.restore_snapshot(), 1);
  }
  const perturb = () => {
    if (i === 4 || i === 13 || i === 15 || i === 16 || i === 17) {
      assert.equal(api.toggle_pose(), 1);
      assert.equal(api.pose_active(), 1);
    } else if (i === 14) {
      assert.equal(api.toggle_pose(), 1);
    }
    assert.equal(api.spawn_object(0, 0), 1);
    const expectedBodies = i === 13 || i === 16 ? count : i === 14 ? count + 12 : count + 1;
    assert.equal(api.get_body_count(), expectedBodies);
    step(i >= 8 ? 80 : 45);
    geometry();
    assert.equal(api.telemetry_nonfinite_count(), 0, 'non-finite after perturb on ' + spec.name);
    return digest();
  };
  const next = perturb();
  const perturbedLines = api.line_count();
  assert.notDeepEqual(next, saved);
  assert.equal(api.restore_snapshot(), 1);
  assert.equal(api.get_tick(), 20);
  assert.equal(api.get_body_count(), count);
  geometry(7);
  assert.equal(api.pose_active(), 0);
  assert.deepEqual(digest(), saved);
  assert.deepEqual(perturb(), next);
  assert.equal(api.line_count(), perturbedLines);
  assert.equal(api.reset_scene(), 1);
  assert.deepEqual(digest(), initial);
  if (i === 11) {
    const excavate = () => {
      api.render_debug(0, 0, 1.2, 16);
      assert.equal(api.excavate(0.31, 0), 1);
      assert.notDeepEqual(digest(), initial);
      step(60);
      geometry();
      assert.equal(api.telemetry_nonfinite_count(), 0, 'non-finite after excavate');
      return digest();
    };
    assert.equal(api.capture_snapshot(), 1);
    const edited = excavate();
    assert.equal(api.restore_snapshot(), 1);
    assert.deepEqual(digest(), initial);
    assert.deepEqual(excavate(), edited);
  }
  if (i === 1) {
    step(600);
    geometry();
    const points = new Float32Array(api.memory.buffer, api.point_buf_ptr(), 51 * 5);
    assert(points[50 * 5 + 1] > 19, 'tower lost height');
  }
  if (i === 3) {
    // The final group of segments traces the virtual capsule after rigid geometry.
    const capsule = () => {
      geometry();
      const last = api.line_buf_ptr() + (api.line_count() - 1) * 28;
      return [...new Float32Array(api.memory.buffer, last, 3)];
    };
    const start = capsule();
    step(270);
    const landing = capsule();
    assert(landing[0] > 3 && landing[1] > start[1] + 1, 'missed stairs');
    step(105);
    assert(capsule()[1] > landing[1] + 1.8, 'missed lift');
  }

  // Run full 360..600-tick physics telemetry gate on a clean reset of every scene.
  const telemetry = runTelemetryGate(spec);
  if (i === 13) {
    // Also run a full 480-tick telemetry gate on Scene 13 AFTER Boost + repeated Blast!
    const blastTelemetry = runTelemetryGate(spec, { scene13BlastStress: true });
    console.log({ scene: 13, name: 'wheel-car-2d-boost-blast', blastTelemetry });
  }
  const stats = checkWave4bDebug(spec);
  console.log({
    scene: i,
    name: spec.name,
    bodies: count,
    lines,
    perturbedLines,
    replay: 'exact',
    stats,
    telemetry,
  });
}
assert.equal(api.init_scene(18), 0);
// VRM runs separately from the rigid world. Its static floor has no contacts.
assert.equal(api.init_scene(12), 1);
for (let t = 0; t < 360; t++) {
  step(1);
  assert.equal(penetration('vrm'), 0);
}
console.log({ scene: 12, name: 'vrm', maxPenetration: penetration('vrm') });
console.log(`ALL ${SCENES.length} NON-VRM WASM SCENES PASSED DETERMINISM + PHYSICS TELEMETRY GATE.`);

// Verify BARYXREC v1 Dual-Peer Diff Replayer exports, 1-ULP pinpointing, and export/re-import roundtrip.
const textDecoder = new TextDecoder();
function readReplayerSummary() {
  const len = api.replayer_summary_len();
  assert(len > 0, 'empty replayer summary');
  const bytes = new Uint8Array(api.memory.buffer, api.replayer_summary_ptr(), len);
  return JSON.parse(textDecoder.decode(bytes));
}
function checkReplayerGeometry(label, expectLines = true) {
  api.replayer_render(VIEW_SOLID, 0);
  const tris = api.replayer_tri_count();
  const lines = api.replayer_line_count();
  assert(tris > 0, `${label}: expected tris(${tris}) > 0`);
  if (expectLines) {
    assert(lines > 0, `${label}: expected overlay lines(${lines}) > 0`);
  } else {
    assert.equal(lines, 0, `${label}: exact-match Solid frame should emit 0 ghost lines`);
  }
  const triFloats = new Float32Array(api.memory.buffer, api.replayer_tri_buf_ptr(), tris * 11);
  for (let i = 0; i < tris; i++) {
    for (let k = 0; k < 9; k++) {
      assert(Number.isFinite(triFloats[i * 11 + k]), `${label}: non-finite replayer tri`);
    }
  }
}

// Preset 0: 3D ledge clip +1 ULP butterfly desync at tick 16.
assert.equal(api.replayer_load_demo(0), 1, 'replayer preset 0');
assert.equal(api.replayer_first_diff_index(), 16, 'preset 0 first diff at tick 16');
let rep0 = readReplayerSummary();
assert.equal(rep0.tick, 16);
assert.equal(rep0.digestMatch, false);
assert.equal(rep0.compareState, 'mismatch');
assert.equal(rep0.diffField, 'position.x');
assert.equal(rep0.ulp, 1);
assert.equal(rep0.joints, 0);
assert(rep0.profile && typeof rep0.profile.broadphase_us === 'number');
assert(typeof rep0.profile.narrowphase_us === 'number');
assert(typeof rep0.profile.solver_us === 'number');
assert(typeof rep0.profile.total_us === 'number');
assert(rep0.maxPosDelta > 1e-8 && rep0.maxPosDelta < 1e-5, `preset 0 tick 16 1-ULP delta lost: ${rep0.maxPosDelta}`);
checkReplayerGeometry('replayer-preset-0-first-diff');
assert.equal(api.replayer_seek(10), 1);
assert.equal(readReplayerSummary().digestMatch, true, 'preset 0 before tick 16 matches');
assert.equal(api.replayer_seek(115), 1);
let rep0Late = readReplayerSummary();
assert(rep0Late.maxPosDelta > 0.01, `preset 0 expected cascading drift, got ${rep0Late.maxPosDelta}`);
checkReplayerGeometry('replayer-preset-0-late');

// Export A (121 frames) & B (121 frames) from preset 0, plus preset 1 (91 frames) for unequal-length check.
const exportedA = new Uint8Array(api.memory.buffer, api.replayer_export_a_ptr(), api.replayer_export_a_len()).slice();
const exportedB = new Uint8Array(api.memory.buffer, api.replayer_export_b_ptr(), api.replayer_export_b_len()).slice();
assert(exportedA.length > 69 && exportedB.length > 69, 'exported BARYXREC sizes');

// Preset 1: 3D 0-bit exact parity control (91 frames).
assert.equal(api.replayer_load_demo(1), 1, 'replayer preset 1');
assert.equal(api.replayer_first_diff_index(), -1, 'preset 1 must have 0 divergences');
assert.equal(readReplayerSummary().digestMatch, true);
assert.equal(readReplayerSummary().compareState, 'match');
checkReplayerGeometry('replayer-preset-1', false);
const exportedShort = new Uint8Array(api.memory.buffer, api.replayer_export_a_ptr(), api.replayer_export_a_len()).slice();

// Cross-track unequal-length check: A=121 frames, B=91 frames -> index 95 must report missing_peer_b and empty peer_mode=2.
const ptrA = api.replayer_staging_ptr(exportedA.length);
new Uint8Array(api.memory.buffer, ptrA, exportedA.length).set(exportedA);
assert.equal(api.replayer_commit_a(), 1, 're-import Peer A');
const ptrShort = api.replayer_staging_ptr(exportedShort.length);
new Uint8Array(api.memory.buffer, ptrShort, exportedShort.length).set(exportedShort);
assert.equal(api.replayer_commit_b(), 1, 'import shorter Peer B');
assert.equal(api.replayer_frame_count(), 121, 'timeline must span longer track');
assert.equal(api.replayer_seek(95), 1, 'seek past shorter B end');
let repUnequal = readReplayerSummary();
assert.equal(repUnequal.digestMatch, false, 'missing B frame must not report match');
assert.equal(repUnequal.compareState, 'missing_peer_b');
api.replayer_render(VIEW_SOLID, 2);
assert.equal(api.replayer_tri_count(), 0, 'peer_mode=2 missing B must draw 0 tris');
assert.equal(api.replayer_line_count(), 0, 'peer_mode=2 missing B must draw 0 lines');

// Atomic invalid upload preserves prior session.
const badBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
const ptrBad = api.replayer_staging_ptr(badBytes.length);
new Uint8Array(api.memory.buffer, ptrBad, badBytes.length).set(badBytes);
assert.equal(api.replayer_commit_a(), 0, 'invalid upload rejected');
assert.equal(api.replayer_frame_count(), 121, 'invalid upload preserved prior session');

// Re-import matching pair B (121 frames) and confirm tick 16 divergence.
const ptrB = api.replayer_staging_ptr(exportedB.length);
new Uint8Array(api.memory.buffer, ptrB, exportedB.length).set(exportedB);
assert.equal(api.replayer_commit_b(), 1, 're-import Peer B');
assert.equal(api.replayer_first_diff_index(), 16, 're-imported first diff');

// Preset 2: 2D ledge clip +1 ULP butterfly desync at tick 16.
assert.equal(api.replayer_load_demo(2), 1, 'replayer preset 2');
assert.equal(api.replayer_is_2d(), 1, 'preset 2 must be 2D');
assert.equal(api.replayer_first_diff_index(), 16, 'preset 2 first diff at tick 16');
let rep2 = readReplayerSummary();
assert.equal(rep2.diffField, 'position.x');
assert.equal(rep2.ulp, 1);
assert(rep2.maxPosDelta > 1e-8 && rep2.maxPosDelta < 1e-5, `preset 2 tick 16 1-ULP delta lost: ${rep2.maxPosDelta}`);
assert.equal(api.replayer_seek(115), 1);
let rep2Late = readReplayerSummary();
assert(rep2Late.maxPosDelta > 1.0, `preset 2 expected >1m cascading drift, got ${rep2Late.maxPosDelta}`);
checkReplayerGeometry('replayer-preset-2');
console.log('BARYXREC DUAL-PEER DIFF REPLAYER WASM SMOKE PASSED (3 PRESETS + UNEQUAL + ATOMIC + ROUNDTRIP).');

// Verify Replayer UI markup mounts StepProfile + Live Inspector hooks, and validate Live Inspector parser/URL guard.
const replayerMarkup = await readFile(new URL('../src/components/Replayer.astro', import.meta.url), 'utf8');
for (const attr of [
  'data-live-url',
  'data-live-toggle',
  'data-live-status',
  'data-profile-strip',
  'data-prof-bp',
  'data-prof-np',
  'data-prof-sv',
  'data-prof-tot',
  'data-joints',
]) {
  assert(replayerMarkup.includes(attr), `Replayer.astro missing required attribute ${attr}`);
}
assert.equal(validateLiveUrl('ws://127.0.0.1:9001').ok, true);
assert.equal(validateLiveUrl('wss://inspector.example.org/stream').ok, true);
assert.equal(validateLiveUrl('').ok, false);
assert.equal(validateLiveUrl('http://127.0.0.1:9001').ok, false);
assert.equal(validateLiveUrl('javascript:alert(1)').ok, false);
assert.equal(validateLiveUrl('not a url').ok, false);

const parsedValid = parseLiveInspectorFrame(JSON.stringify({
  v: 1,
  dim: 3,
  tick: 42,
  digest: 'a'.repeat(64),
  label: 'server-peer',
  fixed_dt: 1 / 60,
  profile: { broadphase_us: 120, narrowphase_us: 240, solver_us: 410, total_us: 810 },
  stats: { bodies: 2, awake: 1, sleeping: 0, contacts: 4, joints: 1 },
  bodies: [
    { id: 1, kind: 0, awake: false, pos: [0, -0.5, 0], rot: [0, 0, 0, 1], vel: [0, 0, 0], half_extents: [5, 0.5, 5] },
    { id: 2, kind: 2, awake: true, pos: [0, 1.5, 0], rot: [0, 0, 0, 1], vel: [0, -1.2, 0], half_extents: [0.5, 0.5, 0.5] },
  ],
}));
assert.equal(parsedValid.ok, true);
assert.equal(parsedValid.frame.tick, 42);
assert.equal(parsedValid.frame.profile.total_us, 810);
assert.equal(parsedValid.frame.stats.joints, 1);
assert.equal(parsedValid.frame.bodies.length, 2);

assert.equal(parseLiveInspectorFrame('{bad json').ok, false);
assert.equal(parseLiveInspectorFrame({ v: 2, dim: 3, tick: 0, bodies: [] }).ok, false);
assert.equal(parseLiveInspectorFrame({ v: 1, dim: 4, tick: 0, bodies: [] }).ok, false);

// Deterministic winding, backface culling, outward lighting, and optional center/com test.
function makeMockCanvas(w, h) {
  let path = [];
  const filledPolys = [];
  const filledRects = [];
  const ctx = {
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    setTransform() {},
    clearRect() {},
    beginPath() { path = []; },
    moveTo(x, y) { path.push([x, y]); },
    lineTo(x, y) { path.push([x, y]); },
    closePath() {},
    fill() { filledPolys.push({ pts: path.map(p => [...p]), fillStyle: this.fillStyle }); },
    stroke() {},
    fillRect(x, y, rw, rh) { filledRects.push({ x, y, rw, rh, fillStyle: this.fillStyle }); },
  };
  return {
    canvas: {
      width: w,
      height: h,
      getBoundingClientRect: () => ({ width: w, height: h }),
      getContext: () => ctx,
    },
    filledPolys,
    filledRects,
  };
}

{
  const parsedCube = parseLiveInspectorFrame({
    v: 1,
    dim: 3,
    tick: 1,
    digest: '0'.repeat(64),
    label: 'unit-cube',
    fixed_dt: 1 / 60,
    bodies: [
      { id: 1, kind: 2, awake: true, pos: [0, 0, 0], rot: [0, 0, 0, 1], vel: [0, 0, 0], half_extents: [0.5, 0.5, 0.5] },
    ],
  });
  assert.equal(parsedCube.ok, true);
  // Minimal v1 frame without center/com falls back cleanly to pos.
  assert.deepEqual(parsedCube.frame.bodies[0].center, [0, 0, 0]);
  assert.deepEqual(parsedCube.frame.bodies[0].com, [0, 0, 0]);

  const mock = makeMockCanvas(400, 400);
  paintLiveInspectorFrame(
    mock.canvas,
    parsedCube.frame,
    { yaw: 0, pitch: 0, distance: 10, targetY: 0 },
    { flags: VIEW_SOLID },
  );
  // Looking straight along -Z from z=+10: ONLY the front +Z face should be drawn; back -Z face must be culled.
  assert.equal(mock.filledPolys.length, 1, `expected only front +Z face drawn, got ${mock.filledPolys.length}`);
  const frontPts = mock.filledPolys[0].pts;
  const xs = frontPts.map(p => p[0]);
  const ys = frontPts.map(p => p[1]);
  const expectedFrontHalf = 0.5 * (400 * 1.15) / (10 - 0.5);
  const expectedBackHalf = 0.5 * (400 * 1.15) / (10 + 0.5);
  const observedHalfX = (Math.max(...xs) - Math.min(...xs)) * 0.5;
  const observedHalfY = (Math.max(...ys) - Math.min(...ys)) * 0.5;
  assert(
    Math.abs(observedHalfX - expectedFrontHalf) < 1e-3 && Math.abs(observedHalfY - expectedFrontHalf) < 1e-3,
    `drawn face half-size (${observedHalfX.toFixed(3)}, ${observedHalfY.toFixed(3)}) did not match front +Z (${expectedFrontHalf.toFixed(3)}, back=${expectedBackHalf.toFixed(3)})`,
  );
  // Outward +Z normal lighting: diff = L1Z = 0.46 / hypot(0.42, 0.78, 0.46), rim = 0.
  const l1z = 0.46 / Math.hypot(0.42, 0.78, 0.46);
  const expectedShade = Math.min(1.08, Math.max(0.28, 0.34 + 0.14 * 0.5 + 0.46 * l1z));
  const expectedR = Math.min(255, Math.round(0x57 * expectedShade));
  const expectedG = Math.min(255, Math.round(0xc4 * expectedShade));
  const expectedB = Math.min(255, Math.round(0xff * expectedShade));
  assert.equal(
    mock.filledPolys[0].fillStyle,
    `rgba(${expectedR},${expectedG},${expectedB},0.92)`,
    `front +Z face shaded with wrong normal: got ${mock.filledPolys[0].fillStyle}`,
  );

  // Additive optional center & com fields: box renders at center, COM marker renders at com.
  const parsedOffset = parseLiveInspectorFrame({
    v: 1,
    dim: 3,
    tick: 2,
    digest: '0'.repeat(64),
    label: 'offset-com',
    fixed_dt: 1 / 60,
    bodies: [
      {
        id: 2,
        kind: 2,
        awake: true,
        pos: [0, 0, 0],
        center: [2, 0, 0],
        com: [-1, 1, 0],
        rot: [0, 0, 0, 1],
        vel: [0, 0, 0],
        half_extents: [0.5, 0.5, 0.5],
      },
    ],
  });
  assert.equal(parsedOffset.ok, true);
  assert.deepEqual(parsedOffset.frame.bodies[0].center, [2, 0, 0]);
  assert.deepEqual(parsedOffset.frame.bodies[0].com, [-1, 1, 0]);
  const mockOffset = makeMockCanvas(400, 400);
  paintLiveInspectorFrame(
    mockOffset.canvas,
    parsedOffset.frame,
    { yaw: 0, pitch: 0, distance: 10, targetY: 0 },
    { flags: VIEW_SOLID | 128 },
  );
  // Box at center.x = +2 projects strictly right of canvas midpoint (x > 200).
  assert(mockOffset.filledPolys.length >= 1);
  const polyCenterX = mockOffset.filledPolys[0].pts.reduce((s, p) => s + p[0], 0) / 4;
  assert(polyCenterX > 260, `expected box centered at body.center.x=+2 (>260), got ${polyCenterX}`);
  // COM marker at com = [-1, 1, 0] projects strictly left & above midpoint (x < 170, y < 170).
  assert.equal(mockOffset.filledRects.length, 1);
  assert(
    mockOffset.filledRects[0].x < 170 && mockOffset.filledRects[0].y < 170,
    `expected COM marker at body.com=[-1,1,0], got (${mockOffset.filledRects[0].x}, ${mockOffset.filledRects[0].y})`,
  );
}
console.log('REPLAYER STEP_PROFILE + LIVE INSPECTOR CONTRACT SMOKE PASSED.');

// Verify VRM Secondary-Motion WASM Bridge (hair Cosserat rods + coupled skirt ring + 0-bit rollback).
{
  assert.equal(api.vrm_begin_init(), 1);
  const writeF32 = vals => {
    const ptr = api.vrm_staging_f32_ptr(vals.length);
    new Float32Array(api.memory.buffer, ptr, vals.length).set(vals);
  };
  writeF32([
    0.08, 0.04, -0.10,
    0.09, -0.02, -0.11,
    0.09, -0.09, -0.12,
    0.10, -0.16, -0.13,
    0.10, -0.23, -0.14,
  ]);
  assert.equal(api.vrm_add_chain(0, 5), 1, 'vrm hair chain');
  const skirtRoots = [];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const s = Math.sin(a), c = Math.cos(a);
    skirtRoots.push([0.11 * s, -0.08, 0.11 * c]);
    writeF32([
      0.11 * s, -0.08, 0.11 * c,
      0.15 * s, -0.22, 0.15 * c,
      0.19 * s, -0.36, 0.19 * c,
    ]);
    assert.equal(api.vrm_add_chain(1, 3), 1, 'vrm skirt chain ' + i);
  }
  writeF32([0, 1.42, 0, 0, 0, 0, 1, 0, 0.93, 0, 0, 0, 0, 1]);
  assert.equal(api.vrm_finalize_init(), 1);
  assert.equal(api.vrm_vert_count(), 5 + 18);

  const vrmDigest = () => Array.from({ length: 8 }, (_, k) => api.vrm_digest_word(k) >>> 0);
  const stepVrm = t => {
    const ang = t * 0.06 + api.vrm_spin_angle();
    const qy = Math.sin(ang * 0.5), qw = Math.cos(ang * 0.5);
    const frame = [0, 1.42, 0, 0, qy, 0, qw, 0, 0.93, 0, 0, qy, 0, qw];
    for (const [rx, ry, rz] of skirtRoots) {
      const ca = Math.cos(ang), sa = Math.sin(ang);
      frame.push(rx * ca + rz * sa, 0.93 + ry, -rx * sa + rz * ca);
    }
    frame.push(0, 0, 0.06, 0, 0, 0, 0, 0.11, 0); // head sphere
    frame.push(1, 0.08, -0.04, 0, 0.08, -0.40, 0.12, 0.09, 0.07); // left thigh
    writeF32(frame);
    assert.equal(api.vrm_step(1, 1), 1, 'vrm_step ' + t);
  };
  for (let t = 0; t < 20; t++) stepVrm(t);
  assert.equal(api.vrm_capture_snapshot(), 1);
  const saved = vrmDigest();
  assert.equal(api.vrm_toggle_spin_gust(), 1);
  assert.equal(api.vrm_trigger_wind_gust(), 1);
  for (let t = 20; t < 45; t++) stepVrm(t);
  const gusted = vrmDigest();
  assert.notDeepEqual(gusted, saved);
  assert.equal(api.vrm_restore_snapshot(), 1);
  assert.deepEqual(vrmDigest(), saved);
  assert.equal(api.vrm_toggle_spin_gust(), 1);
  assert.equal(api.vrm_trigger_wind_gust(), 1);
  for (let t = 20; t < 45; t++) stepVrm(t);
  assert.deepEqual(vrmDigest(), gusted);
  const out = new Float32Array(api.memory.buffer, api.vrm_out_positions_ptr(), api.vrm_out_positions_len());
  assert(out.length === 23 * 3 && out.every(Number.isFinite));
}
console.log('VRM SECONDARY-MOTION WASM BRIDGE SMOKE PASSED.');
