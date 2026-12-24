import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
const bytes = await readFile(new URL('../public/wasm/baryx_demo.wasm', import.meta.url));
for (const path of [homedir(), fileURLToPath(new URL('../../', import.meta.url))]) {
  assert(!bytes.includes(path), 'absolute path in WASM');
}
const { module, instance: { exports: api } } = await WebAssembly.instantiate(bytes, {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
function digest() {
  const words = Array.from({length: 8}, (_, i) => api.get_digest_word(i) >>> 0);
  assert(words.some(Boolean), 'missing digest');
  assert.deepEqual(words.slice(0, 2), [api.get_digest_hi() >>> 0, api.get_digest_lo() >>> 0]);
  return words;
}
function step(n) {
  for (let i=0; i<n; i++) assert.equal(api.step_scene(), 1, 'step ' + api.get_tick());
}
function geometry(flags = 1) {
  api.render_debug(flags, 0.35, 0.22, 15);
  for (const [kind, stride] of [['line', 7], ['point', 5]]) {
    const count = api[kind + '_count']();
    assert(count > 0);
    const data = new Float32Array(api.memory.buffer, api[kind + '_buf_ptr'](), count * stride);
    assert(data.every((v,i) => i % stride === stride-1 || Number.isFinite(v)));
  }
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
const bodies = [46,51,49,8,15,16,6,14,2,6,14,13];
for (let i=0; i<bodies.length; i++) {
  assert.equal(api.init_scene(i), 1, 'scene ' + i);
  assert.equal(api.restore_snapshot(), 0);
  const count = api.get_body_count();
  assert.equal(count, bodies[i]);
  const initial = digest();
  geometry(7);
  const clothInitial = i === 8 ? clothVertices() : null;
  const waterHistory = i === 9 ? dynamicY(4).map((y) => ({ min: y, max: y })) : null;
  step(20);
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
    if (i===4) {assert.equal(api.toggle_pose(), 1); assert.equal(api.pose_active(), 1);}
    assert.equal(api.spawn_object(0,0), 1);
    assert.equal(api.get_body_count(), count+1);
    step(i >= 8 ? 100 : 45);
    geometry();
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
  console.log({scene:i, bodies:count, lines, perturbedLines, replay:'exact'});
}
assert.equal(api.init_scene(bodies.length), 0);
