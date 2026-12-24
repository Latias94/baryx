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
const digest = () => [api.get_digest_hi() >>> 0, api.get_digest_lo() >>> 0];
function step(n) {
  for (let i=0; i<n; i++) assert.equal(api.step_scene(), 1, 'step ' + api.get_tick());
}
function geometry() {
  api.render_debug(1, 0.35, 0.22, 15);
  for (const [kind, stride] of [['line', 7], ['point', 5]]) {
    const count = api[kind + '_count']();
    assert(count > 0);
    const data = new Float32Array(api.memory.buffer, api[kind + '_buf_ptr'](), count * stride);
    assert(data.every((v,i) => i % stride === stride-1 || Number.isFinite(v)));
  }
}
for (let i=0; i<8; i++) {
  assert.equal(api.init_scene(i), 1, 'scene ' + i);
  assert.equal(api.restore_snapshot(), 0);
  const count = api.get_body_count();
  assert.equal(count, [46,51,49,8,15,16,6,14][i]);
  const initial = digest();
  step(20);
  geometry();
  const saved = digest();
  assert.notDeepEqual(saved, initial);
  assert.equal(api.capture_snapshot(), 1);
  const perturb = () => {
    if (i===4) {assert.equal(api.toggle_pose(), 1); assert.equal(api.pose_active(), 1);}
    assert.equal(api.spawn_object(0,0), 1);
    assert.equal(api.get_body_count(), count+1);
    step(45);
    geometry();
    return digest();
  };
  const next = perturb();
  assert.notDeepEqual(next, saved);
  assert.equal(api.restore_snapshot(), 1);
  assert.equal(api.get_tick(), 20);
  assert.equal(api.pose_active(), 0);
  assert.deepEqual(digest(), saved);
  assert.deepEqual(perturb(), next);
  assert.equal(api.reset_scene(), 1);
  assert.deepEqual(digest(), initial);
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
  console.log({scene:i, bodies:count, replay:'exact'});
}
