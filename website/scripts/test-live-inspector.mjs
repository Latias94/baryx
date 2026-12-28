import assert from 'node:assert/strict';
import {
  LIVE_INSPECTOR_BINARY_MAGIC,
  encodeLiveInspectorCommandBinary,
  encodeLiveInspectorCommandJson,
  parseLiveInspectorBinaryFrame,
  parseLiveInspectorFrame,
} from '../src/components/live-inspector.js';

class Writer {
  constructor() { this.chunks = []; }
  u8(v) { this.chunks.push(Uint8Array.of(v & 0xff)); }
  u32(v) {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, v >>> 0, true);
    this.chunks.push(new Uint8Array(b));
  }
  u64(v) {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigUint64(0, BigInt(v), true);
    this.chunks.push(new Uint8Array(b));
  }
  f32(v) {
    const b = new ArrayBuffer(4);
    new DataView(b).setFloat32(0, v, true);
    this.chunks.push(new Uint8Array(b));
  }
  f64(v) {
    const b = new ArrayBuffer(8);
    new DataView(b).setFloat64(0, v, true);
    this.chunks.push(new Uint8Array(b));
  }
  bytes(arr) { this.chunks.push(arr instanceof Uint8Array ? arr : new Uint8Array(arr)); }
  finish() {
    const total = this.chunks.reduce((n, c) => n + c.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.byteLength;
    }
    return out;
  }
}

const BIG_BODY_ID = (1n << 53n) + 42n; // 9007199254741034 (> Number.MAX_SAFE_INTEGER)
const BIG_TICK = (1n << 54n) + 7n;

// 1. Canonical BARYXLI1 keyframe (payload tag 2: f64 world_positions + overlays + telemetry)
{
  const w = new Writer();
  w.bytes(new TextEncoder().encode(LIVE_INSPECTOR_BINARY_MAGIC));
  w.u8(3); // dim
  w.u8(1); // is_f64
  w.u8(2); // payload = bodies + world_positions
  w.u64(BIG_TICK);
  const digest = new Uint8Array(32);
  for (let i = 0; i < 32; i++) digest[i] = i;
  w.bytes(digest);
  w.f64(1000.5); w.f64(-2000.25); w.f64(3000.0); // origin
  w.f32(1 / 60); // fixed_dt
  const label = new TextEncoder().encode('contract-scene');
  w.u32(label.byteLength);
  w.bytes(label);
  w.u64(11); w.u64(22); w.u64(33); w.u64(66); // profile
  w.u32(1); w.u32(1); w.u32(0); w.u32(1); w.u32(2); // stats
  w.u32(1); w.u32(0); // islands
  w.u8(1); // has phase nanos
  for (let i = 0; i < 10; i++) w.u64(BigInt(100 + i));
  // 1 body
  w.u32(1);
  w.u64(BIG_BODY_ID);
  w.u8(2); // dynamic
  w.u8(1); // awake
  for (const v of [1, 2, 3, 0, 0, 0, 1, 0.5, -0.5, 0.25, 0.5, 0.5, 0.5, 1, 2, 3, 1, 2, 3]) {
    w.f32(v);
  }
  // 1 world_position (f64)
  w.f64(1001.5); w.f64(-1998.25); w.f64(3003.0);
  // 1 shape (Ball)
  w.u32(1);
  w.u64(99n); w.u64(BIG_BODY_ID);
  w.f32(0); w.f32(0); w.f32(0);
  w.f32(0); w.f32(0); w.f32(0); w.f32(1);
  w.u8(1); w.f32(0); w.f32(0); w.f32(0); w.f32(0.5);
  // 1 contact
  w.u32(1);
  w.f32(1); w.f32(0); w.f32(0);
  w.f32(0); w.f32(1); w.f32(0);
  w.f32(4.25);
  // 1 chunk
  w.u32(1);
  w.f32(-10); w.f32(0); w.f32(-10);
  w.f32(10); w.f32(5); w.f32(10);
  // 1 line
  w.u32(1);
  w.f32(0); w.f32(0); w.f32(0);
  w.f32(1); w.f32(2); w.f32(3);
  w.u32(0xff8040ff);
  // 1 extension metric
  w.u32(1);
  w.u32(7); w.u64(123456n);

  const bytes = w.finish();
  const parsed = parseLiveInspectorBinaryFrame(bytes.buffer);
  assert.equal(parsed.ok, true, `decode failed: ${parsed.error}`);
  const f = parsed.frame;
  assert.equal(f.dim, 3);
  assert.equal(f.is_f64, true);
  assert.equal(f.tick_exact, BIG_TICK.toString());
  assert.equal(f.label, 'contract-scene');
  assert.equal(f.bodies.length, 1);
  assert.equal(f.bodies[0].id_exact, BIG_BODY_ID.toString());
  assert.deepEqual(f.world_positions, [[1001.5, -1998.25, 3003.0]]);
  assert.equal(f.shapes.length, 1);
  assert.equal(f.contacts.length, 1);
  assert.equal(f.contacts[0].normal_impulse, 4.25);
  assert.equal(f.chunks.length, 1);
  assert.equal(f.lines.length, 1);
  assert.equal(f.lines[0].color, 0xff8040ff);
  assert.equal(f.telemetry.extensions[0].value, 123456n);

  // Reject legacy BARYXLI2 magic and trailing bytes.
  const legacy = bytes.slice();
  legacy[7] = '2'.charCodeAt(0);
  assert.equal(parseLiveInspectorBinaryFrame(legacy).ok, false);

  const trailing = new Uint8Array(bytes.byteLength + 1);
  trailing.set(bytes);
  assert.equal(parseLiveInspectorBinaryFrame(trailing).ok, false);
}

// 2. JSON v1 parser preserves id_exact > 2^53 - 1 and overlays
{
  const parsed = parseLiveInspectorFrame(JSON.stringify({
    v: 1,
    dim: 3,
    tick: 12,
    digest: '00'.repeat(32),
    label: 'json-contract',
    fixed_dt: 1 / 60,
    bodies: [{
      id: Number(BIG_BODY_ID),
      id_exact: BIG_BODY_ID.toString(),
      kind: 2,
      awake: true,
      pos: [1, 2, 3],
      rot: [0, 0, 0, 1],
      vel: [0, 0, 0],
      half_extents: [0.5, 0.5, 0.5],
      center: [1, 2, 3],
      com: [1, 2, 3],
    }],
    contacts: [{ point: [1, 0, 0], normal: [0, 1, 0], normal_impulse: 3.5 }],
    chunks: [{ min: [-2, 0, -2], max: [2, 2, 2] }],
    lines: [{ a: [0, 0, 0], b: [1, 1, 1], color: 0x00ff88ff }],
  }));
  assert.equal(parsed.ok, true);
  assert.equal(parsed.frame.bodies[0].id_exact, BIG_BODY_ID.toString());
  assert.equal(parsed.frame.contacts.length, 1);
  assert.equal(parsed.frame.chunks.length, 1);
  assert.equal(parsed.frame.lines.length, 1);
}

// 3. Binary & JSON LiveInspectorCommand encoders match Rust layout exactly
{
  assert.deepEqual([...encodeLiveInspectorCommandBinary({ cmd: 'pause' })], [0]);
  assert.deepEqual([...encodeLiveInspectorCommandBinary({ cmd: 'resume' })], [1]);
  assert.deepEqual([...encodeLiveInspectorCommandBinary({ cmd: 'step', count: 3 })], [2, 3, 0, 0, 0]);
  assert.equal(encodeLiveInspectorCommandBinary({ cmd: 'scrub', tick: BIG_TICK }).byteLength, 9);
  assert.deepEqual([...encodeLiveInspectorCommandBinary({ cmd: 'select', body_id: null })], [4, 0]);
  assert.equal(encodeLiveInspectorCommandBinary({ cmd: 'select', body_id: BIG_BODY_ID }).byteLength, 10);
  assert.equal(
    encodeLiveInspectorCommandBinary({ cmd: 'pick_drag', body_id: BIG_BODY_ID, target: [1, 2, 3], active: true }).byteLength,
    34,
  );
  assert.equal(
    encodeLiveInspectorCommandJson({ cmd: 'select', body_id: BIG_BODY_ID }),
    `{"cmd":"select","body_id":"${BIG_BODY_ID.toString()}"}`,
  );
}

console.log('live-inspector BARYXLI1 + command contract tests passed');
