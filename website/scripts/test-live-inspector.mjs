import assert from 'node:assert/strict';
import {
  DEBUG_FLAGS,
  LIVE_INSPECTOR_BINARY_MAGIC,
  applyBaryxDeltaToBodies,
  decodeBaryxDelta,
  encodeLiveInspectorCommandBinary,
  encodeLiveInspectorCommandJson,
  paintLiveInspectorFrame,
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
  // 12 shapes covering all LiveInspectorGeometry tags 0..=11
  w.u32(12);
  const pushShapeHeader = id => {
    w.u64(id); w.u64(BIG_BODY_ID);
    w.f32(0); w.f32(0); w.f32(0);
    w.f32(0); w.f32(0); w.f32(0); w.f32(1);
  };
  pushShapeHeader(90n); w.u8(0); // Empty
  pushShapeHeader(91n); w.u8(1); w.f32(0); w.f32(0); w.f32(0); w.f32(0.5); // Ball
  pushShapeHeader(92n); w.u8(2); w.f32(1); w.f32(2); w.f32(3); // Box
  pushShapeHeader(93n); w.u8(3); w.f32(0); w.f32(0); w.f32(0); w.f32(0); w.f32(1); w.f32(0); w.f32(0.2); w.f32(0.3); // Capsule
  pushShapeHeader(94n); w.u8(4); w.f32(1); w.f32(0.4); w.f32(0.5); // Cylinder
  pushShapeHeader(95n); w.u8(5); w.f32(0); w.f32(0); w.f32(0); w.f32(1); w.f32(0); w.f32(0); w.u8(1); // Segment
  pushShapeHeader(96n); w.u8(6); w.u32(8); // Convex
  pushShapeHeader(97n); w.u8(7); w.u32(12); w.u32(6); // Mesh
  pushShapeHeader(98n); w.u8(8); w.u32(4); w.u32(4); // HeightField
  pushShapeHeader(99n); w.u8(9); w.u32(2); w.u32(2); w.u32(2); w.f32(0.5); w.f32(0.5); w.f32(0.5); // Voxels
  pushShapeHeader(100n); w.u8(10); w.f32(0); w.f32(1); w.f32(0); w.f32(0); // HalfSpace
  pushShapeHeader(101n); w.u8(11); w.f32(1); w.f32(0.4); w.f32(0.6); w.f32(0.1); // RoundedTaperedCylinder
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
  assert.equal(f.shapes.length, 12);
  assert.equal(f.shapes[11].geometry.kind, 'RoundedTaperedCylinder');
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

  // Reject negative half_extents, negative ball radius, zero voxel_size, and zero HalfSpace normal.
  const makeBadShapeFrame = (halfExtentX, writeShape) => {
    const bw = new Writer();
    bw.bytes(new TextEncoder().encode(LIVE_INSPECTOR_BINARY_MAGIC));
    bw.u8(3); bw.u8(0); bw.u8(0);
    bw.u64(1n);
    bw.bytes(new Uint8Array(32));
    bw.f64(0); bw.f64(0); bw.f64(0);
    bw.f32(1 / 60);
    bw.u32(0);
    bw.u64(0); bw.u64(0); bw.u64(0); bw.u64(0);
    bw.u32(1); bw.u32(1); bw.u32(0); bw.u32(0); bw.u32(0);
    bw.u32(0); bw.u32(0);
    bw.u8(0);
    bw.u32(1);
    bw.u64(1n); bw.u8(2); bw.u8(1);
    for (const v of [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, halfExtentX, 0.5, 0.5, 0, 0, 0, 0, 0, 0]) bw.f32(v);
    bw.u32(writeShape ? 1 : 0);
    if (writeShape) {
      bw.u64(1n); bw.u64(1n);
      bw.f32(0); bw.f32(0); bw.f32(0);
      bw.f32(0); bw.f32(0); bw.f32(0); bw.f32(1);
      writeShape(bw);
    }
    bw.u32(0); bw.u32(0); bw.u32(0); bw.u32(0);
    return bw.finish();
  };
  assert.equal(parseLiveInspectorBinaryFrame(makeBadShapeFrame(-0.5, null)).ok, false);
  assert.equal(parseLiveInspectorBinaryFrame(makeBadShapeFrame(0.5, bw => {
    bw.u8(1); bw.f32(0); bw.f32(0); bw.f32(0); bw.f32(-0.1);
  })).ok, false);
  assert.equal(parseLiveInspectorBinaryFrame(makeBadShapeFrame(0.5, bw => {
    bw.u8(9); bw.u32(1); bw.u32(1); bw.u32(1); bw.f32(0); bw.f32(1); bw.f32(1);
  })).ok, false);
  assert.equal(parseLiveInspectorBinaryFrame(makeBadShapeFrame(0.5, bw => {
    bw.u8(10); bw.f32(0); bw.f32(0); bw.f32(0); bw.f32(0);
  })).ok, false);
  assert.equal(parseLiveInspectorBinaryFrame(makeBadShapeFrame(0.5, bw => {
    bw.u8(10); bw.f32(1e20); bw.f32(0); bw.f32(0); bw.f32(0);
  })).ok, false);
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
  const dragNegZero = encodeLiveInspectorCommandBinary({
    cmd: 'pick_drag',
    body_id: BIG_BODY_ID,
    target: [-0.0, -0.0, 3],
    active: true,
  });
  assert.equal(dragNegZero.byteLength, 34);
  const dragView = new DataView(dragNegZero.buffer, dragNegZero.byteOffset, dragNegZero.byteLength);
  assert.equal(dragView.getBigUint64(9, true), 0n, '-0.0 must canonicalize to +0.0');
  assert.equal(dragView.getBigUint64(17, true), 0n, '-0.0 must canonicalize to +0.0');
  assert.equal(
    encodeLiveInspectorCommandJson({ cmd: 'select', body_id: BIG_BODY_ID }),
    `{"cmd":"select","body_id":"${BIG_BODY_ID.toString()}"}`,
  );
}

// 4. BARYXDLT incremental delta decoding and body application (updates + removals + sleep)
{
  const writeSignedVarint = (w, vBig) => {
    let z = (vBig << 1n) ^ (vBig < 0n ? -1n : 0n);
    while (true) {
      let byte = Number(z & 0x7fn);
      z >>= 7n;
      if (z !== 0n) byte |= 0x80;
      w.u8(byte);
      if (z === 0n) break;
    }
  };
  const payloadW = new Writer();
  // Body 1: relative pos (+0.5, -0.25, +1.0) at posFracBits=4 -> (+8, -4, +16), linear vel (2, 0, 0) at velFracBits=4 -> (32, 0, 0), went_to_sleep
  payloadW.u64(1n);
  payloadW.u8((1 << 0) | (1 << 1) | (1 << 3) | (1 << 5));
  writeSignedVarint(payloadW, 8n);
  writeSignedVarint(payloadW, -4n);
  writeSignedVarint(payloadW, 16n);
  writeSignedVarint(payloadW, 32n);
  writeSignedVarint(payloadW, 0n);
  writeSignedVarint(payloadW, 0n);
  // Removed body 2
  payloadW.u64(2n);
  const payload = payloadW.finish();

  const dw = new Writer();
  dw.bytes(new TextEncoder().encode('BARYXDLT'));
  // schema_major=1, schema_minor=0
  dw.u8(1); dw.u8(0); dw.u8(0); dw.u8(0);
  dw.u8(2); // World3d
  dw.u8(4); // posFracBits
  dw.u8(4); // velFracBits
  dw.u8(0); // quatPrecision Bits32
  dw.u32(0); // flags
  dw.u64(10n); // base_tick
  dw.u64(11n); // target_tick
  dw.u64(1n); // body_count
  dw.u64(1n); // removed_count
  dw.u64(BigInt(payload.byteLength));
  dw.bytes(new Uint8Array(32)); // checksum placeholder
  dw.bytes(payload);
  const deltaBytes = dw.finish();

  const decoded = decodeBaryxDelta(deltaBytes);
  assert.equal(decoded.ok, true, `delta decode failed: ${decoded.error}`);
  assert.equal(decoded.delta.bodies.length, 1);
  assert.deepEqual(decoded.delta.removed, ['2']);

  const prevFrame = {
    dim: 3,
    is_f64: false,
    tick: 10,
    tick_exact: '10',
    origin: [0, 0, 0],
    bodies: [
      { id: 1, id_exact: '1', kind: 2, awake: true, pos: [1, 2, 3], rot: [0, 0, 0, 1], vel: [0, 0, 0], half_extents: [0.5, 0.5, 0.5], center: [1, 2, 3], com: [1, 2, 3] },
      { id: 2, id_exact: '2', kind: 2, awake: true, pos: [4, 5, 6], rot: [0, 0, 0, 1], vel: [0, 0, 0], half_extents: [0.5, 0.5, 0.5], center: [4, 5, 6], com: [4, 5, 6] },
    ],
  };
  const applied = applyBaryxDeltaToBodies(prevFrame, {
    dim: 3,
    is_f64: false,
    tick: 11,
    tick_exact: '11',
    origin: [0, 0, 0],
    delta: deltaBytes,
  });
  assert.equal(applied.ok, true, `delta apply failed: ${applied.error}`);
  assert.equal(applied.bodies.length, 1);
  assert.equal(applied.bodies[0].id_exact, '1');
  assert.deepEqual(applied.bodies[0].pos, [1.5, 1.75, 4.0]);
  assert.deepEqual(applied.bodies[0].center, [1.5, 1.75, 4.0]);
  assert.deepEqual(applied.bodies[0].vel, [2, 0, 0]);
  assert.equal(applied.bodies[0].awake, false);

  // Delta before first keyframe, tick continuity gaps, target_tick mismatch, and prev/next worldKind/is_f64 mismatch must all fail.
  assert.equal(applyBaryxDeltaToBodies(null, { dim: 3, is_f64: false, tick: 11, tick_exact: '11', origin: [0, 0, 0], delta: deltaBytes }).ok, false);
  assert.equal(applyBaryxDeltaToBodies({ ...prevFrame, tick: 9, tick_exact: '9' }, { dim: 3, is_f64: false, tick: 11, tick_exact: '11', origin: [0, 0, 0], delta: deltaBytes }).ok, false);
  assert.equal(applyBaryxDeltaToBodies(prevFrame, { dim: 3, is_f64: false, tick: 12, tick_exact: '12', origin: [0, 0, 0], delta: deltaBytes }).ok, false);
  assert.equal(applyBaryxDeltaToBodies(prevFrame, { dim: 3, is_f64: true, tick: 11, tick_exact: '11', origin: [0, 0, 0], delta: deltaBytes }).ok, false);
  assert.equal(applyBaryxDeltaToBodies({ ...prevFrame, is_f64: true }, { dim: 3, is_f64: false, tick: 11, tick_exact: '11', origin: [0, 0, 0], delta: deltaBytes }).ok, false);

  // Unknown body receiving a Relative delta or velocity-only delta (no position) must be skipped instead of materialized at origin.
  const appliedUnknown = applyBaryxDeltaToBodies(
    { ...prevFrame, bodies: [prevFrame.bodies[1]] },
    { dim: 3, is_f64: false, tick: 11, tick_exact: '11', origin: [100, 0, 0], delta: deltaBytes },
  );
  assert.equal(appliedUnknown.ok, true);
  assert.equal(appliedUnknown.bodies.length, 0, 'unknown body with relative delta must not materialize');

  const velOnlyPayload = new Writer();
  velOnlyPayload.u64(99n);
  velOnlyPayload.u8(1 << 3); // velocity only, no position
  writeSignedVarint(velOnlyPayload, 16n);
  writeSignedVarint(velOnlyPayload, 0n);
  writeSignedVarint(velOnlyPayload, 0n);
  const velOnlyBodyBytes = velOnlyPayload.finish();
  const vw = new Writer();
  vw.bytes(new TextEncoder().encode('BARYXDLT'));
  vw.u8(1); vw.u8(0); vw.u8(0); vw.u8(0);
  vw.u8(2); vw.u8(4); vw.u8(4); vw.u8(0); vw.u32(0);
  vw.u64(10n); vw.u64(11n); vw.u64(1n); vw.u64(0n); vw.u64(BigInt(velOnlyBodyBytes.byteLength));
  vw.bytes(new Uint8Array(32));
  vw.bytes(velOnlyBodyBytes);
  const appliedVelOnly = applyBaryxDeltaToBodies(
    prevFrame,
    { dim: 3, is_f64: false, tick: 11, tick_exact: '11', origin: [0, 0, 0], delta: vw.finish() },
  );
  assert.equal(appliedVelOnly.ok, true);
  assert.equal(appliedVelOnly.bodies.length, 2, 'unknown body with velocity-only delta must not materialize at origin');
}

// 5. Shared DEBUG_FLAGS bitmask contract: Contacts uses bit 1 (not BVH bit 4)
{
  const makeMockCanvas = () => {
    const fills = [];
    const ctx = {
      setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
      stroke() {}, fill() {},
      fillRect(x, y, w, h) { fills.push({ style: this.fillStyle, x, y, w, h }); },
      fillStyle: '', strokeStyle: '', lineWidth: 1,
    };
    return {
      fills,
      canvas: {
        width: 320, height: 240, clientWidth: 320, clientHeight: 240,
        getBoundingClientRect: () => ({ width: 320, height: 240 }),
        getContext: () => ctx,
      },
    };
  };
  const frame = {
    dim: 3,
    bodies: [],
    contacts: [{ point: [0, 0, 0], normal: [0, 1, 0], normal_impulse: 5.0 }],
    chunks: [],
    lines: [],
  };
  const cam = { yaw: 0, pitch: 0.2, distance: 10, targetY: 0 };

  const bvhOnly = makeMockCanvas();
  paintLiveInspectorFrame(bvhOnly.canvas, frame, cam, { flags: DEBUG_FLAGS.BVH });
  assert.equal(
    bvhOnly.fills.filter(f => f.style === '#ff6b9d').length,
    0,
    'BVH flag must not draw contact witnesses',
  );

  const contactsOnly = makeMockCanvas();
  paintLiveInspectorFrame(contactsOnly.canvas, frame, cam, { flags: DEBUG_FLAGS.CONTACTS });
  assert.equal(
    contactsOnly.fills.filter(f => f.style === '#ff6b9d').length,
    1,
    'CONTACTS flag (bit 1) must draw contact witnesses',
  );
}

console.log('live-inspector BARYXLI1 + BARYXDLT + command + overlay bitmask contract tests passed');
