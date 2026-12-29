import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import {
  DEBUG_FLAGS,
  LIVE_INSPECTOR_BINARY_MAGIC,
  createWasmLiveInspector,
  encodeLiveInspectorCommandJson,
  paintLiveInspectorFrame,
  parseLiveInspectorFrame,
} from '../src/components/live-inspector.js';

const wasmBytes = await readFile(new URL('../public/wasm/baryx_demo.wasm', import.meta.url));
const { instance: { exports: api } } = await WebAssembly.instantiate(wasmBytes, {});
const live = createWasmLiveInspector(api);

// Compact single-chunk / multi-chunk pure-JS BLAKE3-256 (test helper only, <= 1024 B packets)
const BLAKE3_IV = new Uint32Array([
  0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
  0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]);
const MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const rotr = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
function g(state, a, b, c, d, mx, my) {
  state[a] = (state[a] + state[b] + mx) >>> 0;
  state[d] = rotr(state[d] ^ state[a], 16);
  state[c] = (state[c] + state[d]) >>> 0;
  state[b] = rotr(state[b] ^ state[c], 12);
  state[a] = (state[a] + state[b] + my) >>> 0;
  state[d] = rotr(state[d] ^ state[a], 8);
  state[c] = (state[c] + state[d]) >>> 0;
  state[b] = rotr(state[b] ^ state[c], 7);
}
function compress(cv, blockWords, counter, blockLen, flags) {
  const s = new Uint32Array([
    cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
    BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
    counter >>> 0, Math.floor(counter / 0x100000000) >>> 0, blockLen >>> 0, flags >>> 0,
  ]);
  let m = Uint32Array.from(blockWords);
  for (let round = 0; round < 7; round++) {
    g(s, 0, 4, 8, 12, m[0], m[1]); g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]); g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]); g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15]);
    if (round < 6) {
      const next = new Uint32Array(16);
      for (let i = 0; i < 16; i++) next[i] = m[MSG_PERM[i]];
      m = next;
    }
  }
  for (let i = 0; i < 8; i++) {
    s[i] ^= s[i + 8];
    s[i + 8] ^= cv[i];
  }
  return s;
}
function blake3SingleChunk(input) {
  assert(input.byteLength <= 1024, 'test helper supports <= 1024-byte packets');
  let cv = Uint32Array.from(BLAKE3_IV);
  const blocks = Math.max(1, Math.ceil(input.byteLength / 64));
  let out = null;
  for (let b = 0; b < blocks; b++) {
    const start = b * 64;
    const end = Math.min(start + 64, input.byteLength);
    const block = new Uint8Array(64);
    block.set(input.subarray(start, end));
    const view = new DataView(block.buffer);
    const words = new Uint32Array(16);
    for (let i = 0; i < 16; i++) words[i] = view.getUint32(i * 4, true);
    let flags = 0;
    if (b === 0) flags |= 1; // CHUNK_START
    if (b === blocks - 1) flags |= 2 | 8; // CHUNK_END | ROOT
    const state = compress(cv, words, 0, end - start, flags);
    if (b === blocks - 1) out = state.subarray(0, 8);
    else cv = state.subarray(0, 8);
  }
  const bytes = new Uint8Array(32);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < 8; i++) dv.setUint32(i * 4, out[i], true);
  return bytes;
}

class Writer {
  constructor() { this.chunks = []; }
  u8(v) { this.chunks.push(Uint8Array.of(v & 0xff)); }
  u16(v) {
    const b = new ArrayBuffer(2);
    new DataView(b).setUint16(0, v & 0xffff, true);
    this.chunks.push(new Uint8Array(b));
  }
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

function writeSignedVarint(w, vBig) {
  let z = (vBig << 1n) ^ (vBig < 0n ? -1n : 0n);
  while (true) {
    let byte = Number(z & 0x7fn);
    z >>= 7n;
    if (z !== 0n) byte |= 0x80;
    w.u8(byte);
    if (z === 0n) break;
  }
}

function buildAuthenticatedDelta({
  worldKind,
  posFracBits = 4,
  velFracBits = 4,
  quatPrecision = 0,
  baseTick,
  targetTick,
  bodyCount,
  removedCount,
  payload,
}) {
  const prefix = new Writer();
  prefix.bytes(new TextEncoder().encode('BARYXDLT'));
  prefix.u16(1); prefix.u16(0);
  prefix.u8(worldKind);
  prefix.u8(posFracBits);
  prefix.u8(velFracBits);
  prefix.u8(quatPrecision);
  prefix.u32(0); // flags
  prefix.u64(BigInt(baseTick));
  prefix.u64(BigInt(targetTick));
  prefix.u64(BigInt(bodyCount));
  prefix.u64(BigInt(removedCount));
  prefix.u64(BigInt(payload.byteLength));
  const prefixBytes = prefix.finish();
  assert.equal(prefixBytes.byteLength, 60);
  const hashInput = new Uint8Array(prefixBytes.byteLength + payload.byteLength);
  hashInput.set(prefixBytes, 0);
  hashInput.set(payload, prefixBytes.byteLength);
  const checksum = blake3SingleChunk(hashInput);
  const full = new Writer();
  full.bytes(prefixBytes);
  full.bytes(checksum);
  full.bytes(payload);
  return full.finish();
}

function buildBinaryFrame({
  dim = 3,
  isF64 = false,
  payloadTag = 0,
  tick = 0n,
  origin = [0, 0, 0],
  fixedDt = 1 / 60,
  label = 'scene',
  bodies = [],
  worldPositions = [],
  delta = null,
  shapes = [],
  contacts = [],
  chunks = [],
  lines = [],
  extensions = [],
  phaseNanos = null,
}) {
  const w = new Writer();
  w.bytes(new TextEncoder().encode(LIVE_INSPECTOR_BINARY_MAGIC));
  w.u8(dim);
  w.u8(isF64 ? 1 : 0);
  w.u8(payloadTag);
  w.u64(BigInt(tick));
  const digest = new Uint8Array(32);
  for (let i = 0; i < 32; i++) digest[i] = i;
  w.bytes(digest);
  w.f64(origin[0]); w.f64(origin[1]); w.f64(origin[2]);
  w.f32(fixedDt);
  const labelBytes = new TextEncoder().encode(label);
  w.u32(labelBytes.byteLength);
  w.bytes(labelBytes);
  w.u64(11); w.u64(22); w.u64(33); w.u64(66); // profile
  w.u32(bodies.length); w.u32(bodies.length); w.u32(0); w.u32(contacts.length); w.u32(0); // stats
  w.u32(1); w.u32(0); // islands
  if (phaseNanos) {
    w.u8(1);
    for (const ns of phaseNanos) w.u64(ns);
  } else {
    w.u8(0);
  }
  if (payloadTag === 1) {
    w.u32(delta.byteLength);
    w.bytes(delta);
  } else {
    w.u32(bodies.length);
    for (const b of bodies) {
      w.u64(BigInt(b.id));
      w.u8(b.kind ?? 2);
      w.u8(b.awake === false ? 0 : 1);
      for (const v of [
        ...b.pos,
        ...(b.rot ?? [0, 0, 0, 1]),
        ...(b.vel ?? [0, 0, 0]),
        ...(b.half_extents ?? [0.5, 0.5, 0.5]),
        ...(b.local_center ?? [0, 0, 0]),
        ...(b.local_com ?? [0, 0, 0]),
      ]) {
        w.f32(v);
      }
    }
    if (payloadTag === 2) {
      for (const wp of worldPositions) {
        w.f64(wp[0]); w.f64(wp[1]); w.f64(wp[2]);
      }
    }
  }
  w.u32(shapes.length);
  for (const writeShape of shapes) writeShape(w);
  w.u32(contacts.length);
  for (const c of contacts) {
    w.f32(c.point[0]); w.f32(c.point[1]); w.f32(c.point[2]);
    w.f32(c.normal[0]); w.f32(c.normal[1]); w.f32(c.normal[2]);
    w.f32(c.normal_impulse);
  }
  w.u32(chunks.length);
  for (const ch of chunks) {
    w.f32(ch.min[0]); w.f32(ch.min[1]); w.f32(ch.min[2]);
    w.f32(ch.max[0]); w.f32(ch.max[1]); w.f32(ch.max[2]);
  }
  w.u32(lines.length);
  for (const l of lines) {
    w.f32(l.a[0]); w.f32(l.a[1]); w.f32(l.a[2]);
    w.f32(l.b[0]); w.f32(l.b[1]); w.f32(l.b[2]);
    w.u32(l.color);
  }
  w.u32(extensions.length);
  for (const ext of extensions) {
    w.u32(ext.id); w.u64(ext.value);
  }
  return w.finish();
}

const BIG_BODY_ID = (1n << 53n) + 42n;
const BIG_TICK = (1n << 54n) + 7n;

// 1. Canonical BARYXLI1 keyframe (payload tag 2: f64 world_positions + all 12 geometries + overlays)
{
  const pushShape = (id, bodyId, emitGeom) => w => {
    w.u64(id); w.u64(bodyId);
    w.f32(0); w.f32(0); w.f32(0);
    w.f32(0); w.f32(0); w.f32(0); w.f32(1);
    emitGeom(w);
  };
  const bytes = buildBinaryFrame({
    dim: 3,
    isF64: true,
    payloadTag: 2,
    tick: BIG_TICK,
    origin: [1000.5, -2000.25, 3000.0],
    label: 'contract-scene',
    phaseNanos: Array.from({ length: 10 }, (_, i) => BigInt(100 + i)),
    bodies: [{
      id: BIG_BODY_ID,
      pos: [1, 2, 3],
      vel: [0.5, -0.5, 0.25],
      local_center: [0, 0, 0],
      local_com: [0, 0, 0],
    }],
    worldPositions: [[1001.5, -1998.25, 3003.0]],
    shapes: [
      pushShape(90n, BIG_BODY_ID, w => w.u8(0)),
      pushShape(91n, BIG_BODY_ID, w => { w.u8(1); w.f32(0); w.f32(0); w.f32(0); w.f32(0.5); }),
      pushShape(92n, BIG_BODY_ID, w => { w.u8(2); w.f32(1); w.f32(2); w.f32(3); }),
      pushShape(93n, BIG_BODY_ID, w => { w.u8(3); w.f32(0); w.f32(0); w.f32(0); w.f32(0); w.f32(1); w.f32(0); w.f32(0.2); w.f32(0.3); }),
      pushShape(94n, BIG_BODY_ID, w => { w.u8(4); w.f32(1); w.f32(0.4); w.f32(0.5); }),
      pushShape(95n, BIG_BODY_ID, w => { w.u8(5); w.f32(0); w.f32(0); w.f32(0); w.f32(1); w.f32(0); w.f32(0); w.u8(1); }),
      pushShape(96n, BIG_BODY_ID, w => { w.u8(6); w.u32(8); }),
      pushShape(97n, BIG_BODY_ID, w => { w.u8(7); w.u32(12); w.u32(6); }),
      pushShape(98n, BIG_BODY_ID, w => { w.u8(8); w.u32(4); w.u32(4); }),
      pushShape(99n, BIG_BODY_ID, w => { w.u8(9); w.u32(2); w.u32(2); w.u32(2); w.f32(0.5); w.f32(0.5); w.f32(0.5); }),
      pushShape(100n, BIG_BODY_ID, w => { w.u8(10); w.f32(0); w.f32(1); w.f32(0); w.f32(0); }),
      pushShape(101n, BIG_BODY_ID, w => { w.u8(11); w.f32(1); w.f32(0.4); w.f32(0.6); w.f32(0.1); }),
    ],
    contacts: [{ point: [1, 0, 0], normal: [0, 1, 0], normal_impulse: 4.25 }],
    chunks: [{ min: [-10, 0, -10], max: [10, 5, 10] }],
    lines: [{ a: [0, 0, 0], b: [1, 2, 3], color: 0xff8040ff }],
    extensions: [{ id: 7, value: 123456n }],
  });

  live.reset();
  const parsed = live.ingestBinary(bytes.buffer);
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

  // Reject legacy BARYXLI2 magic, trailing bytes, negative zero origin, and invalid geometry.
  const legacy = bytes.slice();
  legacy[7] = '2'.charCodeAt(0);
  assert.equal(live.ingestBinary(legacy).ok, false);

  const trailing = new Uint8Array(bytes.byteLength + 1);
  trailing.set(bytes);
  assert.equal(live.ingestBinary(trailing).ok, false);

  const negZeroOrigin = buildBinaryFrame({ dim: 3, origin: [-0.0, 0, 0], bodies: [] });
  assert.equal(live.ingestBinary(negZeroOrigin).ok, false, '-0.0 origin must be rejected');

  // Oversized binary message (> 4 MiB) must be rejected before copying into WASM.
  const oversized = new Uint8Array(4 * 1024 * 1024 + 1);
  const oversizedRes = live.ingestBinary(oversized);
  assert.equal(oversizedRes.ok, false, 'oversized binary frame must be rejected');
  assert.match(oversizedRes.error, /exceeds maximum allowed wire size/i);

  assert.equal(live.ingestBinary(buildBinaryFrame({
    bodies: [{ id: 1n, pos: [0, 0, 0], half_extents: [-0.5, 0.5, 0.5] }],
  })).ok, false);
  assert.equal(live.ingestBinary(buildBinaryFrame({
    bodies: [{ id: 1n, pos: [0, 0, 0] }],
    shapes: [pushShape(1n, 1n, w => { w.u8(1); w.f32(0); w.f32(0); w.f32(0); w.f32(-0.1); })],
  })).ok, false);
  assert.equal(live.ingestBinary(buildBinaryFrame({
    bodies: [{ id: 1n, pos: [0, 0, 0] }],
    shapes: [pushShape(1n, 1n, w => { w.u8(9); w.u32(1); w.u32(1); w.u32(1); w.f32(0); w.f32(1); w.f32(1); })],
  })).ok, false);
  assert.equal(live.ingestBinary(buildBinaryFrame({
    bodies: [{ id: 1n, pos: [0, 0, 0] }],
    shapes: [pushShape(1n, 1n, w => { w.u8(10); w.f32(0); w.f32(0); w.f32(0); w.f32(0); })],
  })).ok, false);
}

// 2. f64 origin shift preserves 12.25 m precision & rejects i64 lattice overflow at posFracBits=52
{
  live.reset();
  const kf = buildBinaryFrame({
    dim: 3,
    isF64: true,
    payloadTag: 2,
    tick: 10n,
    origin: [0, 0, 0],
    bodies: [{ id: 1n, pos: [1e9, 0, 0] }],
    worldPositions: [[1_000_000_012.25, 0, 0]],
  });
  assert.equal(live.ingestBinary(kf).ok, true);

  const emptyDelta = buildAuthenticatedDelta({
    worldKind: 3, // World3dF64
    baseTick: 10n,
    targetTick: 11n,
    bodyCount: 0,
    removedCount: 0,
    payload: new Uint8Array(0),
  });
  const shifted = buildBinaryFrame({
    dim: 3,
    isF64: true,
    payloadTag: 1,
    tick: 11n,
    origin: [1e9, 0, 0],
    delta: emptyDelta,
  });
  const res = live.ingestBinary(shifted);
  assert.equal(res.ok, true, `origin shift failed: ${res.error}`);
  assert.equal(res.frame.bodies[0].pos[0], 12.25, 'f64 world_position must survive origin shift');

  // i64 overflow at posFracBits=52 must fail cleanly
  const kfBig = buildBinaryFrame({
    dim: 3,
    isF64: true,
    payloadTag: 2,
    tick: 20n,
    origin: [0, 0, 0],
    bodies: [{ id: 1n, pos: [2047, 0, 0] }],
    worldPositions: [[2047, 0, 0]],
  });
  assert.equal(live.ingestBinary(kfBig).ok, true);
  const ovPayload = new Writer();
  ovPayload.u64(1n);
  ovPayload.u8((1 << 0) | (1 << 1));
  writeSignedVarint(ovPayload, (1n << 63n) - 1n);
  writeSignedVarint(ovPayload, 0n);
  writeSignedVarint(ovPayload, 0n);
  const ovDelta = buildAuthenticatedDelta({
    worldKind: 3,
    posFracBits: 52,
    velFracBits: 12,
    baseTick: 20n,
    targetTick: 21n,
    bodyCount: 1,
    removedCount: 0,
    payload: ovPayload.finish(),
  });
  const ovFrame = buildBinaryFrame({
    dim: 3,
    isF64: true,
    payloadTag: 1,
    tick: 21n,
    origin: [0, 0, 0],
    delta: ovDelta,
  });
  assert.equal(live.ingestBinary(ovFrame).ok, false, 'i64 dyadic overflow must be rejected');
}

// 3. Bits64 quaternion pure PI rotation rotates eccentric local_center & local_com
{
  live.reset();
  const kf = buildBinaryFrame({
    dim: 3,
    isF64: false,
    payloadTag: 0,
    tick: 0n,
    bodies: [{
      id: 1n,
      pos: [0, 0, 0],
      rot: [0, 0, 0, 1],
      local_center: [2, 0, 0],
      local_com: [1, 0, 0],
    }],
  });
  assert.equal(live.ingestBinary(kf).ok, true);
  // Quaternion [0, 0, 1, 0] (PI around Z): verim smallest-three packs largest index in low 2 bits (2 = z), others = 0.
  const rotPayload = new Writer();
  rotPayload.u64(1n);
  rotPayload.u8(1 << 2); // ENTRY_HAS_ROTATION
  rotPayload.u64(2n);
  const rotDelta = buildAuthenticatedDelta({
    worldKind: 2, // World3d
    quatPrecision: 1, // Bits64
    baseTick: 0n,
    targetTick: 1n,
    bodyCount: 1,
    removedCount: 0,
    payload: rotPayload.finish(),
  });
  const rotFrame = buildBinaryFrame({
    dim: 3,
    isF64: false,
    payloadTag: 1,
    tick: 1n,
    delta: rotDelta,
  });
  const res = live.ingestBinary(rotFrame);
  assert.equal(res.ok, true, `Bits64 rotation failed: ${res.error}`);
  assert(Math.abs(res.frame.bodies[0].center[0] + 2) < 1e-4, `center=${res.frame.bodies[0].center}`);
  assert(Math.abs(res.frame.bodies[0].com[0] + 1) < 1e-4, `com=${res.frame.bodies[0].com}`);
}

// 4. 2D keyframe + 2D delta + BLAKE3 tamper + non-canonical vel + conflicting sleep bits rejection
{
  live.reset();
  const kf2 = buildBinaryFrame({
    dim: 2,
    isF64: true,
    payloadTag: 2,
    tick: 10n,
    origin: [100, 200, 0],
    bodies: [
      { id: 1n, pos: [1, 2, 0], local_center: [1, 0, 0], local_com: [0, 0.5, 0] },
      { id: 2n, pos: [4, 5, 0] },
    ],
    worldPositions: [[101, 202, 0], [104, 205, 0]],
  });
  assert.equal(live.ingestBinary(kf2).ok, true);

  const p2 = new Writer();
  // Body 1: relative (+0.5, -0.25) -> (+8, -4) at fb=4, rot2 +PI/2 (u16 = 16384), vel (2, 0) -> (32, 0), went_to_sleep
  p2.u64(1n);
  p2.u8((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5));
  writeSignedVarint(p2, 8n);
  writeSignedVarint(p2, -4n);
  p2.u16(16384);
  writeSignedVarint(p2, 32n);
  writeSignedVarint(p2, 0n);
  // Removed body 2
  p2.u64(2n);
  const delta2 = buildAuthenticatedDelta({
    worldKind: 1, // World2dF64
    posFracBits: 4,
    velFracBits: 4,
    baseTick: 10n,
    targetTick: 11n,
    bodyCount: 1,
    removedCount: 1,
    payload: p2.finish(),
  });

  // Tampered BLAKE3 checksum must fail
  const tamperedDelta = delta2.slice();
  tamperedDelta[65] ^= 1;
  assert.equal(live.ingestBinary(buildBinaryFrame({
    dim: 2, isF64: true, payloadTag: 1, tick: 11n, origin: [100.5, 200, 0], delta: tamperedDelta,
  })).ok, false, 'tampered BLAKE3 must be rejected');

  // Non-canonical f32 velocity varint (velFracBits=0, q=2^24+1) must fail
  const badVelPayload = new Writer();
  badVelPayload.u64(1n);
  badVelPayload.u8(1 << 3);
  writeSignedVarint(badVelPayload, (1n << 24n) + 1n);
  writeSignedVarint(badVelPayload, 0n);
  const badVelDelta = buildAuthenticatedDelta({
    worldKind: 1, posFracBits: 4, velFracBits: 0, baseTick: 10n, targetTick: 11n,
    bodyCount: 1, removedCount: 0, payload: badVelPayload.finish(),
  });
  assert.equal(live.ingestBinary(buildBinaryFrame({
    dim: 2, isF64: true, payloadTag: 1, tick: 11n, origin: [100, 200, 0], delta: badVelDelta,
  })).ok, false, 'non-canonical velocity varint must be rejected');

  // Simultaneous went_to_sleep | woke_up must fail
  const badSleepPayload = new Writer();
  badSleepPayload.u64(1n);
  badSleepPayload.u8((1 << 5) | (1 << 6));
  const badSleepDelta = buildAuthenticatedDelta({
    worldKind: 1, posFracBits: 4, velFracBits: 4, baseTick: 10n, targetTick: 11n,
    bodyCount: 1, removedCount: 0, payload: badSleepPayload.finish(),
  });
  assert.equal(live.ingestBinary(buildBinaryFrame({
    dim: 2, isF64: true, payloadTag: 1, tick: 11n, origin: [100, 200, 0], delta: badSleepDelta,
  })).ok, false, 'conflicting sleep transition bits must be rejected');

  // Valid 2D delta succeeds on single pass
  const res2 = live.ingestBinary(buildBinaryFrame({
    dim: 2, isF64: true, payloadTag: 1, tick: 11n, origin: [100.5, 200, 0], delta: delta2,
  }));
  assert.equal(res2.ok, true, `2D delta failed: ${res2.error}`);
  assert.equal(res2.frame.bodies.length, 1);
  assert.equal(res2.frame.bodies[0].id_exact, '1');
  assert.deepEqual(res2.frame.bodies[0].pos, [1.0, 1.75, 0.0]);
  assert.deepEqual(res2.frame.bodies[0].vel, [2, 0, 0]);
  assert.equal(res2.frame.bodies[0].awake, false);
  assert(Math.abs(res2.frame.bodies[0].center[0] - 1.0) < 1e-3);
  assert(Math.abs(res2.frame.bodies[0].center[1] - 2.75) < 1e-3);

  // Delta before keyframe fails after reset
  live.reset();
  assert.equal(live.ingestBinary(buildBinaryFrame({
    dim: 2, isF64: true, payloadTag: 1, tick: 11n, origin: [100, 200, 0], delta: delta2,
  })).ok, false);
}

// 5. JSON v1 parser preserves id_exact > 2^53 - 1 and overlays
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

// 6. WASM binary & JSON LiveInspectorCommand encoders match Rust layout exactly
{
  assert.deepEqual([...live.encodeCommandBinary({ cmd: 'pause' })], [0]);
  assert.deepEqual([...live.encodeCommandBinary({ cmd: 'resume' })], [1]);
  assert.deepEqual([...live.encodeCommandBinary({ cmd: 'step', count: 3 })], [2, 3, 0, 0, 0]);
  assert.equal(live.encodeCommandBinary({ cmd: 'scrub', tick: BIG_TICK }).byteLength, 9);
  assert.deepEqual([...live.encodeCommandBinary({ cmd: 'select', body_id: null })], [4, 0]);
  assert.equal(live.encodeCommandBinary({ cmd: 'select', body_id: BIG_BODY_ID }).byteLength, 10);
  const dragNegZero = live.encodeCommandBinary({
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

// 7. Shared DEBUG_FLAGS bitmask contract: Contacts uses bit 1 (not BVH bit 4)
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

console.log('WASM-backed live-inspector BARYXLI1 + BLAKE3 BARYXDLT + command + overlay bitmask contract tests passed');
