// LiveInspectorFrame v1 protocol validator, JSON & BARYXLI1 binary parser, command encoder, and 2D/3D Canvas renderer.

import { DEBUG_FLAGS } from './canvas-renderer.js';

export { DEBUG_FLAGS };
export const LIVE_INSPECTOR_BINARY_MAGIC = 'BARYXLI1';

const L1_LEN = Math.hypot(0.42, 0.78, 0.46);
const L1X = 0.42 / L1_LEN, L1Y = 0.78 / L1_LEN, L1Z = 0.46 / L1_LEN;
const L2_LEN = Math.hypot(-0.55, 0.25, -0.45);
const L2X = -0.55 / L2_LEN, L2Y = 0.25 / L2_LEN, L2Z = -0.45 / L2_LEN;

const MAX_LIVE_BODIES = 8192;
const MAX_LIVE_OVERLAYS = 65536;
const textDecoder = new TextDecoder('utf-8', { fatal: true });
const textEncoder = new TextEncoder();

const BOX_FACES = [
  [1, 0, 3, 2], // -Z
  [4, 5, 6, 7], // +Z
  [0, 4, 7, 3], // -X
  [5, 1, 2, 6], // +X
  [7, 6, 2, 3], // +Y
  [0, 1, 5, 4], // -Y
];

const BOX_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

/**
 * Validates a user-supplied WebSocket endpoint URL for the Live Inspector client.
 * Only `ws://` and `wss://` URLs with a non-empty host are accepted.
 */
export function validateLiveUrl(raw) {
  if (typeof raw !== 'string') {
    return { ok: false, code: 'empty', message: 'WebSocket URL is required' };
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return { ok: false, code: 'empty', message: 'WebSocket URL is required' };
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, code: 'syntax', message: 'Invalid WebSocket URL syntax' };
  }
  if (parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:') {
    return { ok: false, code: 'protocol', message: 'URL must start with ws:// or wss://' };
  }
  if (!parsed.hostname) {
    return { ok: false, code: 'host', message: 'WebSocket URL must include a host' };
  }
  return { ok: true, url: parsed.href };
}

function nonNegInt(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  return Math.floor(n);
}

function finiteVec(arr, len, fallback) {
  if (!Array.isArray(arr) || arr.length < len) return fallback;
  const out = new Array(len);
  for (let i = 0; i < len; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) return fallback;
    out[i] = v;
  }
  return out;
}

function parseOptionalPoint(arr, fallback) {
  if (!Array.isArray(arr) || arr.length < 2) return [...fallback];
  const x = Number(arr[0]);
  const y = Number(arr[1]);
  const z = arr.length >= 3 ? Number(arr[2]) : 0;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return [...fallback];
  return [x, y, z];
}

/**
 * Parses and validates a `LiveInspectorFrame` v1 JSON payload.
 */
export function parseLiveInspectorFrame(raw) {
  let obj = raw;
  if (typeof raw === 'string') {
    try {
      obj = JSON.parse(raw);
    } catch {
      return { ok: false, error: 'Malformed JSON payload' };
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
    return { ok: false, error: 'Frame payload must be a JSON object' };
  }
  if (obj.v !== 1) {
    return { ok: false, error: `Unsupported LiveInspectorFrame version: ${String(obj.v)}` };
  }
  if (obj.dim !== 2 && obj.dim !== 3) {
    return { ok: false, error: `Invalid dimension: ${String(obj.dim)}` };
  }
  if (typeof obj.tick !== 'number' || !Number.isFinite(obj.tick) || obj.tick < 0) {
    return { ok: false, error: 'Invalid frame tick' };
  }
  if (!Array.isArray(obj.bodies)) {
    return { ok: false, error: 'Frame bodies must be an array' };
  }

  const profileIn = obj.profile && typeof obj.profile === 'object' ? obj.profile : {};
  const profile = {
    broadphase_us: nonNegInt(profileIn.broadphase_us),
    narrowphase_us: nonNegInt(profileIn.narrowphase_us),
    solver_us: nonNegInt(profileIn.solver_us),
    total_us: nonNegInt(profileIn.total_us),
  };

  const statsIn = obj.stats && typeof obj.stats === 'object' ? obj.stats : {};
  const count = Math.min(obj.bodies.length, MAX_LIVE_BODIES);
  const bodies = [];
  for (let i = 0; i < count; i++) {
    const b = obj.bodies[i];
    if (!b || typeof b !== 'object') continue;
    const pos = Array.isArray(b.pos)
      ? [
          Number.isFinite(Number(b.pos[0])) ? Number(b.pos[0]) : 0,
          Number.isFinite(Number(b.pos[1])) ? Number(b.pos[1]) : 0,
          Number.isFinite(Number(b.pos[2])) ? Number(b.pos[2]) : 0,
        ]
      : [0, 0, 0];
    let rot;
    if (Array.isArray(b.rot) && b.rot.length >= 4) {
      rot = finiteVec(b.rot, 4, [0, 0, 0, 1]);
    } else if (Array.isArray(b.rot) && b.rot.length === 2) {
      const c = Number(b.rot[0]), s = Number(b.rot[1]);
      const angle = Number.isFinite(c) && Number.isFinite(s) ? Math.atan2(s, c) : 0;
      rot = [0, 0, Math.sin(angle * 0.5), Math.cos(angle * 0.5)];
    } else if (typeof b.rot === 'number' && Number.isFinite(b.rot)) {
      rot = [0, 0, Math.sin(b.rot * 0.5), Math.cos(b.rot * 0.5)];
    } else {
      rot = [0, 0, 0, 1];
    }
    const vel = Array.isArray(b.vel)
      ? [
          Number.isFinite(Number(b.vel[0])) ? Number(b.vel[0]) : 0,
          Number.isFinite(Number(b.vel[1])) ? Number(b.vel[1]) : 0,
          Number.isFinite(Number(b.vel[2])) ? Number(b.vel[2]) : 0,
        ]
      : [0, 0, 0];
    const heRaw = Array.isArray(b.half_extents) ? b.half_extents : [0.5, 0.5, 0.5];
    const hx = Math.max(0.02, Number.isFinite(Number(heRaw[0])) ? Math.abs(Number(heRaw[0])) : 0.5);
    const hy = Math.max(0.02, Number.isFinite(Number(heRaw[1])) ? Math.abs(Number(heRaw[1])) : 0.5);
    const hz = Math.max(0.02, Number.isFinite(Number(heRaw[2])) ? Math.abs(Number(heRaw[2])) : 0.5);
    const center = parseOptionalPoint(b.center, pos);
    const com = parseOptionalPoint(b.com, pos);
    const id = nonNegInt(b.id, i);
    const id_exact = typeof b.id_exact === 'string' && /^\d+$/.test(b.id_exact)
      ? b.id_exact
      : String(id);
    bodies.push({
      id,
      id_exact,
      kind: nonNegInt(b.kind, 2) & 3,
      awake: Boolean(b.awake),
      pos,
      center,
      com,
      rot,
      vel,
      half_extents: [hx, hy, hz],
    });
  }

  const contacts = [];
  if (Array.isArray(obj.contacts)) {
    const n = Math.min(obj.contacts.length, MAX_LIVE_OVERLAYS);
    for (let i = 0; i < n; i++) {
      const c = obj.contacts[i];
      if (!c || typeof c !== 'object') continue;
      const point = parseOptionalPoint(c.point, [0, 0, 0]);
      const normal = parseOptionalPoint(c.normal, [0, 1, 0]);
      const imp = Number(c.normal_impulse);
      contacts.push({
        point,
        normal,
        normal_impulse: Number.isFinite(imp) && imp >= 0 ? imp : 0,
      });
    }
  }

  const chunks = [];
  if (Array.isArray(obj.chunks)) {
    const n = Math.min(obj.chunks.length, MAX_LIVE_OVERLAYS);
    for (let i = 0; i < n; i++) {
      const ch = obj.chunks[i];
      if (!ch || typeof ch !== 'object') continue;
      chunks.push({
        min: parseOptionalPoint(ch.min, [0, 0, 0]),
        max: parseOptionalPoint(ch.max, [0, 0, 0]),
      });
    }
  }

  const lines = [];
  if (Array.isArray(obj.lines)) {
    const n = Math.min(obj.lines.length, MAX_LIVE_OVERLAYS);
    for (let i = 0; i < n; i++) {
      const l = obj.lines[i];
      if (!l || typeof l !== 'object') continue;
      const color = Number(l.color);
      lines.push({
        a: parseOptionalPoint(l.a, [0, 0, 0]),
        b: parseOptionalPoint(l.b, [0, 0, 0]),
        color: Number.isFinite(color) ? (color >>> 0) : 0xffffffff,
      });
    }
  }

  const stats = {
    bodies: nonNegInt(statsIn.bodies, bodies.length),
    awake: nonNegInt(statsIn.awake, bodies.filter(b => b.kind === 2 && b.awake).length),
    sleeping: nonNegInt(statsIn.sleeping, bodies.filter(b => b.kind === 2 && !b.awake).length),
    contacts: nonNegInt(statsIn.contacts, contacts.length),
    joints: nonNegInt(statsIn.joints, 0),
  };

  const fixedDt = Number(obj.fixed_dt);
  return {
    ok: true,
    frame: {
      v: 1,
      dim: obj.dim,
      is_f64: Boolean(obj.is_f64),
      tick: Math.floor(obj.tick),
      tick_exact: String(Math.floor(obj.tick)),
      digest: typeof obj.digest === 'string' ? obj.digest : '',
      label: typeof obj.label === 'string' && obj.label ? obj.label : 'live-peer',
      fixed_dt: Number.isFinite(fixedDt) && fixedDt > 0 ? fixedDt : 1 / 60,
      origin: parseOptionalPoint(obj.origin, [0, 0, 0]),
      profile,
      stats,
      bodies,
      world_positions: [],
      shapes: [],
      contacts,
      chunks,
      lines,
      delta: null,
    },
  };
}

class BinaryReader {
  constructor(bytes) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = 0;
  }
  ensure(n) {
    if (n < 0 || this.pos + n > this.bytes.byteLength) {
      throw new Error('Unexpected end of BARYXLI1 frame');
    }
  }
  u8() {
    this.ensure(1);
    return this.view.getUint8(this.pos++);
  }
  bool() {
    const v = this.u8();
    if (v !== 0 && v !== 1) throw new Error('Invalid boolean byte');
    return v === 1;
  }
  u32() {
    this.ensure(4);
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  u64() {
    this.ensure(8);
    const v = this.view.getBigUint64(this.pos, true);
    this.pos += 8;
    return v;
  }
  f32() {
    this.ensure(4);
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    if (!Number.isFinite(v)) throw new Error('Non-finite f32');
    return v;
  }
  f64() {
    this.ensure(8);
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    if (!Number.isFinite(v)) throw new Error('Non-finite f64');
    return v;
  }
  slice(n) {
    this.ensure(n);
    const out = this.bytes.subarray(this.pos, this.pos + n);
    this.pos += n;
    return out;
  }
  vec3f32() { return [this.f32(), this.f32(), this.f32()]; }
  vec4f32() { return [this.f32(), this.f32(), this.f32(), this.f32()]; }
  vec3f64() { return [this.f64(), this.f64(), this.f64()]; }
}

function checkNonNeg(v, label) {
  if (!(v >= 0)) throw new Error(`Negative ${label}`);
  return v;
}

function checkPos(v, label) {
  if (!(v > 0)) throw new Error(`Non-positive ${label}`);
  return v;
}

function readGeometry(r) {
  const tag = r.u8();
  switch (tag) {
    case 0: return { kind: 'Empty' };
    case 1: return { kind: 'Ball', center: r.vec3f32(), radius: checkNonNeg(r.f32(), 'Ball.radius') };
    case 2: {
      const half_extents = r.vec3f32();
      half_extents.forEach(v => checkNonNeg(v, 'Box.half_extents'));
      return { kind: 'Box', half_extents };
    }
    case 3: return {
      kind: 'Capsule',
      a: r.vec3f32(),
      b: r.vec3f32(),
      radius_a: checkNonNeg(r.f32(), 'Capsule.radius_a'),
      radius_b: checkNonNeg(r.f32(), 'Capsule.radius_b'),
    };
    case 4: return {
      kind: 'Cylinder',
      half_height: checkNonNeg(r.f32(), 'Cylinder.half_height'),
      top_radius: checkNonNeg(r.f32(), 'Cylinder.top_radius'),
      bottom_radius: checkNonNeg(r.f32(), 'Cylinder.bottom_radius'),
    };
    case 5: return { kind: 'Segment', a: r.vec3f32(), b: r.vec3f32(), chain: r.bool() };
    case 6: return { kind: 'Convex', vertices: r.u32() };
    case 7: return { kind: 'Mesh', vertices: r.u32(), triangles: r.u32() };
    case 8: return { kind: 'HeightField', rows: r.u32(), cols: r.u32() };
    case 9: {
      const dims = [r.u32(), r.u32(), r.u32()];
      const voxel_size = r.vec3f32();
      voxel_size.forEach(v => checkPos(v, 'Voxels.voxel_size'));
      return { kind: 'Voxels', dims, voxel_size };
    }
    case 10: {
      const normal = r.vec3f32();
      const offset = r.f32();
      const n2 = Math.fround(
        Math.fround(Math.fround(normal[0] * normal[0]) + Math.fround(normal[1] * normal[1]))
        + Math.fround(normal[2] * normal[2]),
      );
      if (!Number.isFinite(n2) || !(n2 > 0)) {
        throw new Error('Invalid HalfSpace normal');
      }
      return { kind: 'HalfSpace', normal, offset };
    }
    case 11: return {
      kind: 'RoundedTaperedCylinder',
      half_height: checkNonNeg(r.f32(), 'RoundedTaperedCylinder.half_height'),
      top_radius: checkNonNeg(r.f32(), 'RoundedTaperedCylinder.top_radius'),
      bottom_radius: checkNonNeg(r.f32(), 'RoundedTaperedCylinder.bottom_radius'),
      convex_radius: checkNonNeg(r.f32(), 'RoundedTaperedCylinder.convex_radius'),
    };
    default: throw new Error(`Unknown LiveInspectorGeometry tag: ${tag}`);
  }
}

/**
 * Decodes a canonical `BARYXLI1` binary frame (`ArrayBuffer` or `Uint8Array`).
 */
export function parseLiveInspectorBinaryFrame(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : input instanceof ArrayBuffer
      ? new Uint8Array(input)
      : ArrayBuffer.isView(input)
        ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
        : null;
  if (!bytes || bytes.byteLength < 8) {
    return { ok: false, error: 'Binary frame too short' };
  }
  try {
    const r = new BinaryReader(bytes);
    const magic = textDecoder.decode(r.slice(8));
    if (magic !== LIVE_INSPECTOR_BINARY_MAGIC) {
      return { ok: false, error: `Unsupported binary magic: ${magic}` };
    }
    const dim = r.u8();
    if (dim !== 2 && dim !== 3) {
      return { ok: false, error: `Invalid dimension: ${dim}` };
    }
    const is_f64 = r.bool();
    const payload = r.u8();
    if (payload > 2 || (payload === 2 && !is_f64)) {
      return { ok: false, error: `Invalid payload tag: ${payload}` };
    }
    const tickBig = r.u64();
    const digestBytes = r.slice(32);
    let digest = '';
    for (let i = 0; i < 32; i++) {
      digest += digestBytes[i].toString(16).padStart(2, '0');
    }
    const origin = r.vec3f64();
    const fixed_dt = r.f32();
    if (fixed_dt <= 0) {
      return { ok: false, error: 'Non-positive fixed_dt' };
    }
    const labelLen = r.u32();
    if (labelLen > 65536) {
      return { ok: false, error: 'Label exceeds 64 KiB limit' };
    }
    const label = textDecoder.decode(r.slice(labelLen)) || 'live-peer';
    const profile = {
      broadphase_us: Number(r.u64()),
      narrowphase_us: Number(r.u64()),
      solver_us: Number(r.u64()),
      total_us: Number(r.u64()),
    };
    const stats = {
      bodies: r.u32(),
      awake: r.u32(),
      sleeping: r.u32(),
      contacts: r.u32(),
      joints: r.u32(),
    };
    const awake_islands = r.u32();
    const sleeping_islands = r.u32();
    const hasPhaseNanos = r.bool();
    const phase_nanos = hasPhaseNanos ? Array.from({ length: 10 }, () => r.u64()) : null;

    const bodies = [];
    const world_positions = [];
    let delta = null;
    if (payload === 1) {
      const deltaLen = r.u32();
      delta = r.slice(deltaLen).slice();
      const decoded = decodeBaryxDelta(delta);
      if (!decoded.ok) {
        return { ok: false, error: `Invalid BARYXDLT payload: ${decoded.error}` };
      }
      const d = decoded.delta;
      if (d.dim !== dim) {
        return { ok: false, error: `BARYXDLT dim (${d.dim}) mismatches frame dim (${dim})` };
      }
      const deltaIsF64 = d.worldKind === 1 || d.worldKind === 3;
      if (deltaIsF64 !== is_f64) {
        return { ok: false, error: `BARYXDLT precision (${deltaIsF64}) mismatches frame is_f64 (${is_f64})` };
      }
      if (d.targetTick !== tickBig) {
        return { ok: false, error: `BARYXDLT target_tick (${d.targetTick}) mismatches frame tick (${tickBig})` };
      }
    } else {
      const bodyCount = r.u32();
      if (bodyCount > MAX_LIVE_OVERLAYS) {
        return { ok: false, error: 'Body count exceeds browser render cap' };
      }
      for (let i = 0; i < bodyCount; i++) {
        const rawId = r.u64();
        const kind = r.u8();
        if (kind > 2) throw new Error(`Invalid body kind: ${kind}`);
        const awake = r.bool();
        const pos = r.vec3f32();
        const rot = r.vec4f32();
        const vel = r.vec3f32();
        const half_extents = r.vec3f32();
        half_extents.forEach(v => checkNonNeg(v, 'body.half_extents'));
        const center = r.vec3f32();
        const com = r.vec3f32();
        if (bodies.length < MAX_LIVE_BODIES) {
          bodies.push({
            id: Number(rawId),
            id_exact: rawId.toString(),
            kind,
            awake,
            pos,
            rot,
            vel,
            half_extents: [
              Math.max(0.02, Math.abs(half_extents[0])),
              Math.max(0.02, Math.abs(half_extents[1])),
              Math.max(0.02, Math.abs(half_extents[2])),
            ],
            center,
            com,
          });
        }
      }
      if (payload === 2) {
        for (let i = 0; i < bodyCount; i++) {
          const wp = r.vec3f64();
          if (i < MAX_LIVE_BODIES) world_positions.push(wp);
        }
      }
    }

    const shapeCount = r.u32();
    if (shapeCount > MAX_LIVE_OVERLAYS) throw new Error('Shape count exceeds limit');
    const shapes = [];
    for (let i = 0; i < shapeCount; i++) {
      const id = r.u64();
      const body_id = r.u64();
      const pos = r.vec3f32();
      const rot = r.vec4f32();
      const geometry = readGeometry(r);
      shapes.push({ id_exact: id.toString(), body_id_exact: body_id.toString(), pos, rot, geometry });
    }

    const contactCount = r.u32();
    if (contactCount > MAX_LIVE_OVERLAYS) throw new Error('Contact count exceeds limit');
    const contacts = [];
    for (let i = 0; i < contactCount; i++) {
      const point = r.vec3f32();
      const normal = r.vec3f32();
      const normal_impulse = r.f32();
      if (normal_impulse < 0) throw new Error('Negative contact impulse');
      contacts.push({ point, normal, normal_impulse });
    }

    const chunkCount = r.u32();
    if (chunkCount > MAX_LIVE_OVERLAYS) throw new Error('Chunk count exceeds limit');
    const chunks = [];
    for (let i = 0; i < chunkCount; i++) {
      chunks.push({ min: r.vec3f32(), max: r.vec3f32() });
    }

    const lineCount = r.u32();
    if (lineCount > MAX_LIVE_OVERLAYS) throw new Error('Line count exceeds limit');
    const lines = [];
    for (let i = 0; i < lineCount; i++) {
      lines.push({ a: r.vec3f32(), b: r.vec3f32(), color: r.u32() });
    }

    const extCount = r.u32();
    if (extCount > MAX_LIVE_OVERLAYS) throw new Error('Extension count exceeds limit');
    const extensions = [];
    for (let i = 0; i < extCount; i++) {
      extensions.push({ id: r.u32(), value: r.u64() });
    }

    if (r.pos !== bytes.byteLength) {
      return { ok: false, error: 'Trailing bytes in BARYXLI1 frame' };
    }

    return {
      ok: true,
      frame: {
        v: 1,
        dim,
        is_f64,
        tick: Number(tickBig),
        tick_exact: tickBig.toString(),
        digest,
        label,
        fixed_dt,
        origin,
        profile,
        stats,
        telemetry: { awake_islands, sleeping_islands, phase_nanos, extensions },
        bodies,
        world_positions,
        shapes,
        contacts,
        chunks,
        lines,
        delta,
      },
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

const DELTA_MAGIC = 'BARYXDLT';
const DELTA_HEADER_LEN = 92;
const DELTA_HAS_POSITION = 1 << 0;
const DELTA_POSITION_IS_DELTA = 1 << 1;
const DELTA_HAS_ROTATION = 1 << 2;
const DELTA_HAS_LINEAR_VELOCITY = 1 << 3;
const DELTA_HAS_ANGULAR_VELOCITY = 1 << 4;
const DELTA_WENT_TO_SLEEP = 1 << 5;
const DELTA_WOKE_UP = 1 << 6;
const DELTA_TELEPORTED = 1 << 7;

function readVarintU64(r) {
  let value = 0n;
  let shift = 0n;
  for (let i = 0; i < 10; i++) {
    const byte = r.u8();
    if (i === 9 && byte > 1) throw new Error('Overflowing varint in BARYXDLT');
    if (i > 0 && byte === 0) throw new Error('Non-canonical varint in BARYXDLT');
    value |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) return value;
    shift += 7n;
  }
  throw new Error('Unterminated varint in BARYXDLT');
}

function readSignedVarint(r) {
  const z = readVarintU64(r);
  return (z >> 1n) ^ -(z & 1n);
}

function dequantDyadic(q, fracBits) {
  return Number(q) * (2 ** -fracBits);
}

function unpackRot2ToQuat(bits) {
  if (bits === 0) return [0, 0, 0, 1];
  const signed = bits < 32768 ? bits : bits - 65536;
  const angle = signed * ((Math.PI * 2) / 65536);
  return [0, 0, Math.sin(angle * 0.5), Math.cos(angle * 0.5)];
}

function unpackSmallestThreeQuat(bitsBig, fieldBits) {
  const largest = Number(bitsBig & 3n);
  const maxCode = (1 << (fieldBits - 1)) - 1;
  const mask = (1n << BigInt(fieldBits)) - 1n;
  const signBit = 1n << BigInt(fieldBits - 1);
  const step = Math.SQRT1_2 / maxCode;
  const decode = shift => {
    const raw = (bitsBig >> BigInt(shift)) & mask;
    let code = Number((raw & signBit) !== 0n ? raw - (1n << BigInt(fieldBits)) : raw);
    if (code < -maxCode) code = -maxCode;
    return code * step;
  };
  let a = decode(2);
  let b = decode(2 + fieldBits);
  let c = decode(2 + 2 * fieldBits);
  const sum = a * a + b * b + c * c;
  let omitted;
  if (sum <= 1.0) {
    omitted = Math.sqrt(1.0 - sum);
  } else {
    const inv = 1.0 / Math.sqrt(sum);
    a *= inv; b *= inv; c *= inv; omitted = 0.0;
  }
  const x = largest === 0 ? omitted : a;
  const y = largest === 1 ? omitted : (largest === 0 ? a : b);
  const z = largest === 2 ? omitted : (largest === 3 ? c : b);
  const w = largest === 3 ? omitted : c;
  return [x, y, z, w];
}

/**
 * Decodes a `BARYXDLT` v1 incremental body-delta packet embedded in a `BARYXLI1` delta frame.
 */
export function decodeBaryxDelta(input) {
  const bytes = input instanceof Uint8Array
    ? input
    : input instanceof ArrayBuffer
      ? new Uint8Array(input)
      : null;
  if (!bytes || bytes.byteLength < DELTA_HEADER_LEN) {
    return { ok: false, error: 'BARYXDLT packet too short' };
  }
  try {
    const r = new BinaryReader(bytes);
    const magic = textDecoder.decode(r.slice(8));
    if (magic !== DELTA_MAGIC) return { ok: false, error: `Invalid BARYXDLT magic: ${magic}` };
    const major = r.view.getUint16(r.pos, true); r.pos += 2;
    const minor = r.view.getUint16(r.pos, true); r.pos += 2;
    if (major !== 1 || minor !== 0) return { ok: false, error: `Unsupported BARYXDLT schema ${major}.${minor}` };
    const worldKind = r.u8();
    if (worldKind > 3) return { ok: false, error: `Invalid BARYXDLT world kind: ${worldKind}` };
    const dim = worldKind <= 1 ? 2 : 3;
    const posFracBits = r.u8();
    const velFracBits = r.u8();
    const quatPrecision = r.u8();
    if (posFracBits > 52 || velFracBits > 30 || quatPrecision > 1 || (dim === 2 && quatPrecision !== 0)) {
      return { ok: false, error: 'Invalid BARYXDLT quantization config' };
    }
    const flags = r.u32();
    if (flags !== 0) return { ok: false, error: 'Unsupported BARYXDLT flags' };
    const baseTick = r.u64();
    const targetTick = r.u64();
    if (targetTick < baseTick) return { ok: false, error: 'BARYXDLT target_tick < base_tick' };
    const bodyCountBig = r.u64();
    const removedCountBig = r.u64();
    const payloadLenBig = r.u64();
    r.slice(32); // BLAKE3 checksum (verified by Rust producer; browser validates structure & bounds)
    if (payloadLenBig !== BigInt(bytes.byteLength - DELTA_HEADER_LEN)) {
      return { ok: false, error: 'BARYXDLT payload length mismatch' };
    }
    if (bodyCountBig > BigInt(MAX_LIVE_OVERLAYS) || removedCountBig > BigInt(MAX_LIVE_OVERLAYS)) {
      return { ok: false, error: 'BARYXDLT entry count exceeds browser cap' };
    }
    const bodyCount = Number(bodyCountBig);
    const removedCount = Number(removedCountBig);
    const bodies = [];
    const seenIds = new Set();
    let prevId = null;
    for (let i = 0; i < bodyCount; i++) {
      const id = r.u64();
      if (prevId !== null && id <= prevId) return { ok: false, error: 'Unsorted BARYXDLT body IDs' };
      prevId = id;
      const idExact = id.toString();
      seenIds.add(idExact);
      const ef = r.u8();
      if ((ef & DELTA_POSITION_IS_DELTA) !== 0 && (ef & DELTA_HAS_POSITION) === 0) {
        return { ok: false, error: 'BARYXDLT relative position flag without position' };
      }
      let position = null;
      if ((ef & DELTA_HAS_POSITION) !== 0) {
        const x = dequantDyadic(readSignedVarint(r), posFracBits);
        const y = dequantDyadic(readSignedVarint(r), posFracBits);
        const z = dim === 3 ? dequantDyadic(readSignedVarint(r), posFracBits) : 0;
        position = { relative: (ef & DELTA_POSITION_IS_DELTA) !== 0, value: [x, y, z] };
      }
      let rot = null;
      if ((ef & DELTA_HAS_ROTATION) !== 0) {
        if (dim === 2) {
          r.ensure(2);
          const bits16 = r.view.getUint16(r.pos, true);
          r.pos += 2;
          rot = unpackRot2ToQuat(bits16);
        } else if (quatPrecision === 0) {
          rot = unpackSmallestThreeQuat(BigInt(r.u32()), 10);
        } else {
          const bits64 = r.u64();
          if ((bits64 >> 62n) !== 0n) return { ok: false, error: 'Invalid BARYXDLT 64-bit quaternion bits' };
          rot = unpackSmallestThreeQuat(bits64, 20);
        }
      }
      let vel = null;
      if ((ef & DELTA_HAS_LINEAR_VELOCITY) !== 0) {
        const vx = dequantDyadic(readSignedVarint(r), velFracBits);
        const vy = dequantDyadic(readSignedVarint(r), velFracBits);
        const vz = dim === 3 ? dequantDyadic(readSignedVarint(r), velFracBits) : 0;
        vel = [vx, vy, vz];
      }
      if ((ef & DELTA_HAS_ANGULAR_VELOCITY) !== 0) {
        readSignedVarint(r);
        if (dim === 3) {
          readSignedVarint(r);
          readSignedVarint(r);
        }
      }
      bodies.push({
        id: Number(id),
        id_exact: idExact,
        position,
        rot,
        vel,
        went_to_sleep: (ef & DELTA_WENT_TO_SLEEP) !== 0,
        woke_up: (ef & DELTA_WOKE_UP) !== 0,
        teleported: (ef & DELTA_TELEPORTED) !== 0,
      });
    }
    const removed = [];
    let prevRemoved = null;
    for (let i = 0; i < removedCount; i++) {
      const id = r.u64();
      if (prevRemoved !== null && id <= prevRemoved) return { ok: false, error: 'Unsorted BARYXDLT removed IDs' };
      prevRemoved = id;
      const idExact = id.toString();
      if (seenIds.has(idExact)) return { ok: false, error: 'Overlapping BARYXDLT body and removed ID' };
      removed.push(idExact);
    }
    if (r.pos !== bytes.byteLength) return { ok: false, error: 'Trailing bytes in BARYXDLT packet' };
    return {
      ok: true,
      delta: { dim, worldKind, baseTick, targetTick, bodies, removed },
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Applies a decoded `BARYXDLT` v1 packet onto a prior live keyframe/delta body list.
 */
export function applyBaryxDeltaToBodies(prevFrame, nextFrame) {
  if (!prevFrame || prevFrame.dim !== nextFrame.dim) {
    return { ok: false, error: 'Delta frame received before matching keyframe' };
  }
  const decoded = decodeBaryxDelta(nextFrame.delta);
  if (!decoded.ok) return decoded;
  const d = decoded.delta;
  if (d.dim !== nextFrame.dim) {
    return { ok: false, error: `BARYXDLT dim (${d.dim}) mismatches frame dim (${nextFrame.dim})` };
  }
  const deltaIsF64 = d.worldKind === 1 || d.worldKind === 3;
  if (deltaIsF64 !== Boolean(nextFrame.is_f64)) {
    return { ok: false, error: `BARYXDLT precision (${deltaIsF64}) mismatches frame is_f64 (${Boolean(nextFrame.is_f64)})` };
  }
  if (prevFrame.is_f64 !== undefined && Boolean(prevFrame.is_f64) !== deltaIsF64) {
    return { ok: false, error: `BARYXDLT precision (${deltaIsF64}) mismatches previous frame is_f64 (${Boolean(prevFrame.is_f64)})` };
  }
  const prevTickRaw = prevFrame.tick_exact ?? prevFrame.tick;
  const nextTickRaw = nextFrame.tick_exact ?? nextFrame.tick;
  if (prevTickRaw === undefined || nextTickRaw === undefined) {
    return { ok: false, error: 'Missing tick metadata on delta frame transition' };
  }
  let prevTick;
  let nextTick;
  try {
    prevTick = BigInt(prevTickRaw);
    nextTick = BigInt(nextTickRaw);
  } catch {
    return { ok: false, error: 'Invalid tick metadata on delta frame transition' };
  }
  if (d.targetTick !== nextTick) {
    return { ok: false, error: `BARYXDLT target_tick (${d.targetTick}) mismatches frame tick (${nextTick})` };
  }
  if (d.baseTick !== prevTick) {
    return { ok: false, error: `BARYXDLT base_tick (${d.baseTick}) mismatches previous frame tick (${prevTick})` };
  }
  const prevOrigin = prevFrame.origin || [0, 0, 0];
  const nextOrigin = nextFrame.origin || [0, 0, 0];
  const originShift = [
    nextOrigin[0] - prevOrigin[0],
    nextOrigin[1] - prevOrigin[1],
    nextOrigin[2] - prevOrigin[2],
  ];
  const removedSet = new Set(d.removed);
  const byId = new Map();
  const nextBodies = [];
  for (const b of prevFrame.bodies || []) {
    const key = b.id_exact ?? String(b.id);
    if (removedSet.has(key)) continue;
    const copy = {
      ...b,
      pos: [b.pos[0] - originShift[0], b.pos[1] - originShift[1], b.pos[2] - originShift[2]],
      rot: [...b.rot],
      vel: [...b.vel],
      half_extents: [...b.half_extents],
      center: [b.center[0] - originShift[0], b.center[1] - originShift[1], b.center[2] - originShift[2]],
      com: [b.com[0] - originShift[0], b.com[1] - originShift[1], b.com[2] - originShift[2]],
    };
    byId.set(key, copy);
    nextBodies.push(copy);
  }
  for (const u of d.bodies) {
    let body = byId.get(u.id_exact);
    if (!body) {
      // An unknown body can only be materialized when the delta carries an explicit Absolute position;
      // missing or Relative positions lack a valid baseline (e.g. truncated past MAX_LIVE_BODIES).
      if (!u.position || u.position.relative || nextBodies.length >= MAX_LIVE_BODIES) continue;
      const pos = [
        u.position.value[0] - nextOrigin[0],
        u.position.value[1] - nextOrigin[1],
        u.position.value[2] - nextOrigin[2],
      ];
      body = {
        id: u.id,
        id_exact: u.id_exact,
        kind: 2,
        awake: !u.went_to_sleep,
        pos,
        rot: u.rot ? [...u.rot] : [0, 0, 0, 1],
        vel: u.vel ? [...u.vel] : [0, 0, 0],
        half_extents: [0.25, 0.25, 0.25],
        center: [...pos],
        com: [...pos],
      };
      byId.set(u.id_exact, body);
      nextBodies.push(body);
      continue;
    }
    if (u.position) {
      const oldPos = body.pos;
      const newPos = u.position.relative
        ? [oldPos[0] + u.position.value[0], oldPos[1] + u.position.value[1], oldPos[2] + u.position.value[2]]
        : [u.position.value[0] - nextOrigin[0], u.position.value[1] - nextOrigin[1], u.position.value[2] - nextOrigin[2]];
      const dp = [newPos[0] - oldPos[0], newPos[1] - oldPos[1], newPos[2] - oldPos[2]];
      body.pos = newPos;
      body.center = [body.center[0] + dp[0], body.center[1] + dp[1], body.center[2] + dp[2]];
      body.com = [body.com[0] + dp[0], body.com[1] + dp[1], body.com[2] + dp[2]];
    }
    if (u.rot) body.rot = [...u.rot];
    if (u.vel) body.vel = [...u.vel];
    if (u.went_to_sleep) body.awake = false;
    if (u.woke_up) body.awake = true;
  }
  return { ok: true, bodies: nextBodies };
}

function toBigUint64(value, name) {
  const big = typeof value === 'bigint' ? value : BigInt(value);
  if (big < 0n || big > 0xffff_ffff_ffff_ffffn) {
    throw new Error(`${name} out of u64 range`);
  }
  return big;
}

/**
 * Encodes a `LiveInspectorCommand` to canonical binary bytes (tags 0..5).
 */
export function encodeLiveInspectorCommandBinary(command) {
  if (!command || typeof command !== 'object') {
    throw new Error('Command must be an object');
  }
  switch (command.cmd) {
    case 'pause':
      return new Uint8Array([0]);
    case 'resume':
      return new Uint8Array([1]);
    case 'step': {
      const count = Number(command.count ?? 1);
      if (!Number.isInteger(count) || count < 0 || count > 0xffff_ffff) {
        throw new Error('Invalid step count');
      }
      const buf = new ArrayBuffer(5);
      const view = new DataView(buf);
      view.setUint8(0, 2);
      view.setUint32(1, count, true);
      return new Uint8Array(buf);
    }
    case 'scrub': {
      const tick = toBigUint64(command.tick, 'tick');
      const buf = new ArrayBuffer(9);
      const view = new DataView(buf);
      view.setUint8(0, 3);
      view.setBigUint64(1, tick, true);
      return new Uint8Array(buf);
    }
    case 'select': {
      if (command.body_id === null || command.body_id === undefined) {
        return new Uint8Array([4, 0]);
      }
      const id = toBigUint64(command.body_id, 'body_id');
      const buf = new ArrayBuffer(10);
      const view = new DataView(buf);
      view.setUint8(0, 4);
      view.setUint8(1, 1);
      view.setBigUint64(2, id, true);
      return new Uint8Array(buf);
    }
    case 'pick_drag': {
      const id = toBigUint64(command.body_id, 'body_id');
      const target = command.target;
      if (!Array.isArray(target) || target.length !== 3 || !target.every(v => Number.isFinite(Number(v)))) {
        throw new Error('Invalid pick_drag target');
      }
      const buf = new ArrayBuffer(34);
      const view = new DataView(buf);
      view.setUint8(0, 5);
      view.setBigUint64(1, id, true);
      const canon = v => {
        const n = Number(v);
        return n === 0 ? 0 : n;
      };
      view.setFloat64(9, canon(target[0]), true);
      view.setFloat64(17, canon(target[1]), true);
      view.setFloat64(25, canon(target[2]), true);
      view.setUint8(33, command.active ? 1 : 0);
      return new Uint8Array(buf);
    }
    default:
      throw new Error(`Unknown LiveInspectorCommand: ${String(command.cmd)}`);
  }
}

/**
 * Encodes a `LiveInspectorCommand` to canonical JSON (64-bit IDs/ticks as strings).
 */
export function encodeLiveInspectorCommandJson(command) {
  if (!command || typeof command !== 'object') {
    throw new Error('Command must be an object');
  }
  switch (command.cmd) {
    case 'pause': return '{"cmd":"pause"}';
    case 'resume': return '{"cmd":"resume"}';
    case 'step': {
      const count = Number(command.count ?? 1);
      if (!Number.isInteger(count) || count < 0 || count > 0xffff_ffff) {
        throw new Error('Invalid step count');
      }
      return `{"cmd":"step","count":${count}}`;
    }
    case 'scrub':
      return `{"cmd":"scrub","tick":"${toBigUint64(command.tick, 'tick').toString()}"}`;
    case 'select':
      if (command.body_id === null || command.body_id === undefined) {
        return '{"cmd":"select","body_id":null}';
      }
      return `{"cmd":"select","body_id":"${toBigUint64(command.body_id, 'body_id').toString()}"}`;
    case 'pick_drag': {
      const id = toBigUint64(command.body_id, 'body_id').toString();
      const target = command.target;
      if (!Array.isArray(target) || target.length !== 3 || !target.every(v => Number.isFinite(Number(v)))) {
        throw new Error('Invalid pick_drag target');
      }
      const [x, y, z] = target.map(v => (Number(v) === 0 ? 0 : Number(v)));
      return `{"cmd":"pick_drag","body_id":"${id}","target":[${x},${y},${z}],"active":${Boolean(command.active)}}`;
    }
    default:
      throw new Error(`Unknown LiveInspectorCommand: ${String(command.cmd)}`);
  }
}

void textEncoder;

function bodyRgb(body, colorMode) {
  if (colorMode === 1) {
    if (body.kind === 0) return [0x90, 0xa4, 0xae];
    return body.awake ? [0x5e, 0xe0, 0x8a] : [0x5c, 0x7a, 0xa8];
  }
  if (body.kind === 0) return [0x90, 0xa4, 0xae];
  if (body.kind === 1) return [0xc7, 0x92, 0xea];
  return [0x57, 0xc4, 0xff];
}

function rotateQuat(q, x, y, z) {
  const [qx, qy, qz, qw] = q;
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  return [
    x + qw * tx + (qy * tz - qz * ty),
    y + qw * ty + (qz * tx - qx * tz),
    z + qw * tz + (qx * ty - qy * tx),
  ];
}

/**
 * Renders a validated `LiveInspectorFrame` v1 directly onto the shared Replayer canvas
 * using the same orbit/zoom camera and Solid / X-Ray / Wireframe modes.
 */
export function paintLiveInspectorFrame(canvas, frame, camera, opts) {
  const ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const ratio = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
  const width = Math.round(w * ratio), height = Math.round(h * ratio);
  if (!width || !height) return;

  if (width !== canvas.width || height !== canvas.height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const is2d = frame.dim === 2;
  const { yaw, pitch, distance, targetY = 0 } = camera;
  const { flags = 0 } = opts;
  const colorMode = (flags >>> 9) & 3;
  const viewMode = (flags >>> 11) & 3;
  const showBodies = (flags & DEBUG_FLAGS.HIDE_BODIES) === 0;
  const showContacts = (flags & DEBUG_FLAGS.CONTACTS) !== 0;
  const showVel = (flags & DEBUG_FLAGS.VELOCITIES) !== 0;
  const showCom = (flags & DEBUG_FLAGS.COM) !== 0;
  const focal = Math.min(w, h) * 1.15;
  const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);

  const project = (x, y, z) => {
    if (is2d) {
      return [w / 2 + x * focal / distance, h / 2 - (y - targetY) * focal / distance, 0];
    }
    const ry = y - targetY;
    const depth = x * sy + z * cy;
    const offset = ry * sp + depth * cp;
    if (distance - offset < 0.08) return null;
    const k = focal / (distance - offset);
    return [w / 2 + (x * cy - z * sy) * k, h / 2 - (ry * cp - depth * sp) * k, offset];
  };

  // Ground grid
  const grid = is2d ? 8 : Math.min(10, Math.floor(distance * 0.65));
  ctx.lineWidth = 1;
  for (let i = -grid; i <= grid; i++) {
    ctx.strokeStyle = i === 0 ? '#31535f' : '#183340';
    const a1 = is2d ? project(-grid, i, 0) : project(-grid, 0, i);
    const b1 = is2d ? project(grid, i, 0) : project(grid, 0, i);
    const a2 = is2d ? project(i, -grid, 0) : project(i, 0, -grid);
    const b2 = is2d ? project(i, grid, 0) : project(i, 0, grid);
    ctx.beginPath();
    if (a1 && b1) { ctx.moveTo(a1[0], a1[1]); ctx.lineTo(b1[0], b1[1]); }
    if (a2 && b2) { ctx.moveTo(a2[0], a2[1]); ctx.lineTo(b2[0], b2[1]); }
    ctx.stroke();
  }

  if (showBodies) {
    if (is2d) {
      for (const body of frame.bodies) {
        const [px, py] = body.center || body.pos;
        const [hx, hy] = body.half_extents;
        const [qx, qy, qz, qw] = body.rot;
        const angle = 2 * Math.atan2(qz, qw);
        const ca = Math.cos(angle), sa = Math.sin(angle);
        const corners = [
          [-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy],
        ].map(([lx, ly]) => project(px + lx * ca - ly * sa, py + lx * sa + ly * ca, 0));
        const [r, g, b] = bodyRgb(body, colorMode);
        ctx.beginPath();
        ctx.moveTo(corners[0][0], corners[0][1]);
        for (let k = 1; k < 4; k++) ctx.lineTo(corners[k][0], corners[k][1]);
        ctx.closePath();
        if (viewMode !== 0) {
          ctx.fillStyle = `rgba(${r},${g},${b},${viewMode === 2 ? 0.22 : 0.34})`;
          ctx.fill();
        }
        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    } else {
      const quads = [];
      const wireLines = [];
      for (const body of frame.bodies) {
        const [px, py, pz] = body.center || body.pos;
        const [hx, hy, hz] = body.half_extents;
        const local = [
          [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
          [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ];
        const worldPts = local.map(([lx, ly, lz]) => {
          const [rx, ry, rz] = rotateQuat(body.rot, lx, ly, lz);
          return [px + rx, py + ry, pz + rz];
        });
        const projPts = worldPts.map(p => project(p[0], p[1], p[2]));
        const [r, g, b] = bodyRgb(body, colorMode);

        if (viewMode !== 0) {
          for (const [i0, i1, i2, i3] of BOX_FACES) {
            const pa = projPts[i0], pb = projPts[i1], pc = projPts[i2], pd = projPts[i3];
            if (!pa || !pb || !pc || !pd) continue;
            const area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            if (area >= 0 && viewMode === 1) continue;
            const wa = worldPts[i0], wb = worldPts[i1], wc = worldPts[i2];
            let nx = (wb[1] - wa[1]) * (wc[2] - wa[2]) - (wb[2] - wa[2]) * (wc[1] - wa[1]);
            let ny = (wb[2] - wa[2]) * (wc[0] - wa[0]) - (wb[0] - wa[0]) * (wc[2] - wa[2]);
            let nz = (wb[0] - wa[0]) * (wc[1] - wa[1]) - (wb[1] - wa[1]) * (wc[0] - wa[0]);
            const nlen = Math.hypot(nx, ny, nz) || 1;
            nx /= nlen; ny /= nlen; nz /= nlen;
            const diff = Math.max(0, nx * L1X + ny * L1Y + nz * L1Z);
            const rim = Math.max(0, nx * L2X + ny * L2Y + nz * L2Z);
            const shade = Math.min(1.08, Math.max(0.28, 0.34 + 0.14 * (0.5 + 0.5 * ny) + 0.46 * diff + 0.12 * rim));
            quads.push({
              pts: [pa, pb, pc, pd],
              depth: (pa[2] + pb[2] + pc[2] + pd[2]) * 0.25,
              sr: Math.min(255, Math.round(r * shade)),
              sg: Math.min(255, Math.round(g * shade)),
              sb: Math.min(255, Math.round(b * shade)),
            });
          }
        }
        if (viewMode === 0 || viewMode === 2) {
          for (const [u, v] of BOX_EDGES) {
            if (projPts[u] && projPts[v]) {
              wireLines.push([projPts[u], projPts[v], `rgba(${r},${g},${b},${viewMode === 2 ? 0.55 : 0.92})`]);
            }
          }
        }
      }

      if (quads.length > 1) quads.sort((a, b) => a.depth - b.depth);
      const alpha = viewMode === 2 ? 0.22 : 0.92;
      for (const q of quads) {
        ctx.beginPath();
        ctx.moveTo(q.pts[0][0], q.pts[0][1]);
        ctx.lineTo(q.pts[1][0], q.pts[1][1]);
        ctx.lineTo(q.pts[2][0], q.pts[2][1]);
        ctx.lineTo(q.pts[3][0], q.pts[3][1]);
        ctx.closePath();
        ctx.fillStyle = `rgba(${q.sr},${q.sg},${q.sb},${alpha})`;
        ctx.fill();
        if (viewMode === 1) {
          ctx.strokeStyle = `rgba(${Math.min(255, q.sr + 28)},${Math.min(255, q.sg + 28)},${Math.min(255, q.sb + 28)},0.68)`;
          ctx.lineWidth = 0.85;
          ctx.stroke();
        }
      }
      if (wireLines.length) {
        ctx.lineWidth = 1;
        for (const [a, b, stroke] of wireLines) {
          ctx.strokeStyle = stroke;
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          ctx.stroke();
        }
      }
    }
  }

  // Optional velocity arrows & COM markers
  if (showVel || showCom) {
    ctx.lineWidth = 1.4;
    for (const body of frame.bodies) {
      const [px, py, pz] = body.com || body.pos;
      const p0 = project(px, py, pz);
      if (!p0) continue;
      if (showVel) {
        const [vx, vy, vz] = body.vel;
        if (vx * vx + vy * vy + vz * vz > 1e-4) {
          const p1 = project(px + vx * 0.2, py + vy * 0.2, pz + vz * 0.2);
          if (p1) {
            ctx.strokeStyle = '#ffe066';
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.lineTo(p1[0], p1[1]);
            ctx.stroke();
          }
        }
      }
      if (showCom) {
        ctx.fillStyle = '#ff5555';
        ctx.fillRect(p0[0] - 2.5, p0[1] - 2.5, 5, 5);
      }
    }
  }

  // Mounted static chunks bounds overlay
  if (Array.isArray(frame.chunks) && frame.chunks.length > 0) {
    ctx.strokeStyle = 'rgba(72, 219, 251, 0.55)';
    ctx.lineWidth = 1;
    for (const chunk of frame.chunks) {
      const [minX, minY, minZ] = chunk.min;
      const [maxX, maxY, maxZ] = chunk.max;
      if (is2d) {
        const c0 = project(minX, minY, 0);
        const c1 = project(maxX, minY, 0);
        const c2 = project(maxX, maxY, 0);
        const c3 = project(minX, maxY, 0);
        if (c0 && c1 && c2 && c3) {
          ctx.beginPath();
          ctx.moveTo(c0[0], c0[1]);
          ctx.lineTo(c1[0], c1[1]);
          ctx.lineTo(c2[0], c2[1]);
          ctx.lineTo(c3[0], c3[1]);
          ctx.closePath();
          ctx.stroke();
        }
      } else {
        const corners = [
          project(minX, minY, minZ), project(maxX, minY, minZ),
          project(maxX, maxY, minZ), project(minX, maxY, minZ),
          project(minX, minY, maxZ), project(maxX, minY, maxZ),
          project(maxX, maxY, maxZ), project(minX, maxY, maxZ),
        ];
        for (const [u, v] of BOX_EDGES) {
          if (corners[u] && corners[v]) {
            ctx.beginPath();
            ctx.moveTo(corners[u][0], corners[u][1]);
            ctx.lineTo(corners[v][0], corners[v][1]);
            ctx.stroke();
          }
        }
      }
    }
  }

  // Contact witnesses & normal impulse arrows
  if (showContacts && Array.isArray(frame.contacts) && frame.contacts.length > 0) {
    ctx.lineWidth = 1.4;
    for (const contact of frame.contacts) {
      const [px, py, pz] = contact.point;
      const [nx, ny, nz] = contact.normal;
      const p0 = project(px, py, pz);
      if (!p0) continue;
      ctx.fillStyle = '#ff6b9d';
      ctx.fillRect(p0[0] - 2, p0[1] - 2, 4, 4);
      const scale = Math.min(1.2, 0.25 + Math.max(0, contact.normal_impulse) * 0.05);
      const p1 = project(px + nx * scale, py + ny * scale, pz + nz * scale);
      if (p1) {
        ctx.strokeStyle = '#ff9ff3';
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
      }
    }
  }

  // Host or fracture debug line segments
  if (Array.isArray(frame.lines) && frame.lines.length > 0) {
    ctx.lineWidth = 1.5;
    for (const seg of frame.lines) {
      const p0 = project(seg.a[0], seg.a[1], seg.a[2]);
      const p1 = project(seg.b[0], seg.b[1], seg.b[2]);
      if (!p0 || !p1) continue;
      const rgba = seg.color >>> 0;
      const r = (rgba >>> 24) & 0xff;
      const g = (rgba >>> 16) & 0xff;
      const b = (rgba >>> 8) & 0xff;
      const a = ((rgba & 0xff) / 255).toFixed(3);
      ctx.strokeStyle = `rgba(${r},${g},${b},${a})`;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
    }
  }
}
