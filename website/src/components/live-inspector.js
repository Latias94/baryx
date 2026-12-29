// LiveInspectorFrame v1 JSON parser, WASM-backed BARYXLI1/BARYXDLT session bridge,
// command JSON encoder, and 2D/3D Canvas renderer.

import { DEBUG_FLAGS } from './canvas-renderer.js';

export { DEBUG_FLAGS };
export const LIVE_INSPECTOR_BINARY_MAGIC = 'BARYXLI1';
export const MAX_LIVE_MESSAGE_BYTES = 4 * 1024 * 1024;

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
    },
  };
}

function toBytes(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  return null;
}

function readWasmString(api, ptrFn, lenFn) {
  const len = lenFn();
  if (!len) return '';
  return textDecoder.decode(new Uint8Array(api.memory.buffer, ptrFn(), len));
}

/**
 * Creates a single-source binary Live Inspector bridge backed by the Rust
 * `LiveInspectorSession` inside `baryx_demo.wasm` (full BLAKE3 authentication,
 * `f64` world-position origin tracking, body-local rotation, and strict canonical wire checks).
 */
export function createWasmLiveInspector(api) {
  if (!api || typeof api.live_inspector_ingest_binary !== 'function') {
    throw new Error('WASM module does not export live_inspector_ingest_binary');
  }
  return {
    reset() {
      api.live_inspector_reset();
    },
    ingestBinary(input) {
      const bytes = toBytes(input);
      if (!bytes) {
        return { ok: false, error: 'Binary input must be an ArrayBuffer or TypedArray' };
      }
      if (bytes.byteLength > MAX_LIVE_MESSAGE_BYTES) {
        return {
          ok: false,
          error: `Binary frame (${bytes.byteLength} bytes) exceeds maximum allowed wire size (${MAX_LIVE_MESSAGE_BYTES} bytes)`,
        };
      }
      const ptr = api.live_inspector_in_ptr(bytes.byteLength);
      if (!ptr && bytes.byteLength > 0) {
        return { ok: false, error: 'Binary frame exceeds maximum allowed wire size' };
      }
      if (bytes.byteLength > 0) {
        new Uint8Array(api.memory.buffer, ptr, bytes.byteLength).set(bytes);
      }
      const ok = api.live_inspector_ingest_binary(bytes.byteLength);
      if (!ok) {
        const err = readWasmString(api, api.live_inspector_err_ptr, api.live_inspector_err_len);
        return { ok: false, error: err || 'Malformed binary frame' };
      }
      const raw = readWasmString(api, api.live_inspector_out_ptr, api.live_inspector_out_len);
      const frame = JSON.parse(raw);
      for (const b of frame.bodies) {
        if (typeof b.id_exact !== 'string') b.id_exact = String(b.id);
      }
      frame.contacts = Array.isArray(frame.contacts) ? frame.contacts : [];
      frame.chunks = Array.isArray(frame.chunks) ? frame.chunks : [];
      frame.lines = Array.isArray(frame.lines) ? frame.lines : [];
      if (frame.telemetry) {
        if (Array.isArray(frame.telemetry.profile)) {
          frame.telemetry.profile = frame.telemetry.profile.map(v => BigInt(v));
        }
        if (Array.isArray(frame.telemetry.extensions)) {
          frame.telemetry.extensions = frame.telemetry.extensions.map(ext => ({
            id: ext.id,
            value: BigInt(ext.value),
          }));
        }
      }
      return { ok: true, frame };
    },
    encodeCommandBinary(command) {
      const json = encodeLiveInspectorCommandJson(command);
      const encoded = textEncoder.encode(json);
      const ptr = api.live_inspector_in_ptr(encoded.byteLength);
      if (!ptr && encoded.byteLength > 0) {
        throw new Error('Command exceeds staging buffer');
      }
      new Uint8Array(api.memory.buffer, ptr, encoded.byteLength).set(encoded);
      const ok = api.live_inspector_encode_command(encoded.byteLength);
      if (!ok) {
        const err = readWasmString(api, api.live_inspector_err_ptr, api.live_inspector_err_len);
        throw new Error(err || 'Failed to encode LiveInspectorCommand');
      }
      const outPtr = api.live_inspector_bin_ptr();
      const outLen = api.live_inspector_bin_len();
      return new Uint8Array(api.memory.buffer, outPtr, outLen).slice();
    },
  };
}

function toBigUint64(value, name) {
  const big = typeof value === 'bigint' ? value : BigInt(value);
  if (big < 0n || big > 0xffff_ffff_ffff_ffffn) {
    throw new Error(`${name} out of u64 range`);
  }
  return big;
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
