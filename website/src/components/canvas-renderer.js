// Shared Solid / X-Ray / Wireframe 2D/3D Canvas renderer for Playground and BARYXREC Replayer.
// Uses hardware WebGL 1.0 24-bit Z-Buffer compositing for 3D triangles & crease lines (exact
// pixel-matched projection, zero external dependencies) with automatic Canvas 2D fallback.

export const hex = word => (word >>> 0).toString(16).padStart(8, '0');

/** Single source of truth for Playground, Replayer, and Live Inspector debug overlay bitmasks. */
export const DEBUG_FLAGS = Object.freeze({
  CONTACTS: 1,
  AABBS: 2,
  BVH: 4,
  VELOCITIES: 8,
  ISLANDS: 64,
  COM: 128,
  JOINTS: 256,
  HIDE_BODIES: 1 << 13,
});

const L1_LEN = Math.hypot(0.42, 0.78, 0.46);
const L1X = 0.42 / L1_LEN, L1Y = 0.78 / L1_LEN, L1Z = 0.46 / L1_LEN;
const L2_LEN = Math.hypot(-0.55, 0.25, -0.45);
const L2X = -0.55 / L2_LEN, L2Y = 0.25 / L2_LEN, L2Z = -0.45 / L2_LEN;

export const COLOR_LEGENDS = [
  [
    { color: '#57c4ff', label: 'Dynamic', zh: '动态' },
    { color: '#90a4ae', label: 'Static', zh: '静态' },
    { color: '#c792ea', label: 'Kinematic', zh: '运动学' },
  ],
  [
    { color: '#5ee08a', label: 'Awake', zh: '活跃' },
    { color: '#5c7aa8', label: 'Sleeping', zh: '休眠' },
    { color: '#90a4ae', label: 'Static', zh: '静态' },
  ],
  [
    { color: 'linear-gradient(135deg,#4fc3f7,#81c784,#ffd54f,#ba68c8)', label: 'Island ID', zh: '物理岛 ID' },
    { color: '#90a4ae', label: 'Static', zh: '静态' },
  ],
  [
    { color: '#81c784', label: 'Box', zh: '立方体' },
    { color: '#4fc3f7', label: 'Sphere', zh: '球体' },
    { color: '#ba68c8', label: 'Capsule', zh: '胶囊' },
    { color: '#4db6ac', label: 'Cylinder', zh: '圆柱' },
    { color: '#f06292', label: 'Voxel', zh: '体素' },
  ],
];

export const OVERLAY_LEGENDS = [
  { bit: 1,   color: '#ff4660', label: 'Contacts', zh: '接触' },
  { bit: 32,  color: '#ff7b29', label: 'Impulses', zh: '冲量' },
  { bit: 8,   color: '#ffe066', label: 'Velocities', zh: '速度' },
  { bit: 16,  color: '#ffd166', label: 'Limits', zh: '限位' },
  { bit: 64,  color: 'linear-gradient(135deg,#4fc3f7,#ffd54f,#ba68c8,#4dd0e1)', label: 'Graph', zh: '图着色' },
  { bit: 128, color: 'linear-gradient(90deg,#ff5555 0 33%,#55ee77 33% 66%,#5599ff 66%)', label: 'COM', zh: '质心' },
  { bit: 2,   color: '#ad94ff', label: 'AABBs', zh: '包围盒' },
  { bit: 4,   color: '#8095a5', label: 'BVH', zh: '宽相树' },
];

export const OVERLAY_COLORS = new Set([
  0xff4660ff,
  0xff7b29ff,
  0x78ee88ff,
  0xffd166ff,
  0xffe066ff,
  0xff5555ff,
  0x55ee77ff,
  0x5599ffff,
  0xad94ffff,
  0x8095a580,
  0xffc55cff,
  0x42ffc6ff,
  0xffb040ff,
]);

const GRAPH_PALETTE = new Set([
  0x4fc3f7ff, 0x81c784ff, 0xffd54fff, 0xff8a65ff, 0xba68c8ff, 0x4db6acff, 0xf06292ff, 0xaed581ff,
  0x64b5f6ff, 0xffb74dff, 0x9575cdff, 0x4dd0e1ff, 0xe57373ff, 0xdce775ff, 0x7986cbff, 0xa1887fff,
]);

function isOverlayLine(rgba, flags, colorMode, sceneId) {
  if (OVERLAY_COLORS.has(rgba)) return true;
  if (rgba === 0x38dffaff && sceneId !== 8 && (flags & DEBUG_FLAGS.JOINTS)) return true;
  if ((flags & DEBUG_FLAGS.ISLANDS) && colorMode < 2 && GRAPH_PALETTE.has(rgba)) return true;
  return false;
}

export function rgbaWithFactor(rgba, factor) {
  const r = (rgba >>> 24) & 255;
  const g = (rgba >>> 16) & 255;
  const b = (rgba >>> 8) & 255;
  const a = ((rgba & 255) / 255) * factor;
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

export function renderLegend(container, colorMode, showBodies, layerBits, zh, extraItems = []) {
  if (!container) return;
  container.replaceChildren();
  const appendItem = (color, label) => {
    const item = document.createElement('span');
    item.className = 'legend-item';
    const dot = document.createElement('i');
    dot.className = 'swatch';
    dot.style.background = color;
    item.append(dot, document.createTextNode(label));
    container.append(item);
  };
  if (showBodies) {
    for (const entry of COLOR_LEGENDS[colorMode] ?? COLOR_LEGENDS[0]) {
      appendItem(entry.color, zh ? entry.zh : entry.label);
    }
  }
  const activeOverlays = OVERLAY_LEGENDS.filter(entry => (layerBits & entry.bit) !== 0);
  if ((showBodies && (activeOverlays.length || extraItems.length))) {
    const sep = document.createElement('span');
    sep.className = 'legend-sep';
    sep.setAttribute('aria-hidden', 'true');
    container.append(sep);
  }
  for (const entry of extraItems) {
    appendItem(entry.color, zh ? entry.zh : entry.label);
  }
  for (const entry of activeOverlays) {
    appendItem(entry.color, zh ? entry.zh : entry.label);
  }
  if (!showBodies && !activeOverlays.length && !extraItems.length) {
    const muted = document.createElement('span');
    muted.className = 'legend-muted';
    muted.textContent = zh
      ? '形体已隐藏 · 请开启叠加层或形体'
      : 'Bodies hidden · enable an overlay or Bodies';
    container.append(muted);
  }
}

/**
 * Computes the effective camera distance for a viewport, applying narrow-screen zoom-out
 * compensation once so WASM ray picking and Canvas projection always agree.
 */
export function effectiveCameraDistance(canvas, distance, sceneId = -1) {
  if (sceneId < 8) return distance;
  const { width: w, height: h } = canvas.getBoundingClientRect();
  if (!w || !h) return distance;
  return distance * Math.max(1, 1.35 * Math.min(w, h) / w);
}

// ---------------------------------------------------------------------------
// Hardware WebGL 1.0 24-bit Z-Buffer compositor for 3D solid & crease passes
// ---------------------------------------------------------------------------

const GL_VERT_SRC = `
attribute vec3 aPos;
attribute vec4 aColor;
uniform float uSinYaw;
uniform float uCosYaw;
uniform float uSinPitch;
uniform float uCosPitch;
uniform float uDistance;
uniform float uTargetY;
uniform float uScaleX;
uniform float uScaleY;
uniform float uProjA;
uniform float uProjB;
varying vec4 vColor;
void main() {
  float ry = aPos.y - uTargetY;
  float u = aPos.x * uCosYaw - aPos.z * uSinYaw;
  float depth = aPos.x * uSinYaw + aPos.z * uCosYaw;
  float v = ry * uCosPitch - depth * uSinPitch;
  float offset = ry * uSinPitch + depth * uCosPitch;
  float viewZ = uDistance - offset;
  gl_Position = vec4(u * uScaleX, v * uScaleY, uProjA * viewZ + uProjB, viewZ);
  vColor = aColor;
}
`;

const GL_FRAG_SRC = `
precision mediump float;
varying vec4 vColor;
void main() {
  gl_FragColor = vec4(vColor.rgb * vColor.a, vColor.a);
}
`;

const glRendererCache = new WeakMap();

class GrowFloatBuf {
  constructor(initialFloats = 4096) {
    this.data = new Float32Array(initialFloats);
    this.len = 0;
  }
  reset() {
    this.len = 0;
  }
  ensure(extra) {
    const need = this.len + extra;
    if (need <= this.data.length) return;
    let cap = this.data.length || 4096;
    while (cap < need) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.data.subarray(0, this.len));
    this.data = next;
  }
  pushVertex(x, y, z, r, g, b, a) {
    this.ensure(7);
    const d = this.data;
    let o = this.len;
    d[o++] = x; d[o++] = y; d[o++] = z;
    d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    this.len = o;
  }
  pushTri(ax, ay, az, bx, by, bz, cx, cy, cz, r, g, b, a) {
    this.ensure(21);
    const d = this.data;
    let o = this.len;
    d[o++] = ax; d[o++] = ay; d[o++] = az; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    d[o++] = bx; d[o++] = by; d[o++] = bz; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    d[o++] = cx; d[o++] = cy; d[o++] = cz; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    this.len = o;
  }
  pushLine(ax, ay, az, bx, by, bz, r, g, b, a) {
    this.ensure(14);
    const d = this.data;
    let o = this.len;
    d[o++] = ax; d[o++] = ay; d[o++] = az; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    d[o++] = bx; d[o++] = by; d[o++] = bz; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
    this.len = o;
  }
}

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function getGlRenderer(hostCanvas) {
  if (typeof document === 'undefined') return null;
  const cached = glRendererCache.get(hostCanvas);
  if (cached === false) return null;
  if (cached && !cached.lost && !cached.gl.isContextLost()) return cached;

  try {
    const offscreen = document.createElement('canvas');
    const gl = offscreen.getContext('webgl', {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      glRendererCache.set(hostCanvas, false);
      return null;
    }
    const vs = compileShader(gl, gl.VERTEX_SHADER, GL_VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, GL_FRAG_SRC);
    if (!vs || !fs) {
      glRendererCache.set(hostCanvas, false);
      return null;
    }
    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      glRendererCache.set(hostCanvas, false);
      return null;
    }
    const vbo = gl.createBuffer();
    const state = {
      canvas: offscreen,
      gl,
      program,
      vbo,
      lost: false,
      aPos: gl.getAttribLocation(program, 'aPos'),
      aColor: gl.getAttribLocation(program, 'aColor'),
      uSinYaw: gl.getUniformLocation(program, 'uSinYaw'),
      uCosYaw: gl.getUniformLocation(program, 'uCosYaw'),
      uSinPitch: gl.getUniformLocation(program, 'uSinPitch'),
      uCosPitch: gl.getUniformLocation(program, 'uCosPitch'),
      uDistance: gl.getUniformLocation(program, 'uDistance'),
      uTargetY: gl.getUniformLocation(program, 'uTargetY'),
      uScaleX: gl.getUniformLocation(program, 'uScaleX'),
      uScaleY: gl.getUniformLocation(program, 'uScaleY'),
      uProjA: gl.getUniformLocation(program, 'uProjA'),
      uProjB: gl.getUniformLocation(program, 'uProjB'),
      opaqueSingle: new GrowFloatBuf(16384),
      opaqueDouble: new GrowFloatBuf(4096),
      creases: new GrowFloatBuf(8192),
      translucent: new GrowFloatBuf(4096),
      transList: [],
    };
    offscreen.addEventListener('webglcontextlost', e => {
      e.preventDefault();
      state.lost = true;
    });
    glRendererCache.set(hostCanvas, state);
    return state;
  } catch {
    glRendererCache.set(hostCanvas, false);
    return null;
  }
}

function drawGlBucket(gl, state, buf, mode) {
  if (!buf.len) return;
  const vertexCount = buf.len / 7;
  gl.bindBuffer(gl.ARRAY_BUFFER, state.vbo);
  gl.bufferData(gl.ARRAY_BUFFER, buf.data.subarray(0, buf.len), gl.STREAM_DRAW);
  const stride = 7 * 4;
  gl.enableVertexAttribArray(state.aPos);
  gl.vertexAttribPointer(state.aPos, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(state.aColor);
  gl.vertexAttribPointer(state.aColor, 4, gl.FLOAT, false, stride, 3 * 4);
  gl.drawArrays(mode, 0, vertexCount);
}

function paintTrianglesWebGL(
  ctx,
  hostCanvas,
  w,
  h,
  width,
  height,
  focal,
  camera,
  sy,
  cy,
  sp,
  cp,
  words,
  f,
  triPtr,
  triEnd,
  opts,
) {
  const state = getGlRenderer(hostCanvas);
  if (!state) return false;
  const { gl, canvas: glCanvas } = state;

  if (glCanvas.width !== width || glCanvas.height !== height) {
    glCanvas.width = width;
    glCanvas.height = height;
  }

  const { distance, targetY = 0 } = camera;
  const { floorY, colorMode, viewMode, hasOverlay, sceneId } = opts;
  const separateFloor = camera.pitch > 0;
  const camX = distance * cp * sy;
  const camY = targetY + distance * sp;
  const camZ = distance * cp * cy;

  state.opaqueSingle.reset();
  state.opaqueDouble.reset();
  state.creases.reset();
  state.translucent.reset();
  const transList = state.transList;
  transList.length = 0;

  for (let i = triPtr, idx = 0; i < triEnd; i += 11, idx++) {
    const ax = f[i], ay = f[i + 1], az = f[i + 2];
    const bx = f[i + 3], by = f[i + 4], bz = f[i + 5];
    const cx = f[i + 6], cy0 = f[i + 7], cz = f[i + 8];
    const edgeMask = words[i + 10];
    const doubleSided = (edgeMask & 8) !== 0;
    const unlit = (edgeMask & 16) !== 0;

    let nx = (by - ay) * (cz - az) - (bz - az) * (cy0 - ay);
    let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    let nz = (bx - ax) * (cy0 - ay) - (by - ay) * (cx - ax);
    const nlen = Math.hypot(nx, ny, nz);
    if (nlen <= 1e-8) continue;
    const invLen = 1 / nlen;
    nx *= invLen; ny *= invLen; nz *= invLen;

    const toCam = (camX - ax) * nx + (camY - ay) * ny + (camZ - az) * nz;
    if (!doubleSided && toCam <= 0) continue;
    if (doubleSided && toCam < 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }

    const rgba = words[i + 9];
    let r = (rgba >>> 24) & 255;
    let g = (rgba >>> 16) & 255;
    let b = (rgba >>> 8) & 255;
    const aByte = rgba & 255;
    if (sceneId === 2 && colorMode === 0 && idx < 8) {
      r = 0xff; g = 0xbc; b = 0x58;
    }
    const isFloor = separateFloor && ay <= floorY && by <= floorY && cy0 <= floorY;
    let shade = 1;
    if (!unlit) {
      const diff = Math.max(0, nx * L1X + ny * L1Y + nz * L1Z);
      const rim = Math.max(0, nx * L2X + ny * L2Y + nz * L2Z);
      shade = Math.min(1.08, Math.max(0.28, 0.32 + 0.14 * (0.5 + 0.5 * ny) + 0.48 * diff + 0.12 * rim));
    }
    if (isFloor) {
      if (colorMode === 0 && rgba === 0x90a4aeff) {
        r = 0x1a; g = 0x31; b = 0x42;
      } else if (sceneId !== 11) {
        shade *= 0.68;
      }
    }
    const sr = unlit ? r : Math.min(255, Math.round(r * shade));
    const sg = unlit ? g : Math.min(255, Math.round(g * shade));
    const sb = unlit ? b : Math.min(255, Math.round(b * shade));

    let alpha;
    if (unlit && aByte < 250) {
      alpha = aByte / 255;
    } else if (unlit) {
      alpha = viewMode === 2 ? (hasOverlay ? 0.14 : 0.22) : (hasOverlay ? 0.14 : 0.26);
    } else if (viewMode === 2) {
      alpha = hasOverlay ? 0.14 : 0.22;
    } else {
      alpha = hasOverlay ? 0.46 : 0.94;
    }

    const rf = sr / 255;
    const gf = sg / 255;
    const bf = sb / 255;

    if (viewMode === 2 || unlit) {
      const mx = (ax + bx + cx) / 3;
      const my = (ay + by + cy0) / 3 - targetY;
      const mz = (az + bz + cz) / 3;
      const depth = my * sp + (mx * sy + mz * cy) * cp;
      transList.push({ ax, ay, az, bx, by, bz, cx, cy: cy0, cz, rf, gf, bf, alpha, depth });
    } else if (doubleSided) {
      state.opaqueDouble.pushTri(ax, ay, az, bx, by, bz, cx, cy0, cz, rf, gf, bf, alpha);
    } else {
      state.opaqueSingle.pushTri(ax, ay, az, bx, by, bz, cx, cy0, cz, rf, gf, bf, alpha);
    }

    const crease = viewMode === 2 ? 0 : (edgeMask & 7);
    if (crease) {
      const er = Math.min(255, Math.round(sr * 1.18 + 24)) / 255;
      const eg = Math.min(255, Math.round(sg * 1.18 + 24)) / 255;
      const eb = Math.min(255, Math.round(sb * 1.18 + 24)) / 255;
      const ea = hasOverlay ? 0.34 : (isFloor ? 0.44 : 0.72);
      if (crease & 1) state.creases.pushLine(ax, ay, az, bx, by, bz, er, eg, eb, ea);
      if (crease & 2) state.creases.pushLine(bx, by, bz, cx, cy0, cz, er, eg, eb, ea);
      if (crease & 4) state.creases.pushLine(cx, cy0, cz, ax, ay, az, er, eg, eb, ea);
    }
  }

  if (transList.length > 1) {
    transList.sort((u, v) => u.depth - v.depth);
  }
  for (let k = 0; k < transList.length; k++) {
    const t = transList[k];
    state.translucent.pushTri(
      t.ax, t.ay, t.az, t.bx, t.by, t.bz, t.cx, t.cy, t.cz,
      t.rf, t.gf, t.bf, t.alpha,
    );
  }

  const near = Math.max(0.08, distance * 0.015);
  const far = Math.max(250.0, distance * 8.0);
  const projA = (far + near) / (far - near);
  const projB = (-2.0 * far * near) / (far - near);

  gl.viewport(0, 0, width, height);
  gl.clearColor(0, 0, 0, 0);
  gl.clearDepth(1.0);
  gl.depthMask(true);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  gl.useProgram(state.program);
  gl.uniform1f(state.uSinYaw, sy);
  gl.uniform1f(state.uCosYaw, cy);
  gl.uniform1f(state.uSinPitch, sp);
  gl.uniform1f(state.uCosPitch, cp);
  gl.uniform1f(state.uDistance, distance);
  gl.uniform1f(state.uTargetY, targetY);
  gl.uniform1f(state.uScaleX, (2.0 * focal) / w);
  gl.uniform1f(state.uScaleY, (2.0 * focal) / h);
  gl.uniform1f(state.uProjA, projA);
  gl.uniform1f(state.uProjB, projB);

  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.frontFace(gl.CCW);
  gl.cullFace(gl.BACK);

  // Pass 1 & 2: Opaque solids (write exact nearest-surface color & 24-bit depth, zero bleed).
  gl.disable(gl.BLEND);
  gl.depthMask(true);
  gl.enable(gl.POLYGON_OFFSET_FILL);
  gl.polygonOffset(1.0, 1.0);
  if (state.opaqueSingle.len) {
    gl.enable(gl.CULL_FACE);
    drawGlBucket(gl, state, state.opaqueSingle, gl.TRIANGLES);
  }
  if (state.opaqueDouble.len) {
    gl.disable(gl.CULL_FACE);
    drawGlBucket(gl, state, state.opaqueDouble, gl.TRIANGLES);
  }
  gl.disable(gl.POLYGON_OFFSET_FILL);

  // Pass 3: Depth-tested visible crease outlines.
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.depthMask(false);
  gl.disable(gl.CULL_FACE);
  if (state.creases.len) {
    drawGlBucket(gl, state, state.creases, gl.LINES);
  }

  // Pass 4: Back-to-front translucent surfaces (waterlines, force volumes, X-Ray) depth-tested
  // against the opaque depth buffer.
  if (state.translucent.len) {
    drawGlBucket(gl, state, state.translucent, gl.TRIANGLES);
  }

  ctx.drawImage(glCanvas, 0, 0, w, h);
  return true;
}

/**
 * Renders packed WASM Geometry buffers (`tris`, `lines`, `points`) with flat dual-light shading,
 * automatic crease lines, X-Ray translucency, and overlay auto-dimming.
 */
export function paintDebugBuffers(canvas, memory, buffers, camera, opts) {
  const ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(w * ratio), height = Math.round(h * ratio);
  if (!width || !height) return;

  const { yaw, pitch, distance, targetY = 0 } = camera;
  const {
    is2d = false,
    flags = 0,
    showGrid = true,
    floorY = 0.005,
    forceOverlayDim = false,
    sceneId = -1,
  } = opts;

  if (width !== canvas.width || height !== canvas.height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const focal = Math.min(w, h) * 1.15;
  const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
  function project(x, y, z) {
    if (is2d) {
      return [w / 2 + x * focal / distance, h / 2 - (y - targetY) * focal / distance, 0];
    }
    y -= targetY;
    const depth = x * sy + z * cy;
    const offset = y * sp + depth * cp;
    if (distance - offset < 0.08) return null;
    const k = focal / (distance - offset);
    return [w / 2 + (x * cy - z * sy) * k, h / 2 - (y * cp - depth * sp) * k, offset];
  }
  function addSegment(map, a, b, color) {
    if (!a || !b) return;
    let path = map.get(color);
    if (!path) { path = new Path2D(); map.set(color, path); }
    path.moveTo(a[0], a[1]);
    path.lineTo(b[0], b[1]);
  }
  function strokePaths(map, lineWidth) {
    if (!map.size) return;
    ctx.lineWidth = lineWidth;
    for (const [color, path] of map) {
      ctx.strokeStyle = color;
      ctx.stroke(path);
    }
  }

  // 1. Ground grid drawn behind solid surfaces.
  if (showGrid) {
    const gridPaths = new Map();
    const grid = is2d ? 7 : Math.min(10, Math.floor(distance * 0.65));
    const gridPoint = (x, z) => is2d ? project(x, z, 0) : project(x, 0, z);
    for (let i = -grid; i <= grid; i++) {
      const ink = i === 0 ? '#31535f' : '#183340';
      addSegment(gridPaths, gridPoint(-grid, i), gridPoint(grid, i), ink);
      addSegment(gridPaths, gridPoint(i, -grid), gridPoint(i, grid), ink);
    }
    strokePaths(gridPaths, 1);
  }

  const words = new Uint32Array(memory), f = new Float32Array(memory);
  const coord = i => project(f[i], f[i + 1], f[i + 2]);
  const colorMode = (flags >>> 9) & 3;
  const viewMode = (flags >>> 11) & 3;
  const hasOverlay = forceOverlayDim || (flags & 0x1ff) !== 0;

  // 2 & 3. Solid triangles: hardware WebGL 24-bit Z-buffer in 3D, Canvas 2D in 2D or fallback.
  const triCount = buffers.triCount || 0;
  if (triCount > 0) {
    const triPtr = buffers.triPtr / 4;
    const triEnd = triPtr + 11 * triCount;
    const paintedGl = !is2d && paintTrianglesWebGL(
      ctx,
      canvas,
      w,
      h,
      width,
      height,
      focal,
      camera,
      sy,
      cy,
      sp,
      cp,
      words,
      f,
      triPtr,
      triEnd,
      { floorY, colorMode, viewMode, hasOverlay, sceneId },
    );

    if (!paintedGl) {
      const separateFloor = !is2d && pitch > 0;
      const floorTris = [];
      const mainTris = [];
      for (let i = triPtr, idx = 0; i < triEnd; i += 11, idx++) {
        const ax = f[i], ay = f[i + 1], az = f[i + 2];
        const bx = f[i + 3], by = f[i + 4], bz = f[i + 5];
        const cx = f[i + 6], cy0 = f[i + 7], cz = f[i + 8];
        const pa = project(ax, ay, az);
        const pb = project(bx, by, bz);
        const pc = project(cx, cy0, cz);
        if (!pa || !pb || !pc) continue;
        const edgeMask = words[i + 10];
        const doubleSided = (edgeMask & 8) !== 0;
        const unlit = (edgeMask & 16) !== 0;
        const area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        if (!is2d) {
          if (!doubleSided && area >= 0) continue;
          if (doubleSided && Math.abs(area) < 0.05) continue;
        }
        const rgba = words[i + 9];
        let r = (rgba >>> 24) & 255;
        let g = (rgba >>> 16) & 255;
        let b = (rgba >>> 8) & 255;
        const aByte = rgba & 255;
        if (sceneId === 2 && colorMode === 0 && idx < 8) {
          r = 0xff; g = 0xbc; b = 0x58;
        }
        const isFloor = separateFloor && ay <= floorY && by <= floorY && cy0 <= floorY;
        let shade = 1;
        if (!unlit) {
          let nx = (by - ay) * (cz - az) - (bz - az) * (cy0 - ay);
          let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
          let nz = (bx - ax) * (cy0 - ay) - (by - ay) * (cx - ax);
          const nlen = Math.hypot(nx, ny, nz);
          if (nlen > 1e-7) {
            const inv = (doubleSided && area > 0) ? -1 / nlen : 1 / nlen;
            nx *= inv; ny *= inv; nz *= inv;
          } else {
            nx = 0; ny = 1; nz = 0;
          }
          const diff = Math.max(0, nx * L1X + ny * L1Y + nz * L1Z);
          const rim = Math.max(0, nx * L2X + ny * L2Y + nz * L2Z);
          shade = Math.min(1.08, Math.max(0.28, 0.32 + 0.14 * (0.5 + 0.5 * ny) + 0.48 * diff + 0.12 * rim));
        }
        if (isFloor) {
          if (colorMode === 0 && rgba === 0x90a4aeff) {
            r = 0x1a; g = 0x31; b = 0x42;
          } else if (sceneId !== 11) {
            shade *= 0.68;
          }
        }
        const sr = unlit ? r : Math.min(255, Math.round(r * shade));
        const sg = unlit ? g : Math.min(255, Math.round(g * shade));
        const sb = unlit ? b : Math.min(255, Math.round(b * shade));
        let alpha;
        if (unlit && aByte < 250) {
          alpha = aByte / 255;
        } else if (unlit) {
          alpha = viewMode === 2 ? (hasOverlay ? 0.14 : 0.22) : (hasOverlay ? 0.14 : 0.26);
        } else if (viewMode === 2) {
          alpha = hasOverlay ? 0.14 : 0.22;
        } else {
          alpha = hasOverlay ? 0.46 : 0.94;
        }
        const entry = {
          ax: pa[0], ay: pa[1], bx: pb[0], by: pb[1], cx: pc[0], cy: pc[1],
          depth: (pa[2] + pb[2] + pc[2]) / 3,
          sr, sg, sb, alpha,
          edgeMask, unlit, isFloor,
        };
        if (isFloor) floorTris.push(entry);
        else mainTris.push(entry);
      }
      if (!is2d) {
        if (floorTris.length > 1) floorTris.sort((u, v) => u.depth - v.depth);
        if (mainTris.length > 1) mainTris.sort((u, v) => u.depth - v.depth);
      }
      const drawList = list => {
        for (let k = 0; k < list.length; k++) {
          const t = list[k];
          const fill = `rgba(${t.sr},${t.sg},${t.sb},${t.alpha})`;
          ctx.beginPath();
          ctx.moveTo(t.ax, t.ay);
          ctx.lineTo(t.bx, t.by);
          ctx.lineTo(t.cx, t.cy);
          ctx.closePath();
          ctx.fillStyle = fill;
          ctx.fill();
          if (viewMode === 1 && !hasOverlay && !t.unlit) {
            ctx.strokeStyle = fill;
            ctx.lineWidth = 0.55;
            ctx.stroke();
          }
          const crease = viewMode === 2 ? 0 : (t.edgeMask & 7);
          if (crease) {
            const er = Math.min(255, Math.round(t.sr * 1.18 + 24));
            const eg = Math.min(255, Math.round(t.sg * 1.18 + 24));
            const eb = Math.min(255, Math.round(t.sb * 1.18 + 24));
            const ea = hasOverlay ? 0.34 : (t.isFloor ? 0.44 : 0.72);
            ctx.beginPath();
            if (crease & 1) { ctx.moveTo(t.ax, t.ay); ctx.lineTo(t.bx, t.by); }
            if (crease & 2) { ctx.moveTo(t.bx, t.by); ctx.lineTo(t.cx, t.cy); }
            if (crease & 4) { ctx.moveTo(t.cx, t.cy); ctx.lineTo(t.ax, t.ay); }
            ctx.strokeStyle = `rgba(${er},${eg},${eb},${ea})`;
            ctx.lineWidth = 0.85;
            ctx.stroke();
          }
        }
      };
      drawList(floorTris);
      drawList(mainTris);
    }
  }

  // 4. Lines pass: dim body wireframes when overlays are active, keep diagnostics/ghosts bright.
  const basePaths = new Map();
  const overlayPaths = new Map();
  const lines = buffers.linePtr / 4, end = lines + 7 * (buffers.lineCount || 0);
  const dimFactor = viewMode === 0 ? 0.34 : viewMode === 2 ? 0.42 : 0.50;
  for (let i = lines, idx = 0; i < end; i += 7, idx++) {
    const a = coord(i), b = coord(i + 3);
    if (!a || !b) continue;
    const rgba = words[i + 6];
    const overlay = hasOverlay && isOverlayLine(rgba, flags, colorMode, sceneId);
    if (overlay) {
      addSegment(overlayPaths, a, b, '#' + hex(rgba));
      continue;
    }
    let color;
    if (hasOverlay) {
      if (sceneId === 2 && colorMode === 0 && idx < 16) {
        color = `rgba(255,188,88,${dimFactor})`;
      } else if (colorMode === 0 && rgba === 0x57c4ffff && !is2d && f[i + 1] <= 0 && f[i + 4] <= 0) {
        color = sceneId === 9
          ? (f[i + 1] <= -3 && f[i + 4] <= -3 ? `rgba(40,70,89,${dimFactor})` : `rgba(107,175,255,${dimFactor})`)
          : `rgba(50,98,120,${dimFactor})`;
      } else {
        color = rgbaWithFactor(rgba, dimFactor);
      }
    } else {
      color = '#' + hex(rgba);
      if (colorMode === 0 && rgba === 0x57c4ffff) {
        const depth = (a[2] + b[2]) / 2;
        color = depth < -0.35 ? '#3094ad9c' : depth < 0 ? '#48cadfd9' : '#82f5ff';
        if (sceneId === 9 && f[i + 1] <= 0 && f[i + 4] <= 0) color = f[i + 1] <= -3 && f[i + 4] <= -3 ? '#284659' : '#6bafff';
        else if (!is2d && f[i + 1] <= 0 && f[i + 4] <= 0) color = '#326278';
        if (sceneId === 2 && idx < 16) color = '#ffbc58';
      } else if (sceneId === 2 && colorMode === 0 && idx < 16) {
        color = '#ffbc58';
      }
    }
    addSegment(basePaths, a, b, color);
  }
  strokePaths(basePaths, 1);
  strokePaths(overlayPaths, 1.45);

  // 5. Points pass (contacts, pinned cloth nodes, buoyancy centers, fractures, diff markers).
  const points = buffers.pointPtr / 4, last = points + 5 * (buffers.pointCount || 0);
  for (let i = points; i < last; i += 5) {
    const p = coord(i);
    if (!p) continue;
    const size = f[i + 3];
    const r = size / 2;
    const rgba = words[i + 4];
    if (hasOverlay && size <= 3.1 && !OVERLAY_COLORS.has(rgba)) {
      ctx.fillStyle = rgbaWithFactor(rgba, 0.35);
    } else {
      ctx.fillStyle = colorMode === 0 && rgba === 0x57c4ffff ? '#ffc36b' : '#' + hex(rgba);
    }
    ctx.fillRect(p[0] - r, p[1] - r, 2 * r, 2 * r);
  }
}
