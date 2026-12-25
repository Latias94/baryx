// Camera targets are the centers of the initial stacks, in metres.
const heights = [4, 10, 0, 1.5, 1, 2.3, 1.0, 2.2, 2.4, 0, 2.2, 1];
const distances = [15, 30, 15, 15, 5.2, 9, 15, 14, 9, 14, 12, 20];
const views = {
  8: {
    yaw: 0.53,
    pitch: 0.56,
    action: 'Fire sphere',
    actionZh: '发射球体',
    hint: 'Click the cloth to fire a sphere downward',
    hintZh: '点击布料向下发射球体',
  },
  9: {
    yaw: 0.25,
    pitch: 0.32,
    action: 'Drop crate',
    actionZh: '投放木箱',
    hint: 'Click the water to drop a wooden crate',
    hintZh: '点击水面投放木箱',
  },
  10: {
    yaw: 0.18,
    pitch: 0.26,
    action: 'Drop weight',
    actionZh: '投放重物',
    hint: 'Click the span to overload its hinges',
    hintZh: '点击桥面压载测试铰链断裂',
  },
  11: {
    yaw: 0.48,
    pitch: 0.61,
    action: 'Fire cannonball',
    actionZh: '发射炮弹',
    hint: 'Click to fire · Shift-click a terrace to dig',
    hintZh: '点击发射 · Shift+点击台地挖掘',
  },
};
const hex = word => (word >>> 0).toString(16).padStart(8, '0');

const L1_LEN = Math.hypot(0.42, 0.78, 0.46);
const L1X = 0.42 / L1_LEN, L1Y = 0.78 / L1_LEN, L1Z = 0.46 / L1_LEN;
const L2_LEN = Math.hypot(-0.55, 0.25, -0.45);
const L2X = -0.55 / L2_LEN, L2Y = 0.25 / L2_LEN, L2Z = -0.45 / L2_LEN;

const PRESETS = {
  clean:      { view: 1, color: 0, bodies: true, layers: 0 },
  contacts:   { view: 1, color: 0, bodies: true, layers: 1 | 32 },
  islands:    { view: 1, color: 2, bodies: true, layers: 0 },
  joints:     { view: 2, color: 0, bodies: true, layers: 16 | 128 },
  broadphase: { view: 2, color: 0, bodies: true, layers: 2 | 4 },
};

const COLOR_LEGENDS = [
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

const OVERLAY_LEGENDS = [
  { bit: 1,   color: '#ff4660', label: 'Contacts', zh: '接触' },
  { bit: 32,  color: '#ff7b29', label: 'Impulses', zh: '冲量' },
  { bit: 8,   color: '#ffe066', label: 'Velocities', zh: '速度' },
  { bit: 16,  color: '#ffd166', label: 'Limits', zh: '限位' },
  { bit: 64,  color: 'linear-gradient(135deg,#4fc3f7,#ffd54f,#ba68c8,#4dd0e1)', label: 'Graph', zh: '图着色' },
  { bit: 128, color: 'linear-gradient(90deg,#ff5555 0 33%,#55ee77 33% 66%,#5599ff 66%)', label: 'COM', zh: '质心' },
  { bit: 2,   color: '#ad94ff', label: 'AABBs', zh: '包围盒' },
  { bit: 4,   color: '#8095a5', label: 'BVH', zh: '宽相树' },
];

const OVERLAY_COLORS = new Set([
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
]);

const GRAPH_PALETTE = new Set([
  0x4fc3f7ff, 0x81c784ff, 0xffd54fff, 0xff8a65ff, 0xba68c8ff, 0x4db6acff, 0xf06292ff, 0xaed581ff,
  0x64b5f6ff, 0xffb74dff, 0x9575cdff, 0x4dd0e1ff, 0xe57373ff, 0xdce775ff, 0x7986cbff, 0xa1887fff,
]);

function isOverlayLine(rgba, flags, colorMode, id) {
  if (OVERLAY_COLORS.has(rgba)) return true;
  if (rgba === 0x38dffaff && id !== 8 && (flags & 256)) return true;
  if ((flags & 64) && colorMode < 2 && GRAPH_PALETTE.has(rgba)) return true;
  return false;
}

function rgbaWithFactor(rgba, factor) {
  const r = (rgba >>> 24) & 255;
  const g = (rgba >>> 16) & 255;
  const b = (rgba >>> 8) & 255;
  const a = ((rgba & 255) / 255) * factor;
  return `rgba(${r},${g},${b},${a.toFixed(3)})`;
}

function renderLegend(container, colorMode, showBodies, layerBits, zh) {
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
  if (showBodies && activeOverlays.length) {
    const sep = document.createElement('span');
    sep.className = 'legend-sep';
    sep.setAttribute('aria-hidden', 'true');
    container.append(sep);
  }
  for (const entry of activeOverlays) {
    appendItem(entry.color, zh ? entry.zh : entry.label);
  }
  if (!showBodies && !activeOverlays.length) {
    const muted = document.createElement('span');
    muted.className = 'legend-muted';
    muted.textContent = zh
      ? '形体已隐藏 · 请开启叠加层或形体'
      : 'Bodies hidden · enable an overlay or Bodies';
    container.append(muted);
  }
}

function paint(canvas, api, id, yaw, pitch, distance, flags) {
  const ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(w * ratio), height = Math.round(h * ratio);
  if (!width || !height) return;
  if (id >= 8) distance *= Math.max(1, 1.35 * Math.min(w, h) / w);
  if (width !== canvas.width || height !== canvas.height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const focal = Math.min(w, h) * 1.15;
  const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
  function project(x, y, z) {
    if (id === 2) return [w / 2 + x * focal / distance, h / 2 - y * focal / distance, 0];
    y -= heights[id];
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

  // 1. Ground grid (non-water, non-voxel scenes) drawn behind solid surfaces.
  if (id !== 9 && id !== 11) {
    const gridPaths = new Map();
    const grid = id === 2 ? 7 : Math.min(10, Math.floor(distance * 0.65));
    const gridPoint = (x, z) => id === 2 ? project(x, z, 0) : project(x, 0, z);
    for (let i = -grid; i <= grid; i++) {
      const ink = i === 0 ? '#31535f' : '#183340';
      addSegment(gridPaths, gridPoint(-grid, i), gridPoint(grid, i), ink);
      addSegment(gridPaths, gridPoint(i, -grid), gridPoint(i, grid), ink);
    }
    strokePaths(gridPaths, 1);
  }

  api.render_debug(flags, yaw, pitch, distance);
  // A step or a draw may grow linear memory. Only keep views for this frame.
  const memory = api.memory.buffer;
  const words = new Uint32Array(memory), f = new Float32Array(memory);
  const coord = i => project(f[i], f[i + 1], f[i + 2]);
  const colorMode = (flags >>> 9) & 3;
  const viewMode = (flags >>> 11) & 3;
  const hasOverlay = (flags & 0x1ff) !== 0;

  // 2 & 3. Solid triangles: floor background pass followed by depth-sorted main pass.
  const triCount = api.tri_count ? api.tri_count() : 0;
  if (triCount > 0) {
    const triPtr = api.tri_buf_ptr() / 4;
    const triEnd = triPtr + 11 * triCount;
    const floorY = id === 9 ? -2.99 : 0.005;
    const separateFloor = id !== 2 && pitch > 0;
    const floorTris = [];
    const mainTris = [];
    for (let i = triPtr, idx = 0; i < triEnd; i += 11, idx++) {
      const ax = f[i], ay = f[i + 1], az = f[i + 2];
      const bx = f[i + 3], by = f[i + 4], bz = f[i + 5];
      const cx = f[i + 6], cy = f[i + 7], cz = f[i + 8];
      const pa = project(ax, ay, az);
      const pb = project(bx, by, bz);
      const pc = project(cx, cy, cz);
      if (!pa || !pb || !pc) continue;
      const edgeMask = words[i + 10];
      const doubleSided = (edgeMask & 8) !== 0;
      const unlit = (edgeMask & 16) !== 0;
      const area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
      if (id !== 2) {
        if (!doubleSided && area >= 0) continue;
        if (doubleSided && Math.abs(area) < 0.05) continue;
      }
      const rgba = words[i + 9];
      let r = (rgba >>> 24) & 255;
      let g = (rgba >>> 16) & 255;
      let b = (rgba >>> 8) & 255;
      const aByte = rgba & 255;
      if (id === 2 && colorMode === 0 && idx < 8) {
        r = 0xff; g = 0xbc; b = 0x58;
      }
      const isFloor = separateFloor && ay <= floorY && by <= floorY && cy <= floorY;
      let shade = 1;
      if (!unlit) {
        let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        let nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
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
        } else if (id !== 11) {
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
    if (id !== 2) {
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

  // 4. Lines pass: dim body wireframes when overlays are active, keep diagnostics bright.
  const basePaths = new Map();
  const overlayPaths = new Map();
  const lines = api.line_buf_ptr() / 4, end = lines + 7 * api.line_count();
  const dimFactor = viewMode === 0 ? 0.34 : viewMode === 2 ? 0.42 : 0.50;
  for (let i = lines, idx = 0; i < end; i += 7, idx++) {
    const a = coord(i), b = coord(i + 3);
    if (!a || !b) continue;
    const rgba = words[i + 6];
    const overlay = hasOverlay && isOverlayLine(rgba, flags, colorMode, id);
    if (overlay) {
      addSegment(overlayPaths, a, b, '#' + hex(rgba));
      continue;
    }
    let color;
    if (hasOverlay) {
      if (id === 2 && colorMode === 0 && idx < 16) {
        color = `rgba(255,188,88,${dimFactor})`;
      } else if (colorMode === 0 && rgba === 0x57c4ffff && id !== 2 && f[i + 1] <= 0 && f[i + 4] <= 0) {
        color = id === 9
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
        if (id === 9 && f[i + 1] <= 0 && f[i + 4] <= 0) color = f[i + 1] <= -3 && f[i + 4] <= -3 ? '#284659' : '#6bafff';
        else if (id !== 2 && f[i + 1] <= 0 && f[i + 4] <= 0) color = '#326278';
        if (id === 2 && idx < 16) color = '#ffbc58';
      } else if (id === 2 && colorMode === 0 && idx < 16) {
        color = '#ffbc58';
      }
    }
    addSegment(basePaths, a, b, color);
  }
  strokePaths(basePaths, 1);
  strokePaths(overlayPaths, 1.35);

  // 5. Points pass (contacts, pinned cloth nodes, buoyancy centers, fractures, etc.).
  const points = api.point_buf_ptr() / 4, last = points + 5 * api.point_count();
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

class PhysicsLab extends HTMLElement {
  async connectedCallback() {
    const find = selector => this.querySelector(selector);
    const button = key => find('[data-' + key + ']');
    const canvas = find('canvas'), scene = find('.lab-head select'), status = find('.loading');
    const viewSelect = find('[data-view]');
    const colorSelect = find('[data-color]');
    const bodiesToggle = find('[data-bodies]');
    const legendEl = find('.legend');
    const presetButtons = [...this.querySelectorAll('[data-preset]')];
    const overlayLayers = [...this.querySelectorAll('.debug-layers input[type="checkbox"][value]')];
    const mini = this.classList.contains('mini');
    const zh = this.dataset.lang === 'zh-CN';
    const fail = error => {
      status.hidden = false;
      status.textContent = zh
        ? '物理模拟已停止，请刷新页面重试。'
        : 'Simulation stopped. Reload to retry.';
      console.error(error);
    };
    let api;
    try {
      const response = await fetch('/baryx/wasm/baryx_demo.wasm');
      if (!response.ok) throw Error(response.statusText);
      api = (await WebAssembly.instantiate(await response.arrayBuffer(), {})).instance.exports;
    } catch (error) { fail(error); return; }
    if (!this.isConnected) return;
    status.hidden = true;
    let id, yaw, pitch, distance, targetYaw, targetPitch, targetDistance, drag;
    let running = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    let visible = false, dirty = true, previous = 0, elapsed = 0, frame, saved;
    const digest = () => hex(api.get_digest_hi()) + hex(api.get_digest_lo());

    function currentDebugState() {
      if (mini) return { view: 1, color: 0, bodies: true, layers: 0 };
      const view = viewSelect ? Number(viewSelect.value) : 1;
      const color = colorSelect ? (colorSelect.selectedIndex & 3) : 0;
      const bodies = bodiesToggle ? bodiesToggle.checked : true;
      const layers = overlayLayers.reduce((v, l) => l.checked ? v | Number(l.value) : v, 0);
      return { view, color, bodies, layers };
    }

    function matchesPreset(state, preset) {
      return !!preset
        && preset.view === state.view
        && preset.color === state.color
        && preset.bodies === state.bodies
        && preset.layers === state.layers;
    }

    function syncDebugChrome() {
      if (mini) return;
      const state = currentDebugState();
      for (const btn of presetButtons) {
        const match = matchesPreset(state, PRESETS[btn.dataset.preset]);
        btn.classList.toggle('active', match);
        btn.setAttribute('aria-pressed', match ? 'true' : 'false');
      }
      renderLegend(legendEl, state.color, state.bodies, state.layers, zh);
    }

    function applyPreset(name) {
      const preset = PRESETS[name];
      if (!preset) return;
      if (viewSelect) viewSelect.value = String(preset.view);
      if (colorSelect) colorSelect.value = String(preset.color);
      if (bodiesToggle) bodiesToggle.checked = preset.bodies;
      for (const layer of overlayLayers) {
        layer.checked = (preset.layers & Number(layer.value)) !== 0;
      }
      syncDebugChrome();
      dirty = true;
    }

    function play(on) {
      running = on;
      button('play').textContent = zh ? (on ? '暂停' : '继续') : (on ? 'Pause' : 'Play');
      elapsed = 0;
    }
    function command(ok) {
      dirty = true;
      if (!ok) {
        play(false);
        find('output').textContent = zh
          ? '指令被拒绝，请点击重置。'
          : 'Command rejected. Reset to restart.';
      }
      return ok;
    }
    function reset(syncUrl = false) {
      id = scene.selectedIndex;
      if (!command(api.init_scene(id))) return;
      if (syncUrl && !mini && scene.value) {
        const url = new URL(location.href);
        url.searchParams.set('scene', scene.value);
        history.replaceState(null, '', url);
      }
      const view = views[id];
      yaw = targetYaw = view?.yaw ?? (id === 3 ? -0.28 : id === 6 ? 1.15 : id === 7 ? 0.16 : 0.48);
      pitch = targetPitch = view?.pitch ?? (id === 1 ? 0.14 : id === 6 ? 0.34 : 0.29);
      distance = targetDistance = distances[id];
      button('pose').hidden = id !== 4;
      button('restore').disabled = true;
      button('spawn').textContent = zh
        ? (view?.actionZh ?? (id === 5 ? '施加扰动' : '发射'))
        : (view?.action ?? (id === 5 ? 'Perturb' : 'Spawn'));
      find('output').textContent = zh ? '未保存快照' : 'No saved tick';
      const baseHint = zh
        ? (view?.hintZh ?? (id === 2 ? '点击添加刚体 · 滚轮缩放' : '拖动旋转 · 滚轮缩放 · 点击发射'))
        : (view?.hint ?? (id === 2 ? 'Click to add a shape · Scroll to zoom' : 'Drag to orbit · Scroll to zoom · Click to launch'));
      find('.hint').textContent = mini ? baseHint : baseHint + ' · Space · R · 1/2/3';
      canvas.setAttribute('aria-label', (zh ? '实时物理模拟。' : 'Live physics simulation. ') + baseHint);
      play(running);
    }
    if (!mini) {
      const requested = new URLSearchParams(location.search).get('scene');
      if (requested) {
        const index = [...scene.options].findIndex(o => o.value === requested);
        if (index >= 0) scene.selectedIndex = index;
      }
    }
    scene.onchange = () => reset(true);
    button('play').onclick = () => play(!running);
    button('step').onclick = () => { play(false); command(api.step_scene()); };
    button('reset').onclick = () => reset(false);
    button('spawn').onclick = () => command(api.spawn_object(0, 0));
    button('pose').onclick = () => command(api.toggle_pose());
    button('capture').onclick = () => {
      if (!command(api.capture_snapshot())) return;
      saved = digest();
      button('restore').disabled = false;
      find('output').textContent = (zh ? '第 ' + api.get_tick() + ' 步' : 'Tick ' + api.get_tick()) + ' · ' + saved;
    };
    button('restore').onclick = () => {
      play(false);
      if (command(api.restore_snapshot())) {
        const matched = saved === digest();
        find('output').textContent = (zh
          ? (matched ? '校验一致 ' : '校验不一致 ')
          : (matched ? 'Matched ' : 'Mismatch with ')) + saved;
      }
    };
    const onDebugChange = () => { syncDebugChrome(); dirty = true; };
    for (const layer of overlayLayers) layer.onchange = onDebugChange;
    if (bodiesToggle) bodiesToggle.onchange = onDebugChange;
    if (viewSelect) viewSelect.onchange = onDebugChange;
    if (colorSelect) colorSelect.onchange = onDebugChange;
    for (const btn of presetButtons) {
      btn.onclick = () => applyPreset(btn.dataset.preset);
    }
    syncDebugChrome();

    const onKeyDown = e => {
      if (mini || !visible || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement;
      if (active && (/^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName) || active.isContentEditable)) return;
      if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        if (!e.repeat) play(!running);
      } else if (e.key === 's' || e.key === 'S' || e.key === '.') {
        e.preventDefault();
        play(false);
        command(api.step_scene());
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        if (!e.repeat) reset(false);
      } else if (e.key === '1' || e.key === '2' || e.key === '3') {
        if (!viewSelect) return;
        e.preventDefault();
        viewSelect.value = e.key === '3' ? '0' : e.key;
        onDebugChange();
      } else if (e.key === 'b' || e.key === 'B') {
        if (!bodiesToggle) return;
        e.preventDefault();
        if (!e.repeat) {
          bodiesToggle.checked = !bodiesToggle.checked;
          onDebugChange();
        }
      } else if (e.key === 'c' || e.key === 'C') {
        e.preventDefault();
        if (!e.repeat) {
          applyPreset(matchesPreset(currentDebugState(), PRESETS.contacts) ? 'clean' : 'contacts');
        }
      }
    };
    if (!mini) window.addEventListener('keydown', onKeyDown);

    canvas.onpointerdown = e => {
      if (!e.isPrimary) return;
      canvas.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, yaw, pitch, moved: false };
    };
    canvas.onpointermove = e => {
      if (!e.isPrimary || !drag) return;
      const x = e.clientX - drag.x, y = e.clientY - drag.y;
      drag.moved ||= Math.hypot(x, y) > 4;
      if (drag.moved && id !== 2) {
        targetYaw = drag.yaw - x * 0.009;
        targetPitch = Math.max(-0.2, Math.min(1.35, drag.pitch + y * 0.008));
      }
    };
    canvas.onpointercancel = () => { drag = null; };
    canvas.onpointerup = e => {
      if (!drag || !e.isPrimary) return;
      if (!drag.moved) {
        const b = canvas.getBoundingClientRect(), f = Math.min(b.width, b.height) * 1.15;
        const action = id === 11 && e.shiftKey ? api.excavate : api.spawn_object;
        command(action((e.clientX - b.left - b.width / 2) / f, (b.top + b.height / 2 - e.clientY) / f));
      }
      drag = null;
    };
    canvas.onwheel = e => {
      if (mini) return;
      e.preventDefault();
      targetDistance = Math.min(distances[id] * 3, Math.max(distances[id] * 0.35, targetDistance * Math.exp(e.deltaY * 0.001)));
    };
    reset();
    const observer = new IntersectionObserver(entries => { visible = entries[0].isIntersecting; });
    observer.observe(canvas);
    const resize = new ResizeObserver(() => { dirty = true; });
    resize.observe(canvas);
    function animate(time) {
      const dt = Math.min(0.067, (time - previous) / 1000);
      previous = time;
      if (visible && !document.hidden) {
        if (running) {
          elapsed += dt;
          while (elapsed >= 1 / 60) {
            if (!command(api.step_scene())) break;
            elapsed -= 1 / 60;
          }
          if (mini && !drag) targetYaw += dt * 0.11;
        }
        if (Math.abs(yaw - targetYaw) + Math.abs(pitch - targetPitch) + Math.abs(distance - targetDistance) > 0.0001) {
          yaw += (targetYaw - yaw) * 0.22;
          pitch += (targetPitch - pitch) * 0.22;
          distance += (targetDistance - distance) * 0.22;
          dirty = true;
        }
        if (dirty) {
          const state = currentDebugState();
          const flags = state.layers
            | ((state.color & 3) << 9)
            | ((state.view & 3) << 11)
            | (state.bodies ? 0 : (1 << 13));
          paint(canvas, api, id, yaw, pitch, distance, flags);
          button('tick').textContent = api.get_tick();
          button('count').textContent = api.get_body_count();
          const awake = button('awake'), sleeping = button('sleeping');
          const islands = button('islands'), contacts = button('contacts');
          if (awake) awake.textContent = api.get_awake_count();
          if (sleeping) sleeping.textContent = api.get_sleeping_count();
          if (islands) islands.textContent = api.get_island_count();
          if (contacts) contacts.textContent = api.get_contact_count();
          button('digest').textContent = digest();
          const activePose = api.pose_active();
          button('pose').textContent = zh
            ? (activePose ? '关闭电机' : '开启电机')
            : (activePose ? 'Disable motors' : 'Enable motors');
          dirty = false;
        }
      }
      frame = requestAnimationFrame(run);
    }
    function run(time) { try { animate(time); } catch (error) { fail(error); } }
    frame = requestAnimationFrame(run);
    this.dispose = () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      resize.disconnect();
      if (!mini) window.removeEventListener('keydown', onKeyDown);
    };
  }
  disconnectedCallback() { this.dispose?.(); }
}
customElements.define('physics-lab', PhysicsLab);
