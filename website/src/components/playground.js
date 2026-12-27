import { effectiveCameraDistance, hex, paintDebugBuffers, renderLegend } from './canvas-renderer.js';

// Camera targets are the centers of the initial stacks, in metres.
const heights = [4, 10, 0, 1.5, 1, 2.3, 1.0, 2.2, 2.4, 0, 2.2, 1, 0.90, 1.1, 2.8, 3.0, 3.2, 1.2];
const distances = [15, 30, 15, 15, 5.2, 9, 15, 14, 9, 14, 12, 20, 3.25, 15.5, 19.5, 16.5, 13.5, 16.5];
const views = {
  4: {
    poseOn: 'Enable motors',
    poseOff: 'Disable motors',
    poseOnZh: '开启电机',
    poseOffZh: '关闭电机',
  },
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
  12: {
    yaw: 0.28,
    pitch: 0.14,
    action: 'Wind Gust',
    actionZh: '阵风脉冲',
    poseOn: 'Spin Gust',
    poseOff: 'Stop Gust',
    poseOnZh: '旋转阵风',
    poseOffZh: '停止阵风',
    hint: 'Drag to orbit · Scroll to zoom · Click for a wind gust',
    hintZh: '拖动旋转 · 滚轮缩放 · 点击触发阵风脉冲',
  },
  13: {
    yaw: 0,
    pitch: 0,
    action: 'Blast',
    actionZh: '爆炸冲击',
    poseOn: 'Boost',
    poseOff: 'Cruise',
    poseOnZh: '加速推进',
    poseOffZh: '常规驱动',
    hint: 'Click anywhere to trigger a 2D blast · Scroll to zoom',
    hintZh: '点击任意位置触发 2D 爆炸冲击 · 滚轮缩放',
  },
  14: {
    yaw: 0.58,
    pitch: 0.38,
    action: 'Drop Wave (+12)',
    actionZh: '投放波次 (+12)',
    poseOn: 'Shockwave',
    poseOff: 'Shockwave',
    poseOnZh: '径向引爆',
    poseOffZh: '径向引爆',
    hint: '180–360 bodies live in WASM · Click to drop +12 wave or fire Shockwave',
    hintZh: 'WASM 实时 180–360 刚体压测 · 点击投放 +12 波次或点击径向引爆',
  },
  15: {
    yaw: 0.14,
    pitch: 0.24,
    action: 'Drop Shape',
    actionZh: '投放刚体',
    poseOn: 'Anti-Gravity',
    poseOff: 'Orbital Core',
    poseOnZh: '反重力脉冲',
    poseOffZh: '恢复引力核',
    hint: 'Left: Zero-G updraft · Right: Planetary PointGravity · Click to drop shapes',
    hintZh: '左侧失重上升流 · 右侧行星点引力核 · 点击投放刚体',
  },
  16: {
    yaw: 0.14,
    pitch: 0.18,
    action: 'Push Ball',
    actionZh: '推动重球',
    poseOn: 'Reel In',
    poseOff: 'Pay Out',
    poseOnZh: '收缆提升',
    poseOffZh: '放缆下摆',
    hint: 'Inextensible Cable3d wrapping around boom · Toggle winch or push ball',
    hintZh: '不可伸长 Cable3d 动态绕障 · 切换绞车收放或推动重球',
  },
  17: {
    yaw: 1.08,
    pitch: 0.34,
    poseOn: 'Pivot Turn',
    poseOff: 'Drive Ramp',
    poseOnZh: '原地转向',
    poseOffZh: '爬坡行驶',
    hint: '8-roadwheel tracked vehicle climbing ramp · Toggle Pivot Turn',
    hintZh: '8 负重轮履带车爬坡往返 · 切换原地转向',
  },
};

const PRESETS = {
  clean:      { view: 1, color: 0, bodies: true, layers: 0 },
  contacts:   { view: 1, color: 0, bodies: true, layers: 1 | 32 },
  islands:    { view: 1, color: 2, bodies: true, layers: 0 },
  joints:     { view: 2, color: 0, bodies: true, layers: 16 | 128 },
  broadphase: { view: 2, color: 0, bodies: true, layers: 2 | 4 },
};

function paint(canvas, api, id, yaw, pitch, distance, flags) {
  const effDistance = effectiveCameraDistance(canvas, distance, id);
  api.render_debug(flags, yaw, pitch, effDistance);
  paintDebugBuffers(
    canvas,
    api.memory.buffer,
    {
      triPtr: api.tri_buf_ptr(),
      triCount: api.tri_count ? api.tri_count() : 0,
      linePtr: api.line_buf_ptr(),
      lineCount: api.line_count(),
      pointPtr: api.point_buf_ptr(),
      pointCount: api.point_count(),
    },
    { yaw, pitch, distance: effDistance, targetY: heights[id] },
    {
      is2d: id === 2 || id === 13,
      flags,
      showGrid: id !== 9 && id !== 11,
      floorY: id === 9 ? -2.99 : 0.005,
      sceneId: id,
    },
  );
}

class PhysicsLab extends HTMLElement {
  async connectedCallback() {
    const host = this;
    const find = selector => host.querySelector(selector);
    const button = key => find('[data-' + key + ']');
    const viewport = find('.viewport');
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
    let stepMsEma = 0;
    let vrmStage = null;
    let vrmBooting = false;
    const isVrmScene = () => id === 12;
    const usingVrm = () => id === 12 && Boolean(vrmStage?.ready && vrmStage?.active);
    const stepCurrent = () => {
      if (isVrmScene() && !usingVrm()) return 1;
      const t0 = performance.now();
      const ok = usingVrm() ? (vrmStage.step() ? 1 : 0) : api.step_scene();
      const dtMs = performance.now() - t0;
      stepMsEma = stepMsEma === 0 ? dtMs : stepMsEma * 0.85 + dtMs * 0.15;
      return ok;
    };
    const digest = () => (usingVrm() ? vrmStage.digestHex() : isVrmScene() ? '—' : (hex(api.get_digest_hi()) + hex(api.get_digest_lo())));

    function ensureVrmStage() {
      if (vrmStage) {
        if (vrmStage.ready) {
          vrmStage.setActive(true);
          vrmStage.resetPhysics();
          status.hidden = true;
          dirty = true;
        } else if (vrmStage.failed) {
          status.hidden = false;
          status.textContent = zh
            ? 'VRM 模型加载失败，请确认网络或刷新页面重试。'
            : 'Failed to load VRM model. Reload to retry.';
        }
        return;
      }
      if (vrmBooting || !api.vrm_begin_init) return;
      vrmBooting = true;
      status.hidden = false;
      status.textContent = zh
        ? '正在加载 CC0 二次元 VRM 模型与 Baryx 软体骨骼…'
        : 'Loading CC0 anime VRM model & Baryx softbody rig…';
      import('./vrm-anime-stage.js').then(async ({ VrmAnimeStage }) => {
        if (!host.isConnected) return;
        vrmStage = new VrmAnimeStage(viewport, api, { zh });
        const ok = await vrmStage.waitReady();
        vrmBooting = false;
        if (!host.isConnected) return;
        if (ok && id === 12) {
          vrmStage.setActive(true);
          status.hidden = true;
          button('restore').disabled = true;
          find('output').textContent = zh ? '未保存快照' : 'No saved tick';
          dirty = true;
        } else {
          vrmStage.setActive(false);
          if (id === 12) {
            status.hidden = false;
            status.textContent = zh
              ? 'VRM 模型加载失败，请刷新页面重试。'
              : 'Failed to load VRM model. Reload to retry.';
          }
        }
      }).catch(err => {
        vrmBooting = false;
        console.error(err);
        if (id === 12) {
          status.hidden = false;
          status.textContent = zh
            ? 'VRM 模型加载失败，请刷新页面重试。'
            : 'Failed to load VRM model. Reload to retry.';
        }
      });
    }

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
      if (id === 12) {
        ensureVrmStage();
      } else {
        vrmStage?.setActive(false);
        status.hidden = true;
      }
      if (syncUrl && !mini && scene.value) {
        const url = new URL(location.href);
        url.searchParams.set('scene', scene.value);
        history.replaceState(null, '', url);
      }
      const view = views[id];
      yaw = targetYaw = view?.yaw ?? (id === 3 ? -0.28 : id === 6 ? 1.15 : id === 7 ? 0.16 : 0.48);
      pitch = targetPitch = view?.pitch ?? (id === 1 ? 0.14 : id === 6 ? 0.34 : 0.29);
      distance = targetDistance = distances[id];
      stepMsEma = 0;
      button('pose').hidden = !(id === 4 || id >= 12);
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
    button('step').onclick = () => { play(false); command(stepCurrent()); };
    button('reset').onclick = () => reset(false);
    button('spawn').onclick = () => command(
      isVrmScene()
        ? (usingVrm() && vrmStage.triggerWindGust() ? 1 : 1)
        : (api.trigger_toolbar_spawn ? api.trigger_toolbar_spawn() : api.spawn_object(0, 0)),
    );
    button('pose').onclick = () => command(
      isVrmScene()
        ? (usingVrm() && vrmStage.toggleSpinGust() ? 1 : 1)
        : api.toggle_pose(),
    );
    button('capture').onclick = () => {
      if (isVrmScene() && !usingVrm()) return;
      const ok = usingVrm() ? (vrmStage.captureSnapshot() ? 1 : 0) : api.capture_snapshot();
      if (!command(ok)) return;
      saved = digest();
      button('restore').disabled = false;
      const tk = usingVrm() ? vrmStage.getTick() : api.get_tick();
      find('output').textContent = (zh ? '第 ' + tk + ' 步' : 'Tick ' + tk) + ' · ' + saved;
    };
    button('restore').onclick = () => {
      if (isVrmScene() && !usingVrm()) return;
      play(false);
      const ok = usingVrm() ? (vrmStage.restoreSnapshot() ? 1 : 0) : api.restore_snapshot();
      if (command(ok)) {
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
        command(stepCurrent());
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
      if (drag.moved && id !== 2 && id !== 13) {
        targetYaw = drag.yaw - x * 0.009;
        targetPitch = Math.max(-0.2, Math.min(1.35, drag.pitch + y * 0.008));
      }
    };
    canvas.onpointercancel = () => { drag = null; };
    canvas.onpointerup = e => {
      if (!drag || !e.isPrimary) return;
      if (!drag.moved) {
        if (usingVrm()) {
          command(vrmStage.triggerWindGust() ? 1 : 0);
        } else {
          const b = canvas.getBoundingClientRect(), f = Math.min(b.width, b.height) * 1.15;
          const action = id === 11 && e.shiftKey ? api.excavate : api.spawn_object;
          command(action((e.clientX - b.left - b.width / 2) / f, (b.top + b.height / 2 - e.clientY) / f));
        }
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
            if (!command(stepCurrent())) break;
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
          if (isVrmScene()) {
            const ctx = canvas.getContext('2d');
            if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (usingVrm()) {
              const effDist = effectiveCameraDistance(canvas, distance, id);
              vrmStage.render(yaw, pitch, effDist, heights[id], state.view, state.bodies, state.layers !== 0);
              button('tick').textContent = vrmStage.getTick();
              button('count').textContent = 1;
            }
            const awake = button('awake'), sleeping = button('sleeping');
            const islands = button('islands'), contacts = button('contacts');
            if (awake) awake.textContent = 0;
            if (sleeping) sleeping.textContent = 0;
            if (islands) islands.textContent = 0;
            if (contacts) contacts.textContent = 0;
          } else {
            paint(canvas, api, id, yaw, pitch, distance, flags);
            button('tick').textContent = api.get_tick();
            button('count').textContent = api.get_body_count();
            const awake = button('awake'), sleeping = button('sleeping');
            const islands = button('islands'), contacts = button('contacts');
            if (awake) awake.textContent = api.get_awake_count();
            if (sleeping) sleeping.textContent = api.get_sleeping_count();
            if (islands) islands.textContent = api.get_island_count();
            if (contacts) contacts.textContent = api.get_contact_count();
          }
          const stepMsEl = button('step-ms');
          if (stepMsEl) stepMsEl.textContent = stepMsEma.toFixed(2) + ' ms';
          button('digest').textContent = digest();
          const activePose = usingVrm() ? vrmStage.spinActive() : isVrmScene() ? 0 : api.pose_active();
          const v = views[id];
          button('pose').textContent = zh
            ? (activePose ? (v?.poseOffZh ?? '关闭电机') : (v?.poseOnZh ?? '开启电机'))
            : (activePose ? (v?.poseOff ?? 'Disable motors') : (v?.poseOn ?? 'Enable motors'));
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
      vrmStage?.dispose();
      if (!mini) window.removeEventListener('keydown', onKeyDown);
    };
  }
  disconnectedCallback() { this.dispose?.(); }
}
customElements.define('physics-lab', PhysicsLab);
