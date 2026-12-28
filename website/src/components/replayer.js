import { paintDebugBuffers, renderLegend } from './canvas-renderer.js';
import {
  applyBaryxDeltaToBodies,
  encodeLiveInspectorCommandBinary,
  paintLiveInspectorFrame,
  parseLiveInspectorBinaryFrame,
  parseLiveInspectorFrame,
  validateLiveUrl,
} from './live-inspector.js';

const decoder = new TextDecoder();
const MAX_ARCHIVE_BYTES = 64 * 1024 * 1024;
const MAX_LIVE_MESSAGE_BYTES = 4 * 1024 * 1024;

function formatDeltaMeters(v) {
  const n = Number(v || 0);
  if (!Number.isFinite(n) || n === 0) return '0 m';
  if (Math.abs(n) < 1e-4) return `${n.toExponential(2)} m`;
  return `${n.toFixed(4)} m`;
}

function formatMicros(v) {
  const n = Math.max(0, Math.round(Number(v || 0)));
  return `${n} µs`;
}

class BaryxReplayer extends HTMLElement {
  async connectedCallback() {
    const find = selector => this.querySelector(selector);
    const zh = this.dataset.lang === 'zh-CN';
    const canvas = find('canvas');
    const statusEl = find('.loading');
    const demoSelect = find('[data-demo]');
    const fileA = find('[data-file-a]');
    const fileB = find('[data-file-b]');
    const dlA = find('[data-dl-a]');
    const dlB = find('[data-dl-b]');
    const dropzone = find('[data-dropzone]');
    const statusBadge = find('[data-status-badge]');
    const legendEl = find('.legend');
    const playBtn = find('[data-play]');
    const prevBtn = find('[data-prev]');
    const nextBtn = find('[data-next]');
    const jumpDiffBtn = find('[data-jump-diff]');
    const scrubber = find('[data-scrubber]');
    const diffMarker = find('[data-diff-marker]');
    const readout = find('[data-frame-readout]');
    const viewSelect = find('[data-view]');
    const peerSelect = find('[data-peer-mode]');
    const colorSelect = find('[data-color]');
    const bodiesToggle = find('[data-bodies]');
    const overlayLayers = [...this.querySelectorAll('.debug-layers input[type="checkbox"][value]')];
    const liveUrlInput = find('[data-live-url]');
    const liveToggleBtn = find('[data-live-toggle]');
    const liveStatusEl = find('[data-live-status]');
    const profBpEl = find('[data-prof-bp]');
    const profNpEl = find('[data-prof-np]');
    const profSvEl = find('[data-prof-sv]');
    const profTotEl = find('[data-prof-tot]');
    const profEmptyEl = find('[data-prof-empty]');
    const barBpEl = find('[data-bar-bp]');
    const barNpEl = find('[data-bar-np]');
    const barSvEl = find('[data-bar-sv]');
    const barOtherEl = find('[data-bar-other]');

    const fail = err => {
      statusEl.hidden = false;
      statusEl.textContent = zh
        ? '回放引擎加载失败，请刷新页面重试。'
        : 'Replayer failed to load. Reload to retry.';
      console.error(err);
    };

    let api;
    try {
      const resp = await fetch('/baryx/wasm/baryx_demo.wasm');
      if (!resp.ok) throw Error(resp.statusText);
      api = (await WebAssembly.instantiate(await resp.arrayBuffer(), {})).instance.exports;
    } catch (err) {
      fail(err);
      return;
    }
    if (!this.isConnected) return;
    statusEl.hidden = true;

    let yaw = 0.42, pitch = 0.28, distance = 13, targetYaw = 0.42, targetPitch = 0.28, targetDistance = 13;
    let camHeight = 2.0, is2d = false, drag = null;
    let playing = false, visible = false, dirty = true, previous = 0, elapsed = 0, rafId = 0;
    let summary = null;
    let loadSeq = 0;
    let liveSocket = null;
    let liveFrame = null;
    let liveActive = false;
    let savedOfflineCamera = null;

    function updateProfileStrip(profile) {
      const bp = Math.max(0, Number(profile?.broadphase_us || 0));
      const np = Math.max(0, Number(profile?.narrowphase_us || 0));
      const sv = Math.max(0, Number(profile?.solver_us || 0));
      const rawTot = Math.max(0, Number(profile?.total_us || 0));
      const tot = Math.max(rawTot, bp + np + sv);
      if (profBpEl) profBpEl.textContent = formatMicros(bp);
      if (profNpEl) profNpEl.textContent = formatMicros(np);
      if (profSvEl) profSvEl.textContent = formatMicros(sv);
      if (profTotEl) profTotEl.textContent = formatMicros(tot);
      if (profEmptyEl) profEmptyEl.hidden = tot > 0;
      if (tot > 0) {
        const bpPct = (bp / tot) * 100;
        const npPct = (np / tot) * 100;
        const svPct = (sv / tot) * 100;
        const otherPct = Math.max(0, 100 - bpPct - npPct - svPct);
        if (barBpEl) barBpEl.style.width = `${bpPct.toFixed(1)}%`;
        if (barNpEl) barNpEl.style.width = `${npPct.toFixed(1)}%`;
        if (barSvEl) barSvEl.style.width = `${svPct.toFixed(1)}%`;
        if (barOtherEl) barOtherEl.style.width = `${otherPct.toFixed(1)}%`;
      } else {
        if (barBpEl) barBpEl.style.width = '0%';
        if (barNpEl) barNpEl.style.width = '0%';
        if (barSvEl) barSvEl.style.width = '0%';
        if (barOtherEl) barOtherEl.style.width = '0%';
      }
    }

    function setLiveStatus(state, text) {
      if (!liveStatusEl) return;
      liveStatusEl.dataset.state = state;
      liveStatusEl.textContent = text;
    }

    function setOfflineControlsDisabled(disabled) {
      const liveReady = liveActive && liveSocket && liveSocket.readyState === WebSocket.OPEN;
      if (playBtn) playBtn.disabled = disabled && !liveReady;
      if (prevBtn) prevBtn.disabled = disabled;
      if (nextBtn) nextBtn.disabled = disabled && !liveReady;
      if (jumpDiffBtn) {
        jumpDiffBtn.disabled = disabled ? true : !(summary && summary.firstDiffIndex >= 0);
      }
      if (scrubber) scrubber.disabled = disabled;
      if (demoSelect) demoSelect.disabled = disabled;
      if (peerSelect) peerSelect.disabled = disabled;
    }

    let livePaused = false;
    function sendLiveCommand(command) {
      if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return false;
      try {
        liveSocket.send(encodeLiveInspectorCommandBinary(command));
        return true;
      } catch {
        return false;
      }
    }
    this.sendLiveCommand = sendLiveCommand;

    function hideOfflineAnnotations() {
      const noteA = find('[data-note-a]');
      if (noteA) { noteA.hidden = true; noteA.textContent = ''; }
      const noteB = find('[data-note-b]');
      if (noteB) { noteB.hidden = true; noteB.textContent = ''; }
      if (diffMarker) diffMarker.hidden = true;
    }

    function disconnectLive(reasonText = null) {
      const ws = liveSocket;
      liveSocket = null;
      liveActive = false;
      livePaused = false;
      liveFrame = null;
      if (ws) {
        ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
        try { ws.close(); } catch { /* ignore */ }
      }
      if (liveToggleBtn) liveToggleBtn.textContent = zh ? '连接' : 'Connect';
      if (liveUrlInput) liveUrlInput.disabled = false;
      setPlaying(false);
      setOfflineControlsDisabled(false);
      if (savedOfflineCamera) {
        ({
          yaw,
          pitch,
          distance,
          targetYaw,
          targetPitch,
          targetDistance,
          camHeight,
          is2d,
        } = savedOfflineCamera);
        savedOfflineCamera = null;
      } else if (summary) {
        frameCamera();
      }
      setLiveStatus(reasonText ? 'error' : 'idle', reasonText || (zh ? '离线' : 'Offline'));
      if (summary) {
        syncUI();
      } else {
        updateLegend();
        dirty = true;
      }
    }

    function syncLiveFrame(frame) {
      const firstFrame = !liveFrame || liveFrame.dim !== frame.dim;
      liveFrame = frame;
      is2d = frame.dim === 2;
      if (firstFrame) {
        camHeight = is2d ? 1.0 : 1.5;
        distance = targetDistance = is2d ? 14 : 15;
        yaw = targetYaw = is2d ? 0 : 0.42;
        pitch = targetPitch = is2d ? 0 : 0.28;
      }
      const tickText = frame.tick_exact ?? String(frame.tick);
      hideOfflineAnnotations();
      statusBadge.hidden = false;
      statusBadge.className = 'diff-badge match';
      statusBadge.textContent = zh
        ? `实时调试 · ${frame.label} · 步 ${tickText}`
        : `Live · ${frame.label} · Tick ${tickText}`;
      setLiveStatus('connected', zh ? `实时流 · ${frame.label}` : `Live · ${frame.label}`);
      readout.textContent = zh
        ? `实时流 · ${frame.dim}D · 步数 ${tickText}`
        : `Live Stream · ${frame.dim}D · Tick ${tickText}`;
      find('[data-label-a]').textContent = frame.label;
      find('[data-label-b]').textContent = zh ? '实时流模式' : 'Live Inspector';
      find('[data-digest-a]').textContent = frame.digest ? frame.digest.slice(0, 16) + '…' : '—';
      find('[data-digest-a]').title = frame.digest || '';
      find('[data-digest-b]').textContent = '—';
      find('[data-tick]').textContent = tickText;
      find('[data-count]').textContent = String(frame.stats.bodies);
      find('[data-awake]').textContent = String(frame.stats.awake);
      find('[data-sleeping]').textContent = String(frame.stats.sleeping);
      find('[data-contacts]').textContent = String(frame.stats.contacts);
      const jointsEl = find('[data-joints]');
      if (jointsEl) jointsEl.textContent = String(frame.stats.joints);
      find('[data-diverged]').textContent = '0';
      find('[data-max-delta]').textContent = '0 m';
      updateProfileStrip(frame.profile);
      const ulpCard = find('[data-ulp-card]');
      ulpCard.dataset.state = 'neutral';
      find('[data-ulp-title]').textContent = zh
        ? `实时调试流（${frame.dim}D · ${frame.bodies.length} 个可视化刚体）`
        : `Live Inspector Stream (${frame.dim}D · ${frame.bodies.length} bodies)`;
      find('[data-ulp-detail]').textContent = frame.digest
        ? `BLAKE3 ${frame.digest.slice(0, 24)}…`
        : `dt = ${frame.fixed_dt.toFixed(5)} s`;
      updateLegend();
      dirty = true;
    }

    function connectLive() {
      if (liveSocket || liveActive) {
        disconnectLive();
        return;
      }
      const checked = validateLiveUrl(liveUrlInput?.value ?? '');
      if (!checked.ok) {
        const msg = zh
          ? '无效的 WebSocket 地址（需以 ws:// 或 wss:// 开头）'
          : 'Invalid WebSocket URL (expected ws:// or wss://)';
        setLiveStatus('error', msg);
        showErrorBadge(msg);
        return;
      }
      // Cancel any in-flight offline file upload so it cannot hijack the Live session.
      loadSeq += 1;
      setPlaying(false);
      savedOfflineCamera = {
        yaw,
        pitch,
        distance,
        targetYaw,
        targetPitch,
        targetDistance,
        camHeight,
        is2d,
      };
      if (liveToggleBtn) liveToggleBtn.textContent = zh ? '断开' : 'Disconnect';
      if (liveUrlInput) liveUrlInput.disabled = true;
      setLiveStatus('connecting', zh ? '连接中…' : 'Connecting…');
      let ws;
      try {
        ws = new WebSocket(checked.url);
      } catch {
        disconnectLive(zh ? '浏览器拒绝建立该 WebSocket 连接' : 'Connection blocked by browser policy');
        return;
      }
      liveSocket = ws;
      liveActive = true;
      livePaused = false;
      ws.binaryType = 'arraybuffer';
      setOfflineControlsDisabled(true);
      if (playBtn) playBtn.textContent = zh ? '暂停' : 'Pause';
      hideOfflineAnnotations();
      updateLegend();
      ws.onopen = () => {
        if (liveSocket !== ws) return;
        setOfflineControlsDisabled(true);
        setLiveStatus('connected', zh ? '已连接 · 等待首帧…' : 'Connected · Waiting for frame…');
      };
      ws.onmessage = event => {
        if (liveSocket !== ws) return;
        let parsed;
        if (typeof event.data === 'string') {
          if (event.data.length > MAX_LIVE_MESSAGE_BYTES) {
            setLiveStatus(
              'error',
              zh
                ? '忽略超大实时帧（上限 4 MiB）'
                : 'Ignored oversized live frame (> 4 MiB)',
            );
            return;
          }
          parsed = parseLiveInspectorFrame(event.data);
        } else if (event.data instanceof ArrayBuffer) {
          if (event.data.byteLength > MAX_LIVE_MESSAGE_BYTES) {
            setLiveStatus(
              'error',
              zh
                ? '忽略超大二进制实时帧（上限 4 MiB）'
                : 'Ignored oversized binary live frame (> 4 MiB)',
            );
            return;
          }
          parsed = parseLiveInspectorBinaryFrame(event.data);
        } else {
          setLiveStatus(
            'error',
            zh
              ? '忽略不支持的实时帧载荷类型'
              : 'Ignored unsupported live frame payload type',
          );
          return;
        }
        if (!parsed.ok) {
          setLiveStatus('error', zh ? `忽略畸形帧：${parsed.error}` : `Malformed frame: ${parsed.error}`);
          return;
        }
        if (parsed.frame.delta) {
          const applied = applyBaryxDeltaToBodies(liveFrame, parsed.frame);
          if (!applied.ok) {
            setLiveStatus(
              'error',
              zh ? `增量帧等待关键帧或畸形：${applied.error}` : `Delta frame skipped: ${applied.error}`,
            );
            return;
          }
          parsed.frame.bodies = applied.bodies;
        }
        syncLiveFrame(parsed.frame);
      };
      ws.onerror = () => {
        if (liveSocket !== ws) return;
        disconnectLive(zh ? '连接失败或被远端拒绝' : 'Connection refused or unreachable');
      };
      ws.onclose = () => {
        if (liveSocket !== ws) return;
        disconnectLive(zh ? '连接已断开' : 'Disconnected');
      };
    }

    function readWasmText(ptrFn, lenFn) {
      if (!ptrFn || !lenFn) return '';
      const len = lenFn();
      if (!len) return '';
      const ptr = ptrFn();
      return decoder.decode(new Uint8Array(api.memory.buffer, ptr, len));
    }

    function readSummary() {
      const raw = readWasmText(api.replayer_summary_ptr, api.replayer_summary_len);
      if (!raw) return null;
      try {
        return JSON.parse(raw);
      } catch {
        return null;
      }
    }

    function showErrorBadge(message) {
      statusBadge.hidden = false;
      statusBadge.className = 'diff-badge mismatch';
      statusBadge.textContent = message;
    }

    function currentDebugState() {
      const view = viewSelect ? Number(viewSelect.value) : 1;
      const peerMode = peerSelect ? Number(peerSelect.value) : 0;
      const color = colorSelect ? (colorSelect.selectedIndex & 3) : 0;
      const bodies = bodiesToggle ? bodiesToggle.checked : true;
      const layers = overlayLayers.reduce((v, l) => l.checked ? v | Number(l.value) : v, 0);
      return { view, peerMode, color, bodies, layers };
    }

    function setPlaying(on) {
      playing = on;
      playBtn.textContent = zh ? (on ? '暂停' : '播放') : (on ? 'Pause' : 'Play');
      elapsed = 0;
    }

    function updateLegend() {
      const state = currentDebugState();
      const extras = [];
      if (!liveActive && summary?.hasB && state.peerMode === 0 && summary.compareState === 'mismatch') {
        extras.push({ color: '#ff4660', label: 'Peer B Ghost', zh: '节点 B 叠影' });
        extras.push({ color: '#ffb040', label: '1st Diff Body', zh: '首分歧刚体' });
        extras.push({ color: '#ffe066', label: 'Pos Delta', zh: '位移差矢量' });
      }
      renderLegend(legendEl, state.color, state.bodies, state.layers, zh, extras);
    }

    function syncUI() {
      summary = readSummary();
      if (!summary) return;
      is2d = Boolean(summary.is2d);
      const tickLabel = summary.tickStr || String(summary.tick);
      const diffTickLabel = summary.firstDiffTickStr || String(summary.firstDiffTick);
      const maxIdx = Math.max(0, summary.frameCount - 1);
      scrubber.max = String(maxIdx);
      scrubber.value = String(summary.index);
      readout.textContent = zh
        ? `帧 ${summary.index} / ${maxIdx} · 步数 ${tickLabel}`
        : `Frame ${summary.index} / ${maxIdx} · Tick ${tickLabel}`;

      const hasDiff = summary.firstDiffIndex >= 0;
      jumpDiffBtn.disabled = !hasDiff;
      if (!hasDiff) {
        jumpDiffBtn.textContent = zh ? '零失步 (0-bit)' : '0-Bit Exact';
      } else if (summary.divergenceKind === 'timestep') {
        jumpDiffBtn.textContent = zh ? '步长不一致' : 'Timestep Diff';
      } else if (summary.divergenceKind === 'length') {
        jumpDiffBtn.textContent = zh ? `长度分歧 (步 ${diffTickLabel})` : `Length Diff (Tick ${diffTickLabel})`;
      } else {
        jumpDiffBtn.textContent = zh ? `跳至首分歧 (步 ${diffTickLabel})` : `1st Diff (Tick ${diffTickLabel})`;
      }

      if (hasDiff && maxIdx > 0) {
        diffMarker.hidden = false;
        diffMarker.style.left = `${(Math.min(summary.firstDiffIndex, maxIdx) / maxIdx) * 100}%`;
        diffMarker.title = zh
          ? `首个分歧：第 ${diffTickLabel} 步`
          : `First divergence: Tick ${diffTickLabel}`;
      } else {
        diffMarker.hidden = true;
      }

      dlA.disabled = api.replayer_export_a_len() === 0;
      dlB.disabled = api.replayer_export_b_len() === 0;

      find('[data-label-a]').textContent = summary.labelA || '—';
      find('[data-label-b]').textContent = summary.hasB ? (summary.labelB || 'Peer B') : (zh ? '未加载' : 'Not loaded');
      find('[data-digest-a]').textContent = summary.digestA ? summary.digestA.slice(0, 16) + '…' : '—';
      find('[data-digest-a]').title = summary.digestA || '';
      find('[data-digest-b]').textContent = summary.digestB ? summary.digestB.slice(0, 16) + '…' : '—';
      find('[data-digest-b]').title = summary.digestB || '';

      const noteA = find('[data-note-a]');
      noteA.hidden = !summary.noteA;
      noteA.textContent = summary.noteA || '';
      const noteB = find('[data-note-b]');
      noteB.hidden = !summary.noteB;
      noteB.textContent = summary.noteB || '';

      find('[data-tick]').textContent = tickLabel;
      find('[data-count]').textContent = String(summary.bodies);
      find('[data-awake]').textContent = String(summary.awake);
      find('[data-sleeping]').textContent = String(summary.sleeping);
      find('[data-contacts]').textContent = String(summary.contacts);
      const jointsEl = find('[data-joints]');
      if (jointsEl) jointsEl.textContent = String(summary.joints ?? 0);
      find('[data-diverged]').textContent = String(summary.divergentBodies);
      find('[data-max-delta]').textContent = formatDeltaMeters(summary.maxPosDelta);
      updateProfileStrip(summary.profile);

      const ulpCard = find('[data-ulp-card]');
      const ulpTitle = find('[data-ulp-title]');
      const ulpDetail = find('[data-ulp-detail]');
      const state = summary.compareState;

      if (state === 'single_peer') {
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge neutral';
        statusBadge.textContent = zh ? '单端回放模式' : 'Single-Peer Replay';
        ulpCard.dataset.state = 'neutral';
        ulpTitle.textContent = zh ? '等待加载节点 B' : 'Load Peer B to Compare';
        ulpDetail.textContent = zh
          ? '点击「加载节点 B」或拖入第二份 .baryxrec 文件即可启动双端 1-ULP 诊断。'
          : 'Click "Load Peer B" or drop a second .baryxrec archive for 1-ULP diagnosis.';
      } else if (state === 'metadata_only') {
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge neutral';
        statusBadge.textContent = zh
          ? `步 ${tickLabel} · 仅摘要模式（无关键帧）`
          : `Tick ${tickLabel} · Digest-Only Mode (No Keyframes)`;
        ulpCard.dataset.state = 'neutral';
        ulpTitle.textContent = zh ? '仅摘要录制（无法渲染 3D/2D 几何）' : 'Digest-Only Archive (No World Keyframes)';
        ulpDetail.textContent = zh
          ? '已校验 256 位 BLAKE3 摘要；如需字段级 1-ULP 诊断与叠影，请启用关键帧录制。'
          : '256-bit BLAKE3 digests verified; embed BARYXWLD keyframes for field-level diff and overlay.';
      } else if (state === 'timestep_mismatch') {
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge mismatch';
        statusBadge.textContent = zh ? '固定步长 fixed_dt 不一致' : 'Fixed Timestep (fixed_dt) Mismatch';
        ulpCard.dataset.state = 'mismatch';
        ulpTitle.textContent = zh ? '头部步长差异：Header.fixed_dt' : 'Header Mismatch: fixed_dt';
        ulpDetail.textContent = `A=${summary.fixedDt}s (${summary.aBits}) vs B=${summary.fixedDtB}s (${summary.bBits})`;
      } else if (state === 'missing_peer_a' || state === 'missing_peer_b') {
        const missingPeer = state === 'missing_peer_a' ? (zh ? '节点 A' : 'Peer A') : (zh ? '节点 B' : 'Peer B');
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge mismatch';
        statusBadge.textContent = zh
          ? `步 ${tickLabel} · ${missingPeer} 缺少该帧`
          : `Tick ${tickLabel} · ${missingPeer} Missing Frame`;
        ulpCard.dataset.state = 'mismatch';
        ulpTitle.textContent = zh
          ? `${missingPeer} 在帧 ${summary.index} 无数据`
          : `${missingPeer} has no frame at index ${summary.index}`;
        ulpDetail.textContent = zh
          ? `节点 A 共 ${summary.frameCountA} 帧，节点 B 共 ${summary.frameCountB} 帧。`
          : `Peer A has ${summary.frameCountA} frames; Peer B has ${summary.frameCountB} frames.`;
      } else if (state === 'match') {
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge match';
        statusBadge.textContent = zh
          ? `步 ${tickLabel} · BLAKE3 256-bit 零误差一致`
          : `Tick ${tickLabel} · 256-bit BLAKE3 Match`;
        ulpCard.dataset.state = 'match';
        ulpTitle.textContent = zh ? '当前帧比特一致（0 ULP）' : 'Current Frame Bit-Exact (0 ULP)';
        ulpDetail.textContent = hasDiff
          ? (zh
              ? `首个失步发生在第 ${diffTickLabel} 步，点击「跳至首分歧」可直达。`
              : `First divergence occurs at Tick ${diffTickLabel}. Click "1st Diff" to inspect.`)
          : (zh
              ? '整段录制所有帧的 256 位 ExactInternal 摘要完全一致。'
              : 'All recorded frames match bit-for-bit across full 256-bit ExactInternal digests.');
      } else {
        statusBadge.hidden = false;
        statusBadge.className = 'diff-badge mismatch';
        const ulpSuffix = summary.ulp !== null && summary.ulp !== undefined ? ` · ${summary.ulp} ULP` : '';
        statusBadge.textContent = zh
          ? `步 ${tickLabel} · 检测到失步${ulpSuffix}`
          : `Tick ${tickLabel} · Desync${ulpSuffix}`;
        ulpCard.dataset.state = 'mismatch';
        ulpTitle.textContent = zh
          ? `首个字段差异：${summary.diffTarget || summary.diffKind}${summary.diffField ? '.' + summary.diffField : ''}`
          : `First Field Diff: ${summary.diffTarget || summary.diffKind}${summary.diffField ? '.' + summary.diffField : ''}`;
        const bits = summary.aBits && summary.bBits
          ? `A=${summary.aBits} vs B=${summary.bBits}${ulpSuffix}`
          : (summary.diffTarget || summary.diffKind);
        ulpDetail.textContent = bits;
      }

      updateLegend();
      dirty = true;
    }

    function frameCamera() {
      camHeight = api.replayer_camera_height();
      distance = targetDistance = api.replayer_camera_distance();
      is2d = api.replayer_is_2d() === 1;
      yaw = targetYaw = is2d ? 0 : 0.42;
      pitch = targetPitch = is2d ? 0 : 0.28;
    }

    function seekTo(index) {
      const count = api.replayer_frame_count();
      if (!count) return false;
      const clamped = Math.max(0, Math.min(count - 1, index));
      if (api.replayer_seek(clamped)) {
        syncUI();
        return true;
      }
      const errMsg = readWasmText(api.replayer_last_error_ptr, api.replayer_last_error_len);
      showErrorBadge(errMsg || (zh ? '跳帧恢复失败，已保留原状态' : 'Seek restore failed; prior frame kept'));
      if (summary) scrubber.value = String(summary.index);
      return false;
    }

    function loadDemo(preset) {
      if (liveActive || liveSocket) disconnectLive();
      loadSeq += 1;
      setPlaying(false);
      if (!api.replayer_load_demo(preset)) return;
      frameCamera();
      syncUI();
    }

    async function readArchiveFile(file, token) {
      if (!file || file.size === 0 || file.size > MAX_ARCHIVE_BYTES) {
        if (token === loadSeq) {
          showErrorBadge(zh ? '文件为空或超过 64 MiB 上限' : 'Archive empty or exceeds 64 MiB limit');
        }
        return null;
      }
      try {
        return new Uint8Array(await file.arrayBuffer());
      } catch {
        if (token === loadSeq) {
          showErrorBadge(zh ? '读取本地文件失败' : 'Failed to read local file');
        }
        return null;
      }
    }

    function commitBuffer(slot, buf) {
      if (liveActive || liveSocket) disconnectLive();
      const ptr = api.replayer_staging_ptr(buf.length);
      if (!ptr) {
        showErrorBadge(zh ? '文件过大或为空' : 'Archive empty or exceeds 64 MiB limit');
        return false;
      }
      new Uint8Array(api.memory.buffer, ptr, buf.length).set(buf);
      const ok = slot === 'a' ? api.replayer_commit_a() : api.replayer_commit_b();
      if (!ok) {
        const detail = readWasmText(api.replayer_last_error_ptr, api.replayer_last_error_len);
        showErrorBadge(
          detail || (zh
            ? '无效的 BARYXREC 文件或维度与节点 A 不匹配'
            : 'Invalid BARYXREC archive or WorldKind mismatch'),
        );
        return false;
      }
      setPlaying(false);
      if (slot === 'a') frameCamera();
      syncUI();
      return true;
    }

    async function loadFileInto(slot, file) {
      const token = ++loadSeq;
      const buf = await readArchiveFile(file, token);
      if (!buf || token !== loadSeq) return false;
      return commitBuffer(slot, buf);
    }

    async function loadFilePair(fileAObj, fileBObj) {
      const token = ++loadSeq;
      const bufA = await readArchiveFile(fileAObj, token);
      if (!bufA || token !== loadSeq) return false;
      const bufB = await readArchiveFile(fileBObj, token);
      if (!bufB || token !== loadSeq) return false;
      if (!commitBuffer('a', bufA)) return false;
      return commitBuffer('b', bufB);
    }

    function downloadSlot(slot) {
      const ptr = slot === 'a' ? api.replayer_export_a_ptr() : api.replayer_export_b_ptr();
      const len = slot === 'a' ? api.replayer_export_a_len() : api.replayer_export_b_len();
      if (!ptr || !len) return;
      const bytes = new Uint8Array(api.memory.buffer, ptr, len).slice();
      const label = (slot === 'a' ? summary?.labelA : summary?.labelB) || `baryx-peer-${slot}`;
      const blob = new Blob([bytes], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${label.replace(/[^a-zA-Z0-9._-]+/g, '_')}.baryxrec`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    if (liveToggleBtn) liveToggleBtn.onclick = () => connectLive();
    if (liveUrlInput) {
      liveUrlInput.onkeydown = e => {
        if (e.key === 'Enter') {
          e.preventDefault();
          connectLive();
        }
      };
    }

    demoSelect.onchange = () => { if (!liveActive) loadDemo(Number(demoSelect.value)); };
    fileA.onchange = () => { loadFileInto('a', fileA.files?.[0]); fileA.value = ''; };
    fileB.onchange = () => { loadFileInto('b', fileB.files?.[0]); fileB.value = ''; };
    dlA.onclick = () => downloadSlot('a');
    dlB.onclick = () => downloadSlot('b');
    playBtn.onclick = () => {
      if (liveActive) {
        const nextPaused = !livePaused;
        if (!sendLiveCommand({ cmd: nextPaused ? 'pause' : 'resume' })) return;
        livePaused = nextPaused;
        playBtn.textContent = zh ? (livePaused ? '继续' : '暂停') : (livePaused ? 'Resume' : 'Pause');
        return;
      }
      if (!playing && summary && summary.index >= summary.frameCount - 1) seekTo(0);
      setPlaying(!playing);
    };
    prevBtn.onclick = () => { if (liveActive) return; setPlaying(false); seekTo((summary?.index ?? 0) - 1); };
    nextBtn.onclick = () => {
      if (liveActive) {
        if (!sendLiveCommand({ cmd: 'step', count: 1 })) return;
        livePaused = true;
        if (playBtn) playBtn.textContent = zh ? '继续' : 'Resume';
        return;
      }
      setPlaying(false);
      seekTo((summary?.index ?? 0) + 1);
    };
    jumpDiffBtn.onclick = () => {
      if (liveActive) return;
      if (summary && summary.firstDiffIndex >= 0) {
        setPlaying(false);
        seekTo(summary.firstDiffIndex);
      }
    };
    scrubber.oninput = () => {
      if (liveActive) return;
      setPlaying(false);
      seekTo(Number(scrubber.value));
    };

    const onDebugChange = () => { updateLegend(); dirty = true; };
    viewSelect.onchange = onDebugChange;
    peerSelect.onchange = () => { if (!liveActive) onDebugChange(); };
    colorSelect.onchange = onDebugChange;
    bodiesToggle.onchange = onDebugChange;
    for (const l of overlayLayers) l.onchange = onDebugChange;

    // Drag-and-drop .baryxrec onto viewport (1 file -> Peer B if Peer A loaded, 2 files -> A & B).
    dropzone.ondragover = e => { e.preventDefault(); dropzone.classList.add('drag-over'); };
    dropzone.ondragleave = () => dropzone.classList.remove('drag-over');
    dropzone.ondrop = async e => {
      e.preventDefault();
      dropzone.classList.remove('drag-over');
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length >= 2) {
        await loadFilePair(files[0], files[1]);
      } else if (files.length === 1) {
        await loadFileInto(summary ? 'b' : 'a', files[0]);
      }
    };

    canvas.onpointerdown = e => {
      if (!e.isPrimary) return;
      canvas.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, yaw, pitch };
    };
    canvas.onpointermove = e => {
      if (!e.isPrimary || !drag || is2d) return;
      targetYaw = drag.yaw - (e.clientX - drag.x) * 0.009;
      targetPitch = Math.max(-0.2, Math.min(1.35, drag.pitch + (e.clientY - drag.y) * 0.008));
    };
    canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
    canvas.onwheel = e => {
      e.preventDefault();
      targetDistance = Math.min(48, Math.max(4, targetDistance * Math.exp(e.deltaY * 0.001)));
    };

    const onKeyDown = e => {
      if (liveActive || !visible || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement;
      if (active && (/^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName) || active.isContentEditable)) return;
      if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        if (!e.repeat) playBtn.click();
      } else if (e.key === '[' || e.key === 'ArrowLeft') {
        e.preventDefault();
        prevBtn.click();
      } else if (e.key === ']' || e.key === 'ArrowRight') {
        e.preventDefault();
        nextBtn.click();
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        if (!e.repeat && !jumpDiffBtn.disabled) jumpDiffBtn.click();
      }
    };
    window.addEventListener('keydown', onKeyDown);

    loadDemo(0);

    const observer = new IntersectionObserver(entries => { visible = entries[0].isIntersecting; });
    observer.observe(canvas);
    const resize = new ResizeObserver(() => { dirty = true; });
    resize.observe(canvas);

    const paintFrame = () => {
      const state = currentDebugState();
      const flags = state.layers
        | ((state.color & 3) << 9)
        | ((state.view & 3) << 11)
        | (state.bodies ? 0 : (1 << 13));
      if (liveActive && liveFrame) {
        paintLiveInspectorFrame(
          canvas,
          liveFrame,
          { yaw, pitch, distance, targetY: camHeight },
          { flags },
        );
        return;
      }
      api.replayer_render(flags, state.peerMode);
      paintDebugBuffers(
        canvas,
        api.memory.buffer,
        {
          triPtr: api.replayer_tri_buf_ptr(),
          triCount: api.replayer_tri_count(),
          linePtr: api.replayer_line_buf_ptr(),
          lineCount: api.replayer_line_count(),
          pointPtr: api.replayer_point_buf_ptr(),
          pointCount: api.replayer_point_count(),
        },
        { yaw, pitch, distance, targetY: camHeight },
        {
          is2d,
          flags,
          showGrid: true,
          floorY: 0.005,
          forceOverlayDim: false,
        },
      );
    };

    const animate = time => {
      const dt = Math.min(0.067, (time - previous) / 1000);
      previous = time;
      if (visible && !document.hidden) {
        if (playing && summary) {
          elapsed += dt;
          let steps = 0;
          while (playing && summary && steps < 4) {
            const fixedDt = Number(summary.fixedDt) > 0 ? Number(summary.fixedDt) : (1 / 60);
            const stepSec = Math.max(1e-6, fixedDt * Math.max(1, Number(summary.nextTickDelta || 1)));
            if (elapsed < stepSec) break;
            elapsed -= stepSec;
            if (summary.index + 1 < summary.frameCount) {
              if (!seekTo(summary.index + 1)) {
                setPlaying(false);
                break;
              }
            } else {
              setPlaying(false);
              break;
            }
            steps += 1;
          }
        }
        if (Math.abs(yaw - targetYaw) + Math.abs(pitch - targetPitch) + Math.abs(distance - targetDistance) > 0.0001) {
          yaw += (targetYaw - yaw) * 0.22;
          pitch += (targetPitch - pitch) * 0.22;
          distance += (targetDistance - distance) * 0.22;
          dirty = true;
        }
        if (dirty) {
          paintFrame();
          dirty = false;
        }
      }
      rafId = requestAnimationFrame(run);
    };
    const run = time => { try { animate(time); } catch (err) { fail(err); } };
    rafId = requestAnimationFrame(run);

    this.dispose = () => {
      disconnectLive();
      cancelAnimationFrame(rafId);
      observer.disconnect();
      resize.disconnect();
      window.removeEventListener('keydown', onKeyDown);
    };
  }
  disconnectedCallback() { this.dispose?.(); }
}

customElements.define('baryx-replayer', BaryxReplayer);
