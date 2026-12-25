// Camera targets are the centers of the initial stacks, in metres.
const heights = [4, 10, 0, 1.5, 1, 2.3, 1.0, 2.2, 2.4, 0, 2.2, 1];
const distances = [15, 30, 15, 15, 5.2, 9, 15, 14, 9, 14, 12, 20];
const views = {
  8: {yaw: 0.53, pitch: 0.56, action: 'Fire sphere', hint: 'Click the cloth to fire a sphere downward'},
  9: {yaw: 0.25, pitch: 0.32, action: 'Drop crate', hint: 'Click the water to drop a wooden crate'},
  10: {yaw: 0.18, pitch: 0.26, action: 'Drop weight', hint: 'Click the span to overload its hinges'},
  11: {yaw: 0.48, pitch: 0.61, action: 'Fire cannonball', hint: 'Click to fire · Shift-click a terrace to dig'},
};
const hex = word => (word >>> 0).toString(16).padStart(8, '0');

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
  const focal = Math.min(w,h) * 1.15;
  const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
  function project(x, y, z) {
    if (id === 2) return [w/2+x*focal/distance,h/2-y*focal/distance,0];
    y -= heights[id];
    const depth = x*sy + z*cy;
    const offset = y*sp + depth*cp;
    if (distance-offset < 0.08) return null;
    const k = focal/(distance-offset);
    return [w/2+(x*cy-z*sy)*k,h/2-(y*cp-depth*sp)*k, offset];
  }
  // Batch segments by color and depth band. Keep the other side of a stack visible.
  const paths = new Map();
  function segment(a,b,color) {
    if (!a || !b) return;
    let path = paths.get(color);
    if (!path) {path = new Path2D(); paths.set(color,path);}
    path.moveTo(a[0],a[1]); path.lineTo(b[0],b[1]);
  }
  // The water and voxel scenes supply their own grids.
  if (id !== 9 && id !== 11) {
    const grid = id === 2 ? 7 : Math.min(10,Math.floor(distance*0.65));
    const gridPoint = (x,z) => id===2 ? project(x,z,0) : project(x,0,z);
    for (let i=-grid; i<=grid; i++) {
      const ink = i === 0 ? '#31535f' : '#183340';
      segment(gridPoint(-grid,i),gridPoint(grid,i),ink);
      segment(gridPoint(i,-grid),gridPoint(i,grid),ink);
    }
  }
  api.render_debug(flags,yaw,pitch,distance);
  // A step or a draw may grow linear memory. Only keep views for this frame.
  const memory = api.memory.buffer;
  const words = new Uint32Array(memory), f = new Float32Array(memory);
  const coord = i => project(f[i],f[i+1],f[i+2]);
  const colorMode = (flags >>> 9) & 3;
  const lines = api.line_buf_ptr()/4, end = lines + 7*api.line_count();
  for (let i=lines; i<end; i+=7) {
    const a = coord(i), b = coord(i+3);
    if (!a || !b) continue;
    const rgba = words[i+6];
    let color = '#' + hex(rgba);
    if (colorMode === 0 && rgba === 0x57c4ffff) {
      const depth = (a[2]+b[2])/2;
      color = depth < -0.35 ? '#3094ad9c' : depth < 0 ? '#48cadfd9' : '#82f5ff';
      if (id === 9 && f[i+1]<=0 && f[i+4]<=0) color = f[i+1]<=-3 && f[i+4]<=-3 ? '#284659' : '#6bafff';
      else if (id !== 2 && f[i+1]<=0 && f[i+4]<=0) color = '#326278';
      if (id === 2 && i < lines+16*7) color = '#ffbc58';
    }
    segment(a,b,color);
  }
  ctx.lineWidth = 1;
  for (const [color,path] of paths) {
    ctx.strokeStyle = color;
    ctx.stroke(path);
  }
  const points = api.point_buf_ptr()/4, last = points + 5*api.point_count();
  for (let i=points;i<last;i+=5) {
    const p = coord(i);
    if (!p) continue;
    const r = f[i+3]/2;
    ctx.fillStyle = colorMode === 0 && words[i+4] === 0x57c4ffff ? '#ffc36b' : '#' + hex(words[i+4]);
    ctx.fillRect(p[0]-r,p[1]-r,2*r,2*r);
  }
}

class PhysicsLab extends HTMLElement {
  async connectedCallback() {
    const find = selector => this.querySelector(selector);
    const button = key => find('[data-' + key + ']');
    const canvas = find('canvas'), scene = find('.lab-head select'), status = find('.loading');
    const colorSelect = find('[data-color]');
    const mini = this.classList.contains('mini');
    const fail = error => {
      status.hidden = false;
      status.textContent = 'Simulation stopped. Reload to retry.';
      console.error(error);
    };
    let api;
    try {
      const response = await fetch('/baryx/wasm/baryx_demo.wasm');
      if (!response.ok) throw Error(response.statusText);
      api = (await WebAssembly.instantiate(await response.arrayBuffer(), {})).instance.exports;
    } catch(error) {fail(error); return;}
    if (!this.isConnected) return;
    status.hidden = true;
    let id, yaw, pitch, distance, targetYaw, targetPitch, targetDistance, drag;
    let running = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    let visible = false, dirty = true, previous = 0, elapsed = 0, frame, saved;
    const digest = () => hex(api.get_digest_hi()) + hex(api.get_digest_lo());
    function play(on) {
      running = on;
      button('play').textContent = on ? 'Pause' : 'Play';
      elapsed = 0;
    }
    function command(ok) {
      dirty = true;
      if (!ok) {play(false); find('output').textContent = 'Command rejected. Reset to restart.';}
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
      button('spawn').textContent = view?.action ?? (id === 5 ? 'Perturb' : 'Spawn');
      find('output').textContent = 'No saved tick';
      const hint = view?.hint ?? (id === 2 ? 'Click to add a shape · Scroll to zoom' : 'Drag to orbit · Scroll to zoom · Click to launch');
      find('.hint').textContent = hint;
      canvas.setAttribute('aria-label', 'Live physics simulation. ' + hint);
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
    button('step').onclick = () => {play(false);command(api.step_scene());};
    button('reset').onclick = () => reset(false);
    button('spawn').onclick = () => command(api.spawn_object(0,0));
    button('pose').onclick = () => command(api.toggle_pose());
    button('capture').onclick = () => {
      if (!command(api.capture_snapshot())) return;
      saved = digest();
      button('restore').disabled = false;
      find('output').textContent = 'Tick ' + api.get_tick() + ' · ' + saved;
    };
    button('restore').onclick = () => {
      play(false);
      if (command(api.restore_snapshot())) find('output').textContent =
        (saved === digest() ? 'Matched ' : 'Mismatch with ') + saved;
    };
    const layers = [...this.querySelectorAll('input[type="checkbox"]')];
    for (const layer of layers) layer.onchange = () => {dirty = true;};
    if (colorSelect) colorSelect.onchange = () => {dirty = true;};
    canvas.onpointerdown = e => {
      if (!e.isPrimary) return;
      canvas.setPointerCapture(e.pointerId);
      drag = {x:e.clientX,y:e.clientY,yaw,pitch,moved:false};
    };
    canvas.onpointermove = e => {
      if (!e.isPrimary || !drag) return;
      const x = e.clientX-drag.x, y = e.clientY-drag.y;
      drag.moved ||= Math.hypot(x,y)>4;
      if (drag.moved && id!==2) {
        targetYaw = drag.yaw - x*0.009;
        targetPitch = Math.max(-0.2,Math.min(1.35,drag.pitch+y*0.008));
      }
    };
    canvas.onpointercancel = () => {drag = null;};
    canvas.onpointerup = e => {
      if (!drag || !e.isPrimary) return;
      if (!drag.moved) {
        const b = canvas.getBoundingClientRect(), f = Math.min(b.width,b.height)*1.15;
        const action = id === 11 && e.shiftKey ? api.excavate : api.spawn_object;
        command(action((e.clientX-b.left-b.width/2)/f,(b.top+b.height/2-e.clientY)/f));
      }
      drag = null;
    };
    canvas.onwheel = e => {
      if (mini) return;
      e.preventDefault();
      targetDistance = Math.min(distances[id]*3, Math.max(distances[id]*0.35,targetDistance*Math.exp(e.deltaY*0.001)));
    };
    reset();
    const observer = new IntersectionObserver(entries => {visible = entries[0].isIntersecting;});
    observer.observe(canvas);
    const resize = new ResizeObserver(() => {dirty = true;});
    resize.observe(canvas);
    function animate(time) {
      const dt = Math.min(0.067,(time-previous)/1000);
      previous = time;
      if (visible && !document.hidden) {
        if (running) {
          elapsed += dt;
          while (elapsed >= 1/60) {
            if (!command(api.step_scene())) break;
            elapsed -= 1/60;
          }
          if (mini && !drag) targetYaw += dt*0.11;
        }
        if (Math.abs(yaw-targetYaw)+Math.abs(pitch-targetPitch)+Math.abs(distance-targetDistance)>0.0001) {
          yaw += (targetYaw-yaw)*0.22;
          pitch += (targetPitch-pitch)*0.22;
          distance += (targetDistance-distance)*0.22;
          dirty = true;
        }
        if (dirty) {
          const layerBits = layers.reduce((v,l) => l.checked ? v | Number(l.value) : v,0);
          const colorBits = colorSelect ? ((colorSelect.selectedIndex & 3) << 9) : 0;
          const flags = layerBits | colorBits;
          paint(canvas,api,id,yaw,pitch,distance,flags);
          button('tick').textContent = api.get_tick();
          button('count').textContent = api.get_body_count();
          const awake = button('awake'), sleeping = button('sleeping');
          const islands = button('islands'), contacts = button('contacts');
          if (awake) awake.textContent = api.get_awake_count();
          if (sleeping) sleeping.textContent = api.get_sleeping_count();
          if (islands) islands.textContent = api.get_island_count();
          if (contacts) contacts.textContent = api.get_contact_count();
          button('digest').textContent = digest();
          button('pose').textContent = api.pose_active() ? 'Disable motors' : 'Enable motors';
          dirty = false;
        }
      }
      frame = requestAnimationFrame(run);
    }
    function run(time) {try {animate(time);} catch(error) {fail(error);}}
    frame = requestAnimationFrame(run);
    this.dispose = () => {cancelAnimationFrame(frame);observer.disconnect();resize.disconnect();};
  }
  disconnectedCallback() {this.dispose?.();}
}
customElements.define('physics-lab', PhysicsLab);
