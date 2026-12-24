// VisionFlow dashboard. Plain ES module: no build step and no third-party code.
// Names come from users, so they only ever reach the page through textContent.

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

// Fixed assignment, matching rendering/annotator.py. Order validated for colour-blind separation.
const CLASS_COLORS = {
  person: '#08a8d6', car: '#d98606', motorcycle: '#8b5cf6',
  bicycle: '#65a33d', bus: '#ec4899', truck: '#4f7af0',
};
const CYAN = '#22d3ee', EMERALD = '#34d399', AMBER = '#fbbf24', MUTED = '#94a0b3', GRID = '#1f2937';
const WINDOW_MS = 60_000;

// ---------------------------------------------------------------- helpers

let toastTimer;
function toast(message, info = false) {
  const node = $('toast');
  node.textContent = message;
  node.classList.toggle('info', info);
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, info ? 2500 : 6000);
}

async function api(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error('The server is not reachable.');
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${response.status})`);
  }
  return data;
}

function duration(seconds) {
  const s = Math.floor(seconds);
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(Math.floor(s / 3600))}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}`;
}

/** A WebSocket that reconnects with backoff, and disconnects while `paused()` is true. */
class Channel {
  constructor(path, { binary = false, onMessage, onState = () => {}, paused = () => false }) {
    Object.assign(this, { path, binary, onMessage, onState, paused, delay: 500 });
    this.open();
  }
  open() {
    clearTimeout(this.timer);
    if (this.socket || this.paused()) return;
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${scheme}://${location.host}${this.path}`);
    if (this.binary) socket.binaryType = 'blob';
    socket.onopen = () => { this.delay = 500; this.onState(true); };
    socket.onmessage = (event) => this.onMessage(event.data);
    socket.onclose = () => {
      if (this.socket !== socket) return;
      this.socket = null;
      this.onState(false);
      if (!this.paused()) {
        this.timer = setTimeout(() => this.open(), this.delay);
        this.delay = Math.min(this.delay * 2, 8000);
      }
    };
    this.socket = socket;
  }
  sync() {
    if (this.paused()) this.socket?.close();
    else this.open();
  }
}

// ---------------------------------------------------------------- rolling chart

const tooltip = $('tooltip');

class RollingChart {
  /** series: [{ key, label, color }]. Points: { t, <key>: number }. */
  constructor(container, series, { unit = '', digits = 1, step = false, compact = false, minMax = 1 } = {}) {
    Object.assign(this, { series, unit, digits, step, compact, minMax, points: [], hover: null });
    if (series.length > 1) {
      const legend = el('div', { className: 'legend' });
      for (const s of series) {
        const key = el('i');
        key.style.background = s.color;
        legend.append(el('span', {}, key, s.label));
      }
      container.before(legend);
    }
    this.canvas = el('canvas');
    container.append(this.canvas);
    this.canvas.addEventListener('pointermove', (e) => { this.hover = e; this.draw(); });
    this.canvas.addEventListener('pointerleave', () => { this.hover = null; tooltip.hidden = true; this.draw(); });
    this.resizer = new ResizeObserver(() => this.draw());
    this.resizer.observe(container);
  }
  push(point) {
    this.points.push(point);
    const oldest = point.t - WINDOW_MS - 1000;
    while (this.points.length && this.points[0].t < oldest) this.points.shift();
    this.draw();
  }
  clear() { this.points = []; this.draw(); }
  destroy() { this.resizer.disconnect(); if (this.hover) tooltip.hidden = true; }

  draw() {
    const { canvas, points } = this;
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const peak = Math.max(this.minMax, ...points.flatMap((p) => this.series.map((s) => p[s.key] ?? 0)));
    const max = niceCeil(peak * 1.05);
    const left = this.compact ? 20 : 34, right = w - 4, top = 7, bottom = h - (this.compact ? 5 : 8);
    const now = points.length ? points[points.length - 1].t : 0;
    const x = (t) => right - ((now - t) / WINDOW_MS) * (right - left);
    const y = (v) => bottom - (v / max) * (bottom - top);

    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 1;
    for (const tick of this.compact ? [0, max] : [0, max / 2, max]) {
      const ty = Math.round(y(tick)) + 0.5;
      ctx.strokeStyle = GRID;
      ctx.beginPath(); ctx.moveTo(left, ty); ctx.lineTo(right, ty); ctx.stroke();
      ctx.fillStyle = MUTED;
      ctx.fillText(String(+tick.toFixed(1)), left - 6, ty);
    }

    ctx.save();
    ctx.beginPath(); ctx.rect(left, 0, right - left + 2, h); ctx.clip();
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    for (const s of this.series) {
      ctx.strokeStyle = s.color;
      ctx.beginPath();
      let last = null;
      for (const p of points) {
        if (p[s.key] == null) { last = null; continue; }
        const px = x(p.t), py = y(p[s.key]);
        if (!last || p.t - last.t > 2500) ctx.moveTo(px, py); // leave a visible gap where data is missing
        else {
          if (this.step) ctx.lineTo(px, y(last[s.key]));
          ctx.lineTo(px, py);
        }
        last = p;
      }
      ctx.stroke();
    }
    ctx.restore();
    if (this.hover && points.length) this.drawHover(ctx, x, y, top, bottom, now);
  }

  drawHover(ctx, x, y, top, bottom, now) {
    const px = this.hover.clientX - this.canvas.getBoundingClientRect().left;
    const p = this.points.reduce((a, b) => (Math.abs(x(b.t) - px) < Math.abs(x(a.t) - px) ? b : a));
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x(p.t), top); ctx.lineTo(x(p.t), bottom); ctx.stroke();
    tooltip.replaceChildren(el('div', { textContent: `${Math.round((now - p.t) / 1000)} s ago` }));
    for (const s of this.series) {
      if (p[s.key] == null) continue;
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x(p.t), y(p[s.key]), 4, 0, 7); ctx.fill();
      const key = el('i');
      key.style.background = s.color;
      tooltip.append(el('div', {}, key, el('b', { textContent: p[s.key].toFixed(this.digits) + this.unit }), s.label));
    }
    tooltip.hidden = false;
    const box = tooltip.getBoundingClientRect();
    tooltip.style.left = `${Math.min(this.hover.clientX + 14, innerWidth - box.width - 8)}px`;
    tooltip.style.top = `${Math.max(this.hover.clientY - box.height - 10, 8)}px`;
  }
}

function niceCeil(value) {
  const base = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 4, 5, 10].map((m) => m * base).find((c) => c >= value);
}

const fpsChart = new RollingChart($('chart-fps'), [
  { key: 'fps', label: 'processed', color: CYAN },
  { key: 'source', label: 'source', color: '#64748b' },
], { minMax: 10 });
const latencyChart = new RollingChart($('chart-latency'), [
  { key: 'p50', label: 'p50', color: EMERALD },
  { key: 'p95', label: 'p95', color: AMBER },
], { unit: ' ms', minMax: 20 });

// ---------------------------------------------------------------- video

const video = $('video'), draft = $('draft'), stage = $('stage'), stageMessage = $('stage-message');
const videoCtx = video.getContext('2d', { alpha: false });
let decoding = false, nextBlob = null, hasFrame = false;

async function showFrame(blob) {
  nextBlob = blob; // while one frame decodes, only the newest waiting one is kept
  if (decoding) return;
  decoding = true;
  while (nextBlob) {
    const current = nextBlob;
    nextBlob = null;
    try {
      const bitmap = await createImageBitmap(current);
      if (video.width !== bitmap.width || video.height !== bitmap.height) {
        video.width = bitmap.width;
        video.height = bitmap.height;
        stage.style.aspectRatio = `${bitmap.width} / ${bitmap.height}`;
      }
      videoCtx.drawImage(bitmap, 0, 0);
      bitmap.close();
      hasFrame = true;
    } catch { /* a damaged frame is simply replaced by the next one */ }
  }
  decoding = false;
}

const videoChannel = new Channel('/ws/video', {
  binary: true,
  onMessage: showFrame,
  paused: () => document.hidden, // the server skips rendering when nobody is watching
});
document.addEventListener('visibilitychange', () => {
  videoChannel.sync();
  if (!document.hidden) loadConfig().catch(() => {});
});

// ---------------------------------------------------------------- telemetry

let connected = false, uptimeBase = null, lastEventId = 0;
const setText = (id, value) => { const n = $(id); if (n.textContent !== value) n.textContent = value; };

function setStatus(kind, text) {
  $('status-dot').className = `dot ${kind}`;
  setText('status-text', text);
}

function showStageMessage(text) {
  stageMessage.hidden = !text;
  if (text) stageMessage.textContent = text;
}

async function refreshHealth() {
  const health = await api('GET', '/api/health');
  uptimeBase = Date.now() - health.uptime_s * 1000;
  if (health.status === 'error') {
    setStatus('bad', 'Pipeline stopped');
    showStageMessage(health.error);
  } else if (health.source_state === 'reconnecting') {
    showStageMessage(`Reconnecting to the source… ${health.error ?? ''}`);
  }
}

function onTelemetry(raw) {
  const t = JSON.parse(raw);
  const now = Date.now();
  if (t.status === 'running') {
    const states = {
      running: ['ok', 'Live'], connecting: ['', 'Connecting to source'],
      reconnecting: ['', 'Reconnecting to source'], ended: ['', 'Source ended'], stopped: ['', 'Source stopped'],
    };
    setStatus(...states[t.source_state]);
    if (t.source_state === 'running') showStageMessage(hasFrame ? '' : 'Waiting for the first frame…');
    else if (t.source_state === 'connecting') showStageMessage('Connecting to the source…');
    else if (t.source_state === 'ended') showStageMessage('The video has ended.');
  } else if (t.status === 'starting') {
    setStatus('', 'Loading model');
    showStageMessage('Loading the detection model…');
  }

  setText('fact-source', t.source);
  $('fact-source').title = t.source;
  setText('fact-device', `${t.device.toUpperCase()} · ${t.backend}`);
  if (uptimeBase) setText('fact-uptime', duration((now - uptimeBase) / 1000));

  const e2e = t.latency_ms.end_to_end;
  setText('kpi-fps', t.fps.toFixed(1));
  setText('kpi-fps-note', `source ${t.source_fps.toFixed(0)} · ${t.frames_dropped} dropped`);
  setText('kpi-latency', e2e ? e2e.p95.toFixed(0) : '–');
  setText('kpi-latency-note', e2e ? `p50 ${e2e.p50.toFixed(0)} · p99 ${e2e.p99.toFixed(0)}` : '\u00a0');
  setText('kpi-tracks', String(t.active_tracks));
  const unique = Object.values(t.unique_by_class).reduce((a, b) => a + b, 0);
  setText('kpi-tracks-note', `${unique} seen in total`);
  const sum = (key) => t.lines.reduce((a, line) => a + line[key], 0);
  setText('kpi-crossings', String(sum('total')));
  setText('kpi-crossings-note', `${sum('in')} in · ${sum('out')} out`);
  setText('kpi-cpu', t.cpu_percent.toFixed(0));
  setText('kpi-cpu-note', `whole system ${t.system_cpu_percent.toFixed(0)} %`);
  if (t.gpu) {
    setText('kpi-memory-title', 'GPU memory');
    setText('kpi-memory', t.gpu.vram_mb.toFixed(0));
    setText('kpi-memory-note', t.gpu.util_percent == null ? `RAM ${t.ram_mb.toFixed(0)} MB` : `GPU load ${t.gpu.util_percent} %`);
  } else {
    setText('kpi-memory', t.ram_mb.toFixed(0));
    setText('kpi-memory-note', `${t.viewers} viewer${t.viewers === 1 ? '' : 's'}`);
  }

  fpsChart.push({ t: now, fps: t.fps, source: t.source_fps });
  latencyChart.push({ t: now, p50: e2e?.p50, p95: e2e?.p95 });
  renderClasses(t.unique_by_class, t.active_by_class);
  renderLines(t.lines);
  renderZones(t.zones);
  renderStages(t.latency_ms);
  renderEvents(t.recent_events);
}

new Channel('/ws/metrics', {
  onMessage: onTelemetry,
  onState: (open) => {
    connected = open;
    if (open) {
      // Event ids restart with the server, so start the feed afresh.
      lastEventId = 0;
      $('feed').replaceChildren();
      Promise.all([refreshHealth(), loadConfig()]).catch((error) => toast(error.message));
    } else {
      hasFrame = false;
      setStatus('bad', 'Disconnected');
      showStageMessage('Connection lost. Reconnecting…');
    }
  },
});
setInterval(() => { if (connected) refreshHealth().catch(() => {}); }, 3000);

// ---------------------------------------------------------------- breakdown and tables

const classRows = new Map();
for (const [name, color] of Object.entries(CLASS_COLORS)) {
  const bar = el('div', { className: 'bar' });
  bar.style.background = color;
  const total = el('b'), active = el('span');
  $('class-bars').append(el('li', {}, el('span', { textContent: name }), bar, el('span', {}, total, active)));
  classRows.set(name, { bar, total, active });
}

function renderClasses(unique, active) {
  const max = Math.max(1, ...Object.values(unique));
  for (const [name, row] of classRows) {
    const count = unique[name] ?? 0;
    row.bar.style.width = `${(count / max) * 100}%`;
    row.bar.style.visibility = count ? 'visible' : 'hidden';
    row.total.textContent = String(count);
    row.active.textContent = ` ·${String(active[name] ?? 0).padStart(3)}`;
  }
}

function removeButton(kind, id, name) {
  const button = el('button', { type: 'button', className: 'remove', textContent: '×', title: `Delete ${name}` });
  button.setAttribute('aria-label', `Delete ${name}`);
  button.onclick = async () => {
    button.disabled = true;
    try {
      await api('DELETE', `/api/${kind}/${encodeURIComponent(id)}`);
      toast(`Deleted ${name}`, true);
    } catch (error) {
      button.disabled = false;
      toast(error.message);
    }
  };
  return button;
}

/** Keep one DOM row per item, so 5 Hz updates never steal focus or swallow a click. */
function reconcile(rows, items, create, destroy = () => {}) {
  const ids = new Set(items.map((item) => item.id));
  for (const [id, row] of rows) {
    if (!ids.has(id)) { destroy(row); row.node.remove(); rows.delete(id); }
  }
  for (const item of items) {
    if (!rows.has(item.id)) rows.set(item.id, create(item));
    rows.get(item.id).update(item);
  }
}

const lineRows = new Map(), zoneRows = new Map();
const emptyLines = el('tr', {}, el('td', { colSpan: 5, className: 'empty', textContent: 'No lines yet. Use “Draw line” above the video.' }));
const emptyZones = el('p', { className: 'empty', textContent: 'No zones yet. Use “Draw zone” above the video.' });

function renderLines(lines) {
  reconcile(lineRows, lines, (line) => {
    const cells = ['in', 'out', 'total'].map((key) => [key, el('td', { className: 'num' })]);
    const node = el('tr', {}, el('td', { className: 'name', textContent: line.name, title: line.name }),
      ...cells.map(([, cell]) => cell), el('td', {}, removeButton('lines', line.id, line.name)));
    $('lines-body').append(node);
    return { node, update: (l) => cells.forEach(([key, cell]) => { cell.textContent = String(l[key]); }) };
  });
  if (lines.length) emptyLines.remove(); else $('lines-body').append(emptyLines);
}

function renderZones(zones) {
  reconcile(zoneRows, zones, (zone) => {
    const stat = (label, className = '') => {
      const value = el('b');
      return { value, node: el('div', { className: `stat ${className}` }, value, label) };
    };
    const occupancy = stat('inside', 'occupancy'), peak = stat('peak'), avg = stat('avg'), p95 = stat('p95'), max = stat('max');
    const holder = el('div', { className: 'chart' });
    const node = el('div', { className: 'zone' }, el('div', { className: 'title', textContent: zone.name, title: zone.name }),
      occupancy.node, holder, peak.node, avg.node, p95.node, max.node, removeButton('zones', zone.id, zone.name));
    $('zones').append(node);
    const chart = new RollingChart(holder, [{ key: 'n', label: 'inside', color: EMERALD }],
      { digits: 0, step: true, compact: true, minMax: 1.9 });
    return {
      node, chart,
      update: (z) => {
        occupancy.value.textContent = String(z.occupancy);
        peak.value.textContent = String(z.peak_occupancy);
        avg.value.textContent = z.avg_dwell_s.toFixed(1);
        p95.value.textContent = z.p95_dwell_s.toFixed(1);
        max.value.textContent = z.max_dwell_s.toFixed(1);
        chart.push({ t: Date.now(), n: z.occupancy });
      },
    };
  }, (row) => row.chart.destroy());
  if (zones.length) emptyZones.remove(); else $('zones').append(emptyZones);
}

const STAGES = { detect: 'Detection', track: 'Tracking', analytics: 'Analytics', render: 'Rendering', encode: 'JPEG encoding', end_to_end: 'End to end' };
const stageRows = Object.entries(STAGES).map(([key, label]) => {
  const cells = ['p50', 'p95', 'p99'].map((p) => [p, el('td', { className: 'num', textContent: '–' })]);
  $('stages-body').append(el('tr', {}, el('td', { textContent: label }), ...cells.map(([, cell]) => cell)));
  return { key, cells };
});
function renderStages(latency) {
  for (const { key, cells } of stageRows) {
    for (const [p, cell] of cells) cell.textContent = latency[key] ? latency[key][p].toFixed(1) : '–';
  }
}

// ---------------------------------------------------------------- event feed

const feed = $('feed');
const FEED_GROUP = { crossing: 'crossing', enter: 'zone', exit: 'zone', alert: 'alert' };

function renderEvents(events) {
  for (const event of events) {
    if (event.id <= lastEventId) continue;
    lastEventId = event.id;
    const text = el('span');
    if (event.type === 'crossing') {
      text.append(el('span', { className: `tag ${event.direction.toLowerCase()}`, textContent: event.direction }));
    } else if (event.type === 'alert') {
      text.append(el('span', { className: 'tag alert', textContent: '⚠ Alert' }));
    }
    text.append(event.message);
    const time = new Date(event.wall_time * 1000).toLocaleTimeString([], { hour12: false });
    const item = el('li', {}, el('time', { textContent: time }), text);
    item.dataset.group = FEED_GROUP[event.type];
    feed.prepend(item);
  }
  while (feed.childElementCount > 300) feed.lastElementChild.remove();
  filterFeed();
}

function filterFeed() {
  const wanted = $('feed-filter').value;
  let visible = 0;
  for (const item of feed.children) {
    item.hidden = wanted !== 'all' && item.dataset.group !== wanted;
    if (!item.hidden) visible += 1;
  }
  $('feed-empty').hidden = visible > 0;
}
$('feed-filter').onchange = filterFeed;

// ---------------------------------------------------------------- settings

const SLIDERS = [
  { key: 'confidence', label: 'Confidence threshold', min: 0.15, max: 0.9, step: 0.05, digits: 2 },
  { key: 'iou', label: 'NMS overlap (IoU)', min: 0.1, max: 0.95, step: 0.05, digits: 2 },
  { key: 'heatmap_opacity', label: 'Heatmap opacity', min: 0, max: 1, step: 0.05, digits: 2 },
  { key: 'trail_length', label: 'Trail length', min: 2, max: 120, step: 1, digits: 0, unit: ' frames' },
  { key: 'jpeg_quality', label: 'Stream quality', min: 20, max: 100, step: 5, digits: 0 },
  { key: 'alert_occupancy', label: 'Alert above occupancy', min: 0, max: 30, step: 1, digits: 0 },
  { key: 'alert_dwell_s', label: 'Alert above dwell', min: 1, max: 120, step: 1, digits: 0, unit: ' s' },
];
const OVERLAYS = { boxes: 'Boxes', ids: 'IDs', trails: 'Trails', heatmap: 'Heatmap', lines: 'Lines', zones: 'Zones', hud: 'FPS HUD' };

let runtime = null, pending = {}, patchTimer;
const settingViews = [];

function patchConfig(change, delay = 0) {
  pending = { ...pending, ...change, ...(change.overlays && { overlays: { ...pending.overlays, ...change.overlays } }) };
  clearTimeout(patchTimer);
  patchTimer = setTimeout(async () => {
    const body = pending;
    pending = {};
    try {
      runtime = (await api('PATCH', '/api/config', body)).runtime;
    } catch (error) {
      toast(error.message);
    }
    if (!Object.keys(pending).length) showSettings(); // reflects what the server accepted
  }, delay);
}

async function loadConfig() {
  runtime = (await api('GET', '/api/config')).runtime;
  showSettings();
}
function showSettings() {
  if (runtime) for (const update of settingViews) update(runtime);
}

for (const spec of SLIDERS) {
  const output = el('output');
  const input = el('input', { type: 'range', id: `slider-${spec.key}`, min: spec.min, max: spec.max, step: spec.step });
  const label = el('label', { textContent: spec.label, htmlFor: input.id });
  const show = () => { output.textContent = Number(input.value).toFixed(spec.digits) + (spec.unit ?? ''); };
  input.oninput = () => { show(); patchConfig({ [spec.key]: Number(input.value) }, 200); };
  $('sliders').append(el('div', { className: 'field' }, el('div', { className: 'slider-head' }, label, output), input));
  settingViews.push((config) => { input.value = config[spec.key]; show(); });
}

$('colormap').onchange = (event) => patchConfig({ heatmap_colormap: event.target.value });
settingViews.push((config) => { $('colormap').value = config.heatmap_colormap; });

function toggleChip(container, label, color, onClick) {
  const button = el('button', { type: 'button' });
  if (color) {
    const swatch = el('i');
    swatch.style.background = color;
    button.append(swatch);
  }
  button.append(label);
  button.setAttribute('aria-pressed', 'false');
  button.onclick = () => runtime && onClick(button.getAttribute('aria-pressed') !== 'true', button);
  container.append(button);
  return button;
}

for (const [key, label] of Object.entries(OVERLAYS)) {
  const button = toggleChip($('overlay-toggles'), label, null, (on) => {
    button.setAttribute('aria-pressed', on);
    patchConfig({ overlays: { [key]: on } });
  });
  settingViews.push((config) => button.setAttribute('aria-pressed', config.overlays[key]));
}

const classButtons = {};
for (const [name, color] of Object.entries(CLASS_COLORS)) {
  classButtons[name] = toggleChip($('class-toggles'), name, color, (on, button) => {
    button.setAttribute('aria-pressed', on);
    const classes = Object.keys(classButtons).filter((c) => classButtons[c].getAttribute('aria-pressed') === 'true');
    if (!classes.length) {
      button.setAttribute('aria-pressed', 'true');
      toast('At least one class must stay selected.');
      return;
    }
    patchConfig({ classes });
  });
  settingViews.push((config) => classButtons[name].setAttribute('aria-pressed', config.classes.includes(name)));
}

// ---------------------------------------------------------------- source, reset

const SOURCE_FIELDS = {
  file: { label: 'Path on the server', placeholder: 'samples/sample.mp4', value: '' },
  webcam: { label: 'Webcam index', placeholder: '0', value: '0' },
  stream: { label: 'Stream URL', placeholder: 'rtsp://192.168.1.20:554/stream', value: '' },
};
$('source-kind').onchange = () => {
  const field = SOURCE_FIELDS[$('source-kind').value];
  $('source-uri-row').hidden = !field;
  $('source-uri').required = Boolean(field);
  if (field) {
    $('source-uri-label').textContent = field.label;
    $('source-uri').placeholder = field.placeholder;
    $('source-uri').value = field.value;
  }
};
$('source-form').onsubmit = async (event) => {
  event.preventDefault();
  const kind = $('source-kind').value, button = $('source-submit');
  button.disabled = true;
  button.textContent = 'Switching…';
  try {
    await api('POST', '/api/source', { uri: kind === 'synthetic' ? 'synthetic' : $('source-uri').value.trim() });
    clearHistory();
    hasFrame = false;
    toast('Source switched', true);
  } catch (error) {
    toast(error.message);
  }
  button.disabled = false;
  button.textContent = 'Switch source';
};

function clearHistory() {
  feed.replaceChildren();
  filterFeed();
  fpsChart.clear();
  latencyChart.clear();
  for (const row of zoneRows.values()) row.chart.clear();
}
$('reset').onclick = async () => {
  try {
    await api('POST', '/api/reset');
    clearHistory();
    toast('Counters, dwell times and heatmap were reset', true);
  } catch (error) {
    toast(error.message);
  }
};

// ---------------------------------------------------------------- drawing lines and zones

const drawing = { mode: null, points: [], cursor: null, done: false };
const drawForm = $('draw-form'), drawHint = $('draw-hint');

function startDrawing(mode) {
  if (drawing.mode === mode) { stopDrawing(); return; }
  Object.assign(drawing, { mode, points: [], cursor: null, done: false });
  stage.classList.add('drawing');
  $('draw-line').setAttribute('aria-pressed', mode === 'line');
  $('draw-zone').setAttribute('aria-pressed', mode === 'zone');
  drawForm.hidden = true;
  drawHint.hidden = false;
  updateDraft();
}

function stopDrawing() {
  Object.assign(drawing, { mode: null, points: [], cursor: null, done: false });
  stage.classList.remove('drawing');
  $('draw-line').setAttribute('aria-pressed', 'false');
  $('draw-zone').setAttribute('aria-pressed', 'false');
  drawForm.hidden = true;
  drawHint.hidden = true;
  updateDraft();
}

function finishShape() {
  drawing.done = true;
  drawing.cursor = null;
  drawHint.hidden = true;
  drawForm.hidden = false;
  $('draw-flip').hidden = drawing.mode !== 'line';
  $('draw-form-label').textContent = drawing.mode === 'line' ? 'Line name' : 'Zone name';
  $('draw-name').value = '';
  $('draw-name').focus({ preventScroll: true });
  updateDraft();
}

function pointFrom(event) {
  const box = draft.getBoundingClientRect();
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
}
function pixelDistance(a, b) {
  const box = draft.getBoundingClientRect();
  return Math.hypot((a[0] - b[0]) * box.width, (a[1] - b[1]) * box.height);
}

draft.addEventListener('pointermove', (event) => {
  if (!drawing.mode || drawing.done) return;
  drawing.cursor = pointFrom(event);
  updateDraft();
});
draft.addEventListener('pointerdown', (event) => {
  if (!drawing.mode || drawing.done || event.button !== 0) return;
  event.preventDefault();
  const point = pointFrom(event), { points } = drawing;
  if (drawing.mode === 'zone' && points.length >= 3 && pixelDistance(point, points[0]) < 14) { finishShape(); return; }
  if (points.length && pixelDistance(point, points[points.length - 1]) < 5) return; // second half of a double-click
  points.push(point);
  if (drawing.mode === 'line' && points.length === 2) finishShape();
  else updateDraft();
});
draft.addEventListener('dblclick', () => {
  if (drawing.mode === 'zone' && !drawing.done && drawing.points.length >= 3) finishShape();
});
document.addEventListener('keydown', (event) => {
  if (!drawing.mode) return;
  if (event.key === 'Escape') stopDrawing();
  else if (event.key === 'Enter' && drawing.mode === 'zone' && !drawing.done && drawing.points.length >= 3) {
    event.preventDefault();
    finishShape();
  }
});

function updateDraft() {
  const { mode, points, cursor, done } = drawing;
  if (mode === 'line') drawHint.textContent = points.length ? 'Click the end point' : 'Click the start point. Esc cancels';
  if (mode === 'zone') {
    drawHint.textContent = points.length < 3 ? `Click the corners (${points.length} of at least 3). Esc cancels`
      : 'Click the first corner, double-click or press Enter to finish';
  }
  const w = draft.clientWidth, h = draft.clientHeight, dpr = devicePixelRatio || 1;
  draft.width = w * dpr;
  draft.height = h * dpr;
  if (!points.length) return;
  const ctx = draft.getContext('2d');
  ctx.scale(dpr, dpr);
  const path = [...points, ...(cursor && !done ? [cursor] : [])].map(([x, y]) => [x * w, y * h]);
  const color = mode === 'line' ? CYAN : EMERALD;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash(done ? [] : [7, 5]);
  ctx.beginPath();
  path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  if (mode === 'zone' && path.length > 2) {
    ctx.closePath();
    ctx.globalAlpha = 0.18;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  ctx.stroke();
  ctx.setLineDash([]);
  for (const [x, y] of points) { ctx.beginPath(); ctx.arc(x * w, y * h, 5, 0, 7); ctx.fill(); }
  if (mode === 'line' && path.length === 2) {
    // Arrow towards the IN side: the right-hand side of start -> end.
    const [[ax, ay], [bx, by]] = path;
    const length = Math.hypot(bx - ax, by - ay) || 1;
    const nx = -(by - ay) / length, ny = (bx - ax) / length;
    const mx = (ax + bx) / 2, my = (ay + by) / 2, tx = mx + nx * 34, ty = my + ny * 34;
    ctx.beginPath();
    ctx.moveTo(mx, my); ctx.lineTo(tx, ty);
    ctx.moveTo(tx - nx * 9 - ny * 6, ty - ny * 9 + nx * 6); ctx.lineTo(tx, ty);
    ctx.lineTo(tx - nx * 9 + ny * 6, ty - ny * 9 - nx * 6);
    ctx.stroke();
    ctx.font = '600 13px ui-monospace, monospace';
    ctx.fillText('IN', tx + nx * 14 - 8, ty + ny * 14 + 4);
  }
}
new ResizeObserver(updateDraft).observe(stage);

$('draw-line').onclick = () => startDrawing('line');
$('draw-zone').onclick = () => startDrawing('zone');
$('draw-cancel').onclick = stopDrawing;
$('draw-flip').onclick = () => { drawing.points.reverse(); updateDraft(); };
drawForm.onsubmit = async (event) => {
  event.preventDefault();
  const name = $('draw-name').value.trim();
  const points = drawing.points.map(([x, y]) => [+x.toFixed(4), +y.toFixed(4)]);
  try {
    if (drawing.mode === 'line') await api('POST', '/api/lines', { name, start: points[0], end: points[1] });
    else await api('POST', '/api/zones', { name, polygon: points });
    toast(`Saved ${name}`, true);
    stopDrawing();
  } catch (error) {
    toast(error.message);
  }
};
