import { fitCanvas, reducedMotion } from './dom.js';
import { classColor, geometry, hover, hovered, objectName, same, select, selection, view } from './store.js';

const PAINT = '#f7f8f5', INK = '#23272b', YELLOW = '#f2b705', RED = '#d6402b';
const CASING = 'rgb(35 39 43 / 0.75)';
const TRAIL_MS = 1500, FLASH_MS = 450, REACH = 9;
const FONT = '600 13px Overpass, sans-serif', SMALL = '600 12px Overpass, sans-serif';

/** Everything drawn on top of the video: sharp at any size, and different for every viewer. */
export class Overlay {
  constructor(canvas, heatmap) {
    Object.assign(this, { canvas, heatmap, header: null, trails: new Map(), places: new Map(), counts: new Map(), flashes: new Map() });
    this.pointer = null;
    this.enabled = true; // off while something else, such as drawing a shape, owns the pointer
    canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType === 'touch') return;
      this.pointer = [event.offsetX, event.offsetY];
      this.request();
    });
    canvas.addEventListener('pointerleave', () => { this.pointer = null; hover(null); this.request(); });
    canvas.addEventListener('click', (event) => {
      if (this.enabled) select(this.hit(event.offsetX, event.offsetY));
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
    for (const signal of [view, selection, hovered, geometry]) signal.on(() => this.request());
  }

  request() {
    this.pending ??= requestAnimationFrame(() => { this.pending = null; this.draw(); });
  }

  /** Take over a new frame. Call it right after that frame was painted. */
  show(header) {
    if (this.header && header.epoch !== this.header.epoch) this.trails.clear();
    this.header = header;
    this.follow(header);
    this.draw();
  }

  clear() {
    this.header = null;
    this.trails.clear();
    this.counts.clear();
    this.draw();
  }

  follow({ t, tracks, lines }) {
    for (const track of tracks) {
      const [x1, , x2, y2] = track.box;
      if (!this.trails.has(track.id)) this.trails.set(track.id, []);
      this.trails.get(track.id).push([t, (x1 + x2) / 2, y2]);
    }
    for (const [id, points] of this.trails) {
      while (points.length && t - points[0][0] > TRAIL_MS) points.shift();
      if (!points.length) { this.trails.delete(id); this.places.delete(id); }
    }
    for (const [id, counts] of Object.entries(lines)) {
      const total = counts[0] + counts[1], before = this.counts.get(id);
      if (before !== undefined && total > before) this.flashes.set(id, performance.now());
      this.counts.set(id, total);
    }
  }

  // -------------------------------------------------------------- finding what is under the pointer

  hit(x, y) {
    if (!this.header) return null;
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const inside = this.header.tracks
      .filter(({ box: [x1, y1, x2, y2] }) => x >= x1 * w - 3 && x <= x2 * w + 3 && y >= y1 * h - 3 && y <= y2 * h + 3)
      .sort((a, b) => area(a.box) - area(b.box)); // the smallest one is the hardest to reach otherwise
    if (view.value.lines) {
      for (const line of geometry.value.lines) {
        if (segmentDistance([x, y], scale(line.start, w, h), scale(line.end, w, h)) < REACH) return { kind: 'line', id: line.id };
      }
    }
    for (const { rect, item } of this.nameplates ?? []) {
      if (x >= rect.x && x <= rect.x + rect.w && y >= rect.y && y <= rect.y + rect.h) return item;
    }
    if (inside.length) return { kind: 'track', id: inside[0].id };
    if (view.value.zones) {
      const zone = geometry.value.zones.find((z) => pointInPolygon([x / w, y / h], z.polygon));
      if (zone) return { kind: 'zone', id: zone.id };
    }
    return null;
  }

  // -------------------------------------------------------------- drawing

  draw() {
    const fit = fitCanvas(this.canvas);
    if (!fit) return;
    const { ctx, width: w, height: h } = fit;
    ctx.clearRect(0, 0, w, h);
    if (!this.header) return;
    if (this.pointer && this.enabled) {
      const item = this.hit(...this.pointer);
      hover(item);
      this.canvas.style.cursor = item ? 'pointer' : '';
    }
    const show = view.value, { tracks } = this.header;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (show.heatmap) this.heatmap.draw(ctx, w, h);
    if (show.zones) for (const zone of geometry.value.zones) this.zone(ctx, zone, w, h);
    if (show.trails) for (const track of tracks) this.trail(ctx, track, w, h);
    for (const track of tracks) {
      const active = this.state({ kind: 'track', id: track.id });
      if (show.boxes || active) this.box(ctx, track, active, w, h);
    }
    if (show.lines) for (const line of geometry.value.lines) this.line(ctx, line, w, h);
    this.labels(ctx, show, w, h);
  }

  /** 'selected', 'hovered' or null. */
  state(item) {
    if (same(selection.value, item)) return 'selected';
    return same(hovered.value, item) ? 'hovered' : null;
  }

  zone(ctx, zone, w, h) {
    const over = this.header.zones[zone.id]?.[1], state = this.state({ kind: 'zone', id: zone.id });
    const path = new Path2D();
    zone.polygon.forEach(([x, y], i) => (i ? path.lineTo(x * w, y * h) : path.moveTo(x * w, y * h)));
    path.closePath();
    ctx.fillStyle = over ? 'rgb(214 64 43 / 0.22)' : `rgb(247 248 245 / ${state ? 0.2 : 0.08})`;
    ctx.fill(path);
    if (over) hatch(ctx, path, w, h); // red is never the only sign
    ctx.setLineDash(over ? [] : [10, 7]);
    stroke(ctx, path, state === 'selected' ? YELLOW : over ? RED : PAINT, over || state ? 3 : 2);
    ctx.setLineDash([]);
  }

  line(ctx, line, w, h) {
    const a = scale(line.start, w, h), b = scale(line.end, w, h);
    const state = this.state({ kind: 'line', id: line.id });
    const path = new Path2D();
    path.moveTo(...a);
    path.lineTo(...b);
    const since = performance.now() - (this.flashes.get(line.id) ?? -Infinity);
    let width = state ? 5 : 3;
    if (since < FLASH_MS) {
      width += reducedMotion.matches ? 5 : 9 * (1 - since / FLASH_MS);
      this.request();
    }
    const color = state === 'selected' ? YELLOW : PAINT;
    stroke(ctx, path, color, width);
    // The arrowhead points to the IN side, which is on the right when looking from start to end.
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const u = [(b[0] - a[0]) / length, (b[1] - a[1]) / length], n = [-u[1], u[0]];
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const at = (along, out) => [m[0] + u[0] * along + n[0] * out, m[1] + u[1] * along + n[1] * out];
    const arrow = new Path2D();
    arrow.moveTo(...at(-8, 6));
    arrow.lineTo(...at(0, 15));
    arrow.lineTo(...at(8, 6));
    stroke(ctx, arrow, color, 3);
  }

  trail(ctx, track, w, h) {
    const points = this.trails.get(track.id);
    if (!points || points.length < 2) return;
    ctx.strokeStyle = classColor(track.class);
    ctx.lineWidth = 2.5;
    for (let i = 1; i < points.length; i += 1) {
      ctx.globalAlpha = 0.9 * (1 - (this.header.t - points[i][0]) / TRAIL_MS);
      ctx.beginPath();
      ctx.moveTo(points[i - 1][1] * w, points[i - 1][2] * h);
      ctx.lineTo(points[i][1] * w, points[i][2] * h);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  box(ctx, track, state, w, h) {
    const [x1, y1, x2, y2] = track.box, color = classColor(track.class);
    const path = new Path2D();
    path.rect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    if (state) {
      ctx.fillStyle = 'rgb(247 248 245 / 0.18)';
      ctx.fill(path);
    }
    stroke(ctx, path, state === 'selected' ? YELLOW : color, state ? 3 : 2);
  }

  // -------------------------------------------------------------- labels

  /**
   * Names of lines and zones are placed first and always shown. Objects follow, the selected one first and
   * then from front to back; each tries a few places and gives way if all are taken. An object keeps its
   * place while it can, so labels do not jump about.
   */
  labels(ctx, show, w, h) {
    const taken = [];
    const free = (r) => r.x >= 0 && r.y >= 0 && r.x + r.w <= w && r.y + r.h <= h && !taken.some((t) => overlap(t, r));
    const place = (options) => options.findIndex(free);
    const plates = [];

    ctx.font = FONT;
    ctx.textBaseline = 'middle';
    const { zones, lines } = geometry.value;
    for (const zone of show.zones ? zones : []) {
      const [count, over] = this.header.zones[zone.id] ?? [0, false];
      const text = `${zone.name}  ${count}${over ? '  over limit' : ''}`;
      const item = { kind: 'zone', id: zone.id }, size = { w: textWidth(ctx, text) + 16, h: 22 };
      const corners = [...zone.polygon].sort((p, q) => p[1] - q[1] || p[0] - q[0]);
      const options = corners.flatMap(([x, y]) => [[x * w, y * h - 11], [x * w - size.w, y * h - 11]])
        .map(([x, y]) => clamp({ x, y, ...size }, w, h));
      const rect = options[Math.max(place(options), 0)];
      taken.push(rect);
      plates.push({ rect, item, text, fill: over ? RED : INK, ink: PAINT });
    }
    for (const line of show.lines ? lines : []) {
      const [into, out] = this.header.lines[line.id] ?? [0, 0];
      const text = `${line.name}  ${into} in  ${out} out`;
      const item = { kind: 'line', id: line.id }, size = { w: textWidth(ctx, text) + 16, h: 22 };
      const ends = [scale(line.end, w, h), scale(line.start, w, h)].sort((p, q) => q[1] - p[1]);
      const options = ends.flatMap(([x, y]) => [[x + 8, y - 26], [x - size.w - 8, y - 26], [x - size.w / 2, y + 6], [x - size.w / 2, y - 30]])
        .map(([x, y]) => clamp({ x, y, ...size }, w, h));
      const rect = options[Math.max(place(options), 0)];
      taken.push(rect);
      plates.push({ rect, item, text, fill: PAINT, ink: INK });
    }

    const rank = (track) => ({ selected: 2, hovered: 1 }[this.state({ kind: 'track', id: track.id })] ?? 0);
    const tracks = [...this.header.tracks].sort((a, b) => rank(b) - rank(a) || b.box[3] - a.box[3]);
    for (const track of tracks) {
      const active = rank(track) > 0;
      if (!show.labels && !active) continue;
      const rows = active ? this.detail(track) : [objectName(track)];
      ctx.font = SMALL;
      const size = { w: Math.max(...rows.map((r) => textWidth(ctx, r))) + 20, h: rows.length * 16 + 4 };
      const [x1, y1, x2, y2] = [track.box[0] * w, track.box[1] * h, track.box[2] * w, track.box[3] * h];
      const options = [[x1 - 1, y1 - size.h - 2], [x2 - size.w + 1, y1 - size.h - 2], [x1 - 1, y2 + 3], [x2 + 4, y1], [x1 - size.w - 4, y1]]
        .map(([x, y]) => (active ? clamp({ x, y, ...size }, w, h) : { x, y, ...size }));
      const last = this.places.get(track.id);
      let choice = last !== undefined && options[last] && free(options[last]) ? last : place(options);
      if (choice < 0 && active) choice = 0; // what was asked for is always shown
      if (choice < 0) { this.places.delete(track.id); continue; }
      this.places.set(track.id, choice);
      const rect = options[choice];
      taken.push(rect);
      ctx.fillStyle = 'rgb(35 39 43 / 0.88)';
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
      ctx.fillStyle = this.state({ kind: 'track', id: track.id }) === 'selected' ? YELLOW : classColor(track.class);
      ctx.fillRect(rect.x, rect.y, 4, rect.h);
      ctx.fillStyle = PAINT;
      rows.forEach((row, i) => ctx.fillText(row, rect.x + 11, rect.y + 11 + i * 16));
    }

    ctx.font = FONT;
    for (const { rect, item, text, fill, ink } of plates) {
      const selected = this.state(item) === 'selected';
      ctx.fillStyle = selected ? YELLOW : fill;
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
      ctx.fillStyle = selected ? INK : ink;
      ctx.fillText(text, rect.x + 8, rect.y + 12);
    }
    this.nameplates = plates;
  }

  detail(track) {
    const rows = [objectName(track), `${Math.round(track.speed)} px/s, in view ${Math.round(track.age)} s`];
    for (const [id, seconds] of Object.entries(track.zones)) {
      const zone = geometry.value.zones.find((z) => z.id === id);
      if (zone) rows.push(`${zone.name} for ${Math.round(seconds)} s`);
    }
    return rows;
  }
}

// ---------------------------------------------------------------- geometry and strokes

const scale = ([x, y], w, h) => [x * w, y * h];
const area = ([x1, y1, x2, y2]) => (x2 - x1) * (y2 - y1);
// Digits differ in width and a canvas cannot ask for tabular ones, so labels are sized for the widest.
const textWidth = (ctx, text) => ctx.measureText(text.replace(/\d/g, '0')).width;
const overlap = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
const clamp = (r, w, h) => ({ ...r, x: Math.max(0, Math.min(r.x, w - r.w)), y: Math.max(0, Math.min(r.y, h - r.h)) });

/** A coloured stroke on a dark casing, so it shows on any picture. */
function stroke(ctx, path, color, width) {
  ctx.strokeStyle = CASING;
  ctx.lineWidth = width + 2;
  ctx.stroke(path);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke(path);
}

function hatch(ctx, path, w, h) {
  ctx.save();
  ctx.clip(path);
  ctx.strokeStyle = 'rgb(214 64 43 / 0.55)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  for (let x = -h; x < w; x += 18) { ctx.moveTo(x, h); ctx.lineTo(x + h, 0); }
  ctx.stroke();
  ctx.restore();
}

export function segmentDistance(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

export function pointInPolygon([x, y], polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const [xi, yi] = polygon[i], [xj, yj] = polygon[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
