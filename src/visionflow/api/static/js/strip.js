import { Channel, unpack } from './channel.js';
import { api, fitCanvas } from './dom.js';
import { classColor, select, selection } from './store.js';

const PIXELS_PER_S = 46; // about 20 seconds on a desktop, and people keep their proportions
const GUTTER = 22, AXIS = 20;
const LAG = 9; // columns: hides that new ones arrive in small batches
const PAINT = '#f7f8f5', YELLOW = '#f2b705', RECESS = '#23272b';

/**
 * The passage strip of one line. The horizontal axis is time, so the picture is made of tiles that never
 * change once full. Older tiles are fetched only when someone scrolls to them.
 */
export class Strip {
  constructor(canvas, { onScroll = () => {} } = {}) {
    Object.assign(this, { canvas, onScroll, line: null, info: null, tiles: new Map(), marks: [], spans: [] });
    this.latest = null; // newest column received
    this.position = null; // column at the right edge while live
    this.end = null; // column at the right edge while scrolled back
    this.clock = null; // Unix ms at column 0
    this.message = 'Choose a line to see who crossed it.';
    this.channel = null;
    this.listen();
    const tick = (now) => { this.frame(now); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
    document.addEventListener('visibilitychange', () => { if (!document.hidden && this.line) this.show(this.line); });
  }

  get live() { return this.end === null; }

  /** Unix ms at time 0 of the server's monotonic clock; every frame header carries both. */
  setClock({ t, wall }) { this.clock = wall * 1000 - t; }

  // -------------------------------------------------------------- data

  async show(line) {
    this.channel?.close();
    this.channel = null;
    clearTimeout(this.retry);
    if (line !== this.line) this.backToLive();
    const request = Symbol('request');
    this.request = request;
    this.line = line;
    if (!line) { this.info = null; this.message = 'Add a counting line to see who crosses it.'; return; }
    try {
      const info = await api('GET', `/api/lines/${encodeURIComponent(line)}/strip`);
      if (this.request !== request) return;
      if (info.rev !== this.info?.rev || info.line !== this.info.line) this.tiles.clear();
      Object.assign(this, { info, spans: info.spans, marks: info.marks, latest: info.live_from - 1, position: null });
      this.kept = new Set(info.chunks);
      this.channel = new Channel(() => `/ws/strip?line=${encodeURIComponent(line)}&after=${this.latest}`, {
        binary: true,
        onMessage: (data) => this.receive(unpack(data)),
        paused: () => document.hidden,
      });
    } catch {
      if (this.request !== request) return;
      this.info = null;
      this.message = 'The strip starts with the first frame.';
      this.retry = setTimeout(() => this.show(line), 1000);
    }
  }

  receive({ header, body }) {
    if (header.line !== this.line) return;
    if (header.rev !== this.info.rev) { this.show(this.line); return; } // the line moved or was reset
    const { rows, count, first } = header, size = this.info.chunk_columns;
    const image = new ImageData(count, rows);
    for (let i = 0, o = 0; i < body.length; i += 3, o += 4) {
      image.data[o] = body[i];
      image.data[o + 1] = body[i + 1];
      image.data[o + 2] = body[i + 2];
      image.data[o + 3] = 255;
    }
    for (let chunk = Math.floor(first / size); chunk * size < first + count; chunk += 1) {
      let tile = this.tiles.get(chunk);
      if (!(tile instanceof HTMLCanvasElement)) {
        tile = Object.assign(document.createElement('canvas'), { width: size, height: rows });
        this.tiles.set(chunk, tile);
      }
      tile.getContext('2d').putImageData(image, first - chunk * size, 0);
      this.kept.add(chunk);
    }
    this.latest = first + count - 1;
    for (const span of header.spans) {
      const last = this.spans.at(-1);
      if (last && span[0] <= last[1]) last[1] = Math.max(last[1], span[1]);
      else this.spans.push(span);
    }
    const known = this.marks.at(-1)?.id ?? 0;
    this.marks.push(...header.marks.filter((mark) => mark.id > known));
    this.expire();
  }

  expire() {
    const oldest = this.oldest;
    while (this.marks.length && this.marks[0].column < oldest) this.marks.shift();
    while (this.spans.length && this.spans[0][1] < oldest) this.spans.shift();
    for (const chunk of this.tiles.keys()) if ((chunk + 1) * this.info.chunk_columns < oldest) this.tiles.delete(chunk);
  }

  get oldest() { return this.latest - this.info.keep_s * this.info.columns_per_s; }

  fetchTile(chunk) {
    if (this.tiles.has(chunk) || !this.kept.has(chunk)) return;
    this.tiles.set(chunk, null); // on its way
    const image = new Image();
    image.onload = () => { if (this.tiles.get(chunk) === null) this.tiles.set(chunk, image); };
    image.onerror = () => { this.tiles.delete(chunk); this.kept.delete(chunk); };
    image.src = `/api/lines/${encodeURIComponent(this.line)}/strip/${chunk}?rev=${this.info.rev}`;
  }

  // -------------------------------------------------------------- moving through time

  listen() {
    const { canvas } = this;
    let drag = null;
    canvas.addEventListener('pointerdown', (event) => {
      drag = { x: event.clientX, end: this.right, moved: false };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', (event) => {
      const mark = this.markAt(event.offsetX, event.offsetY);
      canvas.style.cursor = mark ? 'pointer' : drag ? 'grabbing' : 'grab';
      if (!drag) return;
      const moved = event.clientX - drag.x;
      if (Math.abs(moved) > 4) drag.moved = true;
      if (drag.moved) this.scrollTo(drag.end - moved / this.scale);
    });
    canvas.addEventListener('pointerup', (event) => {
      if (drag && !drag.moved) {
        const mark = this.markAt(event.offsetX, event.offsetY);
        if (mark) select({ kind: 'track', id: mark.track, eventId: mark.id, mark });
      }
      drag = null;
    });
    canvas.addEventListener('pointercancel', () => { drag = null; });
    canvas.addEventListener('wheel', (event) => {
      const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.shiftKey ? event.deltaY : 0;
      if (!delta) return; // plain vertical scrolling belongs to the page
      event.preventDefault();
      this.scrollTo(this.right + delta / this.scale);
    }, { passive: false });
    canvas.addEventListener('keydown', (event) => {
      const step = { ArrowLeft: -2, ArrowRight: 2, PageUp: -15, PageDown: 15 }[event.key];
      if (step && this.info) this.scrollTo(this.right + step * this.info.columns_per_s);
      else if (event.key === 'Home' && this.info) this.scrollTo(-Infinity);
      else if (event.key === 'End') this.backToLive();
      else return;
      event.preventDefault();
    });
  }

  get scale() { return PIXELS_PER_S / (this.info?.columns_per_s ?? 60); }
  get right() { return this.end ?? this.position ?? this.latest ?? 0; }

  scrollTo(column) {
    if (!this.info) return;
    const first = Math.max(this.oldest, this.spans[0]?.[0] ?? this.latest);
    const page = this.canvas.clientWidth / this.scale;
    const end = Math.max(column, Math.min(first + page, this.latest));
    this.end = end >= this.latest - LAG ? null : end;
    this.onScroll(this.live);
  }

  backToLive() {
    this.end = null;
    this.onScroll(true);
  }

  // -------------------------------------------------------------- drawing

  frame(now) {
    const elapsed = Math.min(now - (this.before ?? now), 100);
    this.before = now;
    if (this.info && this.latest !== null) {
      const target = this.latest - LAG;
      if (this.position === null || Math.abs(target - this.position) > this.info.columns_per_s) this.position = target;
      else this.position += (elapsed / 1000) * this.info.columns_per_s + (target - this.position) * 0.04;
      this.position = Math.min(this.position, this.latest);
    }
    this.draw();
  }

  markAt(x, y) {
    if (!this.info) return null;
    let best = null, nearest = 14;
    for (const mark of this.marks) {
      const distance = Math.abs(this.x(mark.column) - x);
      const near = mark.direction === 'IN' ? y < GUTTER + 6 : y > this.canvas.clientHeight - AXIS - GUTTER - 6;
      if (near && distance < nearest) { best = mark; nearest = distance; }
    }
    return best;
  }

  x(column) { return this.canvas.clientWidth - (this.right - column) * this.scale; }

  draw() {
    const fit = fitCanvas(this.canvas);
    if (!fit) return;
    const { ctx, width: w, height: h } = fit;
    const style = getComputedStyle(this.canvas), ink = style.color, muted = style.getPropertyValue('--muted');
    const top = GUTTER, bottom = h - GUTTER - AXIS;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = RECESS;
    ctx.fillRect(0, top, w, bottom - top);
    ctx.font = '600 12px Overpass, sans-serif';
    ctx.textBaseline = 'middle';
    if (!this.info) {
      ctx.fillStyle = PAINT;
      ctx.textAlign = 'center';
      ctx.fillText(this.message, w / 2, (top + bottom) / 2);
      ctx.textAlign = 'left';
      return;
    }
    const { chunk_columns: size, columns_per_s: rate } = this.info, scale = this.scale;
    const from = this.right - w / scale, to = this.right;

    for (let chunk = Math.floor(from / size); chunk * size <= to; chunk += 1) {
      this.fetchTile(chunk);
      const tile = this.tiles.get(chunk);
      if (tile) ctx.drawImage(tile, this.x(chunk * size), top, size * scale + 0.5, bottom - top);
    }
    this.gaps(ctx, from, to, top, bottom);

    // Where the drawn line begins; above it the strip only looks further up, to show whole people.
    const edge = top + this.info.far_end * (bottom - top);
    if (this.info.far_end > 0.01) {
      ctx.fillStyle = PAINT;
      ctx.fillRect(0, edge, 10, 2);
      ctx.fillRect(w - 10, edge, 10, 2);
    }

    const chosen = selection.value;
    for (const mark of this.marks) {
      const x = this.x(mark.column);
      if (x < -20 || x > w + 20) continue;
      const selected = chosen?.kind === 'track' && chosen.id === mark.track;
      this.mark(ctx, mark, x, top, bottom, selected, ink);
    }
    ctx.clearRect(0, 0, 30, top); // markers scroll out behind these two words
    ctx.clearRect(0, bottom, 30, GUTTER);
    ctx.fillStyle = muted;
    ctx.fillText('In', 0, GUTTER / 2);
    ctx.fillText('Out', 0, bottom + GUTTER / 2);

    if (this.clock !== null) {
      ctx.textAlign = 'center';
      const second = 1000 / rate, start = this.clock + from * second, end = this.clock + to * second;
      for (let t = Math.ceil(start / 5000) * 5000; t <= end; t += 5000) {
        const x = this.x((t - this.clock) / second);
        if (x < 24 || x > w - 24) continue;
        ctx.fillText(new Date(t).toLocaleTimeString([], { hour12: false }), x, h - AXIS / 2 + 2);
      }
      ctx.textAlign = 'left';
    }
  }

  gaps(ctx, from, to, top, bottom) {
    let cursor = from;
    const missing = [];
    for (const [a, b] of this.spans) {
      if (b <= cursor) continue;
      if (a > to) break;
      if (a > cursor) missing.push([cursor, a]);
      cursor = b;
    }
    if (cursor < Math.min(to, this.latest)) missing.push([cursor, Math.min(to, this.latest)]);
    ctx.strokeStyle = 'rgb(247 248 245 / 0.22)';
    ctx.lineWidth = 1.5;
    for (const [a, b] of missing) {
      const x = this.x(a), width = this.x(b) - x;
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, top, width, bottom - top);
      ctx.clip();
      ctx.fillStyle = RECESS;
      ctx.fillRect(x, top, width, bottom - top);
      ctx.beginPath();
      const height = bottom - top;
      for (let i = x - height - (x % 12); i < x + width; i += 12) { ctx.moveTo(i, bottom); ctx.lineTo(i + height, top); }
      ctx.stroke();
      ctx.restore();
    }
  }

  mark(ctx, mark, x, top, bottom, selected, ink) {
    const into = mark.direction === 'IN', edge = into ? top : bottom, away = into ? -1 : 1;
    if (selected) {
      ctx.fillStyle = YELLOW;
      ctx.fillRect(x - 1, top, 2, bottom - top);
    }
    // A pin pointing at the portrait: outlined in ink, filled with the colour of its class.
    ctx.beginPath();
    ctx.moveTo(x, edge + away * 2);
    ctx.lineTo(x - 7, edge + away * 14);
    ctx.lineTo(x + 7, edge + away * 14);
    ctx.closePath();
    ctx.fillStyle = selected ? YELLOW : classColor(mark.class);
    ctx.fill();
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}
