// What the whole page agrees on: the scene's lines and zones, this viewer's choices, and what is selected.
import { api } from './dom.js';

/** Calls every listener with the current value when it changes. */
export class Signal {
  #listeners = new Set();
  constructor(value) { this.value = value; }
  set(value) {
    this.value = value;
    for (const listener of this.#listeners) listener(value);
  }
  on(listener) {
    this.#listeners.add(listener);
    listener(this.value);
    return () => this.#listeners.delete(listener);
  }
}

export const same = (a, b) => a === b || (a != null && b != null && a.kind === b.kind && a.id === b.id);

/** { kind: 'track' | 'line' | 'zone', id, eventId? } or null. */
export const selection = new Signal(null);
export const hovered = new Signal(null);
export const select = (item) => selection.set(item);
export const hover = (item) => { if (!same(item, hovered.value)) hovered.set(item); };

// ---------------------------------------------------------------- lines, zones and classes

export const geometry = new Signal({ lines: [], zones: [] });
let revision = null, loading = false;

/** Fetch lines and zones when the server says they changed, whoever changed them. */
export async function followGeometry(latest) {
  if (latest === revision || loading) return;
  loading = true;
  try {
    const [lines, zones] = await Promise.all([api('GET', '/api/lines'), api('GET', '/api/zones')]);
    revision = latest;
    geometry.set({ lines, zones });
  } catch { /* the next frame asks again */ } finally {
    loading = false;
  }
}
export function forgetGeometry() { revision = null; }

export const classes = new Map((await api('GET', '/api/classes').catch(() => [])).map((c) => [c.name, c]));
export const classColor = (name) => classes.get(name)?.color ?? '#c8c8c8';
export const objectName = (track) => `${track.class[0].toUpperCase()}${track.class.slice(1)} ${track.id}`;

// ---------------------------------------------------------------- this viewer's choices

const KEY = 'visionflow.view';
const DEFAULTS = { boxes: true, labels: true, trails: true, heatmap: false, lines: true, zones: true, stripLine: null };

function load() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY)) };
  } catch {
    return { ...DEFAULTS };
  }
}
export const view = new Signal(load());
export function setView(change) {
  view.set({ ...view.value, ...change });
  try { localStorage.setItem(KEY, JSON.stringify(view.value)); } catch { /* private window: lasts until closed */ }
}
