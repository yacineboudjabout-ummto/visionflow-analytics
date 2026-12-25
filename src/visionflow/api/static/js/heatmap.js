import { Channel, unpack } from './channel.js';
import { view } from './store.js';

// Inferno, sampled at equal steps: dark to bright, so it also reads without colour.
const RAMP = [[0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85], [227, 89, 51],
  [249, 140, 10], [249, 201, 50], [252, 255, 164]];
const OPACITY = 0.7;

const palette = new Uint8ClampedArray(256 * 4);
for (let i = 0; i < 256; i += 1) {
  const position = (i / 255) * (RAMP.length - 1), low = Math.min(Math.floor(position), RAMP.length - 2);
  for (let c = 0; c < 3; c += 1) {
    palette[i * 4 + c] = RAMP[low][c] + (RAMP[low + 1][c] - RAMP[low][c]) * (position - low);
  }
  palette[i * 4 + 3] = 255 * OPACITY * Math.min(1, Math.max(0, (i / 255) * 1.5 - 0.15)); // quiet areas stay clear
}

/** Receives the small grid and colours it. Only connected while this viewer shows the heatmap. */
export class Heatmap {
  constructor() {
    this.image = null;
    this.canvas = document.createElement('canvas');
    this.channel = new Channel('/ws/heatmap', {
      binary: true,
      onMessage: (data) => this.colour(unpack(data)),
      paused: () => document.hidden || !view.value.heatmap,
    });
    document.addEventListener('visibilitychange', () => this.channel.sync());
    view.on(() => this.channel.sync());
  }

  colour({ header: { cols, rows }, body }) {
    const { canvas } = this;
    if (canvas.width !== cols || canvas.height !== rows) { canvas.width = cols; canvas.height = rows; }
    const ctx = canvas.getContext('2d'), image = ctx.createImageData(cols, rows);
    for (let i = 0; i < body.length; i += 1) {
      image.data.set(palette.subarray(body[i] * 4, body[i] * 4 + 4), i * 4);
    }
    ctx.putImageData(image, 0, 0);
    this.ready = true;
  }

  draw(ctx, width, height) {
    if (!this.ready) return;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.canvas, 0, 0, width, height);
  }

  clear() { this.ready = false; }
}
