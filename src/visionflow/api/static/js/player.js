import { Channel, unpack } from './channel.js';

/** Shows the clean video. `onFrame(header)` runs in the same task as the drawing, so overlays always match. */
export class Player {
  constructor(canvas, { onFrame, onState = () => {} }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.onFrame = onFrame;
    this.header = null;
    this.next = null;
    this.decoding = false;
    this.channel = new Channel('/ws/live', {
      binary: true,
      onMessage: (data) => { this.next = data; this.decode(); }, // only the newest waiting frame is kept
      onState,
      paused: () => document.hidden, // the server skips encoding when nobody is watching
    });
    document.addEventListener('visibilitychange', () => this.channel.sync());
  }

  async decode() {
    if (this.decoding) return;
    this.decoding = true;
    while (this.next) {
      const { header, body } = unpack(this.next);
      this.next = null;
      try {
        const bitmap = await createImageBitmap(new Blob([body], { type: 'image/jpeg' }));
        const { canvas } = this;
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
          canvas.width = bitmap.width;
          canvas.height = bitmap.height;
          canvas.parentElement.style.aspectRatio = `${bitmap.width} / ${bitmap.height}`;
        }
        this.ctx.drawImage(bitmap, 0, 0);
        bitmap.close();
      } catch { continue; } // a damaged frame is simply replaced by the next one
      this.header = header;
      this.onFrame(header);
    }
    this.decoding = false;
  }
}
