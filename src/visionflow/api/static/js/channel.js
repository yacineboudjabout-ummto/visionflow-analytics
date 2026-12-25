/** A WebSocket that reconnects with backoff, and stays closed while `paused()` is true. */
export class Channel {
  /** `path` may be a function, for addresses that change between connections. */
  constructor(path, { binary = false, onMessage, onState = () => {}, paused = () => false }) {
    Object.assign(this, { path, binary, onMessage, onState, paused, delay: 500 });
    this.open();
  }

  open() {
    clearTimeout(this.timer);
    if (this.socket || this.paused()) return;
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const path = typeof this.path === 'function' ? this.path() : this.path;
    const socket = new WebSocket(`${scheme}://${location.host}${path}`);
    if (this.binary) socket.binaryType = 'arraybuffer';
    socket.onopen = () => { this.delay = 500; this.onState(true); };
    socket.onmessage = (event) => { if (this.socket === socket) this.onMessage(event.data); };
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

  close() {
    clearTimeout(this.timer);
    const socket = this.socket;
    this.socket = null;
    socket?.close();
  }

  /** Follow a change of `paused()`. */
  sync() {
    if (this.paused()) this.close();
    else this.open();
  }
}

const decoder = new TextDecoder();

/** Split a binary message into its JSON header and body. The format is in pipeline/live.py. */
export function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0);
  return {
    header: JSON.parse(decoder.decode(new Uint8Array(buffer, 4, size))),
    body: new Uint8Array(buffer, 4 + size),
  };
}
