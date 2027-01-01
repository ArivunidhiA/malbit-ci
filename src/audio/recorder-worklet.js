// AudioWorklet processor: runs off the main thread, resamples the audio
// context's native rate (typically 48 kHz) down to 16 kHz mono, and posts
// ~256 ms Int16 PCM chunks plus an RMS level. This replaces the deprecated
// ScriptProcessorNode and fixes the prior 48->16 kHz sample-rate mismatch
// that was feeding Whisper garbled audio.

const OUT_RATE = 16000;
const OUT_CHUNK = 4096; // 256 ms at 16 kHz

class RecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.acc = [];
    this.leftover = new Float32Array(0);
    this.readPos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const incoming = input[0];

    const buf = new Float32Array(this.leftover.length + incoming.length);
    buf.set(this.leftover, 0);
    buf.set(incoming, this.leftover.length);

    const ratio = sampleRate / OUT_RATE; // global `sampleRate` = context rate
    let pos = this.readPos;
    while (Math.floor(pos) + 1 < buf.length) {
      const i = Math.floor(pos);
      const frac = pos - i;
      this.acc.push(buf[i] * (1 - frac) + buf[i + 1] * frac);
      pos += ratio;
      if (this.acc.length >= OUT_CHUNK) this.flush();
    }

    const keepFrom = Math.min(Math.floor(pos), buf.length);
    this.leftover = buf.slice(keepFrom);
    this.readPos = pos - keepFrom;
    return true;
  }

  flush() {
    const n = this.acc.length;
    const pcm = new Int16Array(n);
    let sum = 0;
    for (let k = 0; k < n; k++) {
      const f = this.acc[k];
      const c = f < -1 ? -1 : f > 1 ? 1 : f;
      pcm[k] = Math.max(-32768, Math.min(32767, Math.round(c * 32768)));
      sum += f * f;
    }
    const level = Math.min(1, Math.sqrt(sum / n) * 5);
    this.port.postMessage({ pcm: pcm.buffer, level }, [pcm.buffer]);
    this.acc = [];
  }
}

registerProcessor("recorder-processor", RecorderProcessor);
