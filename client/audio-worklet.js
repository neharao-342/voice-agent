// Runs on the browser's audio thread.
// Takes mic audio at the device rate (usually 48 kHz), downsamples to 16 kHz
// with a box-filter (averaging = cheap anti-aliasing), converts to Int16 and
// posts fixed 512-sample (32 ms) frames to the main thread.

class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions || {};
    this.targetRate = o.targetRate || 16000;
    this.frameSize = o.frameSize || 512;
    this.ratio = sampleRate / this.targetRate;   // `sampleRate` is a worklet global
    this.acc = 0;        // sum of input samples in the current output bucket
    this.count = 0;      // how many input samples are in the bucket
    this.pos = 0;        // fractional position within the bucket
    this.out = new Int16Array(this.frameSize);
    this.outIdx = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[0];                    // mono: first channel
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i];
      this.count++;
      this.pos += 1;
      if (this.pos >= this.ratio) {         // bucket complete -> emit one 16 kHz sample
        this.pos -= this.ratio;
        let s = this.acc / this.count;
        this.acc = 0; this.count = 0;
        s = Math.max(-1, Math.min(1, s));
        this.out[this.outIdx++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.outIdx === this.frameSize) {
          this.port.postMessage(this.out.buffer, [this.out.buffer]);   // zero-copy transfer
          this.out = new Int16Array(this.frameSize);
          this.outIdx = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('pcm-capture', PcmCapture);
