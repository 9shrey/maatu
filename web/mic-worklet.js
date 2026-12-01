// Runs on the audio thread: downsample the microphone to 16 kHz mono PCM16 and post
// 20 ms frames (320 samples) to the page, plus a level reading for the meter.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // e.g. 3 at 48 kHz
    this.phase = 0;
    this.acc = 0;
    this.accN = 0;
    this.frame = new Int16Array(320);
    this.n = 0;
    this.sq = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      // box-filter decimation: average the input samples that fall in each output sample
      this.acc += ch[i];
      this.accN += 1;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const v = Math.max(-1, Math.min(1, this.acc / this.accN));
        this.acc = 0;
        this.accN = 0;
        this.sq += v * v;
        this.frame[this.n++] = v < 0 ? v * 32768 : v * 32767;
        if (this.n === this.frame.length) {
          const level = Math.sqrt(this.sq / this.n);
          this.port.postMessage({ pcm: this.frame.buffer, level }, [this.frame.buffer]);
          this.frame = new Int16Array(320);
          this.n = 0;
          this.sq = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
