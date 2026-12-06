// Buffer render quanta into 64 ms packets. The AudioContext supplies 16 kHz mono.
class MicrophoneProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new Int16Array(1024);
    this.offset = 0;
    this.active = true;
    this.port.onmessage = () => {
      this.active = false;
      if (this.offset) this.port.postMessage(this.packet.slice(0, this.offset).buffer);
      this.port.postMessage("finished");
    };
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (this.active && channel) {
      for (const sample of channel) {
        const clamped = Math.max(-1, Math.min(1, sample));
        this.packet[this.offset++] = Math.round(clamped * (clamped < 0 ? 32768 : 32767));
        if (this.offset === this.packet.length) {
          this.port.postMessage(this.packet.buffer, [this.packet.buffer]);
          this.packet = new Int16Array(1024);
          this.offset = 0;
        }
      }
    }
    return this.active;
  }
}
registerProcessor("speakonce-microphone", MicrophoneProcessor);
