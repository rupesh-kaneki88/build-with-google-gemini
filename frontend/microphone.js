function wav(packets) {
  const size = packets.reduce((bytes, packet) => bytes + packet.byteLength, 0);
  const header = new DataView(new ArrayBuffer(44));
  const label = (at, word) =>
    [...word].forEach((char, index) => header.setUint8(at + index, char.charCodeAt(0)));
  label(0, "RIFF");
  header.setUint32(4, 36 + size, true);
  label(8, "WAVE");
  label(12, "fmt ");
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, 16000, true);
  header.setUint32(28, 32000, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  label(36, "data");
  header.setUint32(40, size, true);
  return new Blob([header.buffer, ...packets], { type: "audio/wav" });
}

function packetRms(buffer) {
  const samples = new Int16Array(buffer);
  if (!samples.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const norm = samples[i] / 32768;
    sum += norm * norm;
  }
  return Math.sqrt(sum / samples.length);
}

export async function prepareMicrophone() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    throw new Error(
      "Microphone capture requires a supported browser on localhost or HTTPS. You can also type a request.",
    );
  }
  const context = new AudioContext({ sampleRate: 16000 });
  let stream, source, rumbleFilter, processor, timeout;
  function dispose() {
    clearTimeout(timeout);
    stream?.getTracks().forEach((track) => track.stop());
    source?.disconnect();
    rumbleFilter?.disconnect();
    processor?.disconnect();
    if (context.state !== "closed") context.close().catch(() => {});
  }
  try {
    await context.resume();
    await context.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    source = context.createMediaStreamSource(stream);
    rumbleFilter = context.createBiquadFilter();
    rumbleFilter.type = "highpass";
    rumbleFilter.frequency.value = 90;
    processor = new AudioWorkletNode(context, "speakonce-microphone", {
      channelCount: 1,
      channelCountMode: "explicit",
    });
    const packets = [];
    let finish;
    const drained = new Promise((resolve) => {
      finish = resolve;
    });
    return {
      dispose,
      start(onPacket, onLevel) {
        processor.port.onmessage = ({ data }) => {
          if (data === "finished") return finish();
          if (onLevel) onLevel(packetRms(data));
          if (onPacket) onPacket(data);
          else packets.push(data);
        };
        source.connect(rumbleFilter).connect(processor);
        processor.connect(context.destination);
      },
      async stop() {
        processor.port.postMessage("stop");
        timeout = setTimeout(finish, 800);
        await drained;
        dispose();
        return wav(packets);
      },
    };
  } catch (error) {
    dispose();
    if (error.name === "NotAllowedError")
      throw new Error(
        "Microphone access was denied. Allow microphone access in this browser or type your request.",
      );
    if (error.name === "NotFoundError")
      throw new Error("No microphone was found. Connect a microphone or type your request.");
    throw error;
  }
}

export function clampNoiseGate(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 35;
  return Math.min(95, Math.max(5, Math.round(numeric)));
}

export function gateToStartRms(gate = 35) {
  const t = clampNoiseGate(gate) / 100;
  return 0.008 + Math.pow(t, 1.55) * 0.062;
}

// A level detector for hands-free endpointing. Manual finish always uses the full capture.
export function createSpeechDetector({ getGate = () => 35, pauseMs = 1150 } = {}) {
  let noiseFloor = 0.008;
  const openingLevels = [];
  let consecutiveLoud = 0;
  let lastSpeech = null;

  const thresholds = () => {
    const gate = clampNoiseGate(typeof getGate === "function" ? getGate() : getGate);
    const t = gate / 100;
    const minStart = gateToStartRms(gate);
    const mult = 1.85 + t * 2.05;
    const start = Math.max(minStart, noiseFloor * mult);
    const cont = Math.max(minStart * 0.72, noiseFloor * Math.max(1.45, mult * 0.72));
    return { start, cont };
  };

  return {
    get heardSpeech() {
      return lastSpeech !== null;
    },
    get threshold() {
      return thresholds().start;
    },
    update(level, now) {
      if (openingLevels.length < 6) {
        openingLevels.push(level);
        // Use the quietest opening frames so an early word does not set the room level.
        const ordered = [...openingLevels].sort((a, b) => a - b);
        noiseFloor = Math.max(0.004, ordered[Math.floor(ordered.length / 4)]);
        return false;
      }
      const { start, cont } = thresholds();
      if (level >= (lastSpeech === null ? start : cont)) {
        consecutiveLoud++;
        if (consecutiveLoud >= 3 || lastSpeech !== null) lastSpeech = now;
      } else {
        consecutiveLoud = 0;
        // Track steady room sound without teaching the detector that speech is noise.
        if (level < start) noiseFloor += (level - noiseFloor) * 0.1;
      }
      return lastSpeech !== null && now - lastSpeech >= pauseMs;
    },
  };
}
