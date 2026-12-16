// Frontend PCM16 16 kHz mono recorder from the real microphone (AudioWorklet).
// Produces 100 ms PCM16 chunks compatible with the WebSocket speech session and WAV playback.

export const TARGET_SAMPLE_RATE = 16_000;
export const CHUNK_SAMPLES = 1_600; // 100 ms per chunk = 3,200 bytes

export interface PcmRecording {
  stop: () => Promise<Int16Array>;
}

export class MicrophoneError extends Error {}

// Runs on the audio thread: downmix is done by the node, this only resamples to 16 kHz.
// Averaging the input samples covered by each output sample limits aliasing.
const WORKLET_SOURCE = `
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / ${TARGET_SAMPLE_RATE};
    this.sum = 0;
    this.weight = 0;
    this.need = this.ratio;
    this.chunk = new Int16Array(${CHUNK_SAMPLES});
    this.length = 0;
    this.port.onmessage = () => {
      this.emit();
      this.port.postMessage('done');
    };
  }
  emit() {
    if (!this.length) return;
    const out = this.chunk.slice(0, this.length);
    this.port.postMessage(out.buffer, [out.buffer]);
    this.length = 0;
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    for (let i = 0; i < input.length; i++) {
      let left = 1;
      while (left > 1e-9) {
        const used = Math.min(left, this.need);
        this.sum += input[i] * used;
        this.weight += used;
        this.need -= used;
        left -= used;
        if (this.need <= 1e-9) {
          const v = Math.max(-1, Math.min(1, this.sum / this.weight));
          this.chunk[this.length++] = Math.round(v * 32767);
          this.sum = 0;
          this.weight = 0;
          this.need = this.ratio;
          if (this.length === this.chunk.length) this.emit();
        }
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
`;

export async function requestMicrophone(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new MicrophoneError('Microphone is not available. Open the app via localhost or HTTPS.');
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      // Browser voice processing can distort the sounds being scored.
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
  } catch (error) {
    const name = (error as DOMException).name;
    throw new MicrophoneError(
      name === 'NotAllowedError'
        ? 'Microphone access was denied. Allow it in your browser settings.'
        : name === 'NotFoundError'
        ? 'No microphone was found.'
        : 'Could not open the microphone. Check that no other app is using it.'
    );
  }
}

export async function startPcmRecording(
  onChunk: (pcm: ArrayBuffer) => void
): Promise<PcmRecording> {
  const stream = await requestMicrophone();
  const context = new AudioContext();
  const release = () => {
    stream.getTracks().forEach((t) => t.stop());
    void context.close().catch(() => {});
  };
  const recorded: Int16Array[] = [];
  let onDone = () => {};
  let node: AudioWorkletNode;
  let source: MediaStreamAudioSourceNode;

  try {
    const moduleUrl = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'text/javascript' }));
    try {
      await context.audioWorklet.addModule(moduleUrl);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
    source = context.createMediaStreamSource(stream);
    node = new AudioWorkletNode(context, 'pcm-capture', {
      channelCount: 1,
      channelCountMode: 'explicit',
    });
    node.port.onmessage = ({ data }) => {
      if (data === 'done') return onDone();
      recorded.push(new Int16Array(data));
      onChunk(data);
    };
    source.connect(node);
    node.connect(context.destination); // output stays silent; keeps the node processing
    await context.resume();
  } catch {
    release();
    throw new MicrophoneError('This browser could not start audio recording.');
  }

  let stopped: Promise<Int16Array> | null = null;
  return {
    stop: () => {
      if (stopped) return stopped;
      stopped = new Promise<void>((resolve) => {
        onDone = resolve;
        setTimeout(resolve, 500); // never hang if the audio thread is gone
        node.port.postMessage('flush');
      }).then(() => {
        source.disconnect();
        node.disconnect();
        release();
        const all = new Int16Array(recorded.reduce((n, c) => n + c.length, 0));
        let offset = 0;
        recorded.forEach((c) => {
          all.set(c, offset);
          offset += c.length;
        });
        return all;
      });
      return stopped;
    },
  };
}

/** Wraps 16 kHz mono PCM16 in a WAV container so the <audio> element can play it back. */
export function pcm16ToWavBlob(pcm: Int16Array, sampleRate = TARGET_SAMPLE_RATE): Blob {
  const dataBytes = pcm.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);
  new Int16Array(buffer, 44).set(pcm);
  return new Blob([buffer], { type: 'audio/wav' });
}
