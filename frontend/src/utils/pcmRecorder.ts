// Captures the microphone and produces raw PCM signed 16-bit little-endian,
// mono, 16 kHz chunks: the only format the backend accepts
// (see GET /api/v1/audio-config). MediaRecorder (webm/opus) is NOT usable here.

export const TARGET_SAMPLE_RATE = 16_000;
export const CHUNK_SAMPLES = 1_600; // 100 ms per chunk = 3,200 bytes (backend max is 128 KiB)

// Runs on the audio thread: box-filter downsample from the device rate to 16 kHz
// and convert to Int16. Posts one chunk per CHUNK_SAMPLES output samples.
const WORKLET_SOURCE = `
class Pcm16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / ${TARGET_SAMPLE_RATE};
    this.pos = 0;
    this.acc = 0;
    this.count = 0;
    this.out = new Int16Array(${CHUNK_SAMPLES});
    this.n = 0;
    this.port.onmessage = (e) => {
      if (e.data === 'flush') {
        const rest = this.out.slice(0, this.n);
        this.n = 0;
        this.port.postMessage({ flushed: rest.buffer }, [rest.buffer]);
      }
    };
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i];
      this.count++;
      this.pos += 1;
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio;
        let v = this.acc / this.count;
        this.acc = 0;
        this.count = 0;
        if (v > 1) v = 1; else if (v < -1) v = -1;
        this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
        if (this.n === this.out.length) {
          const full = this.out;
          this.out = new Int16Array(${CHUNK_SAMPLES});
          this.n = 0;
          this.port.postMessage({ pcm: full.buffer }, [full.buffer]);
        }
      }
    }
    return true;
  }
}
registerProcessor('pcm16k-processor', Pcm16kProcessor);
`;

export interface PcmRecording {
  /** Stops capture, delivers the last partial chunk to onChunk, returns the full recording. */
  stop: () => Promise<Int16Array>;
}

export class MicrophoneError extends Error {}

export async function startPcmRecording(
  onChunk: (pcm: ArrayBuffer) => void
): Promise<PcmRecording> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new MicrophoneError(
      'Microphone is not available. Open the app on localhost or over HTTPS.'
    );
  }

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        // Noise suppression can smear phonemes, so keep it off. Auto gain keeps the
        // level steady because the backend does not normalize loudness yet.
        noiseSuppression: false,
        autoGainControl: true,
      },
    });
  } catch {
    throw new MicrophoneError(
      'Microphone access was blocked. Allow it in the browser settings and try again.'
    );
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  const moduleUrl = URL.createObjectURL(
    new Blob([WORKLET_SOURCE], { type: 'application/javascript' })
  );

  const stopTracks = () => stream.getTracks().forEach((t) => t.stop());

  try {
    await ctx.audioWorklet.addModule(moduleUrl);
  } catch {
    stopTracks();
    void ctx.close().catch(() => {});
    throw new MicrophoneError('This browser cannot capture audio for analysis (AudioWorklet).');
  } finally {
    URL.revokeObjectURL(moduleUrl);
  }
  if (ctx.state === 'suspended') await ctx.resume().catch(() => {});

  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, 'pcm16k-processor', {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    channelCount: 1,
    channelCountMode: 'explicit',
  });
  // Some browsers only pull nodes that reach the destination; route through a muted gain.
  const mute = ctx.createGain();
  mute.gain.value = 0;
  source.connect(node);
  node.connect(mute);
  mute.connect(ctx.destination);

  const recorded: Int16Array[] = [];
  let flushResolve: (() => void) | null = null;

  node.port.onmessage = (event: MessageEvent) => {
    if (event.data.pcm) {
      const chunk = new Int16Array(event.data.pcm as ArrayBuffer);
      recorded.push(chunk);
      onChunk(chunk.buffer as ArrayBuffer);
    } else if (event.data.flushed) {
      const rest = new Int16Array(event.data.flushed as ArrayBuffer);
      if (rest.length > 0) {
        recorded.push(rest);
        onChunk(rest.buffer as ArrayBuffer);
      }
      flushResolve?.();
    }
  };

  let stopped: Promise<Int16Array> | null = null;

  return {
    stop: () => {
      if (stopped) return stopped;
      stopped = new Promise<Int16Array>((resolve) => {
        const finish = () => {
          source.disconnect();
          node.disconnect();
          mute.disconnect();
          stopTracks();
          void ctx.close().catch(() => {});
          let total = 0;
          recorded.forEach((c) => (total += c.length));
          const all = new Int16Array(total);
          let offset = 0;
          recorded.forEach((c) => {
            all.set(c, offset);
            offset += c.length;
          });
          resolve(all);
        };
        // Safety net so stop() can never hang if the worklet does not answer.
        const timer = setTimeout(finish, 1000);
        flushResolve = () => {
          clearTimeout(timer);
          finish();
        };
        node.port.postMessage('flush');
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
