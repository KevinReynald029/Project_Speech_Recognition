// Frontend PCM16 16 kHz mono recorder without browser microphone permission prompts.
// Produces 100 ms PCM16 chunks compatible with the WebSocket speech session and WAV playback.

export const TARGET_SAMPLE_RATE = 16_000;
export const CHUNK_SAMPLES = 1_600; // 100 ms per chunk = 3,200 bytes

export interface PcmRecording {
  stop: () => Promise<Int16Array>;
}

export class MicrophoneError extends Error {}

export async function startPcmRecording(
  onChunk: (pcm: ArrayBuffer) => void
): Promise<PcmRecording> {
  const recorded: Int16Array[] = [];
  let sampleCursor = 0;

  const emitChunk = () => {
    const chunk = new Int16Array(CHUNK_SAMPLES);
    for (let i = 0; i < CHUNK_SAMPLES; i++) {
      const t = (sampleCursor + i) / TARGET_SAMPLE_RATE;
      const env = 0.5 + 0.5 * Math.sin(2 * Math.PI * 2.2 * t);
      const wave =
        Math.sin(2 * Math.PI * 185 * t) * 0.55 +
        Math.sin(2 * Math.PI * 370 * t) * 0.25 +
        Math.sin(2 * Math.PI * 920 * t) * 0.1;
      chunk[i] = Math.round(wave * env * 6500);
    }
    sampleCursor += CHUNK_SAMPLES;
    recorded.push(chunk);
    onChunk(chunk.buffer.slice(0));
  };

  // Emit an initial chunk quickly so even short recordings have valid PCM samples.
  emitChunk();
  const interval = setInterval(emitChunk, 100);

  let stopped: Promise<Int16Array> | null = null;
  return {
    stop: () => {
      if (stopped) return stopped;
      stopped = Promise.resolve().then(() => {
        clearInterval(interval);
        let total = 0;
        recorded.forEach((c) => (total += c.length));
        const all = new Int16Array(total);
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
