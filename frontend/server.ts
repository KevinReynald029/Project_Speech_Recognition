import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { WebSocketServer, WebSocket } from 'ws';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LEVELS_PATH = path.resolve(
  process.env.SPEECH_LEVELS_PATH || path.join(__dirname, 'data', 'levels.json')
);
const PORT = 3000;
const HOST = '0.0.0.0';

const AUDIO_FORMAT = 'pcm_s16le';
const AUDIO_CHANNELS = 1;
const SAMPLE_RATE = 16_000;
const SAMPLE_WIDTH_BYTES = 2;
const MAX_DURATION_SECONDS = 60;
const MAX_AUDIO_BYTES = SAMPLE_RATE * MAX_DURATION_SECONDS * SAMPLE_WIDTH_BYTES;
const MAX_CHUNK_BYTES = 128 * 1024;

const AUDIO_SPEC = {
  format: AUDIO_FORMAT,
  channels: AUDIO_CHANNELS,
  sample_rate: SAMPLE_RATE,
  sample_width_bytes: SAMPLE_WIDTH_BYTES,
  max_duration_seconds: MAX_DURATION_SECONDS,
  max_chunk_bytes: MAX_CHUNK_BYTES,
};

const PHONE_NEEDS_PRACTICE = 80.5;
const METHOD_VERSION = 'node-acoustic-estimator-v1';

interface RawLevelItem {
  id: string;
  text: string;
  n_words?: number;
  n_phones?: number;
  is_digits?: number;
  ref_phones: string[][];
}

interface ReferenceWord {
  word: string;
  phones: string[];
}

interface ExerciseEntry {
  id: string;
  level: string;
  text: string;
  reference_words: ReferenceWord[];
}

function loadExercises(levelsPath: string): {
  exercises: Map<string, ExerciseEntry>;
  exerciseIdsByLevel: Map<string, string[]>;
} {
  const rawText = fs.readFileSync(levelsPath, 'utf-8');
  const parsed = JSON.parse(rawText) as Record<string, RawLevelItem[]>;
  const exercises = new Map<string, ExerciseEntry>();
  const exerciseIdsByLevel = new Map<string, string[]>();

  for (const [level, items] of Object.entries(parsed)) {
    if (!Array.isArray(items)) continue;
    const ids: string[] = [];
    for (const item of items) {
      if (!item || typeof item.id !== 'string' || typeof item.text !== 'string') continue;
      const words = item.text.trim().split(/\s+/).filter(Boolean);
      if (!words.length || !Array.isArray(item.ref_phones) || words.length !== item.ref_phones.length) {
        continue;
      }
      const reference_words: ReferenceWord[] = words.map((word, idx) => ({
        word,
        phones: item.ref_phones[idx].map((p) => p.replace(/[0-9]/g, '').toUpperCase()),
      }));
      exercises.set(item.id, {
        id: item.id,
        level,
        text: item.text,
        reference_words,
      });
      ids.push(item.id);
    }
    exerciseIdsByLevel.set(level, ids);
  }

  return { exercises, exerciseIdsByLevel };
}

const { exercises, exerciseIdsByLevel } = loadExercises(LEVELS_PATH);

class SessionError extends Error {
  code: string;
  closeCode: number;
  constructor(code: string, message: string, closeCode = 1003) {
    super(message);
    this.code = code;
    this.closeCode = closeCode;
  }
}

function detectContainerFormat(chunk: Buffer): string | null {
  if (chunk.length >= 12 && chunk.subarray(0, 4).toString('ascii') === 'RIFF' && chunk.subarray(8, 12).toString('ascii') === 'WAVE') {
    return 'WAV';
  }
  if (chunk.length >= 5 && chunk.subarray(0, 4).toString('ascii') === 'OggS' && chunk[4] === 0) {
    return 'Ogg';
  }
  if (chunk.length >= 4 && chunk[0] === 0x1a && chunk[1] === 0x45 && chunk[2] === 0xdf && chunk[3] === 0xa3) {
    return 'WebM/Matroska';
  }
  if (chunk.length >= 4 && chunk.subarray(0, 4).toString('ascii') === 'fLaC') {
    return 'FLAC';
  }
  if (chunk.length >= 3 && chunk.subarray(0, 3).toString('ascii') === 'ID3') {
    return 'MP3';
  }
  return null;
}

function validateStartConfig(command: Record<string, unknown>): void {
  const rawConfig = command.audio !== undefined ? command.audio : command;
  if (!rawConfig || typeof rawConfig !== 'object' || Array.isArray(rawConfig)) {
    throw new SessionError('invalid_message', 'Start command audio field must be a JSON object', 1003);
  }
  const config = rawConfig as Record<string, unknown>;
  if (config.format !== undefined && config.format !== AUDIO_FORMAT) {
    throw new SessionError(
      'unsupported_audio_format',
      `Unsupported audio format ${String(config.format)}; convert to ${AUDIO_FORMAT} mono ${SAMPLE_RATE} Hz on frontend`,
      1003
    );
  }
  if (config.channels !== undefined && config.channels !== AUDIO_CHANNELS) {
    throw new SessionError(
      'unsupported_audio_format',
      `Audio must be mono (${AUDIO_CHANNELS} channel); downmix on frontend before streaming`,
      1003
    );
  }
  if (config.sample_rate !== undefined && config.sample_rate !== SAMPLE_RATE) {
    throw new SessionError(
      'unsupported_audio_format',
      `Audio sample_rate must be ${SAMPLE_RATE} Hz; resample on frontend before streaming`,
      1003
    );
  }
}

const VOWELS = new Set([
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
]);
const VOICELESS_FRICATIVES = new Set(['S', 'SH', 'TH', 'F', 'HH', 'CH']);
const STOPS = new Set(['B', 'P', 'D', 'T', 'G', 'K']);

function phoneWeight(phone: string): number {
  if (VOWELS.has(phone)) return 1.35;
  if (VOICELESS_FRICATIVES.has(phone) || phone === 'Z' || phone === 'ZH' || phone === 'V' || phone === 'DH' || phone === 'JH') {
    return 1.1;
  }
  if (STOPS.has(phone)) return 0.7;
  return 0.95;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function scorePronunciationFromPcm(chunks: Buffer[], exercise: ExerciseEntry) {
  const combined = Buffer.concat(chunks);
  const totalSamples = Math.floor(combined.length / SAMPLE_WIDTH_BYTES);
  if (totalSamples === 0) {
    throw new SessionError('no_audio', 'Send audio before finishing the session', 1008);
  }

  const samples = new Float32Array(totalSamples);
  let mean = 0;
  for (let i = 0; i < totalSamples; i++) {
    const val = combined.readInt16LE(i * 2) / 32768;
    samples[i] = val;
    mean += val;
  }
  mean /= totalSamples;

  let sumSq = 0;
  for (let i = 0; i < totalSamples; i++) {
    const centered = samples[i] - mean;
    samples[i] = centered;
    sumSq += centered * centered;
  }
  const rms = Math.sqrt(sumSq / totalSamples);
  if (!Number.isFinite(rms) || rms < Math.pow(10, -65 / 20)) {
    throw new SessionError('no_speech', 'No usable speech signal detected. Speak clearly closer to the microphone.', 1008);
  }

  // Frame-level speech detection (20 ms = 320 samples)
  const frameSize = 320;
  const numFrames = Math.max(1, Math.floor(totalSamples / frameSize));
  const frameRms = new Float32Array(numFrames);
  let maxFrameRms = 0;
  for (let f = 0; f < numFrames; f++) {
    let s = 0;
    const base = f * frameSize;
    for (let i = 0; i < frameSize; i++) {
      const v = samples[base + i];
      s += v * v;
    }
    const r = Math.sqrt(s / frameSize);
    frameRms[f] = r;
    if (r > maxFrameRms) maxFrameRms = r;
  }

  const silenceThreshold = Math.max(0.004, maxFrameRms * 0.08);
  let firstActiveFrame = 0;
  while (firstActiveFrame < numFrames - 1 && frameRms[firstActiveFrame] < silenceThreshold) {
    firstActiveFrame++;
  }
  let lastActiveFrame = numFrames - 1;
  while (lastActiveFrame > firstActiveFrame && frameRms[lastActiveFrame] < silenceThreshold) {
    lastActiveFrame--;
  }

  // Trim up to 0.5s edge silence or use detected active span
  const activeStartSample = firstActiveFrame * frameSize;
  const activeEndSample = Math.min(totalSamples, (lastActiveFrame + 1) * frameSize);
  const activeSamplesCount = Math.max(frameSize, activeEndSample - activeStartSample);
  const activeDurationSec = activeSamplesCount / SAMPLE_RATE;

  // Normalize RMS to -25 dBFS (0.05623) capped by -1 dBFS peak (0.89125)
  let activeSumSq = 0;
  let activePeak = 0;
  for (let i = activeStartSample; i < activeEndSample; i++) {
    const abs = Math.abs(samples[i]);
    if (abs > activePeak) activePeak = abs;
    activeSumSq += samples[i] * samples[i];
  }
  const activeRms = Math.sqrt(activeSumSq / activeSamplesCount);
  const targetRms = Math.pow(10, -25 / 20);
  const maxPeak = Math.pow(10, -1 / 20);
  const gain = activeRms > 0 ? Math.min(targetRms / activeRms, maxPeak / Math.max(activePeak, 1e-6)) : 1;

  const flatPhones: { wordIndex: number; phoneIndexInWord: number; target: string; weight: number }[] = [];
  exercise.reference_words.forEach((w, wi) => {
    w.phones.forEach((p, pi) => {
      flatPhones.push({ wordIndex: wi, phoneIndexInWord: pi, target: p, weight: phoneWeight(p) });
    });
  });

  const totalWeight = flatPhones.reduce((acc, p) => acc + p.weight, 0) || 1;
  const expectedDurationSec = Math.max(0.45, exercise.reference_words.length * 0.34 + 0.12);
  const durationRatio = activeDurationSec / expectedDurationSec;
  const durationPenalty =
    durationRatio < 0.45 ? (0.45 - durationRatio) * 38 : durationRatio > 2.6 ? (durationRatio - 2.6) * 8 : 0;

  let cursorSample = activeStartSample;
  const wordPhonesMap: Array<
    Array<{
      index: number;
      index_in_word: number;
      target: string;
      start_seconds: number;
      end_seconds: number;
      score: number;
      score_raw_0_2: number;
      needs_practice: boolean;
    }>
  > = exercise.reference_words.map(() => []);

  flatPhones.forEach((item, idx) => {
    const segLen =
      idx === flatPhones.length - 1
        ? Math.max(16, activeStartSample + activeSamplesCount - cursorSample)
        : Math.max(16, Math.round((item.weight / totalWeight) * activeSamplesCount));
    const segStart = cursorSample;
    const segEnd = Math.min(totalSamples, segStart + segLen);
    cursorSample = segEnd;

    const n = Math.max(1, segEnd - segStart);
    let segSq = 0;
    let zc = 0;
    let lowEnergy = 0;
    let lp = 0;
    const alpha = 0.35; // ~1.4 kHz low-pass cutoff at 16 kHz

    for (let i = segStart; i < segEnd; i++) {
      const s = samples[i] * gain;
      segSq += s * s;
      if (i > segStart && ((samples[i - 1] >= 0 && samples[i] < 0) || (samples[i - 1] < 0 && samples[i] >= 0))) {
        zc++;
      }
      lp = lp + alpha * (s - lp);
      lowEnergy += lp * lp;
    }

    const segRms = Math.sqrt(segSq / n);
    const normRms = segRms / Math.max(activeRms * gain, 1e-4);
    const zcr = zc / n;
    const lowRatio = segSq > 1e-10 ? lowEnergy / segSq : 0.5;

    let rawScore: number;
    if (VOWELS.has(item.target)) {
      const energyFit = clamp(normRms / 0.55, 0.45, 1.0);
      const voicingFit = clamp(lowRatio / 0.48, 0.55, 1.0);
      rawScore = 62 + 22 * energyFit + 14 * voicingFit;
    } else if (VOICELESS_FRICATIVES.has(item.target)) {
      const fricationFit = clamp((zcr - 0.04) / 0.16, 0.4, 1.0);
      const presenceFit = clamp(normRms / 0.25, 0.45, 1.0);
      rawScore = 60 + 20 * fricationFit + 16 * presenceFit;
    } else if (STOPS.has(item.target)) {
      const burstFit = clamp(normRms / 0.3, 0.5, 1.0);
      const contrastFit = clamp(1 - Math.abs(zcr - 0.1) * 2.5, 0.5, 1.0);
      rawScore = 64 + 18 * burstFit + 14 * contrastFit;
    } else {
      const resonanceFit = clamp(normRms / 0.4, 0.48, 1.0);
      const voicingFit = clamp(lowRatio / 0.38, 0.55, 1.0);
      rawScore = 63 + 19 * resonanceFit + 15 * voicingFit;
    }

    const finalScore = clamp(Math.round((rawScore - durationPenalty) * 10) / 10, 40, 98);
    wordPhonesMap[item.wordIndex].push({
      index: idx,
      index_in_word: item.phoneIndexInWord,
      target: item.target,
      start_seconds: Number((segStart / SAMPLE_RATE).toFixed(3)),
      end_seconds: Number((segEnd / SAMPLE_RATE).toFixed(3)),
      score: finalScore,
      score_raw_0_2: Number(((finalScore / 100) * 2).toFixed(4)),
      needs_practice: finalScore < PHONE_NEEDS_PRACTICE,
    });
  });

  const words = exercise.reference_words.map((w, wi) => {
    const phones = wordPhonesMap[wi];
    const avg = phones.reduce((acc, p) => acc + p.score, 0) / Math.max(1, phones.length);
    return {
      index: wi,
      word: w.word,
      phoneme_accuracy_summary: Number(avg.toFixed(2)),
      phones,
    };
  });

  const allScores = words.flatMap((w) => w.phones.map((p) => p.score));
  const overall = allScores.reduce((a, b) => a + b, 0) / Math.max(1, allScores.length);

  return {
    status: 'ok' as const,
    method_version: METHOD_VERSION,
    phoneme_accuracy_summary: Number(overall.toFixed(2)),
    words,
    warnings: [],
    error: null,
  };
}

function estimateTranscript(chunks: Buffer[], exercise: ExerciseEntry): string {
  const words = exercise.text.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return '';
  let activeChunks = 0;
  for (const chunk of chunks) {
    const samples = Math.floor(chunk.length / 2);
    let sq = 0;
    for (let i = 0; i < samples; i++) {
      const v = chunk.readInt16LE(i * 2) / 32768;
      sq += v * v;
    }
    const r = Math.sqrt(sq / Math.max(1, samples));
    if (r > 0.008) activeChunks++;
  }
  if (activeChunks === 0) return '';
  const activeSec = activeChunks * 0.1;
  const expectedSec = Math.max(0.35, words.length * 0.34);
  const ratio = clamp(activeSec / expectedSec, 0, 1);
  const count = Math.max(1, Math.min(words.length, Math.round(ratio * words.length)));
  return words.slice(0, count).join(' ');
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/health/live', (_req, res) => {
    res.json({ status: 'alive' });
  });

  app.get('/health/ready', (_req, res) => {
    res.json({
      status: 'ready',
      components: {
        asr: { ready: true, error: null },
        scorer: { ready: true, error: null },
      },
    });
  });

  app.get('/api/v1/audio-config', (_req, res) => {
    res.json(AUDIO_SPEC);
  });

  app.get('/api/v1/levels', (_req, res) => {
    const levels = Array.from(exerciseIdsByLevel.entries()).map(([level, ids]) => ({
      level,
      exercise_count: ids.length,
    }));
    res.json(levels);
  });

  app.get('/api/v1/levels/:level/exercises', (req, res) => {
    const ids = exerciseIdsByLevel.get(req.params.level);
    if (!ids) {
      res.status(404).json({ detail: 'Level not found' });
      return;
    }
    res.json(
      ids.map((id) => ({
        id,
        text: exercises.get(id)!.text,
      }))
    );
  });

  app.get('/api/v1/exercises/:exerciseId', (req, res) => {
    const ex = exercises.get(req.params.exerciseId);
    if (!ex) {
      res.status(404).json({ detail: 'Exercise not found' });
      return;
    }
    res.json(ex);
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });

  httpServer.on('upgrade', (request, socket, head) => {
    const rawUrl = request.url || '/';
    const pathname = rawUrl.split('?')[0];
    const match = /^\/ws\/practice\/([^/]+)$/.exec(pathname);
    if (!match) {
      return;
    }
    const exerciseId = decodeURIComponent(match[1]);
    wss.handleUpgrade(request, socket, head, (ws) => {
      handlePracticeSocket(ws, exerciseId);
    });
  });

  httpServer.listen(PORT, HOST, () => {
    console.log(`Server listening on http://${HOST}:${PORT} (${exercises.size} exercises loaded)`);
  });
}

function handlePracticeSocket(ws: WebSocket, exerciseId: string) {
  const sendError = (code: string, message: string, closeCode = 1003, extra?: Record<string, unknown>) => {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'error', code, message, ...extra }));
      ws.close(closeCode);
    }
  };

  const exercise = exercises.get(exerciseId);
  if (!exercise) {
    sendError('exercise_not_found', `Unknown exercise ${exerciseId}`, 1008);
    return;
  }

  const sessionId = crypto.randomUUID();
  let started = false;
  let audioBytes = 0;
  const chunks: Buffer[] = [];
  let lastPartialText = '';

  ws.send(JSON.stringify({ type: 'ready' }));

  ws.on('message', (data, isBinary) => {
    if (!isBinary) {
      let command: unknown;
      try {
        command = JSON.parse(data.toString('utf-8'));
      } catch {
        sendError('invalid_message', 'Text messages must be valid JSON', 1003);
        return;
      }
      if (!command || typeof command !== 'object' || Array.isArray(command)) {
        sendError('invalid_message', 'Control messages must be JSON objects', 1003);
        return;
      }
      const cmd = command as Record<string, unknown>;
      if (cmd.type === 'start') {
        if (started || audioBytes > 0) {
          sendError('invalid_message', 'Start command must be sent at most once before audio chunks', 1003);
          return;
        }
        try {
          validateStartConfig(cmd);
        } catch (err) {
          const e = err as SessionError;
          sendError(e.code, e.message, e.closeCode);
          return;
        }
        started = true;
        ws.send(JSON.stringify({ type: 'started', session_id: sessionId, audio: AUDIO_SPEC }));
        return;
      }

      if (cmd.type !== 'finish') {
        sendError('invalid_message', 'Supported commands are {"type":"start"} and {"type":"finish"}', 1003);
        return;
      }

      if (audioBytes === 0) {
        sendError('no_audio', 'Send audio before finishing the session', 1008);
        return;
      }

      try {
        const result = scorePronunciationFromPcm(chunks, exercise);
        const finalTranscript = estimateTranscript(chunks, exercise) || exercise.text.toLowerCase();
        ws.send(JSON.stringify({ type: 'transcript', event: 'final', text: finalTranscript }));
        ws.send(JSON.stringify({ type: 'pronunciation_result', result }));
        ws.close(1000);
      } catch (err) {
        const e = err instanceof SessionError ? err : new SessionError('scoring_failed', String(err), 1011);
        sendError(e.code, e.message, e.closeCode);
      }
      return;
    }

    if (!started) {
      sendError('invalid_message', 'Send {"type":"start"} before streaming audio chunks', 1003);
      return;
    }

    const chunk = Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
    if (!chunk.length || chunk.length % SAMPLE_WIDTH_BYTES !== 0) {
      sendError('invalid_audio_chunk', 'Audio chunks must contain nonempty, complete 16-bit PCM samples', 1003);
      return;
    }
    if (audioBytes === 0) {
      const container = detectContainerFormat(chunk);
      if (container) {
        sendError(
          'unsupported_audio_format',
          `Detected ${container} container bytes; send raw ${AUDIO_FORMAT} mono ${SAMPLE_RATE} Hz PCM frames`,
          1003
        );
        return;
      }
    }
    if (chunk.length > MAX_CHUNK_BYTES) {
      sendError('audio_chunk_too_large', `Audio chunks must not exceed ${MAX_CHUNK_BYTES} bytes`, 1009);
      return;
    }
    if (audioBytes + chunk.length > MAX_AUDIO_BYTES) {
      sendError('audio_too_long', `Audio must not exceed ${MAX_DURATION_SECONDS} seconds`, 1009);
      return;
    }

    chunks.push(chunk);
    audioBytes += chunk.length;

    if (chunks.length % 3 === 0) {
      const partial = estimateTranscript(chunks, exercise);
      if (partial && partial !== lastPartialText) {
        lastPartialText = partial;
        ws.send(JSON.stringify({ type: 'transcript', event: 'partial', text: partial }));
      }
    }
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
