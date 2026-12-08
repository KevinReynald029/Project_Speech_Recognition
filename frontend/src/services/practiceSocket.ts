// WebSocket client for ws://<backend>/ws/practice/{exercise_id}
// Protocol (backend/backend/app.py):
//   server -> {"type":"ready"}            client -> {"type":"start", audio:{...}}
//   client -> binary PCM16 16 kHz mono chunks (<= 128 KiB each)
//   server -> {"type":"transcript","event":"partial"|"final_segment"|"final","text":...}
//   client -> {"type":"finish"}
//   server -> {"type":"pronunciation_result","result":{...}}  (then closes) or {"type":"error",...}

export interface BackendPhone {
  index: number;
  index_in_word: number;
  target: string;
  start_seconds: number;
  end_seconds: number;
  score: number; // 0-100
  score_raw_0_2: number;
  needs_practice: boolean;
}

export interface BackendWord {
  index: number;
  word: string;
  phoneme_accuracy_summary: number; // 0-100
  phones: BackendPhone[];
}

export interface BackendResult {
  status: 'ok' | 'error';
  method_version?: string;
  phoneme_accuracy_summary: number | null; // 0-100
  words: BackendWord[];
  warnings: string[];
  error: { code: string; message: string } | null;
}

export class PracticeError extends Error {
  code: string;
  constructor(code: string, message: string) {
    super(message);
    this.code = code;
  }
}

export interface PracticeSessionHandlers {
  onTranscript?: (text: string, event: string) => void;
  onError?: (error: PracticeError) => void;
}

export function practiceSocketUrl(exerciseId: string, apiBase = ''): string {
  const path = `/ws/practice/${encodeURIComponent(exerciseId)}`;
  if (apiBase) {
    return apiBase.replace(/^http/, 'ws').replace(/\/$/, '') + path;
  }
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${scheme}://${window.location.host}${path}`;
}

export class PracticeSession {
  readonly result: Promise<BackendResult>;

  private ws: WebSocket;
  private queue: ArrayBuffer[] = [];
  private open = false; // true once "ready" arrived and "start" was sent
  private finishRequested = false;
  private settled = false;
  private closedByClient = false;
  private resolveResult!: (r: BackendResult) => void;
  private rejectResult!: (e: PracticeError) => void;

  constructor(url: string, private handlers: PracticeSessionHandlers = {}) {
    this.result = new Promise<BackendResult>((resolve, reject) => {
      this.resolveResult = resolve;
      this.rejectResult = reject;
    });
    this.result.catch(() => {}); // callers that never await it must not trigger unhandled rejections

    this.ws = new WebSocket(url);
    this.ws.binaryType = 'arraybuffer';
    this.ws.onmessage = (event) => this.handleMessage(event);
    this.ws.onerror = () =>
      this.fail(new PracticeError('connection_failed', 'Cannot reach the speech server.'));
    this.ws.onclose = () => {
      if (!this.settled && !this.closedByClient) {
        this.fail(new PracticeError('connection_closed', 'Connection to the speech server was lost.'));
      }
    };
  }

  /** Queues audio until the server is ready, then streams it. */
  sendAudio(chunk: ArrayBuffer): void {
    if (this.settled || this.finishRequested) return;
    if (this.open) this.ws.send(chunk);
    else this.queue.push(chunk);
  }

  /** Call after the last audio chunk; the server then returns the final transcript and scores. */
  finish(): void {
    if (this.settled || this.finishRequested) return;
    this.finishRequested = true;
    if (this.open) this.ws.send(JSON.stringify({ type: 'finish' }));
  }

  close(): void {
    this.closedByClient = true;
    this.queue = [];
    if (!this.settled) {
      this.settled = true;
      this.rejectResult(new PracticeError('cancelled', 'Session cancelled.'));
    }
    if (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING) {
      this.ws.close();
    }
  }

  private fail(error: PracticeError): void {
    if (this.settled) return;
    this.settled = true;
    this.queue = [];
    this.rejectResult(error);
    this.handlers.onError?.(error);
    if (this.ws.readyState === WebSocket.OPEN) this.ws.close();
  }

  private handleMessage(event: MessageEvent): void {
    if (typeof event.data !== 'string') return;
    let msg: any;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    switch (msg.type) {
      case 'ready':
        this.ws.send(
          JSON.stringify({
            type: 'start',
            audio: { format: 'pcm_s16le', channels: 1, sample_rate: 16000 },
          })
        );
        this.open = true;
        this.queue.forEach((c) => this.ws.send(c));
        this.queue = [];
        if (this.finishRequested) this.ws.send(JSON.stringify({ type: 'finish' }));
        break;
      case 'transcript':
        this.handlers.onTranscript?.(String(msg.text ?? ''), String(msg.event ?? ''));
        break;
      case 'pronunciation_result':
        if (!this.settled) {
          this.settled = true;
          this.resolveResult(msg.result as BackendResult);
        }
        break;
      case 'error':
        this.fail(new PracticeError(String(msg.code ?? 'error'), String(msg.message ?? 'Unknown error')));
        break;
      default:
        break; // "started" and unknown messages need no action
    }
  }
}
