/**
 * Backend client for the normalized API contract (ui_blueprint.md §4).
 *
 * All calls are relative (`/api/...`) so the Vite proxy forwards them to
 * Lin's FastAPI service on http://127.0.0.1:8000 in dev and preview.
 * Set VITE_API_BASE only when the backend is served from another origin.
 */
import type { BackendKind, SamplingParams } from './presets';

export type HealthStatus = 'ready' | 'switching' | 'busy' | 'error';

export interface HealthResponse {
  backend: BackendKind;
  status: HealthStatus;
  active_job_id: string | null;
  vram_used_mib: number | null;
  vram_total_mib: number | null;
  error_detail?: string;
}

export interface PreprocessResponse {
  input_id: string;
  orig_width: number;
  orig_height: number;
  had_alpha: boolean;
  exif_transposed: boolean;
  padded_preview_url: string;
}

export interface ParseErrorInfo {
  line: number;
  col: number;
  message: string;
}

export interface ChunkEvent {
  /** 0-based chunk index from the backend; resume with `offset + 1`. */
  offset: number;
  text: string;
  token_count: number;
  tokens_per_sec: number;
  elapsed_ms: number;
  loop_suspected: boolean;
}

export interface DoneEvent {
  finish_reason: string;
  valid_xml: boolean;
  svg_text?: string | null;
  parse_error?: ParseErrorInfo | null;
  svg_url?: string | null;
  txt_url?: string | null;
}

export interface CreateJobRequest {
  input_id: string;
  backend: BackendKind;
  params: SamplingParams;
}

export interface JobStreamHandlers {
  onChunk: (event: ChunkEvent) => void;
  onDone: (event: DoneEvent) => void;
  onError: (message: string) => void;
}

const API_BASE: string = import.meta.env.VITE_API_BASE ?? '';

/** Consecutive reconnect attempts with zero events before giving up. */
export const MAX_ZERO_EVENT_RECONNECT_ATTEMPTS = 5;

async function readErrorMessage(res: Response): Promise<string> {
  const fallback = `Request failed (${res.status} ${res.statusText})`;
  try {
    const data = (await res.json()) as { detail?: unknown; message?: unknown };
    if (typeof data.detail === 'string') return data.detail;
    if (typeof data.message === 'string') return data.message;
    return fallback;
  } catch {
    return fallback;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new Error('Backend unreachable at 127.0.0.1:8000 — is the FastAPI service running?');
  }
  if (!res.ok) throw new Error(await readErrorMessage(res));
  return (await res.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', { signal });
}

export async function switchBackend(backend: BackendKind): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/backend/switch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ backend }),
  });
}

export async function preprocessImage(file: File): Promise<PreprocessResponse> {
  const form = new FormData();
  form.append('file', file);
  return requestJson<PreprocessResponse>('/api/preprocess', { method: 'POST', body: form });
}

export async function createJob(body: CreateJobRequest): Promise<{ job_id: string }> {
  return requestJson<{ job_id: string }>('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function cancelJob(jobId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  }).catch(() => {
    throw new Error('Could not reach the backend to cancel the job.');
  });
  if (!res.ok) throw new Error(await readErrorMessage(res));
}

/**
 * Subscribe to a job's SSE stream, resuming from a chunk-index `offset`
 * (the next chunk index to request; used to reconnect after a page
 * refresh). Connection drops auto-retry with the current offset, but
 * only up to MAX_ZERO_EVENT_RECONNECT_ATTEMPTS consecutive attempts
 * that receive zero events — after that the stream closes and `onError`
 * fires so the caller can clear the stale job. Returns an unsubscribe
 * function.
 */
export function connectJobStream(
  jobId: string,
  offset: number,
  handlers: JobStreamHandlers,
): () => void {
  let closed = false;
  let source: EventSource | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let currentOffset = offset;
  let consecutiveZeroEventFailures = 0;
  let receivedEventOnConnection = false;

  const close = (): void => {
    closed = true;
    if (retryTimer !== null) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (source) {
      source.close();
      source = null;
    }
  };

  const scheduleReconnect = (): void => {
    if (closed || retryTimer !== null) return;
    if (source) {
      source.close();
      source = null;
    }
    retryTimer = setTimeout(() => {
      retryTimer = null;
      connect();
    }, 1000);
  };

  const connect = (): void => {
    if (closed) return;
    receivedEventOnConnection = false;
    const url = `${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/stream?offset=${currentOffset}`;
    source = new EventSource(url);

    source.addEventListener('chunk', (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent<string>).data) as ChunkEvent;
        receivedEventOnConnection = true;
        consecutiveZeroEventFailures = 0;
        currentOffset = (data.offset ?? 0) + 1;
        handlers.onChunk(data);
      } catch {
        // Ignore malformed keep-alive frames.
      }
    });

    source.addEventListener('done', (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent<string>).data) as DoneEvent;
        close();
        handlers.onDone(data);
      } catch {
        close();
        handlers.onError('Received a malformed completion event from the backend.');
      }
    });

    source.addEventListener('error', (ev) => {
      const raw = (ev as MessageEvent<string>).data;
      if (typeof raw === 'string' && raw) {
        // Named server `error` event carrying a message.
        let message = 'The generation job failed.';
        try {
          const parsed = JSON.parse(raw) as { message?: unknown; detail?: unknown };
          if (typeof parsed.message === 'string') message = parsed.message;
          else if (typeof parsed.detail === 'string') message = parsed.detail as string;
        } catch {
          message = raw;
        }
        close();
        handlers.onError(message);
      }
      // No data: transport drop — onerror below schedules the reconnect.
    });

    source.onerror = () => {
      if (closed) return;
      if (receivedEventOnConnection) {
        // Progress was made on this connection, so a drop is a fresh
        // transient failure: reconnect without counting toward the cap.
        consecutiveZeroEventFailures = 0;
        scheduleReconnect();
        return;
      }
      consecutiveZeroEventFailures += 1;
      if (consecutiveZeroEventFailures >= MAX_ZERO_EVENT_RECONNECT_ATTEMPTS) {
        close();
        handlers.onError(
          `Could not reconnect to the generation stream after ${MAX_ZERO_EVENT_RECONNECT_ATTEMPTS} attempts. ` +
            'The saved job may no longer exist (for example after a backend restart), so it was cleared. ' +
            'Start a new generation to retry.',
        );
        return;
      }
      scheduleReconnect();
    };
  };

  connect();
  return close;
}
