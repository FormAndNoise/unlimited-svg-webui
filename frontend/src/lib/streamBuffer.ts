/**
 * Off-React mutable chunk buffer for the live token stream.
 *
 * SSE chunks are appended to a plain array outside React state. The UI is
 * flushed at most once per interval (default 200ms, blueprint range
 * 150–250ms), so a 30,000-token run never re-renders per token and never
 * freezes the DOM. The flushed snapshot is a single string the virtualized
 * line viewer consumes.
 */

export interface ChunkMeta {
  token_count: number;
  tokens_per_sec: number;
  elapsed_ms: number;
  loop_suspected: boolean;
}

export interface ChunkBufferOptions {
  intervalMs?: number;
  onFlush: (text: string, meta: ChunkMeta | null) => void;
}

export const DEFAULT_FLUSH_INTERVAL_MS = 200;

export class ChunkBuffer {
  readonly intervalMs: number;
  private readonly onFlush: ChunkBufferOptions['onFlush'];
  private chunks: string[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;
  private lastMeta: ChunkMeta | null = null;
  private disposed = false;

  constructor(options: ChunkBufferOptions) {
    this.onFlush = options.onFlush;
    this.intervalMs = options.intervalMs ?? DEFAULT_FLUSH_INTERVAL_MS;
  }

  append(text: string, meta?: ChunkMeta): void {
    if (this.disposed) return;
    if (meta) this.lastMeta = meta;
    if (!text) return;
    this.chunks.push(text);
    this.schedule();
  }

  /** Immediate flush (used on done/cancel); clears any pending timer. */
  flushNow(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.onFlush(this.getText(), this.lastMeta);
  }

  getText(): string {
    return this.chunks.join('');
  }

  get length(): number {
    return this.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  }

  get meta(): ChunkMeta | null {
    return this.lastMeta;
  }

  hasPendingFlush(): boolean {
    return this.timer !== null;
  }

  reset(): void {
    this.chunks = [];
    this.lastMeta = null;
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  dispose(): void {
    this.reset();
    this.disposed = true;
  }

  private schedule(): void {
    if (this.timer !== null) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.flushNow();
    }, this.intervalMs);
  }
}
