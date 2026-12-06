import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  connectJobStream,
  MAX_ZERO_EVENT_RECONNECT_ATTEMPTS,
  type ChunkEvent,
  type JobStreamHandlers,
} from '../api';

type Listener = (ev: MessageEvent<string>) => void;

class MockEventSource {
  static instances: MockEventSource[] = [];

  readonly url: string;
  onerror: (() => void) | null = null;
  close = vi.fn(() => undefined);
  private listeners = new Map<string, Listener[]>();

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: Listener): void {
    const existing = this.listeners.get(type) ?? [];
    existing.push(listener);
    this.listeners.set(type, existing);
  }

  emit(type: string, data: unknown): void {
    const event = { data: typeof data === 'string' ? data : JSON.stringify(data) } as MessageEvent<string>;
    for (const listener of this.listeners.get(type) ?? []) listener(event);
  }

  emitChunk(offset: number): void {
    const chunk: ChunkEvent = {
      offset,
      text: `<chunk-${offset}>`,
      token_count: offset + 1,
      tokens_per_sec: 10,
      elapsed_ms: offset * 10,
      loop_suspected: false,
    };
    this.emit('chunk', chunk);
  }

  triggerTransportError(): void {
    this.onerror?.();
  }
}

function makeHandlers(): JobStreamHandlers {
  return {
    onChunk: vi.fn(),
    onDone: vi.fn(),
    onError: vi.fn(),
  };
}

describe('connectJobStream', () => {
  beforeEach(() => {
    MockEventSource.instances = [];
    vi.stubGlobal('EventSource', MockEventSource);
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('tracks the resume offset as the next chunk index (offset + 1), not characters', () => {
    const handlers = makeHandlers();
    const close = connectJobStream('job-1', 0, handlers);

    expect(MockEventSource.instances).toHaveLength(1);
    expect(MockEventSource.instances[0].url).toContain('/api/jobs/job-1/stream?offset=0');

    const first = MockEventSource.instances[0];
    first.emitChunk(0);
    first.emitChunk(1);
    first.emitChunk(2);
    expect(handlers.onChunk).toHaveBeenCalledTimes(3);

    first.triggerTransportError();
    vi.advanceTimersByTime(1000);

    expect(MockEventSource.instances).toHaveLength(2);
    // Character-count tracking would have produced a far larger offset;
    // chunk-index tracking resumes exactly at the next chunk.
    expect(MockEventSource.instances[1].url).toContain('/api/jobs/job-1/stream?offset=3');
    expect(handlers.onError).not.toHaveBeenCalled();

    close();
  });

  it('resumes from a restored chunk-index offset on reconnect', () => {
    const handlers = makeHandlers();
    const close = connectJobStream('job-2', 5, handlers);

    expect(MockEventSource.instances[0].url).toContain('offset=5');

    MockEventSource.instances[0].emitChunk(5);
    MockEventSource.instances[0].triggerTransportError();
    vi.advanceTimersByTime(1000);

    expect(MockEventSource.instances).toHaveLength(2);
    expect(MockEventSource.instances[1].url).toContain('offset=6');

    close();
  });

  it('stops after 5 consecutive zero-event failures and reports via onError once', () => {
    const handlers = makeHandlers();
    const close = connectJobStream('gone-job', 0, handlers);

    for (let attempt = 0; attempt < MAX_ZERO_EVENT_RECONNECT_ATTEMPTS; attempt += 1) {
      const current = MockEventSource.instances[MockEventSource.instances.length - 1];
      current.triggerTransportError();
      vi.advanceTimersByTime(1000);
    }

    expect(MockEventSource.instances).toHaveLength(MAX_ZERO_EVENT_RECONNECT_ATTEMPTS);
    expect(handlers.onChunk).not.toHaveBeenCalled();
    expect(handlers.onError).toHaveBeenCalledTimes(1);
    expect(handlers.onError).toHaveBeenCalledWith(expect.stringContaining('5 attempts'));

    // No further reconnects are scheduled after giving up.
    vi.advanceTimersByTime(10000);
    expect(MockEventSource.instances).toHaveLength(MAX_ZERO_EVENT_RECONNECT_ATTEMPTS);
    expect(handlers.onError).toHaveBeenCalledTimes(1);

    close();
  });

  it('does not count a drop after progress toward the zero-event cap', () => {
    const handlers = makeHandlers();
    const close = connectJobStream('job-3', 0, handlers);

    // Four zero-event failures, then progress on the fifth connection.
    for (let attempt = 0; attempt < 4; attempt += 1) {
      MockEventSource.instances[MockEventSource.instances.length - 1].triggerTransportError();
      vi.advanceTimersByTime(1000);
    }
    expect(MockEventSource.instances).toHaveLength(5);
    expect(handlers.onError).not.toHaveBeenCalled();

    const progressed = MockEventSource.instances[4];
    progressed.emitChunk(0);
    progressed.triggerTransportError();
    vi.advanceTimersByTime(1000);

    // Reconnected (not given up) because the dropped connection had an event.
    expect(MockEventSource.instances).toHaveLength(6);
    expect(MockEventSource.instances[5].url).toContain('offset=1');
    expect(handlers.onError).not.toHaveBeenCalled();

    close();
  });

  it('unsubscribe closes the source and prevents reconnects', () => {
    const handlers = makeHandlers();
    const close = connectJobStream('job-4', 0, handlers);

    close();
    expect(MockEventSource.instances[0].close).toHaveBeenCalled();

    MockEventSource.instances[0].triggerTransportError();
    vi.advanceTimersByTime(5000);
    expect(MockEventSource.instances).toHaveLength(1);
    expect(handlers.onError).not.toHaveBeenCalled();
  });
});
