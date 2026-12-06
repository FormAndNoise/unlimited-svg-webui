import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ChunkBuffer, DEFAULT_FLUSH_INTERVAL_MS, type ChunkMeta } from '../streamBuffer';

const meta = (n: number): ChunkMeta => ({
  token_count: n,
  tokens_per_sec: 42,
  elapsed_ms: n * 10,
  loop_suspected: false,
});

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('ChunkBuffer throttling', () => {
  it('defaults to a 200ms flush inside the blueprint 150–250ms range', () => {
    expect(DEFAULT_FLUSH_INTERVAL_MS).toBeGreaterThanOrEqual(150);
    expect(DEFAULT_FLUSH_INTERVAL_MS).toBeLessThanOrEqual(250);
    const buffer = new ChunkBuffer({ onFlush: () => undefined });
    expect(buffer.intervalMs).toBe(DEFAULT_FLUSH_INTERVAL_MS);
  });

  it('does not flush synchronously per chunk', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    buffer.append('<svg', meta(1));
    buffer.append('><path', meta(2));
    buffer.append(' d="M0"/>', meta(3));
    expect(onFlush).not.toHaveBeenCalled();
    vi.advanceTimersByTime(199);
    expect(onFlush).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(onFlush).toHaveBeenCalledTimes(1);
    expect(onFlush).toHaveBeenCalledWith('<svg><path d="M0"/>', meta(3));
  });

  it('coalesces a burst of chunks into one flush with complete text', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    const pieces = Array.from({ length: 1000 }, (_, i) => `<${i}>`);
    for (const piece of pieces) buffer.append(piece);
    vi.advanceTimersByTime(200);
    expect(onFlush).toHaveBeenCalledTimes(1);
    expect(onFlush.mock.calls[0][0]).toBe(pieces.join(''));
    expect(buffer.length).toBe(pieces.join('').length);
  });

  it('flushes again on the next window after new chunks arrive', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    buffer.append('a');
    vi.advanceTimersByTime(200);
    buffer.append('b');
    vi.advanceTimersByTime(200);
    expect(onFlush).toHaveBeenCalledTimes(2);
    expect(onFlush.mock.calls[1][0]).toBe('ab');
  });

  it('flushNow delivers immediately and cancels the pending timer', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    buffer.append('hello', meta(5));
    expect(buffer.hasPendingFlush()).toBe(true);
    buffer.flushNow();
    expect(onFlush).toHaveBeenCalledTimes(1);
    expect(onFlush).toHaveBeenCalledWith('hello', meta(5));
    vi.advanceTimersByTime(1000);
    expect(onFlush).toHaveBeenCalledTimes(1);
  });

  it('reset clears text and any pending flush', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    buffer.append('gone');
    buffer.reset();
    expect(buffer.getText()).toBe('');
    expect(buffer.hasPendingFlush()).toBe(false);
    vi.advanceTimersByTime(1000);
    expect(onFlush).not.toHaveBeenCalled();
  });

  it('dispose silences further appends', () => {
    const onFlush = vi.fn();
    const buffer = new ChunkBuffer({ onFlush });
    buffer.dispose();
    buffer.append('late');
    vi.advanceTimersByTime(1000);
    expect(onFlush).not.toHaveBeenCalled();
    expect(buffer.getText()).toBe('');
  });
});
