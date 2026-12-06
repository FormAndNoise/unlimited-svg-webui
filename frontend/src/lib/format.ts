/** Small display formatters shared by the top telemetry bar and tab title. */

export function formatInt(value: number): string {
  return Math.round(value).toLocaleString('en-US');
}

/** Milliseconds → `MM:SS` (minutes may exceed 59 on very long runs). */
export function formatElapsed(elapsedMs: number): string {
  const totalSeconds = Math.max(0, Math.floor(elapsedMs / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

export function progressPct(tokens: number, maxTokens: number): number {
  if (!maxTokens || maxTokens <= 0) return 0;
  return Math.min(100, Math.round((tokens / maxTokens) * 100));
}

export function formatMibToGb(mib: number): string {
  return (mib / 1024).toFixed(1);
}
