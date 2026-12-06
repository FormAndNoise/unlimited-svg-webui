import { useEffect, useRef, useState } from 'react';

const LINE_H = 18;
const OVERSCAN = 10;

interface VirtualLinesProps {
  lines: string[];
  /** 1-based line to scroll to and highlight (XML Diagnostics inspect jump). */
  highlightLine?: number | null;
}

/**
 * Virtualized mono line viewer for Live Stream (output.txt).
 * Only the visible window (± overscan) is in the DOM, so tens of
 * thousands of tokens render as a few dozen rows. Follows the tail
 * while streaming until the user scrolls up.
 */
export default function VirtualLines({ lines, highlightLine = null }: VirtualLinesProps) {
  const scrollerRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(180);
  const [following, setFollowing] = useState(true);
  const followingRef = useRef(true);

  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setViewportH(el.clientHeight));
    ro.observe(el);
    setViewportH(el.clientHeight);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = scrollerRef.current;
    if (el && followingRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [lines.length]);

  useEffect(() => {
    if (highlightLine == null) return;
    const el = scrollerRef.current;
    if (!el) return;
    followingRef.current = false;
    setFollowing(false);
    el.scrollTop = Math.max(0, (highlightLine - 1) * LINE_H - viewportH / 2);
    // viewportH is read once for the jump; line count changes re-render anyway.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [highlightLine, lines.length]);

  const handleScroll = (): void => {
    const el = scrollerRef.current;
    if (!el) return;
    setScrollTop(el.scrollTop);
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < LINE_H * 2;
    followingRef.current = nearBottom;
    setFollowing(nearBottom);
  };

  const start = Math.max(0, Math.floor(scrollTop / LINE_H) - OVERSCAN);
  const end = Math.min(lines.length, Math.ceil((scrollTop + viewportH) / LINE_H) + OVERSCAN);
  const visible = lines.slice(start, end);

  return (
    <div className="relative h-full">
      <div
        ref={scrollerRef}
        onScroll={handleScroll}
        role="log"
        aria-label="Live output text"
        className="h-full overflow-auto bg-app font-mono text-[12px] leading-[18px]"
      >
        <div
          className="relative w-max min-w-full"
          style={{ height: Math.max(lines.length * LINE_H, viewportH) }}
        >
          {visible.map((line, i) => {
            const lineNo = start + i + 1;
            const isHighlight = lineNo === highlightLine;
            return (
              <div
                key={lineNo}
                style={{ top: (lineNo - 1) * LINE_H }}
                className={`absolute left-0 right-0 flex ${
                  isHighlight ? 'bg-danger/25 text-white' : 'text-[#D1D5DB]'
                }`}
              >
                <span className="w-12 shrink-0 select-none pr-2 text-right text-[#6B7280]">
                  {lineNo}
                </span>
                <span className="whitespace-pre pr-6">{line || ' '}</span>
              </div>
            );
          })}
          {lines.length === 0 && (
            <p className="px-4 py-3 text-[#9CA3AF]">Waiting for output…</p>
          )}
        </div>
      </div>
      {following && lines.length > 0 && (
        <span className="pointer-events-none absolute right-3 top-2 rounded bg-elevated px-2 py-0.5 text-[11px] text-[#9CA3AF]">
          Following tail — scroll up to pause
        </span>
      )}
    </div>
  );
}
