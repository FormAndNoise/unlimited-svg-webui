import { useMemo } from 'react';
import VirtualLines from './VirtualLines';
import { getContextLines, type ParseLocation } from '../lib/svg';

export type DrawerTab = 'stream' | 'diagnostics';

export interface Diagnostics {
  sourceText: string;
  error: ParseLocation | null;
  valid: boolean;
  elements: number;
  paths: number;
}

interface BottomDrawerProps {
  open: boolean;
  onToggle: () => void;
  tab: DrawerTab;
  onTabChange: (tab: DrawerTab) => void;
  streamText: string;
  highlightLine: number | null;
  diagnostics: Diagnostics | null;
}

const TAB_CLASS = (active: boolean): string =>
  `rounded-md px-2.5 py-1 text-[13px] ${
    active ? 'bg-elevated text-white' : 'text-[#9CA3AF] hover:text-white'
  }`;

export default function BottomDrawer({
  open,
  onToggle,
  tab,
  onTabChange,
  streamText,
  highlightLine,
  diagnostics,
}: BottomDrawerProps) {
  const lines = useMemo(() => (streamText ? streamText.split('\n') : []), [streamText]);
  const context = useMemo(() => {
    if (!diagnostics?.error) return [];
    return getContextLines(diagnostics.sourceText, diagnostics.error.line, 5);
  }, [diagnostics]);
  const errorCol = diagnostics?.error?.col ?? 1;

  return (
    <section aria-label="Output drawer" className="shrink-0 border-t border-subtle bg-panel">
      <div className="flex h-10 items-center gap-2 px-3">
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={open}
          aria-controls="drawer-body"
          aria-label={open ? 'Collapse output drawer' : 'Expand output drawer'}
          className="rounded-md border border-subtle bg-elevated px-2 py-1 text-[12px] text-white"
        >
          <span aria-hidden="true">{open ? '▾' : '▸'}</span>
        </button>
        <div role="tablist" aria-label="Output views" className="flex items-center gap-1">
          <button
            type="button"
            role="tab"
            id="tab-stream"
            aria-selected={tab === 'stream'}
            aria-controls="drawer-body"
            onClick={() => onTabChange('stream')}
            className={TAB_CLASS(tab === 'stream')}
          >
            Live Stream (output.txt)
          </button>
          <button
            type="button"
            role="tab"
            id="tab-diagnostics"
            aria-selected={tab === 'diagnostics'}
            aria-controls="drawer-body"
            onClick={() => onTabChange('diagnostics')}
            className={TAB_CLASS(tab === 'diagnostics')}
          >
            XML Diagnostics
            {diagnostics?.error && (
              <span className="ml-1.5 rounded-full bg-danger/20 px-1.5 py-0.5 font-mono text-[11px] text-danger">
                L{diagnostics.error.line}:C{diagnostics.error.col}
              </span>
            )}
          </button>
        </div>
        <span className="ml-auto hidden text-[12px] text-[#9CA3AF] sm:inline">
          {lines.length.toLocaleString('en-US')} lines
        </span>
      </div>

      {open && (
        <div id="drawer-body" role="tabpanel" aria-labelledby={tab === 'stream' ? 'tab-stream' : 'tab-diagnostics'} className="h-[220px] border-t border-subtle">
          {tab === 'stream' ? (
            <VirtualLines lines={lines} highlightLine={highlightLine} />
          ) : (
            <div className="h-full overflow-auto bg-app p-3 font-mono text-[12px] leading-[18px] text-[#D1D5DB]">
              {!diagnostics ? (
                <p className="text-[#9CA3AF]">
                  No diagnostics yet — run a generation and any XML problem will be reported here with its
                  exact line and column.
                </p>
              ) : (
                <div className="space-y-2">
                  <p>
                    {diagnostics.valid ? (
                      <span className="font-semibold text-ok">✓ Valid XML</span>
                    ) : (
                      <span className="font-semibold text-danger">✕ ParseError</span>
                    )}
                    <span className="text-[#9CA3AF]">
                      {'  ·  Elements: '}
                      {diagnostics.elements}
                      {'  ·  Paths: '}
                      {diagnostics.paths}
                    </span>
                  </p>
                  {diagnostics.error && (
                    <>
                      <p>
                        <span className="text-danger">
                          Line {diagnostics.error.line}, Column {diagnostics.error.col}
                        </span>
                        <span className="text-[#9CA3AF]"> — {diagnostics.error.message}</span>
                      </p>
                      <div aria-label="Error context (±5 lines)">
                        {context.map((row) => (
                          <div key={row.lineNo}>
                            <div className={`flex ${row.isError ? 'bg-danger/20 text-white' : ''}`}>
                              <span className="w-12 shrink-0 select-none pr-2 text-right text-[#6B7280]">
                                {row.lineNo}
                              </span>
                              <span className="whitespace-pre">{row.text || ' '}</span>
                            </div>
                            {row.isError && (
                              <div className="flex text-danger" aria-hidden="true">
                                <span className="w-12 shrink-0" />
                                <span className="whitespace-pre">
                                  {' '.repeat(Math.max(0, errorCol - 1) + 1)}^
                                </span>
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                  {diagnostics.valid && (
                    <p className="text-[#9CA3AF]">Markup parsed cleanly — no error location to inspect.</p>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
