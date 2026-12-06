import type { BackendKind } from '../lib/presets';
import type { HealthResponse } from '../lib/api';
import { formatElapsed, formatInt, formatMibToGb } from '../lib/format';

export interface Telemetry {
  tokens: number;
  tokensPerSec: number;
  elapsedMs: number;
  loopSuspected: boolean;
}

interface TopBarProps {
  backend: BackendKind;
  health: HealthResponse | null;
  healthOffline: boolean;
  switching: boolean;
  running: boolean;
  maxTokens: number;
  telemetry: Telemetry;
  onBackendChange: (backend: BackendKind) => void;
  onToggleControls: () => void;
}

type PillTone = 'ok' | 'warn' | 'accent' | 'danger' | 'muted';

function pillFor(
  health: HealthResponse | null,
  healthOffline: boolean,
  running: boolean,
): { label: string; tone: PillTone; title: string } {
  if (healthOffline || !health) {
    return { label: 'Backend offline', tone: 'danger', title: 'Cannot reach 127.0.0.1:8000' };
  }
  const vram =
    health.vram_used_mib != null && health.vram_total_mib != null && health.vram_total_mib > 0
      ? ` · VRAM ${formatMibToGb(health.vram_used_mib)}/${formatMibToGb(health.vram_total_mib)} GB`
      : '';
  switch (health.status) {
    case 'ready':
      return { label: `Ready${vram}`, tone: 'ok', title: `Backend ready${vram}` };
    case 'switching':
      return { label: `Switching${vram}`, tone: 'warn', title: 'Model switch in progress' };
    case 'busy':
      return {
        label: running ? `Generating${vram}` : `Busy${vram}`,
        tone: 'accent',
        title: 'Backend is generating',
      };
    case 'error':
      return {
        label: 'Error',
        tone: 'danger',
        title: health.error_detail ?? 'Backend reported an error',
      };
  }
}

const TONE_CLASSES: Record<PillTone, string> = {
  ok: 'border-ok/50 bg-ok/10 text-ok',
  warn: 'border-warn/50 bg-warn/10 text-warn',
  accent: 'border-accent/50 bg-accent/10 text-accent',
  danger: 'border-danger/50 bg-danger/10 text-danger',
  muted: 'border-subtle bg-elevated text-[#9CA3AF]',
};

export default function TopBar({
  backend,
  health,
  healthOffline,
  switching,
  running,
  maxTokens,
  telemetry,
  onBackendChange,
  onToggleControls,
}: TopBarProps) {
  const pill = pillFor(health, healthOffline, running);
  const switchDisabled = switching || running;

  return (
    <header className="flex h-[52px] shrink-0 items-center gap-3 border-b border-subtle bg-panel px-3 sm:px-4">
      <h1 className="shrink-0 text-[15px] font-semibold tracking-tight">Unlimited-SVG</h1>

      <div
        role="group"
        aria-label="Backend"
        className="flex shrink-0 overflow-hidden rounded-md border border-subtle"
      >
        <button
          type="button"
          aria-pressed={backend === 'vllm'}
          disabled={switchDisabled}
          onClick={() => onBackendChange('vllm')}
          className={`px-2.5 py-1.5 text-[13px] disabled:cursor-not-allowed disabled:opacity-50 ${
            backend === 'vllm' ? 'bg-accent text-white' : 'bg-elevated text-[#9CA3AF] hover:text-white'
          }`}
        >
          vLLM (WSL2)
        </button>
        <button
          type="button"
          aria-pressed={backend === 'hf'}
          disabled={switchDisabled}
          onClick={() => onBackendChange('hf')}
          className={`px-2.5 py-1.5 text-[13px] disabled:cursor-not-allowed disabled:opacity-50 ${
            backend === 'hf' ? 'bg-accent text-white' : 'bg-elevated text-[#9CA3AF] hover:text-white'
          }`}
        >
          HF Transformers
        </button>
      </div>

      <span
        title={pill.title}
        className={`hidden shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 text-[12px] font-medium sm:inline-flex ${TONE_CLASSES[pill.tone]}`}
      >
        <span className="h-2 w-2 rounded-full bg-current" aria-hidden="true" />
        {pill.label}
      </span>

      <div className="flex min-w-0 flex-1 items-center justify-center gap-2 text-[13px] text-[#9CA3AF] sm:gap-3">
        <span className="truncate">
          <span className="font-medium text-white">{formatInt(telemetry.tokens)}</span>
          {' / '}
          {formatInt(maxTokens)} tokens
        </span>
        <span className="hidden md:inline">{telemetry.tokensPerSec.toFixed(1)} tok/s</span>
        <span className="hidden md:inline">{formatElapsed(telemetry.elapsedMs)}</span>
        {telemetry.loopSuspected && (
          <span className="shrink-0 rounded-full border border-warn/50 bg-warn/10 px-2 py-0.5 text-[12px] font-medium text-warn">
            Loop Suspected
          </span>
        )}
      </div>

      <button
        type="button"
        onClick={onToggleControls}
        aria-label="Toggle controls panel"
        className="shrink-0 rounded-md border border-subtle bg-elevated px-3 py-1.5 text-[13px] text-white lg:hidden"
      >
        Controls
      </button>
    </header>
  );
}
