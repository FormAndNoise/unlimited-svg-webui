import { useEffect, useRef, useState } from 'react';
import {
  PRESET_HINTS,
  PRESET_LABELS,
  TOKEN_QUICK_PICKS,
  buildCliFlags,
  formatParamNumber,
  samplingControlsDisabled,
  summaryBadge,
  type PresetId,
  type SamplingParams,
} from '../lib/presets';

export interface InputInfo {
  fileName: string;
  localPreviewUrl: string;
  origWidth: number | null;
  origHeight: number | null;
  inputId: string | null;
  hadAlpha: boolean;
  exifTransposed: boolean;
  paddedPreviewUrl: string | null;
}

interface LeftRailProps {
  input: InputInfo | null;
  preprocessBusy: boolean;
  preprocessError: string | null;
  onImageFile: (file: File) => void;
  preset: PresetId;
  onPresetChange: (preset: PresetId) => void;
  params: SamplingParams;
  onParamPatch: (patch: Partial<SamplingParams>) => void;
  running: boolean;
  canGenerate: boolean;
  generateHint: string | null;
  onGenerate: () => void;
  onCancel: () => void;
  cancelling: boolean;
  onCloseMobile: () => void;
}

const SECTION_TITLE = 'text-[12px] font-semibold uppercase tracking-wide text-[#9CA3AF]';

function SliderRow(props: {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disabled?: boolean;
  disabledHint?: string;
  onChange: (value: number) => void;
}) {
  const { id, label, value, min, max, step, disabled = false, disabledHint, onChange } = props;
  return (
    <div className={disabled ? 'opacity-45' : ''}>
      <div className="mb-1 flex items-center justify-between">
        <label htmlFor={id} className="text-[13px] text-white">
          {label}
        </label>
        <output htmlFor={id} className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[12px] text-[#F3F4F6]">
          {formatParamNumber(value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-disabled={disabled || undefined}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-[34px] w-full disabled:cursor-not-allowed"
      />
      {disabled && disabledHint && <p className="-mt-1 text-[12px] text-[#9CA3AF]">{disabledHint}</p>}
    </div>
  );
}

export default function LeftRail(props: LeftRailProps) {
  const {
    input,
    preprocessBusy,
    preprocessError,
    onImageFile,
    preset,
    onPresetChange,
    params,
    onParamPatch,
    running,
    canGenerate,
    generateHint,
    onGenerate,
    onCancel,
    cancelling,
    onCloseMobile,
  } = props;

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [accordionOpen, setAccordionOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const greedyDisabled = samplingControlsDisabled(params);

  const handleCopyFlags = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(buildCliFlags(params));
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const presetIds: PresetId[] = ['diagram', 'photo', 'custom'];

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between px-4 pt-3 lg:hidden">
        <span className="text-[13px] font-medium text-[#9CA3AF]">Controls</span>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close controls"
          className="rounded-md border border-subtle bg-elevated px-2.5 py-1 text-[13px] text-white"
        >
          Close
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {/* Input Card */}
        <section aria-labelledby="input-card-title" className="rounded-lg border border-subtle bg-elevated p-3">
          <h2 id="input-card-title" className={SECTION_TITLE}>
            Input image
          </h2>
          {input ? (
            <div className="mt-3 flex gap-3">
              <img
                src={input.localPreviewUrl}
                alt={`Input ${input.fileName}`}
                className="h-[88px] w-[88px] shrink-0 rounded-md border border-subtle bg-white object-contain"
              />
              <div className="min-w-0 flex-1">
                <p className="truncate text-[13px] font-medium text-white" title={input.fileName}>
                  {input.fileName}
                </p>
                <p className="mt-0.5 text-[12px] text-[#9CA3AF]">
                  {input.origWidth != null && input.origHeight != null
                    ? `${input.origWidth}×${input.origHeight} → 2048×2048`
                    : '→ 2048×2048 padded'}
                </p>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {input.exifTransposed && (
                    <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[11px] text-accent">
                      EXIF transposed
                    </span>
                  )}
                  {input.hadAlpha && (
                    <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[11px] text-accent">
                      Alpha → White
                    </span>
                  )}
                  {preprocessBusy && (
                    <span className="rounded-full bg-warn/15 px-2 py-0.5 text-[11px] text-warn">
                      Preprocessing…
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  disabled={running}
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-2 rounded-md border border-subtle bg-panel px-2.5 py-1 text-[12px] text-white disabled:opacity-50"
                >
                  Replace
                </button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const file = e.dataTransfer.files?.[0];
                if (file) onImageFile(file);
              }}
              className={`mt-3 flex w-full flex-col items-center gap-1 rounded-md border border-dashed px-3 py-5 text-center ${
                dragOver ? 'border-accent bg-accent/10' : 'border-subtle bg-panel'
              }`}
            >
              <span className="text-[13px] font-medium text-white">Drop PNG / JPG / WebP here</span>
              <span className="text-[12px] text-[#9CA3AF]">or click to choose · Ctrl+V to paste</span>
            </button>
          )}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="sr-only"
            aria-label="Choose an input image"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onImageFile(file);
              e.target.value = '';
            }}
          />
          {preprocessError && (
            <p role="alert" className="mt-2 text-[12px] text-danger">
              {preprocessError}
            </p>
          )}
        </section>

        {/* Preset segmented control */}
        <section aria-labelledby="preset-title">
          <h2 id="preset-title" className={SECTION_TITLE}>
            Preset
          </h2>
          <div
            role="radiogroup"
            aria-label="Sampling preset"
            className="mt-2 flex overflow-hidden rounded-md border border-subtle"
          >
            {presetIds.map((id) => (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={preset === id}
                disabled={running}
                onClick={() => onPresetChange(id)}
                className={`flex-1 px-2 py-2 text-[13px] disabled:opacity-50 ${
                  preset === id ? 'bg-accent text-white' : 'bg-elevated text-[#9CA3AF] hover:text-white'
                }`}
              >
                {PRESET_LABELS[id]}
              </button>
            ))}
          </div>
          <p className="mt-1.5 text-[12px] text-[#9CA3AF]">{PRESET_HINTS[preset]}</p>
        </section>

        {/* Token budget */}
        <section aria-labelledby="budget-title">
          <h2 id="budget-title" className={SECTION_TITLE}>
            Token budget
          </h2>
          <div className="mt-2 flex gap-1.5" role="group" aria-label="Token budget quick-pick">
            {TOKEN_QUICK_PICKS.map((tokens) => (
              <button
                key={tokens}
                type="button"
                aria-pressed={params.max_new_tokens === tokens}
                disabled={running}
                onClick={() => onParamPatch({ max_new_tokens: tokens })}
                className={`flex-1 rounded-md border px-1 py-1.5 text-[13px] disabled:opacity-50 ${
                  params.max_new_tokens === tokens
                    ? 'border-accent bg-accent text-white'
                    : 'border-subtle bg-elevated text-[#9CA3AF] hover:text-white'
                }`}
              >
                {tokens / 1000}k
              </button>
            ))}
          </div>
          <label htmlFor="token-budget-input" className="mt-2.5 block text-[13px] text-white">
            Exact budget (1–30,000)
          </label>
          <input
            id="token-budget-input"
            type="number"
            min={1}
            max={30000}
            step={1}
            value={params.max_new_tokens}
            disabled={running}
            onChange={(e) => {
              const value = Number(e.target.value);
              if (Number.isFinite(value)) onParamPatch({ max_new_tokens: value });
            }}
            className="mt-1 h-[34px] w-full rounded-md border border-subtle bg-elevated px-2.5 text-[13px] text-white disabled:opacity-50"
          />
        </section>

        {/* Sampling parameters accordion */}
        <section aria-labelledby="sampling-title" className="rounded-lg border border-subtle bg-elevated">
          <button
            type="button"
            id="sampling-title"
            aria-expanded={accordionOpen}
            aria-controls="sampling-panel"
            onClick={() => setAccordionOpen((v) => !v)}
            className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left"
          >
            <span className={SECTION_TITLE}>Sampling parameters</span>
            <span className="flex items-center gap-2">
              <span className="rounded-full bg-panel px-2 py-0.5 font-mono text-[11px] text-[#9CA3AF]">
                {summaryBadge(params)}
              </span>
              <span aria-hidden="true" className="text-[#9CA3AF]">
                {accordionOpen ? '▾' : '▸'}
              </span>
            </span>
          </button>
          {accordionOpen && (
            <div id="sampling-panel" className="space-y-3 border-t border-subtle px-3 py-3">
              <label htmlFor="do-sample-switch" className="flex items-center justify-between gap-3">
                <span>
                  <span className="block text-[13px] text-white">do_sample</span>
                  <span className="block text-[12px] text-[#9CA3AF]">
                    Off = greedy decoding (deterministic)
                  </span>
                </span>
                <input
                  id="do-sample-switch"
                  type="checkbox"
                  checked={params.do_sample}
                  disabled={running}
                  onChange={(e) => onParamPatch({ do_sample: e.target.checked })}
                  className="h-4 w-4 shrink-0"
                />
              </label>

              <SliderRow
                id="temperature-slider"
                label="temperature"
                value={params.temperature}
                min={0}
                max={1.5}
                step={0.05}
                disabled={greedyDisabled || running}
                disabledHint="Inactive during greedy decoding"
                onChange={(v) => onParamPatch({ temperature: v })}
              />
              <SliderRow
                id="top-p-slider"
                label="top_p"
                value={params.top_p}
                min={0.1}
                max={1}
                step={0.01}
                disabled={greedyDisabled || running}
                disabledHint="Inactive during greedy decoding"
                onChange={(v) => onParamPatch({ top_p: v })}
              />
              <SliderRow
                id="top-k-slider"
                label="top_k"
                value={params.top_k}
                min={0}
                max={200}
                step={1}
                disabled={greedyDisabled || running}
                disabledHint="Inactive during greedy decoding"
                onChange={(v) => onParamPatch({ top_k: v })}
              />
              <SliderRow
                id="repetition-slider"
                label="repetition_penalty"
                value={params.repetition_penalty}
                min={1}
                max={1.5}
                step={0.01}
                disabled={running}
                onChange={(v) => onParamPatch({ repetition_penalty: v })}
              />

              <button
                type="button"
                onClick={() => void handleCopyFlags()}
                className="w-full rounded-md border border-subtle bg-panel px-3 py-2 text-[13px] text-white hover:border-accent"
              >
                {copied ? 'Copied ✓' : 'Copy CLI Flags'}
              </button>
              {greedyDisabled && (
                <p className="text-[12px] text-[#9CA3AF]">
                  Greedy mode: temperature, top_p and top_k are sent but ignored by the sampler.
                </p>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Sticky footer */}
      <div className="shrink-0 border-t border-subtle bg-panel p-4">
        {running ? (
          <button
            type="button"
            onClick={onCancel}
            disabled={cancelling}
            className="h-[34px] w-full rounded-md bg-danger text-[14px] font-medium text-white disabled:opacity-60"
          >
            {cancelling ? 'Cancelling…' : 'Cancel'}
          </button>
        ) : (
          <button
            type="button"
            onClick={onGenerate}
            disabled={!canGenerate}
            aria-disabled={!canGenerate || undefined}
            className="h-[34px] w-full rounded-md bg-accent text-[14px] font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            Generate
          </button>
        )}
        {!running && generateHint && (
          <p className="mt-2 text-center text-[12px] text-[#9CA3AF]">{generateHint}</p>
        )}
      </div>
    </div>
  );
}
