import type { ReactNode } from 'react';
import type { ParseLocation } from '../lib/svg';

export type ViewMode = 'padded' | 'result' | 'split' | 'side' | 'onion';
export type Backdrop = 'white' | 'gray' | 'checker';
export type ZoomMode = 'fit' | '100' | '200';

export interface StageFailure extends ParseLocation {
  finishReason: string;
}

interface CenterStageProps {
  mode: ViewMode;
  onModeChange: (mode: ViewMode) => void;
  backdrop: Backdrop;
  onBackdropChange: (backdrop: Backdrop) => void;
  zoom: ZoomMode;
  onZoomChange: (zoom: ZoomMode) => void;
  paddedUrl: string | null;
  resultUrl: string | null;
  wipe: number;
  onWipeChange: (value: number) => void;
  failure: StageFailure | null;
  salvaged: boolean;
  jobError: string | null;
  reconnected: boolean;
  canExportSvg: boolean;
  canExportTxt: boolean;
  canCopySvg: boolean;
  copiedSvg: boolean;
  onDownloadSvg: () => void;
  onDownloadTxt: () => void;
  onCopySvg: () => void;
  onAutoClosePreview: () => void;
  onInspect: () => void;
}

const SELECT_CLASS =
  'h-[34px] rounded-md border border-subtle bg-elevated px-2 text-[13px] text-white';
const EXPORT_CLASS =
  'h-[34px] rounded-md border border-subtle bg-elevated px-3 text-[13px] text-white disabled:cursor-not-allowed disabled:opacity-45';

const BACKDROP_CLASS: Record<Backdrop, string> = {
  white: 'bg-white',
  gray: 'bg-[#7F7F7F]',
  checker: 'checkerboard',
};

function Chip({ children }: { children: ReactNode }) {
  return (
    <span className="absolute left-2 top-2 z-10 rounded bg-black/60 px-2 py-0.5 text-[11px] font-medium text-white">
      {children}
    </span>
  );
}

function EmptyState({ title, hint }: { title: string; hint: string }) {
  return (
    <div className="flex h-full w-full items-center justify-center px-6">
      <div className="flex max-w-md flex-col items-center gap-1 rounded-lg bg-white/75 px-6 py-4 text-center shadow-sm">
        <p className="text-[15px] font-medium text-[#374151]">{title}</p>
        <p className="text-[13px] text-[#4B5563]">{hint}</p>
      </div>
    </div>
  );
}

export default function CenterStage(props: CenterStageProps) {
  const {
    mode,
    onModeChange,
    backdrop,
    onBackdropChange,
    zoom,
    onZoomChange,
    paddedUrl,
    resultUrl,
    wipe,
    onWipeChange,
    failure,
    salvaged,
    jobError,
    reconnected,
    canExportSvg,
    canExportTxt,
    canCopySvg,
    copiedSvg,
    onDownloadSvg,
    onDownloadTxt,
    onCopySvg,
    onAutoClosePreview,
    onInspect,
  } = props;

  const cancelled = failure?.finishReason === 'cancelled';
  const fillImg = 'absolute inset-0 h-full w-full object-contain';

  // Square 1:1 box: width-driven (aspect-ratio), capped by viewport height
  // via dvh so Fit never overflows vertically; 100%/200% use true pixels
  // and scroll. Block + mx-auto keeps oversized boxes scrollable from the
  // top-left instead of centering them out of reach.
  const squareBox = (children: ReactNode): ReactNode => (
    <div
      className="relative mx-auto shrink-0"
      style={
        zoom === 'fit'
          ? { width: 'min(100%, calc(100dvh - 330px))', aspectRatio: '1 / 1' }
          : {
              width: zoom === '100' ? 2048 : 4096,
              height: zoom === '100' ? 2048 : 4096,
            }
      }
    >
      {children}
    </div>
  );

  const renderStage = (): ReactNode => {
    if (mode === 'side') {
      return (
        <div
          className="mx-auto grid w-full grid-cols-2 divide-x divide-black/20"
          style={{ height: 'max(280px, calc(100dvh - 330px))' }}
        >
          <div className="relative flex items-center justify-center overflow-hidden">
            <Chip>Padded Input</Chip>
            {paddedUrl ? (
              <img src={paddedUrl} alt="Padded input (2048×2048)" className="max-h-full max-w-full object-contain" />
            ) : (
              <EmptyState title="No input yet" hint="Add an image in the controls panel." />
            )}
          </div>
          <div className="relative flex items-center justify-center overflow-hidden">
            <Chip>Result</Chip>
            {resultUrl ? (
              <img src={resultUrl} alt="Generated SVG result" className="max-h-full max-w-full object-contain" />
            ) : (
              <EmptyState title="No result yet" hint="Run Generate to render the SVG here." />
            )}
          </div>
        </div>
      );
    }

    if (mode === 'padded') {
      return paddedUrl ? (
        squareBox(<img src={paddedUrl} alt="Padded input (2048×2048)" className={fillImg} />)
      ) : (
        squareBox(
          <EmptyState
            title="Padded Input"
            hint="Drop an image, paste with Ctrl+V, or click the input card — the 2048×2048 padded preview appears here."
          />,
        )
      );
    }

    if (mode === 'result') {
      return resultUrl ? (
        squareBox(<img src={resultUrl} alt="Generated SVG result" className={fillImg} />)
      ) : (
        squareBox(
          <EmptyState
            title="Result"
            hint="No valid SVG to show yet. Generate a run, or use Auto-Close & Preview to salvage partial output."
          />,
        )
      );
    }

    if (mode === 'split') {
      return squareBox(
        <>
          <Chip>Split Wipe</Chip>
          {paddedUrl && <img src={paddedUrl} alt="Padded input" className={fillImg} />}
          {resultUrl && (
            <img
              src={resultUrl}
              alt="Generated SVG result"
              className={fillImg}
              style={{ clipPath: `inset(0 ${100 - wipe}% 0 0)` }}
            />
          )}
          {!paddedUrl && !resultUrl && (
            <EmptyState title="Split Wipe" hint="Generate a run to compare input and result." />
          )}
          <div
            aria-hidden="true"
            className="absolute inset-y-0 w-0.5 bg-accent"
            style={{ left: `${wipe}%` }}
          />
        </>,
      );
    }

    // onion
    return squareBox(
      <>
        <Chip>Onion Skin</Chip>
        {paddedUrl && <img src={paddedUrl} alt="Padded input" className={fillImg} />}
        {resultUrl && (
          <img src={resultUrl} alt="Generated SVG result overlaid on input" className={`${fillImg} opacity-50`} />
        )}
        {!paddedUrl && !resultUrl && (
          <EmptyState title="Onion Skin" hint="Generate a run to overlay the result on the input." />
        )}
      </>,
    );
  };

  return (
    <main aria-label="Canvas stage" className="flex min-w-[320px] flex-1 flex-col bg-app lg:min-w-[480px]">
      {/* Viewport toolbar */}
      <div className="flex flex-wrap items-center gap-2 border-b border-subtle bg-panel px-3 py-2">
        <label className="flex items-center gap-1.5 text-[12px] text-[#9CA3AF]">
          Mode
          <select
            aria-label="View mode"
            value={mode}
            onChange={(e) => onModeChange(e.target.value as ViewMode)}
            className={SELECT_CLASS}
          >
            <option value="padded">Padded Input</option>
            <option value="result">Result</option>
            <option value="split">Split Wipe</option>
            <option value="side">Side-by-Side</option>
            <option value="onion">Onion Skin</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-[12px] text-[#9CA3AF]">
          Backdrop
          <select
            aria-label="Canvas backdrop"
            value={backdrop}
            onChange={(e) => onBackdropChange(e.target.value as Backdrop)}
            className={SELECT_CLASS}
          >
            <option value="white">White</option>
            <option value="gray">Gray #7F7F7F</option>
            <option value="checker">Checker</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-[12px] text-[#9CA3AF]">
          Zoom
          <select
            aria-label="Zoom"
            value={zoom}
            onChange={(e) => onZoomChange(e.target.value as ZoomMode)}
            className={SELECT_CLASS}
          >
            <option value="fit">Fit</option>
            <option value="100">100%</option>
            <option value="200">200%</option>
          </select>
        </label>

        <span className="mx-1 hidden h-6 w-px bg-subtle sm:block" aria-hidden="true" />

        <button
          type="button"
          onClick={onDownloadSvg}
          disabled={!canExportSvg}
          title={canExportSvg ? 'Download the SVG (repaired file when salvaged)' : 'No SVG available to download yet'}
          className="h-[34px] rounded-md bg-accent px-3 text-[13px] font-medium text-white disabled:cursor-not-allowed disabled:opacity-45"
        >
          Download .svg
        </button>
        <button
          type="button"
          onClick={onDownloadTxt}
          disabled={!canExportTxt}
          title={canExportTxt ? 'Download raw model output (output.txt)' : 'No output text available yet'}
          className={EXPORT_CLASS}
        >
          Download output.txt
        </button>
        <button
          type="button"
          onClick={onCopySvg}
          disabled={!canCopySvg}
          title={canCopySvg ? 'Copy SVG markup to the clipboard' : 'No SVG available to copy yet'}
          className={EXPORT_CLASS}
        >
          {copiedSvg ? 'Copied ✓' : 'Copy SVG'}
        </button>
      </div>

      {mode === 'split' && (
        <div className="flex items-center gap-3 border-b border-subtle bg-panel px-3 py-2">
          <label htmlFor="wipe-position" className="text-[12px] text-[#9CA3AF]">
            Wipe position
          </label>
          <input
            id="wipe-position"
            type="range"
            min={0}
            max={100}
            step={1}
            value={wipe}
            onChange={(e) => onWipeChange(Number(e.target.value))}
            className="h-[34px] flex-1"
            aria-valuetext={`${wipe}% result visible`}
          />
          <output htmlFor="wipe-position" className="font-mono text-[12px] text-white">
            {wipe}%
          </output>
        </div>
      )}

      {reconnected && (
        <p role="status" className="border-b border-accent/40 bg-accent/10 px-3 py-2 text-[13px] text-accent">
          Reconnected to the in-flight job after refresh — stream resumed from the saved offset.
        </p>
      )}

      {jobError && (
        <div role="alert" className="border-b border-danger/40 bg-danger/10 px-3 py-2 text-[13px] text-danger">
          {jobError}
        </div>
      )}

      {!failure && salvaged && (
        <p role="status" className="border-b border-ok/40 bg-ok/10 px-3 py-2 text-[13px] text-ok">
          Showing a salvaged preview — the raw output.txt is unchanged. Downloads export the repaired file.
        </p>
      )}

      {failure && (
        <div
          role="alert"
          className={`flex flex-wrap items-center gap-2 border-b px-3 py-2 text-[13px] ${
            cancelled
              ? 'border-warn/40 bg-warn/10 text-warn'
              : 'border-danger/40 bg-danger/10 text-danger'
          }`}
        >
          <span className="min-w-0 flex-1">
            {cancelled
              ? 'Generation cancelled — partial output preserved. '
              : 'Output is not valid XML. '}
            {failure.message}{' '}
            <span className="font-mono">
              (Line {failure.line}, Column {failure.col})
            </span>
          </span>
          <button
            type="button"
            onClick={onAutoClosePreview}
            className="rounded-md bg-accent px-3 py-1.5 text-[13px] font-medium text-white"
          >
            Auto-Close &amp; Preview
          </button>
          <button
            type="button"
            onClick={onInspect}
            className="rounded-md border border-current px-3 py-1.5 text-[13px] font-medium"
          >
            Inspect L:C
          </button>
        </div>
      )}

      {/* 1:1 viewport */}
      <div className={`flex-1 overflow-auto p-4 ${BACKDROP_CLASS[backdrop]}`}>{renderStage()}</div>
    </main>
  );
}
