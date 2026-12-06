import { useEffect, useMemo, useRef, useState } from 'react';
import TopBar, { type Telemetry } from './components/TopBar';
import LeftRail, { type InputInfo } from './components/LeftRail';
import CenterStage, {
  type Backdrop,
  type StageFailure,
  type ViewMode,
  type ZoomMode,
} from './components/CenterStage';
import BottomDrawer, { type Diagnostics, type DrawerTab } from './components/BottomDrawer';
import {
  applyParamPatch,
  clampParams,
  paramsForPreset,
  type BackendKind,
  type PresetId,
  type SamplingParams,
} from './lib/presets';
import {
  cancelJob,
  connectJobStream,
  createJob,
  fetchHealth,
  preprocessImage,
  switchBackend,
  type DoneEvent,
  type HealthResponse,
} from './lib/api';
import { ChunkBuffer } from './lib/streamBuffer';
import {
  extractParseLocation,
  repairedFilename,
  revokeObjectUrl,
  salvageSvg,
  summarizeSvg,
  svgTextToBlobUrl,
  validateSvg,
} from './lib/svg';
import { progressPct } from './lib/format';

const JOB_KEY = 'unlimited-svg:jobId';
const OFFSET_KEY = 'unlimited-svg:offset';

function storageGet(key: string): string | null {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}
function storageSet(key: string, value: string): void {
  try {
    sessionStorage.setItem(key, value);
  } catch {
    // sessionStorage unavailable (private mode etc.) — reconnect just won't persist.
  }
}
function storageRemove(key: string): void {
  try {
    sessionStorage.removeItem(key);
  } catch {
    // ignore
  }
}

/** Backend-returned preview URLs: absolute and /api… pass through; other absolute paths are served under /api. */
function resolveBackendUrl(url: string | null): string | null {
  if (!url) return null;
  if (/^https?:\/\//i.test(url) || url.startsWith('/api/') || url.startsWith('data:') || url.startsWith('blob:')) {
    return url;
  }
  if (url.startsWith('/')) return `/api${url}`;
  return url;
}

function downloadText(text: string, filename: string, mime: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => revokeObjectUrl(url), 1000);
}

const ZERO_TELEMETRY: Telemetry = { tokens: 0, tokensPerSec: 0, elapsedMs: 0, loopSuspected: false };

export default function App() {
  // Backend / health
  const [backend, setBackend] = useState<BackendKind>('vllm');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthOffline, setHealthOffline] = useState(false);
  const [switching, setSwitching] = useState(false);
  const [backendNotice, setBackendNotice] = useState<string | null>(null);

  // Controls (left rail)
  const [preset, setPreset] = useState<PresetId>('diagram');
  const [params, setParams] = useState<SamplingParams>(() => paramsForPreset('diagram'));
  const [input, setInput] = useState<InputInfo | null>(null);
  const [preprocessBusy, setPreprocessBusy] = useState(false);
  const [preprocessError, setPreprocessError] = useState<string | null>(null);

  // Job / stream
  const [jobId, setJobId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [telemetry, setTelemetry] = useState<Telemetry>(ZERO_TELEMETRY);
  const [streamText, setStreamText] = useState('');
  const [done, setDone] = useState<DoneEvent | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [rawResultText, setRawResultText] = useState<string | null>(null);
  const [salvagedText, setSalvagedText] = useState<string | null>(null);
  const [directSvgUrl, setDirectSvgUrl] = useState<string | null>(null);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [reconnected, setReconnected] = useState(false);
  const [announce, setAnnounce] = useState('');

  // Stage / drawer
  const [viewMode, setViewMode] = useState<ViewMode>('padded');
  const [backdrop, setBackdrop] = useState<Backdrop>('gray');
  const [zoom, setZoom] = useState<ZoomMode>('fit');
  const [wipe, setWipe] = useState(50);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>('stream');
  const [highlightLine, setHighlightLine] = useState<number | null>(null);
  const [railOpenMobile, setRailOpenMobile] = useState(false);
  const [copiedSvg, setCopiedSvg] = useState(false);

  const offsetRef = useRef(0);
  const switchingRef = useRef(false);
  const streamCloseRef = useRef<(() => void) | null>(null);
  const bufferRef = useRef<ChunkBuffer | null>(null);
  if (!bufferRef.current) {
    bufferRef.current = new ChunkBuffer({
      onFlush: (text, meta) => {
        setStreamText(text);
        if (meta) {
          setTelemetry({
            tokens: meta.token_count,
            tokensPerSec: meta.tokens_per_sec,
            elapsedMs: meta.elapsed_ms,
            loopSuspected: meta.loop_suspected,
          });
        }
        storageSet(OFFSET_KEY, String(offsetRef.current));
      },
    });
  }

  const previewText = salvagedText ?? rawResultText;
  const resultUrl = blobUrl ?? directSvgUrl;

  // Validate-then-Blob: only valid SVG text becomes a displayable Blob URL.
  useEffect(() => {
    if (!previewText || !validateSvg(previewText).valid) {
      setBlobUrl(null);
      return;
    }
    const url = svgTextToBlobUrl(previewText);
    setBlobUrl(url);
    return () => revokeObjectUrl(url);
  }, [previewText]);

  // Backend-hosted artifact fallback when done carries svg_url but no svg_text.
  useEffect(() => {
    if (!done || done.svg_text || !done.svg_url) return;
    let alive = true;
    const url = done.svg_url;
    fetch(url)
      .then((r) => (r.ok ? r.text() : Promise.reject(new Error(`Artifact fetch failed (${r.status})`))))
      .then((text) => {
        if (alive) setRawResultText(text);
      })
      .catch(() => {
        if (alive) setDirectSvgUrl(resolveBackendUrl(url));
      });
    return () => {
      alive = false;
    };
  }, [done]);

  // Health polling (synced backend unless a switch is in flight).
  useEffect(() => {
    let cancelled = false;
    const poll = async (): Promise<void> => {
      try {
        const h = await fetchHealth();
        if (cancelled) return;
        setHealth(h);
        setHealthOffline(false);
        setBackendNotice(null);
        if (!switchingRef.current) setBackend(h.backend);
      } catch {
        if (!cancelled) setHealthOffline(true);
      }
    };
    void poll();
    const timer = setInterval(() => void poll(), 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  // Biome-style completion handler (stable setters + refs only).
  const handleDone = (d: DoneEvent): void => {
    setRunning(false);
    setCancelling(false);
    setJobError(null);
    storageRemove(JOB_KEY);
    storageRemove(OFFSET_KEY);
    setDone(d);
    const bufferText = bufferRef.current?.getText() ?? '';
    setRawResultText(d.svg_text ?? (bufferText || null));
    setSalvagedText(null);
    if (d.valid_xml) {
      setAnnounce('Generation complete. The SVG is valid XML.');
      setViewMode((cur) => (cur === 'padded' ? 'result' : cur));
    } else {
      setAnnounce(`Generation finished (${d.finish_reason}). The output is not valid XML — Auto-Close or Inspect can help.`);
    }
  };

  const connectStream = (job: string, offset: number): void => {
    streamCloseRef.current?.();
    const buffer = bufferRef.current;
    if (!buffer) return;
    const close = connectJobStream(job, offset, {
      onChunk: (e) => {
        offsetRef.current = e.offset + 1;
        buffer.append(e.text, {
          token_count: e.token_count,
          tokens_per_sec: e.tokens_per_sec,
          elapsed_ms: e.elapsed_ms,
          loop_suspected: e.loop_suspected,
        });
      },
      onDone: (d) => {
        buffer.flushNow();
        handleDone(d);
      },
      onError: (message) => {
        buffer.flushNow();
        setRunning(false);
        setCancelling(false);
        setJobError(message);
        setAnnounce(`Generation failed. ${message}`);
        storageRemove(JOB_KEY);
        storageRemove(OFFSET_KEY);
      },
    });
    streamCloseRef.current = close;
  };

  // Reconnect to an in-flight job after a page refresh.
  const reconnectStartedRef = useRef(false);
  useEffect(() => {
    if (reconnectStartedRef.current) return;
    reconnectStartedRef.current = true;
    const savedJob = storageGet(JOB_KEY);
    if (!savedJob) return;
    const savedOffset = Number(storageGet(OFFSET_KEY) ?? '0') || 0;
    offsetRef.current = savedOffset;
    setJobId(savedJob);
    setRunning(true);
    setReconnected(true);
    setDrawerOpen(true);
    connectStream(savedJob, savedOffset);
    // connectStream closes over stable setters/refs; run once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Teardown on unmount.
  useEffect(() => {
    return () => {
      streamCloseRef.current?.();
      bufferRef.current?.dispose();
    };
  }, []);

  // Browser tab title: [42%] Unlimited-SVG while generating.
  useEffect(() => {
    const pct = progressPct(telemetry.tokens, params.max_new_tokens);
    document.title = running ? `[${pct}%] Unlimited-SVG` : 'Unlimited-SVG Workbench';
    return () => {
      document.title = 'Unlimited-SVG Workbench';
    };
  }, [running, telemetry.tokens, params.max_new_tokens]);

  const handlePresetChange = (id: PresetId): void => {
    setPreset(id);
    if (id !== 'custom') setParams(paramsForPreset(id));
  };

  const handleParamPatch = (patch: Partial<SamplingParams>): void => {
    const next = applyParamPatch(params, preset, patch);
    setParams(next.params);
    setPreset(next.preset);
  };

  const handleBackendChange = async (next: BackendKind): Promise<void> => {
    if (next === backend || running || switching) return;
    setBackend(next);
    switchingRef.current = true;
    setSwitching(true);
    setBackendNotice(null);
    try {
      const h = await switchBackend(next);
      setHealth(h);
      setHealthOffline(false);
      setBackend(next);
    } catch (e) {
      setBackendNotice(e instanceof Error ? e.message : 'Backend switch failed.');
    } finally {
      switchingRef.current = false;
      setSwitching(false);
    }
  };

  const handleImageFile = async (file: File): Promise<void> => {
    if (!file.type.startsWith('image/')) {
      setPreprocessError('That file is not an image. Use a PNG, JPG, or WebP image.');
      return;
    }
    const localUrl = URL.createObjectURL(file);
    const previous = input;
    setPreprocessError(null);
    setInput({
      fileName: file.name || 'pasted-image',
      localPreviewUrl: localUrl,
      origWidth: null,
      origHeight: null,
      inputId: null,
      hadAlpha: false,
      exifTransposed: false,
      paddedPreviewUrl: null,
    });
    if (previous?.localPreviewUrl && previous.localPreviewUrl !== localUrl) {
      revokeObjectUrl(previous.localPreviewUrl);
    }
    // Local dimensions for an instant readout while the server preprocesses.
    const dims = await new Promise<{ w: number; h: number } | null>((resolve) => {
      const img = new Image();
      img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
      img.onerror = () => resolve(null);
      img.src = localUrl;
    });
    if (dims) {
      setInput((cur) =>
        cur && cur.localPreviewUrl === localUrl
          ? { ...cur, origWidth: dims.w, origHeight: dims.h }
          : cur,
      );
    }
    setPreprocessBusy(true);
    try {
      const res = await preprocessImage(file);
      setInput((cur) =>
        cur && cur.localPreviewUrl === localUrl
          ? {
              ...cur,
              inputId: res.input_id,
              origWidth: res.orig_width,
              origHeight: res.orig_height,
              hadAlpha: res.had_alpha,
              exifTransposed: res.exif_transposed,
              paddedPreviewUrl: res.padded_preview_url,
            }
          : cur,
      );
    } catch (e) {
      setPreprocessError(
        e instanceof Error
          ? `${e.message} The image is previewed locally; Generate stays unavailable until the backend accepts it.`
          : 'The backend could not preprocess this image.',
      );
      setInput((cur) =>
        cur && cur.localPreviewUrl === localUrl ? { ...cur, inputId: null } : cur,
      );
    } finally {
      setPreprocessBusy(false);
    }
  };

  // Ctrl+V paste anywhere (except while typing in a form field).
  useEffect(() => {
    const onPaste = (e: ClipboardEvent): void => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
      const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith('image/'));
      const file = item?.getAsFile();
      if (file) void handleImageFile(file);
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
    // handleImageFile reads the current `input` for URL revocation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') setRailOpenMobile(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const handleGenerate = async (): Promise<void> => {
    if (!input?.inputId || running) return;
    setCancelling(false);
    setJobError(null);
    setDone(null);
    setRawResultText(null);
    setSalvagedText(null);
    setDirectSvgUrl(null);
    setHighlightLine(null);
    setReconnected(false);
    offsetRef.current = 0;
    bufferRef.current?.reset();
    setStreamText('');
    setTelemetry(ZERO_TELEMETRY);
    setDrawerTab('stream');
    setDrawerOpen(true);
    try {
      const { job_id } = await createJob({
        input_id: input.inputId,
        backend,
        params: clampParams(params),
      });
      setJobId(job_id);
      storageSet(JOB_KEY, job_id);
      storageSet(OFFSET_KEY, '0');
      setRunning(true);
      setAnnounce('Generation started.');
      connectStream(job_id, 0);
    } catch (e) {
      setJobError(e instanceof Error ? e.message : 'Could not start the generation job.');
      setAnnounce('Could not start generation.');
    }
  };

  const handleCancel = async (): Promise<void> => {
    if (!jobId || cancelling) return;
    setCancelling(true);
    try {
      await cancelJob(jobId);
      // The stream emits the final `done` (finish_reason: cancelled).
    } catch (e) {
      setCancelling(false);
      setJobError(e instanceof Error ? e.message : 'Could not cancel the job.');
    }
  };

  const failure = useMemo<StageFailure | null>(() => {
    if (running || !done || done.valid_xml) return null;
    if (salvagedText && validateSvg(salvagedText).valid) return null;
    const source = rawResultText ?? streamText;
    if (done.parse_error) return { ...done.parse_error, finishReason: done.finish_reason };
    const loc = extractParseLocation('', source);
    if (loc) return { ...loc, finishReason: done.finish_reason };
    return {
      line: 1,
      col: 1,
      message: 'Backend reported invalid XML without a location.',
      finishReason: done.finish_reason,
    };
  }, [running, done, salvagedText, rawResultText, streamText]);

  const diagnostics = useMemo<Diagnostics | null>(() => {
    const source = rawResultText ?? streamText;
    if (!source) return null;
    const summary = summarizeSvg(source);
    const error = done
      ? done.parse_error ?? summary.error
      : null; // stay quiet mid-stream: partial output is "invalid" by definition
    return {
      sourceText: source,
      error,
      valid: summary.valid,
      elements: summary.elements,
      paths: summary.paths,
    };
  }, [done, rawResultText, streamText]);

  const handleAutoClose = (): void => {
    const source = rawResultText ?? bufferRef.current?.getText() ?? streamText;
    if (!source) return;
    const repaired = salvageSvg(source);
    if (validateSvg(repaired).valid) {
      setSalvagedText(repaired);
      setViewMode('result');
      setAnnounce('Salvaged preview ready. The raw output text is unchanged.');
    } else {
      setJobError('Auto-close could not produce valid XML from this output. Use Inspect L:C to see where it breaks.');
    }
  };

  const handleInspect = (): void => {
    const line = failure?.line ?? diagnostics?.error?.line ?? null;
    if (line != null) setHighlightLine(line);
    setDrawerTab('diagnostics');
    setDrawerOpen(true);
  };

  const exportSvgText = salvagedText ?? rawResultText;
  const canExportSvg = !!(exportSvgText && validateSvg(exportSvgText).valid);
  const txtSource = bufferRef.current?.getText() || streamText;
  const canExportTxt = !!(txtSource || rawResultText);

  const handleDownloadSvg = (): void => {
    if (!exportSvgText) return;
    downloadText(
      exportSvgText,
      salvagedText ? repairedFilename('output.svg') : 'output.svg',
      'image/svg+xml',
    );
  };

  const handleDownloadTxt = (): void => {
    const text = txtSource || rawResultText;
    if (text) downloadText(text, 'output.txt', 'text/plain;charset=utf-8');
  };

  const handleCopySvg = async (): Promise<void> => {
    if (!exportSvgText) return;
    try {
      await navigator.clipboard.writeText(exportSvgText);
      setCopiedSvg(true);
      setTimeout(() => setCopiedSvg(false), 1600);
    } catch {
      setJobError('Copy failed — clipboard permission was denied by the browser.');
    }
  };

  const canGenerate = !!input?.inputId && !preprocessBusy && !switching && !running;
  const generateHint = running
    ? null
    : !input
      ? 'Add an input image to generate'
      : preprocessBusy
        ? 'Preprocessing image…'
        : switching
          ? 'Switching backend…'
          : !input.inputId
            ? 'Backend has not accepted this image yet'
            : healthOffline
              ? 'Backend offline — generation will fail until it reconnects'
              : null;

  const paddedUrl = input
    ? resolveBackendUrl(input.paddedPreviewUrl) ?? input.localPreviewUrl
    : null;

  return (
    <div className="flex h-full flex-col bg-app">
      <TopBar
        backend={backend}
        health={health}
        healthOffline={healthOffline}
        switching={switching}
        running={running}
        maxTokens={params.max_new_tokens}
        telemetry={telemetry}
        onBackendChange={(next) => void handleBackendChange(next)}
        onToggleControls={() => setRailOpenMobile((v) => !v)}
      />
      {healthOffline && (
        <p role="status" className="shrink-0 border-b border-danger/40 bg-danger/10 px-4 py-1.5 text-[13px] text-danger">
          Backend unreachable at 127.0.0.1:8000 — start Lin&apos;s FastAPI service in WSL2. The workbench stays
          usable offline; Generate needs the backend.
        </p>
      )}
      {backendNotice && (
        <p role="status" className="flex shrink-0 items-center gap-2 border-b border-warn/40 bg-warn/10 px-4 py-1.5 text-[13px] text-warn">
          <span className="min-w-0 flex-1">{backendNotice}</span>
          <button
            type="button"
            aria-label="Dismiss backend notice"
            onClick={() => setBackendNotice(null)}
            className="shrink-0 rounded border border-warn/50 px-1.5 text-[12px] text-warn"
          >
            ×
          </button>
        </p>
      )}

      <div className="flex min-h-0 flex-1">
        {railOpenMobile && (
          <button
            type="button"
            aria-label="Close controls overlay"
            onClick={() => setRailOpenMobile(false)}
            className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          />
        )}
        <aside
          aria-label="Controls"
          className={`fixed inset-y-0 left-0 z-40 w-[300px] max-w-[85vw] shrink-0 border-r border-subtle bg-panel shadow-xl transition-transform lg:static lg:z-auto lg:w-[280px] lg:translate-x-0 lg:shadow-none xl:w-[320px] ${
            railOpenMobile ? 'translate-x-0' : '-translate-x-full'
          }`}
        >
          <LeftRail
            input={input}
            preprocessBusy={preprocessBusy}
            preprocessError={preprocessError}
            onImageFile={(file) => void handleImageFile(file)}
            preset={preset}
            onPresetChange={handlePresetChange}
            params={params}
            onParamPatch={handleParamPatch}
            running={running}
            canGenerate={canGenerate}
            generateHint={generateHint}
            onGenerate={() => void handleGenerate()}
            onCancel={() => void handleCancel()}
            cancelling={cancelling}
            onCloseMobile={() => setRailOpenMobile(false)}
          />
        </aside>

        <div className="flex min-w-0 flex-1 flex-col">
          <CenterStage
            mode={viewMode}
            onModeChange={setViewMode}
            backdrop={backdrop}
            onBackdropChange={setBackdrop}
            zoom={zoom}
            onZoomChange={setZoom}
            paddedUrl={paddedUrl}
            resultUrl={resultUrl}
            wipe={wipe}
            onWipeChange={setWipe}
            failure={failure}
            salvaged={!!salvagedText}
            jobError={jobError}
            reconnected={reconnected}
            canExportSvg={canExportSvg}
            canExportTxt={canExportTxt}
            canCopySvg={canExportSvg}
            copiedSvg={copiedSvg}
            onDownloadSvg={handleDownloadSvg}
            onDownloadTxt={handleDownloadTxt}
            onCopySvg={() => void handleCopySvg()}
            onAutoClosePreview={handleAutoClose}
            onInspect={handleInspect}
          />
          <BottomDrawer
            open={drawerOpen}
            onToggle={() => setDrawerOpen((v) => !v)}
            tab={drawerTab}
            onTabChange={setDrawerTab}
            streamText={streamText}
            highlightLine={highlightLine}
            diagnostics={diagnostics}
          />
        </div>
      </div>

      <div aria-live="polite" className="sr-only">
        {announce}
      </div>
    </div>
  );
}
