# Unlimited-SVG Workbench — Frontend (Phase 2B)

TypeScript + React (Vite + Tailwind) implementation of the locked design in `ui_blueprint.md`:
Top Run Bar, collapsible Left Rail with sticky Generate/Cancel footer, dominant 1:1 Center
Stage, and a collapsible Bottom Drawer (live stream + XML diagnostics).

## Run

Backend first (Lin's FastAPI service, WSL2, `http://127.0.0.1:8000`), then:

```bash
npm install
npm run dev      # http://localhost:5173 — Vite proxies /api to 127.0.0.1:8000 (SSE unbuffered)
npm run build    # typecheck + production build to dist/
npm run preview  # serve dist/ with the same /api proxy
npm test         # vitest (preset coupling, SVG salvage/location, chunk buffer, SSE stream offset/reconnect)
```

## Key implementation decisions

- **SVG safety:** model output is validated with `DOMParser('image/svg+xml')` plus a
  deterministic tag-stack scan, then rendered only as a Blob URL inside `<img>`
  (revoked on replace/unmount). Never `dangerouslySetInnerHTML` / inline `<svg>` injection.
- **Streaming:** SSE chunks land in an off-React mutable buffer (`src/lib/streamBuffer.ts`),
  flushed to React every 200 ms. `Live Stream (output.txt)` is a hand-rolled virtualized
  line list (visible window only) with tail-following that pauses on scroll-up.
- **Reconnect:** the active `job_id` + chunk-index offset persist in `sessionStorage`;
  a refresh reconnects to `/api/jobs/{id}/stream?offset=…`, where `offset` is the next
  chunk index to request (`ChunkEvent.offset + 1`). Pre-refresh text itself is
  not recoverable client-side (the server only resumes forward), so the stream restarts
  from the saved offset — diagnostics/salvage then cover the resumed tail. Reconnects
  are bounded: after 5 consecutive attempts that receive zero events the stream closes
  and reports via `onError`, so the saved (stale) job is cleared instead of retrying forever.
- **Failure recovery is non-blocking:** invalid/truncated output keeps the canvas up
  behind an amber/red banner with one-click `Auto-Close & Preview` (client-side salvage
  exported as `output-repaired.svg`; raw `output.txt` is never modified) and
  `Inspect L:C` (jumps to XML Diagnostics at the exact line/column, ±5 lines context).
- **Presets:** Diagram/CAD defaults greedy (`do_sample=false`); any sampling edit demotes
  to Custom (token-budget edits do not); greedy disables temperature/top_p/top_k in place.
- **Exports** are local Blob downloads of the exact streamed text (deterministic and
  offline-friendly); the backend artifact endpoints remain available as a fallback path.

## Assumptions (confirm against Lin's implementation)

1. `POST /api/jobs` `params` keys mirror the preset table:
   `do_sample, temperature, top_p, top_k, repetition_penalty, max_new_tokens`.
2. SSE `ChunkEvent.offset` is a 0-based chunk index; reconnect resumes at
   `offset + 1` via `?offset=` (confirmed in Phase 3 — it is not a character offset).
3. `padded_preview_url` is absolute or `/api…`; other absolute paths are served under `/api`.
4. Switching backends while a job is active returns `409` (surfaced in the top bar).

## Known risks & alternatives considered

- **Parser coordinates vary** (browser/jsdom `parsererror` text). Mitigated by the
  structural scanner in `src/lib/svg.ts`, which also powers salvage — but exotic
  malformed XML (raw `<` in text, conditional sections) can still mislead the scan.
  Alternative: WebAssembly XML parser — heavier; rejected for now.
- **EventSource** cannot send headers (no auth) and reconnect handling is manual.
  Alternative: `fetch` + ReadableStream SSE parser (full control, AbortController),
  at the cost of hand-rolled buffering/backoff. Revisit if auth is added.
- **Tailwind v3 pinned** (stable config, blueprint tokens as theme colors) over v4's
  CSS-first config to keep the build boring. No component library: native controls
  keep controls-row height/keyboard behavior predictable.
- **Custom virtualization** (~60 lines) over `react-virtuoso` — fewer deps, exact
  18 px line math; revisit if horizontal scrolling/wrapping is needed.
- **Backend coupling:** everything degrades offline except Generate (preprocess needs
  an `input_id`); the UI says so plainly instead of failing silently.
