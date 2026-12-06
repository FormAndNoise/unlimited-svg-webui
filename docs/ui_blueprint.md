# Unlimited-SVG Web Workbench — UI & API Blueprint

**Purpose:** Locked-down specification for **Pixel 2** (Frontend) and **Lin** (Backend) so implementation proceeds without design-on-the-go.

---

## 1. Visual Tokens & Spacing
- **Theme:** Dark neutral chrome (prevents color cast when judging SVG strokes).
- **Surfaces:**
  - `--bg-app`: `#0F1115`
  - `--bg-panel`: `#161920`
  - `--bg-elevated`: `#1E222B`
  - `--border-subtle`: `#2A303C`
- **Text & Status:**
  - `--text-primary`: `#F3F4F6`
  - `--text-muted`: `#9CA3AF`
  - `--accent`: `#3B82F6`
  - `--ok`: `#10B981`
  - `--warn`: `#F59E0B` (`Switching VRAM`, `Loop Suspected`, `Partial XML`)
  - `--danger`: `#EF4444` (`Cancel`, `OOM`, `ParseError`)
- **Canvas Backdrops:** `White (#FFFFFF)`, `Mid-Gray (#7F7F7F)` *(matches model pad `(127, 127, 127)`)*, `Checkerboard (#E5E7EB / #FFFFFF, 16px)`.
- **Geometry:** Base `4px` grid; Rail padding `16px`; Section gap `16px`; Control row gap `10px`; Input height `34px`; Radius `8px` (cards) / `6px` (controls).

---

## 2. Layout Hierarchy & Responsive Breakpoints
1. **Top Run Bar (`48–52px` fixed):**
   - Left: App title + **Backend Segmented Switch (`vLLM (WSL2)` | `HF Transformers`)** + **VRAM Status Pill** (`Ready · Green`, `Switching · Amber`, `Generating · Blue`, `OOM/Error · Red`).
   - Center: Live run telemetry (`N / 30,000 tokens`, `tok/s`, `MM:SS`, `Loop Suspected` badge when triggered) + browser tab title `[42%]`.
   - Right: Secondary `Controls` toggle (when `<1024px`).
2. **Left Rail (`320px` @ `>=1280px`, `280px` @ `1024–1279px`, slide-over `<1024px`):**
   - **Scrollable Body:**
     - **Input Card:** Dropzone / file picker / `Ctrl+V` paste (`PNG/JPG/WebP`). Displays `88×88` thumbnail + `orig W×H → 2048×2048` + `EXIF` / `Alpha → White` badges + `Replace`.
     - **Preset Segmented Control:** `Diagram / CAD` | `Photo / Scene` | `Custom`.
     - **Token Budget Quick-Pick:** `4k` | `12k` | `20k` | `30k` + exact numeric input (`1–30000`).
     - **Sampling Parameters Accordion (collapsed by default):** Summary badge (`sample · T=0.2 · p=0.9 · k=50 · rep=1.05`). Controls: `do_sample` switch, `temperature`, `top_p`, `top_k`, `repetition_penalty`, plus **`Copy CLI Flags`** button.
       - *Coupling:* Editing any slider switches preset to `Custom`. Turning `do_sample` OFF disables `temperature`, `top_p`, `top_k` in place (`opacity: 0.45`, helper text `"Inactive during greedy decoding"`).
   - **Sticky Footer:** Primary `Generate` button (or `Cancel` danger button during active run).
3. **Center Stage (`flex: 1`, min `480px`):**
   - **Viewport Toolbar:** Mode (`Padded Input`, `Result`, `Split Wipe`, `Side-by-Side`, `Onion Skin`), Backdrop (`White`, `Gray #7F7F7F`, `Checker`), Zoom (`Fit`, `100%`, `200%`), and Promoted Exports (`Download .svg`, `Download output.txt`, `Copy SVG`).
   - **1:1 Viewport:** Renders backend-returned `2048×2048` padded input pre-run; renders SVG via `DOMParser` + **Blob URL in `<img>`** post-run (never raw inline `<svg>` DOM injection).
   - **Non-Blocking Failure / Salvage Banner:** On truncation or `ParseError`, keeps canvas visible with amber/red banner, **1-click `Auto-Close & Preview`** (non-destructive client-side salvage), and **1-click `Inspect L:C`** (opens Bottom Drawer at exact failing line/column).
4. **Collapsible Bottom Drawer (`40px` collapsed bar, `260px` expanded):**
   - Tabs: `Live Stream (output.txt)` (off-React chunk buffer, `150–250ms` UI flush, virtualized lines) and `XML Diagnostics` (element/path count, `ParseError` `Line:Col` ±5 context lines).

---

## 3. Preset Parameter Defaults

| Preset | `do_sample` | `temperature` | `top_p` | `top_k` | `repetition_penalty` | `max_new_tokens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Diagram / CAD** *(Default)* | `false` *(greedy)* | `0.0` | `1.0` | `0` | `1.0` | `30000` |
| **Photo / Scene** | `true` | `0.7` | `0.95` | `50` | `1.05` | `30000` |
| **Custom** | User-defined | `0.0–1.5` | `0.1–1.0` | `0–200` | `1.0–1.5` | `1–30000` |

---

## 4. Normalized Backend API Contract (WSL2 FastAPI)
- `GET /api/health` → `{ backend: "vllm" | "hf", status: "ready" | "switching" | "busy" | "error", active_job_id, vram_used_mib, vram_total_mib, error_detail? }`
- `POST /api/backend/switch` `{ backend: "vllm" | "hf" }` → Unloads active model, starts/loads target, returns updated health (`409` if job active).
- `POST /api/preprocess` (multipart image) → Returns `{ input_id, orig_width, orig_height, had_alpha, exif_transposed, padded_preview_url }`.
- `POST /api/jobs` `{ input_id, backend, params }` → Starts single-GPU job, returns `{ job_id }`.
- `GET /api/jobs/{job_id}/stream?offset=0` (SSE) → Emits `chunk` (`text`, `token_count`, `tokens_per_sec`, `elapsed_ms`, `loop_suspected`), `done` (`finish_reason`, `valid_xml`, `svg_text?`, `parse_error? { line, col, message }`, `svg_url?`, `txt_url`), `error`.
- `POST /api/jobs/{job_id}/cancel` → Aborts decode cleanly, preserves partial tokens, runs validation, emits final `done` (`finish_reason: "cancelled"`).
- `GET /api/jobs/{job_id}/artifacts/{svg|txt}` → Downloads raw `.svg` (if valid) or `.txt`.
