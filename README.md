# Unlimited-SVG Web Workbench

Local web interface and WSL2 inference backend for [`baidu/Unlimited-SVG`](https://github.com/baidu/Unlimited-SVG), tuned to run within 12 GB VRAM (verified on NVIDIA RTX 3060).

## Architecture

- **`backend/` (WSL2 `Ubuntu-24.04`, Python 3.12 via `uv`):** FastAPI + SSE streaming service bound to `127.0.0.1:8000`, managing isolated `.venv-svg-vllm` (default, fused Triton SAM-ViT-B kernel) and `.venv-svg-hf` (direct-CUDA + chunked SAM global attention) workers under a single-GPU lock.
- **`frontend/` (Windows / Node, Vite + React + TypeScript):** 2-column workbench with Top Run Bar, Collapsible Left Rail, 1:1 Center Stage (`DOMParser` + Blob `<img>` SVG isolation), and virtualized Bottom Stream / XML Diagnostics drawer.
- **`docs/ui_blueprint.md`:** Locked-down UI tokens, component states, presets, and API contract.

## Quick Start

### 1. Backend (WSL2 `Ubuntu-24.04`)
```bash
/home/deploy/projects/unlimited-svg-webui/backend/start_backend.sh
```

### 2. Frontend (Windows)
```powershell
cd frontend
npm install
npm run dev
```

## Verification
- Backend: `pytest` (`22 passed`)
- Frontend: `npx tsc --noEmit`, `npx vitest run` (`46 passed`), `npm run build`
