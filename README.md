<div align="center">

<img src="brand/unlimited_svg_social_preview.png" alt="Unlimited-SVG Web Workbench Social Preview Banner" width="100%" />

# Unlimited-SVG Web Workbench

### Local web workbench and GPU inference wrapper for Baidu's [`Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) model, tuned to run within 12 GB VRAM.

By **Aarik Wells · [Form & Noise](https://github.com/FormAndNoise)**

[![React 18 + Vite](https://img.shields.io/badge/Frontend-React%2018%20%2F%20TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)](frontend/package.json)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2F%20Python%203.12-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/requirements.txt)
[![Hardware Tested](https://img.shields.io/badge/Tested-RTX%203060%2012GB%20(WSL2)-2E7D32?style=flat-square)](docs/ui_blueprint.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-D45500.svg?style=flat-square)](LICENSE)

</div>

---

## What It Does

Unlimited-SVG Web Workbench provides a local browser UI and FastAPI job server for running Baidu's [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) raster-to-SVG model on consumer GPUs. It handles image preprocessing (square padding up to 2048 px), streams generated SVG tokens live over Server-Sent Events (SSE), detects degenerate token loops, validates XML output, and isolates rendered SVGs in the browser via `DOMParser` and Blob `<img>` elements.

<div align="center">
  <img src="brand/unlimited_svg_lockup_dark.png" alt="Unlimited-SVG Web Workbench Lockup" width="80%" />
</div>

## What Works Today

- **FastAPI + SSE backend (`backend/`)**: Runs on `127.0.0.1:8000` from any checkout directory, managing single-GPU job locking, upload validation, image preprocessing, loop detection, and XML validation.
- **Dual inference worker support**: Supports an isolated `vLLM` worker (`.venv-svg-vllm`, default) or a direct Hugging Face / PyTorch worker (`.venv-svg-hf`, `backend/workers/hf_worker.py`) with chunked SAM global attention to stay within 12 GB VRAM.
- **React + TypeScript workbench (`frontend/`)**: Two-column interface with run bar, collapsible controls, 1:1 SVG preview stage, and virtualized token stream / XML diagnostics drawer (UI contract documented in [`docs/ui_blueprint.md`](docs/ui_blueprint.md)).

## How It Was Tested

- **Automated CI checks (CPU-only)**: GitHub Actions ([CI workflow](https://github.com/FormAndNoise/unlimited-svg-webui/actions)) runs:
  - Backend `pytest` (`backend/tests/`: 22 tests across 4 files; 21 run in CPU-only CI and 1 local-vLLM preflight test skips when `.venv-svg-vllm` is not installed).
  - Frontend `npx tsc --noEmit`, `npm test` (46 Vitest tests across 4 files), and `npm run build`.
- **Manual GPU hardware verification**: Tested end-to-end on a Windows host running WSL2 (`Ubuntu-24.04`) with an NVIDIA RTX 3060 (12 GB VRAM) against `baidu/Unlimited-SVG`, where all 22 backend tests including the local vLLM preflight check execute. *Note: live GPU inference requires installing the upstream `vLLM` or `transformers`/`torch` worker environment and downloading model weights from Hugging Face.*

---

## Quick Start

### Prerequisites

- **Linux or WSL2 (`Ubuntu-24.04`)** with Python 3.12+ and an NVIDIA GPU (12 GB+ VRAM recommended for live inference)
- **Node.js 20+** and `npm` for the React frontend
- **Hugging Face access** to download [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) weights (model weights are not bundled in this repository)

### 1. Clone the Repository

```bash
git clone https://github.com/FormAndNoise/unlimited-svg-webui.git
cd unlimited-svg-webui
```

### 2. Install & Start the Backend (Linux / WSL2)

Create a virtual environment for the FastAPI server and install its dependencies:

```bash
python3 -m venv .venv-backend
.venv-backend/bin/pip install -r backend/requirements.txt
```

To run live model inference, create one of the worker environments expected by `backend/config.py` (or point to existing environments via `UNLIMITED_SVG_VLLM_VENV` / `UNLIMITED_SVG_HF_VENV`):

- **vLLM worker (default, `.venv-svg-vllm`)**: Install `vllm` and the `baidu/Unlimited-SVG` runtime requirements per the [upstream instructions](https://github.com/baidu/Unlimited-SVG).
- **Direct Hugging Face worker (`.venv-svg-hf`)**: Install `torch` (CUDA), `transformers`, `safetensors`, `huggingface_hub`, and `Pillow` for `backend/workers/hf_worker.py`.

Launch the API server from the repository root:

```bash
./backend/start_backend.sh
```

`backend/start_backend.sh` and `backend/config.py` automatically resolve the current checkout directory. Override paths or ports with environment variables (`UNLIMITED_SVG_WORKSPACE`, `UNLIMITED_SVG_DATA_DIR`, `UNLIMITED_SVG_HOST`, `UNLIMITED_SVG_PORT`, `UNLIMITED_SVG_DEFAULT_BACKEND`).

### 3. Install & Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local Vite URL printed in the terminal (the frontend connects to `http://127.0.0.1:8000` by default).

### 4. Run Tests

```bash
# Backend tests (from repository root)
PYTHONPATH=. .venv-backend/bin/pytest backend/tests

# Frontend tests and build
cd frontend
npx tsc --noEmit
npm test
npm run build
```

---

## Upstream Attribution & Licensing

- **This workbench wrapper (`unlimited-svg-webui`)**: Licensed under the [MIT License](LICENSE) — Copyright (c) 2026 Aarik Wells (Form & Noise).
- **Upstream model (`baidu/Unlimited-SVG`)**: Developed by Baidu ([GitHub repository](https://github.com/baidu/Unlimited-SVG), [Hugging Face model card](https://huggingface.co/baidu/Unlimited-SVG)), listed under the **MIT License**. This project is an independent local workbench and is not affiliated with or endorsed by Baidu. Users download model weights directly from Hugging Face under Baidu's terms.

## Role & Development Method

**Aarik Wells · [Form & Noise](https://github.com/FormAndNoise)**

I directed the product design, VRAM constraints, UI blueprint, backend/frontend workflow, and RTX 3060 verification for this project. AI systems generated the source code; I do not hand-write the implementation. I test each build against real inference runs, log failures, and direct remediation—often using independent cross-model reviews as an extra check, not a guarantee.
