#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export UNLIMITED_SVG_WORKSPACE="${UNLIMITED_SVG_WORKSPACE:-$ROOT}"
PYTHON_BIN="${UNLIMITED_SVG_BACKEND_PYTHON:-$ROOT/.venv-backend/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi
exec "$PYTHON_BIN" -m backend.run
