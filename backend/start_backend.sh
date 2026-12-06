#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/deploy/projects/unlimited-svg-webui"
cd "$ROOT"
export PYTHONPATH="$ROOT"
exec "$ROOT/.venv-backend/bin/python" -m backend.run
