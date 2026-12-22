#!/bin/sh
# One-step install: Python packages, image engine, quantized models and the texture rasterizer.
# Safe to run again. Options go to `maquette setup`, e.g. ./install.sh --no-texture
set -eu
cd "$(dirname "$0")"
command -v uv >/dev/null || {
  echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
}
command -v git >/dev/null || { echo "Install git first." >&2; exit 1; }
[ -d .venv ] || uv venv --python 3.12
# --inexact keeps the compiled rasterizer on later runs.
uv sync --inexact --all-extras
exec uv run --no-sync maquette setup "$@"
