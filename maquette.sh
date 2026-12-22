#!/bin/sh
# Start the studio. Extra arguments go to `maquette web`, e.g. ./maquette.sh --no-open --port 7861
# The NVIDIA GPU is found automatically. Override with MAQUETTE_DEVICE or MAQUETTE_SD_CLI.
set -eu
cd "$(dirname "$0")"
# --no-sync keeps the locally compiled rasterizer in place.
exec uv run --no-sync maquette web "$@"
