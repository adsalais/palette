#!/bin/sh
# Start the studio. Extra arguments go to `palette web`, e.g. ./palette.sh --no-open --port 7861
# The NVIDIA GPU is found automatically. Override with PALETTE_DEVICE or PALETTE_SD_CLI.
set -eu
cd "$(dirname "$0")"
# --no-sync keeps the locally compiled rasterizer in place.
exec uv run --no-sync palette web "$@"
