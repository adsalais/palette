#!/bin/sh
# Compile Tencent's rasterizer, required for textured meshes, into .venv.
# Builds in a temporary copy so .vendor stays clean. Needs nvcc and a C++ compiler it supports.
# Override the compiler with e.g. HOST_CXX=g++-12 and the toolkit with CUDA_HOME.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
source=$root/.vendor/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer
[ -d "$source" ] || { echo "Run 'uv run --no-sync maquette mesh setup' first." >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc is missing. Install the CUDA toolkit." >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [ -z "${HOST_CXX:-}" ]; then
  # Each nvcc release accepts GCC up to some version. Use the first one that really compiles.
  echo '#include <vector>' > "$work/test.cu"
  for name in g++-13 g++-12 g++-11 g++; do
    if command -v $name >/dev/null && nvcc -ccbin $name -c "$work/test.cu" -o "$work/test.o" 2>"$work/test.log"; then
      HOST_CXX=$name; break
    fi
  done
  if [ -z "${HOST_CXX:-}" ]; then
    [ ! -f "$work/test.log" ] || cat "$work/test.log" >&2
    echo "No installed C++ compiler works with this nvcc. Try: sudo apt install g++-12" >&2
    exit 1
  fi
fi
export CXX=$HOST_CXX CC=$(echo "$HOST_CXX" | sed 's/g++/gcc/') NVCC_PREPEND_FLAGS="-ccbin $HOST_CXX"
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
cp -r "$source" "$work/"
uv pip install --reinstall --python "$root/.venv/bin/python" --no-build-isolation --no-deps "$work/custom_rasterizer"
"$root/.venv/bin/python" -c 'import torch, custom_rasterizer_kernel; print("Rasterizer ready")'
