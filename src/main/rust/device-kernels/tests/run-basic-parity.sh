#!/usr/bin/env bash
set -euo pipefail

crate=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=$(cd "$crate/../../../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
nvcc=${NVCC:-$(command -v nvcc)}
cuda_bin=$(dirname "$(realpath "$nvcc")")
arch=${JGPT_CUDA_ARCH:-sm_86}

cd "$crate"
bash "$crate/build-cubin.sh" "$work/kernels.cubin"

options=()
host_cxx=${CUDAHOSTCXX:-$(command -v g++-13 || true)}
if [[ -n "$host_cxx" ]]; then options+=(-ccbin "$host_cxx"); fi
if [[ -f "$root/build/cuda_include_mirror/cuda_runtime.h" ]]; then
    options+=(-I "$root/build/cuda_include_mirror")
fi
python3 tests/extract-elementwise-reference.py "$root/src/main/cpp" "$work/elementwise-reference.cuh"
"$nvcc" "${options[@]}" -I "$work" -arch="$arch" "-DJGPT_FA_TILE_SIZE=${JGPT_FA_TILE_SIZE:-128}" -I "$root/src/main/cpp" -I "$root/src/main/rust/tts-cuda" \
    tests/basic-parity.cu -lcuda -o "$work/basic-parity"
"$work/basic-parity" "$work/kernels.cubin"
