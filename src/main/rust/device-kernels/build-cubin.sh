#!/usr/bin/env bash
set -euo pipefail

crate=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
output=$(realpath -m -- "${1:?expected cubin output path}")
nvcc=${NVCC:-$(command -v nvcc)}
cuda_bin=$(dirname "$(realpath "$nvcc")")
arch=${JGPT_CUDA_ARCH:-sm_86}
toolchain=${JGPT_RUST_TOOLCHAIN:-nightly}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

cd "$crate"
CARGO_TARGET_DIR="$work/target" CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS="-C target-cpu=$arch" \
    cargo "+$toolchain" rustc --locked -Zbuild-std=core --release --target nvptx64-nvidia-cuda \
    --crate-type=cdylib -- --emit=asm
"$cuda_bin/ptxas" -arch="$arch" "$work"/target/nvptx64-nvidia-cuda/release/deps/jgpt_device_kernels.s \
    -o "$output"
