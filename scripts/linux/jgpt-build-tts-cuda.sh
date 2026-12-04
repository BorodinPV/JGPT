#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cuda_home=${CUDA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")}
java_home=${JAVA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v javac)")")")}
sources="$root/src/main/rust/tts-cuda"
build=$(realpath -e -- "${1:?expected output directory}")

backend_options=()
case "${JGPT_TTS_CUDA_KERNELS:-cpp}" in
    cpp)
        host_options=()
        host_cxx=${CUDAHOSTCXX:-$(command -v g++-13 || true)}
        if [[ -n "$host_cxx" ]]; then host_options+=(-ccbin "$host_cxx"); fi
        if [[ -f "$root/build/cuda_include_mirror/cuda_runtime.h" ]]; then
            host_options+=(-I "$root/build/cuda_include_mirror")
        fi
        "$cuda_home/bin/nvcc" "${host_options[@]}" -O3 -Xcompiler=-fPIC -gencode arch=compute_86,code=sm_86 \
            -gencode arch=compute_86,code=compute_86 -c "$sources/windows.cu" -o "$build/windows.o"
        backend_options+=(-C "link-arg=$build/windows.o")
        ;;
    rust)
        export JGPT_TTS_RUST_CUBIN="$build/tts-kernels.cubin"
        NVCC="$cuda_home/bin/nvcc" bash "$sources/../device-kernels/build-cubin.sh" "$JGPT_TTS_RUST_CUBIN"
        backend_options+=(--cfg jgpt_rust_device_kernels)
        ;;
    *)
        echo "JGPT_TTS_CUDA_KERNELS must be cpp or rust" >&2
        exit 2
        ;;
esac
rustc --edition=2024 --crate-type cdylib -O -L "native=$cuda_home/lib64" -C "link-arg=-Wl,-rpath,$cuda_home/lib64" \
    "${backend_options[@]}" "$sources/conv.rs" -o "$build/libjgpt_tts_cuda_rust.so"
cc -Wall -Wextra -Werror -O2 -shared -fPIC -I"$java_home/include" -I"$java_home/include/linux" \
    "$sources/jni.c" -L"$build" -ljgpt_tts_cuda_rust -Wl,-rpath,'$ORIGIN' -Wl,-z,defs \
    -o "$build/libjgpt_tts_cuda_jni.so"
