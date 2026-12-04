#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
java_home=${JAVA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v javac)")")")}
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
bash "$root/scripts/linux/jgpt-build-tts-cuda.sh" "$build"
(cd "$root"; mvn -q compile)
"$java_home/bin/javac" --add-modules=jdk.incubator.vector -cp "$root/target/classes" \
    -d "$build" "$root/src/test/java/com/veles/llm/jgpt/tts/CudaConvPilot.java"
"$java_home/bin/java" --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector \
    -cp "$root/target/classes:$build" com.veles.llm.jgpt.tts.CudaConvPilot \
    "$build/libjgpt_tts_cuda_jni.so" "$build"
