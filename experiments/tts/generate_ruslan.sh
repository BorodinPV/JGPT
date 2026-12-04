#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# != 2 && $# != 3 ]]; then
    echo "Usage: $0 PROMPTS_FILE OUTPUT_DIRECTORY [RAW_RUN_DIRECTORY]" >&2
    exit 2
fi
prompts=$(realpath "$1")
out=$(realpath -m "$2")
run="$root/checkpoints/tts-ruslan-1h-v1"
checkpoint=audio-smoke
mode=()
if [[ $# == 3 ]]; then
    run=$(realpath "$3")
    checkpoint=audio-raw
    mode=(--raw-codes)
fi
cd "$root"
test -s "$prompts"
test -s "$run/checkpoints/$checkpoint/model_final.bin"
mkdir "$out"
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so" JGPT_FP16_MATMUL=1 JGPT_FLASH_ATTENTION=1
classpath=$(mktemp)
trap 'rm -f -- "$classpath"' EXIT
mvn -q -DskipTests compile dependency:build-classpath "-Dmdep.outputFile=$classpath"
java --enable-preview --source 25 --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector \
  "-Djgpt.cuda.extra.lib=$root/build/libjgpt_cuda_extra.so" \
  -cp "$root/target/classes:$(cat "$classpath")" "$root/experiments/tts/GenerateAudioCodes.java" \
  "$run/checkpoints/$checkpoint/model_final.bin" "$run/tokenizer.bin" "$prompts" "$out" 1408 "${mode[@]}"
