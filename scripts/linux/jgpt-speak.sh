#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 OUTPUT.wav (--text TEXT | --text-file PATH) [--acoustic CHECKPOINT | --correction | --correction-attention] [--clear-k] [--intonation neutral|question|exclamation|calm]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
model_dir="${JGPT_TTS_MODEL_DIR:-$root/checkpoints/tts-java}"
if [[ ! -f "$model_dir/acoustic-java.bin" ]]; then
    echo "JGPT TTS model directory is missing: $model_dir" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
(
    cd "$root"
    mvn -q compile dependency:build-classpath -DincludeScope=runtime "-Dmdep.outputFile=$work/classpath"
)
classpath="$root/target/classes:$(cat "$work/classpath")"
java_bin=java
if [[ -n "${JAVA_HOME:-}" ]]; then java_bin="$JAVA_HOME/bin/java"; fi
"$java_bin" --enable-preview --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector \
    -cp "$classpath" com.veles.llm.jgpt.tts.Speak "$model_dir" "$@"
