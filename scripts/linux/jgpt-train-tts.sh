#!/usr/bin/env bash
set -euo pipefail

from_scratch=false
if [[ "${1:-}" == --from-scratch ]]; then
    from_scratch=true
    shift
fi
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 [--from-scratch] RECORDINGS.jsonl OUTPUT.bin EPOCHS LEARNING_RATE [LIMIT]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
model="${JGPT_TTS_MODEL_DIR:-$root/checkpoints/tts-java}"
if [[ -e "$2" ]]; then
    echo "Output checkpoint already exists: $2" >&2
    exit 2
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
java=("$java_bin" --enable-preview --enable-native-access=ALL-UNNAMED
      --add-modules=jdk.incubator.vector -cp "$classpath")
limit=()
if [[ $# == 5 ]]; then limit=("$5"); fi
"${java[@]}" com.veles.llm.jgpt.tts.PrepareRecordedSpeech "$model" "$1" "$work/training.bin" "${limit[@]}"
initial="$model/acoustic-java.bin"
if [[ "$from_scratch" == true ]]; then
    initial="$work/initial-random.bin"
    "${java[@]}" com.veles.llm.jgpt.tts.InitAcoustic "$model/acoustic-java.bin" \
        "$work/training.bin" "$initial" "${JGPT_TTS_SEED:-730}"
fi
"${java[@]}" com.veles.llm.jgpt.tts.TrainAcoustic "$initial" "$work/training.bin" "$2" "$3" "$4"
