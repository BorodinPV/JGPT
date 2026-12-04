#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
usage() {
    cat >&2 <<'HELP'
Usage:
  jgpt-train-tts-scratch.sh fetch CORPUS_DIR
  jgpt-train-tts-scratch.sh train CORPUS_DIR NEW_RUN_DIR EPOCHS LEARNING_RATE
  jgpt-train-tts-scratch.sh manifests TRAIN.jsonl HOLDOUT.jsonl NEW_RUN_DIR EPOCHS LEARNING_RATE
  jgpt-train-tts-scratch.sh prepared DATA_RUN_DIR NEW_RUN_DIR EPOCHS LEARNING_RATE
  jgpt-train-tts-scratch.sh aligned DATA_DIR FRONTEND_DIR NEW_RUN_DIR EPOCHS LEARNING_RATE
  jgpt-train-tts-scratch.sh speak-aligned RUN_DIR FRONTEND_DIR OUTPUT.wav TEXT
  jgpt-train-tts-scratch.sh speak RUN_DIR OUTPUT.wav TEXT [HIFIGAN.onnx]
CORPUS_DIR contains wav/ and metadata.csv. fetch downloads the official Ruslan corpus.
JGPT_TTS_BACKEND selects cpu (default) or cuda (experimental CUDA convolutions).
JGPT_TTS_OPTIMIZER selects sgd (default) or adamw (CUDA only).
JGPT_TTS_PREP_WORKERS sets preparation workers (8 by default, 1–64).
JGPT_TTS_WIDTH sets the acoustic width (256 by default; 256 or 512).
HELP
    exit 2
}

[[ $# -ge 1 ]] || usage
operation=$1
shift
case "$operation" in
  fetch)
    [[ $# == 1 ]] || usage
    destination=$(realpath -m -- "$1")
    mkdir -p "$destination"
    exec > >(tee -a "$destination/download.log") 2>&1
    archive="$destination/RUSLAN.zip"
    metadata="$destination/metadata.csv"
    curl_options=(--fail --location --retry 4 --connect-timeout 30)
    if ! command -v 7z >/dev/null; then
        echo "7z is required to read the official Ruslan ZIP (32-bit header overflow)" >&2
        exit 1
    fi
    if [[ ! -s "$archive" ]]; then
        if [[ $(stat -c %s -- "$archive.part" 2>/dev/null || true) != 8039905860 ]]; then
            echo "Downloading official Ruslan audio archive to $archive"
            curl "${curl_options[@]}" --continue-at - \
                'https://drive.usercontent.google.com/download?id=1Y6vv--gcDx-S8DieSGaD7WnB86kZLgc_&export=download&confirm=t' \
                -o "$archive.part"
        fi
        archive_input="$archive.part"
    else
        archive_input="$archive"
    fi
    if [[ ! -s "$metadata" ]]; then
        curl "${curl_options[@]}" \
            'https://drive.usercontent.google.com/download?id=11TD_ZwIOo-Wo75GYv-OWWOS3ABmwmAdK&export=download&confirm=t' \
            -o "$metadata.part"
        if ! grep -aq 'RUSLAN|' "$metadata.part"; then
            echo "Ruslan metadata has an unexpected format" >&2
            exit 1
        fi
        mv -- "$metadata.part" "$metadata"
    fi
    mkdir -p "$destination/wav"
    echo "Extracting WAV files"
    status=0
    7z e -tzip -y -bso1 -bsp1 "-o$destination/wav" "$archive_input" 'RUSLAN/*_RUSLAN.wav' || status=$?
    count=$(find "$destination/wav" -maxdepth 1 -type f -name '*_RUSLAN.wav' | wc -l)
    if (( status > 1 || count != 22200 )); then
        echo "Ruslan extraction failed (7z status $status, $count of 22200 WAV files)" >&2
        exit 1
    fi
    if [[ "$archive_input" != "$archive" ]]; then
        mv -- "$archive_input" "$archive"
    fi
    echo "Extracted $count WAV files"
    echo "Corpus directory: $destination"
    exit
    ;;
  train)
    [[ $# == 4 ]] || usage
    corpus=$(realpath -e -- "$1")
    run=$(realpath -m -- "$2")
    epochs=$3
    rate=$4
    [[ -d "$corpus/wav" && -r "$corpus/metadata.csv" ]] || usage
    ;;
  manifests)
    [[ $# == 5 ]] || usage
    train=$(realpath -e -- "$1")
    holdout=$(realpath -e -- "$2")
    run=$(realpath -m -- "$3")
    epochs=$4
    rate=$5
    ;;
  prepared)
    [[ $# == 4 ]] || usage
    prepared=$(realpath -e -- "$1")
    run=$(realpath -m -- "$2")
    epochs=$3
    rate=$4
    for name in train.bin holdout.bin shape.bin duration-table.bin; do
        [[ -s "$prepared/$name" ]] || usage
    done
    ;;
  aligned)
    [[ $# == 5 ]] || usage
    prepared=$(realpath -e -- "$1")
    frontend=$(realpath -e -- "$2")
    run=$(realpath -m -- "$3")
    epochs=$4
    rate=$5
    [[ -s "$prepared/train.bin" && -s "$prepared/holdout.bin" && -s "$frontend/java-frontend/acoustic-symbols.tsv" ]] || usage
    ;;
  speak-aligned)
    [[ $# == 4 ]] || usage
    run=$(realpath -e -- "$1")
    frontend=$(realpath -e -- "$2")
    wav=$(realpath -m -- "$3")
    text=$4
    ;;
  speak)
    [[ $# == 3 || $# == 4 ]] || usage
    run=$(realpath -e -- "$1")
    wav=$(realpath -m -- "$2")
    text=$3
    vocoder_args=()
    if [[ $# == 4 ]]; then vocoder_args+=("$(realpath -e -- "$4")"); fi
    ;;
  *) usage ;;
esac
backend=${JGPT_TTS_BACKEND:-cpu}
[[ "$backend" == cpu || "$backend" == cuda ]] || usage
optimizer=${JGPT_TTS_OPTIMIZER:-sgd}
[[ "$optimizer" == sgd || ( "$optimizer" == adamw && "$backend" == cuda ) ]] || usage
if [[ "$operation" != speak && "$operation" != speak-aligned ]]; then
    [[ "$epochs" =~ ^[1-9][0-9]*$ ]] || usage
    [[ "${JGPT_TTS_WIDTH:-256}" =~ ^(256|512)$ ]] || usage
    prep_workers=${JGPT_TTS_PREP_WORKERS:-8}
    [[ "$prep_workers" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || usage
    mkdir -- "$run"
    exec > >(tee -a "$run/train.log") 2>&1
    echo "Run: $run"
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
(cd "$root"; mvn -q compile dependency:build-classpath "-Dmdep.outputFile=$work/classpath" -DincludeScope=runtime)
java_bin=java
if [[ -n "${JAVA_HOME:-}" ]]; then java_bin="$JAVA_HOME/bin/java"; fi
java_options=(--enable-preview --add-modules=jdk.incubator.vector)
if [[ "$backend" == cuda && "$operation" != speak && "$operation" != speak-aligned ]]; then
    bash "$root/scripts/linux/jgpt-build-tts-cuda.sh" "$work"
    java_options+=(--enable-native-access=ALL-UNNAMED "-Djgpt.tts.cuda.library=$work/libjgpt_tts_cuda_jni.so")
    if [[ "$optimizer" == adamw ]]; then
        java_options+=("-Djgpt.tts.adamw=true" "-Djgpt.cuda.lib=${JGPT_CUDA_LIB:-$root/build/libjgpt_cuda.so}")
    fi
elif [[ "$operation" == speak-aligned || "$operation" == speak ]]; then
    java_options+=(--enable-native-access=ALL-UNNAMED)
fi
jgpt=("$java_bin" "${java_options[@]}"
      -cp "$root/target/classes:$(cat "$work/classpath")")
scratch=("${jgpt[@]}" com.veles.llm.jgpt.tts.ScratchSpeech)
if [[ "$operation" == speak ]]; then
    "${scratch[@]}" speak "$run" "$wav" "$text" "${vocoder_args[@]}"
elif [[ "$operation" == speak-aligned ]]; then
    "${scratch[@]}" speak-aligned "$run" "$frontend" "$wav" "$text"
else
    if [[ "$operation" == train ]]; then
        train="$run/train.jsonl"
        holdout="$run/holdout.jsonl"
        "${scratch[@]}" manifest "$corpus/wav" "$corpus/metadata.csv" "$train" "$holdout"
    fi
    if [[ "$operation" == prepared ]]; then
        for name in train.bin holdout.bin shape.bin duration-table.bin; do
            ln -- "$prepared/$name" "$run/$name"
        done
        echo "Reusing prepared data: $prepared"
    elif [[ "$operation" == aligned ]]; then
        for name in train.bin holdout.bin; do
            ln -- "$prepared/$name" "$run/$name"
        done
        "${scratch[@]}" aligned-shape "$frontend" "$run" "${JGPT_TTS_WIDTH:-512}"
        echo "Reusing annotated speech: $prepared"
    else
        echo "Preparing and aligning real recordings"
        "${scratch[@]}" prepare "$train" "$holdout" "$run" "${JGPT_TTS_WIDTH:-256}" "$prep_workers"
    fi
    echo "Training randomly initialized acoustic model (backend: $backend, optimizer: $optimizer)"
    "${scratch[@]}" train "$run" "$epochs" "$rate"
    if [[ "$operation" == aligned ]]; then
        echo "Training randomly initialized contextual durations"
        "${jgpt[@]}" com.veles.llm.jgpt.tts.TrainDurations "$run" "$epochs"
    fi
    echo "Best checkpoint: $run/$(cat "$run/best.txt")"
fi
