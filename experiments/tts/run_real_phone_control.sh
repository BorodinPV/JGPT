#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[[ $# == 1 ]] || { echo "Usage: $0 NEW_RUN_DIRECTORY" >&2; exit 2; }
run=$(realpath -m "$1")
cd "$root"
p="$root/checkpoints/external-comparison/.venv/bin/python"
"$p" experiments/tts/prepare_real_phone_control.py data/tts/ruslan-1h checkpoints/tts-asr/phonoscopic experiments/tts/local-codec "$run"
source env/12L-768-sft-wide.env
unset JGPT_REEVAL JGPT_STOP_FILE JGPT_EXIT_AFTER_STEP
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so" JGPT_DROPOUT=0
export JGPT_DECODER_LAYER_CUDA_GRAPH=0 JGPT_TRAIN_PERF=0 JGPT_EVAL_MODE=full
export JGPT_EVAL_EVERY_STEPS=150 JGPT_SAVE_EVERY_STEPS=10000 JGPT_LOG_EVERY=30
cp="$root/target/classes:$(cat "$root/checkpoints/sft-wide-v2-review.LfNGuA/classpath")"
jvm=(java --enable-preview --source 25 --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx4g "-Djgpt.cuda.extra.lib=$root/build/libjgpt_cuda_extra.so" -cp "$cp")
for variant in plain aligned; do
    cd "$run/$variant"
    hints=false
    if [[ "$variant" == aligned ]]; then hints=true; fi
    "${jvm[@]}" "$root/experiments/tts/TrainRawAudioCodes.java" 30 > train.log 2>&1
    "${jvm[@]}" "$root/experiments/tts/GenerateAlignedCodes.java" checkpoints/audio-raw/model_final.bin tokenizer.bin prompts.tsv . "$hints" > generate.log 2>&1
    "$p" "$root/experiments/tts/decode_audio_codes.py" "$root/experiments/tts/local-codec" . > decode.log 2>&1
done
"$p" "$root/experiments/tts/score_asr.py" "$root/checkpoints/tts-asr/whisper-base" "$run/plain" "$run/aligned" 2> "$run/asr.log"
