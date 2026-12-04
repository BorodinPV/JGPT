#!/usr/bin/env bash
# Run after codec.py prepare. Uses an isolated checkpoint and state root.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
run=${1:-"$root/checkpoints/tts-smoke-v1"}
run=$(realpath "$run")
[[ -s "$run/train/speech.jsonl" ]]
mkdir -p "$run/state"

source "$root/env/12L-768-sft-wide.env"
unset JGPT_REEVAL JGPT_STOP_FILE JGPT_EXIT_AFTER_STEP
export JGPT_TOKENIZER_PATH="$run/tokenizer.bin" JGPT_CHECKPOINT_SUBDIR=audio-smoke
export JGPT_PRESET_NUM_LAYERS=2 JGPT_D_MODEL=128 JGPT_NUM_HEADS=4 JGPT_D_INTERMEDIATE=512
export JGPT_MAX_SEQ_LEN="${JGPT_TTS_SEQ_LEN:-512}" JGPT_VOCAB_SIZE="${JGPT_TTS_VOCAB_SIZE:-2048}"
export JGPT_BATCH_SIZE=2 JGPT_ACCUMULATION_STEPS=1 JGPT_EPOCHS="${JGPT_TTS_EPOCHS:-80}" JGPT_LEARNING_RATE=0.001
export JGPT_VAL_FRACTION=0 JGPT_DROPOUT=0 JGPT_BPE_LOWERCASE=0
export JGPT_SAVE_EVERY_STEPS=10000 JGPT_EVAL_EVERY_STEPS=10000 JGPT_DECODER_LAYER_CUDA_GRAPH=0
export JGPT_FINETUNE=0 JGPT_TRAIN_PERF=0 JGPT_ALLOW_NO_GPU=0
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so"

classpath_file=$(mktemp)
trap 'rm -f -- "$classpath_file"' EXIT
cd "$root"
printf '[TTS] Компиляция и подготовка зависимостей…\n'
mvn -q compile dependency:build-classpath "-Dmdep.outputFile=$classpath_file"
cp="$root/target/classes:$(cat "$classpath_file")"
jvm=(java --enable-preview --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx4g "-Djgpt.cuda.extra.lib=$root/build/libjgpt_cuda_extra.so" -cp "$cp")

cd "$run"
printf '[TTS] Запуск тренера: эпохи=%s, контекст=%s\n[TTS] Лог: %s/train.log\n' "$JGPT_EPOCHS" "$JGPT_MAX_SEQ_LEN" "$run"
"${jvm[@]}" com.veles.llm.jgpt.app.AllBooksTrain --data-dir "$run/train" 2>&1 | tee -a train.log
printf '[TTS] Тренер завершился. Чекпоинты: %s/checkpoints/audio-smoke\n' "$run"
if [[ "${JGPT_TTS_TRAIN_ONLY:-0}" == 1 ]]; then exit 0; fi
weights="$run/checkpoints/audio-smoke/model_final.bin"
if [[ -s "$run/heldout.txt" ]]; then
    head -1 "$run/phrases.txt" > "$run/seen.txt"
    for split in seen heldout; do
        "${jvm[@]}" com.veles.llm.jgpt.app.InferChat --model "$weights" --tokenizer "$run/tokenizer.bin" \
          --temperature 0 --repetition-penalty 1 --max-new-tokens "${JGPT_TTS_MAX_NEW:-240}" --prompts-file "$split.txt" > "$split.log" 2>&1
    done
    exit 0
fi
for kind in seen unseen; do
    prompt="Доброе утро."
    if [[ "$kind" == unseen ]]; then prompt="Сегодня доброе утро."; fi
    printf '%s\n' "$prompt" > "$kind.txt"
    "${jvm[@]}" com.veles.llm.jgpt.app.InferChat --model "$weights" --tokenizer "$run/tokenizer.bin" \
      --temperature 0 --repetition-penalty 1 --max-new-tokens "${JGPT_TTS_MAX_NEW:-240}" --prompts-file "$kind.txt" > "$kind.log" 2>&1
done
