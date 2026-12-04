#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$PWD

case "${1:-}" in
    ""|--no-build|--check) ;;
    *) echo "Usage: $0 [--no-build|--check]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2

source env/12L-768-sft-wide.env
export JGPT_STATS_PRESET=12L-768-sft-wide-v2
export JGPT_CHECKPOINT_SUBDIR=wide_12L_768_sft_wide_v2
export JGPT_FINETUNE=0 JGPT_ALLOW_NO_GPU=0
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so"
export JGPT_CUDA_EXTRA_LIB="$root/build/libjgpt_cuda_extra.so"
export JGPT_STOP_FILE="$root/state/STOP"

data="$root/data/sft/wide-v2/train"
seed="$root/checkpoints/wide_12L_768_16k_1024/gen/best.g000505/model.bin"
if [[ ! -s "$seed" ]]; then
    seed="$root/checkpoints/compare-76100-80600.JChVY3/model_76100.bin"
fi
output="$root/checkpoints/$JGPT_CHECKPOINT_SUBDIR"
log="$root/training_12L_768_sft_wide_v2.log"
java_bin="${JAVA_HOME:-/usr/lib/jvm/java-25-openjdk-amd64}/bin/java"

fail() { echo "[SFT] $*" >&2; exit 1; }
[[ -x "$java_bin" ]] || fail "Set JAVA_HOME to JDK 25."
compgen -G "$data/*.jsonl" >/dev/null || fail "Missing train JSONL: $data"
[[ -s "$JGPT_TOKENIZER_PATH" ]] || fail "Missing tokenizer: $JGPT_TOKENIZER_PATH"
if [[ ! -e "$output" && ! -s "$seed" ]]; then
    fail "Missing seed weights from step 76100: $seed"
fi
printf '[SFT] Train: %s\n[SFT] Checkpoints: %s\n[SFT] Log: %s\n' "$data" "$output" "$log"
[[ "${1:-}" != --check ]] || exit 0

if [[ "${1:-}" != --no-build ]]; then
    bash scripts/linux/build-cuda.sh
fi
[[ -s "$JGPT_CUDA_LIB" && -s "$JGPT_CUDA_EXTRA_LIB" ]] || fail "CUDA libraries are missing in build/."
classpath_file=$(mktemp)
trap 'rm -f -- "$classpath_file"' EXIT
mvn -q compile dependency:build-classpath -DincludeScope=runtime "-Dmdep.outputFile=$classpath_file"
if [[ ! -e "$output" ]]; then
    mkdir "$output"
    ln "$seed" "$output/model_final.bin"
fi

"$java_bin" "${JGPT_LINUX_JAVA_MEM:--Xmx8g}" --enable-preview \
    --enable-native-access=ALL-UNNAMED --sun-misc-unsafe-memory-access=allow \
    --add-modules=jdk.incubator.vector "-Djgpt.cuda.extra.lib=$JGPT_CUDA_EXTRA_LIB" \
    -cp "$root/target/classes:$(tr -d '\r\n' < "$classpath_file")" \
    com.veles.llm.jgpt.app.AllBooksTrain --boo "$root" --data-dir "$data" 2>&1 | tee -a "$log"
