#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: jgpt-train-12L-768.sh [--data-dir PATH] [--check] [--no-build]

Run the 12L-768 pretraining preset from this JGPT checkout on Linux.
The default dataset is data/books/pretrain_txt under the checkout.
Set JGPT_ROOT to use a different checkout. PATH is relative to the project
unless it is absolute.

--check     Check input paths and print the run configuration.
--no-build  Use the existing build/libjgpt_cuda.so.

LM tokens are cached under data/cache/pretrain. JGPT_TOKEN_CACHE=0 uses
the old in-memory loader. JGPT_LINUX_JAVA_MEM overrides the cached mode's -Xmx8g.
HELP
}

fail() {
    printf '[12L-768] %s\n' "$*" >&2
    exit 1
}

data_dir="${JGPT_DATA_DIR:-}"
check_only=0
skip_build=0
while (( $# )); do
    case "$1" in
        --data-dir)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != --* ]] || fail "Expected a path after --data-dir."
            data_dir="$2"
            shift
            ;;
        --check) check_only=1 ;;
        --no-build) skip_build=1 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift
done

root="${JGPT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$root" || fail "Project directory not found: $root"
root="$PWD"
data_dir="${data_dir:-$root/data/books/pretrain_txt}"
preset="$root/env/12L-768-pretrain.env"
[[ -f "$preset" && -f pom.xml ]] || fail "Missing Maven project or preset: $preset"
source "$preset"

[[ -d "$data_dir" ]] || fail "Corpus directory not found: $data_dir (copy the Windows corpus or pass --data-dir PATH)."
data_dir="$(cd "$data_dir" && pwd)"
sample="$(find "$data_dir" -type f -name '*.txt' -size +0c -print -quit)"
[[ -n "$sample" ]] || fail "No nonempty .txt files in: $data_dir"
export JGPT_DATA_DIR="$data_dir"

checkpoints="$root/checkpoints/$JGPT_CHECKPOINT_SUBDIR"
tokenizer="$root/$JGPT_TOKENIZER_PATH"
if [[ -d "$checkpoints" ]] && [[ -n "$(find "$checkpoints" -maxdepth 1 -type f -name '*.bin' -print -quit)" ]]; then
    [[ -s "$tokenizer" ]] || fail "Copy the original tokenizer for the imported weights: $tokenizer"
fi

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-25-openjdk-amd64}"
[[ -x "$JAVA_HOME/bin/java" ]] || fail "Set JAVA_HOME to a JDK 25 installation."
command -v mvn >/dev/null || fail "Maven is missing."
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so"
if (( skip_build )); then
    [[ -s "$JGPT_CUDA_LIB" ]] || fail "Missing CUDA library: $JGPT_CUDA_LIB"
fi

log_file="$root/training_12L_768.log"
export JGPT_FINETUNE=0
export JGPT_IF_STEP_BEYOND_PLAN=fail
export JGPT_ALLOW_NO_GPU=0
# Disk token cache keeps the corpus outside heap; bound JVM memory on this 32 GiB machine.
if [[ "${JGPT_TOKEN_CACHE:-1}" != "0" ]]; then
    export JGPT_JAVA_MEM="${JGPT_LINUX_JAVA_MEM:--Xmx8g}"
elif [[ -n "${JGPT_LINUX_JAVA_MEM:-}" ]]; then
    export JGPT_JAVA_MEM="$JGPT_LINUX_JAVA_MEM"
fi
printf '[12L-768] Corpus: %s\n[12L-768] Checkpoints: %s\n[12L-768] Tokenizer: %s\n[12L-768] Log: %s\n' \
    "$data_dir" "$checkpoints" "$tokenizer" "$log_file"
printf '[12L-768] seq=%s batch=%s accum=%s dropout=%s loss=%s\n' \
    "$JGPT_MAX_SEQ_LEN" "$JGPT_BATCH_SIZE" "$JGPT_ACCUMULATION_STEPS" "$JGPT_DROPOUT" "$JGPT_TRAIN_LOSS_MODE"
printf '[12L-768] token_cache=%s  Java memory=%s\n' "${JGPT_TOKEN_CACHE:-1}" "$JGPT_JAVA_MEM"
(( ! check_only )) || exit 0

if (( ! skip_build )); then
    bash "$root/scripts/linux/build-cuda.sh"
fi
[[ -s "$JGPT_CUDA_LIB" ]] || fail "CUDA build did not produce: $JGPT_CUDA_LIB"

classpath_file="$(mktemp)"
trap 'rm -f -- "$classpath_file"' EXIT
mvn -q compile dependency:build-classpath -DincludeScope=runtime "-Dmdep.outputFile=$classpath_file"
classpath="$root/target/classes:$(tr -d '\r\n' < "$classpath_file")"

"$JAVA_HOME/bin/java" "$JGPT_JAVA_MEM" \
    --enable-native-access=ALL-UNNAMED \
    --sun-misc-unsafe-memory-access=allow \
    --add-modules=jdk.incubator.vector \
    --enable-preview \
    -cp "$classpath" com.veles.llm.jgpt.app.AllBooksTrain \
    --boo "$root" --data-dir "$data_dir" 2>&1 | tee -a "$log_file"
