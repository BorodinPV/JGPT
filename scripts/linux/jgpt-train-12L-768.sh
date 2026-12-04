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
--no-build  Do not rebuild CUDA. The default library and cubin are the
            Rust kernels under /mnt/ssd250/jgpt-graph-ab.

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

# This run uses the Rust cubin and the fused backward flags. The preset turns
# decoder CUDA graphs on unless the variable is already set; keep them off.
export JGPT_DECODER_LAYER_CUDA_GRAPH=0
export JGPT_RUST_CUDA_CUBIN="${JGPT_RUST_CUDA_CUBIN:-/mnt/ssd250/jgpt-graph-ab/kernels.cubin}"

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
if [[ -z "${JGPT_CUDA_LIB:-}" ]]; then
    rust_cuda_lib="/mnt/ssd250/jgpt-graph-ab/lib/libjgpt_cuda.so"
    if [[ -s "$rust_cuda_lib" ]]; then
        export JGPT_CUDA_LIB="$rust_cuda_lib"
    else
        export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so"
    fi
fi
# Verify companion extra library and Rust cubin before any Java launch.
cuda_lib_dir="$(dirname "$JGPT_CUDA_LIB")"
cuda_extra_lib="$cuda_lib_dir/libjgpt_cuda_extra.so"
if [[ ! -s "$cuda_extra_lib" ]]; then
    fail "Missing companion CUDA extra library: $cuda_extra_lib (expected next to $JGPT_CUDA_LIB)"
fi
export JGPT_CUDA_EXTRA_LIB="$cuda_extra_lib"
if [[ "$JGPT_CUDA_LIB" != "$root/build/libjgpt_cuda.so" ]]; then
    skip_build=1
fi
if (( skip_build )); then
    [[ -s "$JGPT_CUDA_LIB" ]] || fail "Missing CUDA library: $JGPT_CUDA_LIB"
    [[ -s "$JGPT_CUDA_EXTRA_LIB" ]] || fail "Missing CUDA extra library: $JGPT_CUDA_EXTRA_LIB"
    [[ -s "$JGPT_RUST_CUDA_CUBIN" ]] || fail "Missing Rust cubin: $JGPT_RUST_CUDA_CUBIN"
fi
# Packed QKV forward path:可通过 JGPT_QKV_PACKED={true|false} переключить для A/B.
export JGPT_QKV_PACKED="${JGPT_QKV_PACKED:-true}"
# FP16 O → Wo attention projection:可通过 JGPT_ATTN_WO_HALF={true|false} переключить для A/B.
export JGPT_ATTN_WO_HALF="${JGPT_ATTN_WO_HALF:-false}"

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
printf '[12L-768] seq=%s batch=%s accum=%s dropout=%s loss=%s graph=%s\n' \
    "$JGPT_MAX_SEQ_LEN" "$JGPT_BATCH_SIZE" "$JGPT_ACCUMULATION_STEPS" "$JGPT_DROPOUT" \
    "$JGPT_TRAIN_LOSS_MODE" "$JGPT_DECODER_LAYER_CUDA_GRAPH"
printf '[12L-768] token_cache=%s  Java memory=%s\n' "${JGPT_TOKEN_CACHE:-1}" "$JGPT_JAVA_MEM"
printf '[12L-768] cuda=%s\n[12L-768] cuda_extra=%s\n[12L-768] cubin=%s\n' "$JGPT_CUDA_LIB" "$JGPT_CUDA_EXTRA_LIB" "$JGPT_RUST_CUDA_CUBIN"
printf '[12L-768] qkvPacked=%s attnWoHalf=%s backward fusedFp16 rmsNormHalf directWeightGrad\n' "$JGPT_QKV_PACKED" "$JGPT_ATTN_WO_HALF"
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
    -Djgpt.cuda.lib="$JGPT_CUDA_LIB" \
    -Djgpt.forward.qkvPacked="$JGPT_QKV_PACKED" \
    -Djgpt.forward.attnWoHalf="$JGPT_ATTN_WO_HALF" \
    -Djgpt.backward.fusedFp16=true \
    -Djgpt.backward.rmsNormHalf=true \
    -Djgpt.backward.directWeightGrad=true \
    --enable-native-access=ALL-UNNAMED \
    --sun-misc-unsafe-memory-access=allow \
    --add-modules=jdk.incubator.vector \
    --enable-preview \
    -cp "$classpath" com.veles.llm.jgpt.app.AllBooksTrain \
    --boo "$root" --data-dir "$data_dir" 2>&1 | tee -a "$log_file"
