#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
original="$root/checkpoints/tts-silero-scale.C6g788"
extra="$root/checkpoints/tts-silero-second.A8epkb"
trainer="$root/checkpoints/tts-acoustic-2x/train_wide.py"
python_bin="${JGPT_TTS_PYTHON:-$root/checkpoints/external-comparison/.venv/bin/python}"
epochs="${1:-8}"
resume=()
if (( $# > 2 )); then
    echo "Usage: $0 [ADDITIONAL_EPOCHS] [CHECKPOINT]" >&2
    exit 2
fi
if (( $# == 2 )); then
    if [[ ! -f "$2" ]]; then
        echo "Checkpoint is missing: $2" >&2
        exit 1
    fi
    resume=(--resume "$(realpath -- "$2")")
fi
runtime="${JGPT_TTS_CUDA_RUNTIME:-}"
if [[ -z "$runtime" && -r /tmp/jgpt-tts-cuda-runtime ]]; then
    read -r runtime < /tmp/jgpt-tts-cuda-runtime
fi
if [[ ! -x "$python_bin" || ! -f "$trainer" || ! -f "$original/dataset.json" || ! -f "$extra/dataset.json" ]]; then
    echo "Missing the Python environment, trainer or aligned corpus." >&2
    exit 1
fi
if [[ ! "$epochs" =~ ^[1-9][0-9]*$ ]]; then
    echo "The epoch count must be a positive integer." >&2
    exit 2
fi
if [[ -n "$runtime" ]]; then
    if [[ ! -d "$runtime/torch" ]]; then
        echo "CUDA PyTorch runtime directory is missing: $runtime" >&2
        exit 1
    fi
    export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
fi
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
run=$(mktemp -d "$root/checkpoints/tts-acoustic-2x-run.XXXXXX")
printf 'Run directory: %s\nLog: %s/train.log\n' "$run" "$run"
"$python_bin" -Bu "$trainer" "$original" "$extra" --epochs "$epochs" --out "$run" "${resume[@]}" 2>&1 | tee "$run/train.log"
