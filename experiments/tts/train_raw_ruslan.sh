#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[[ $# == 1 ]] || { echo "Usage: $0 NEW_RUN_DIRECTORY" >&2; exit 2; }
run=$(realpath -m "$1")
mkdir "$run"
mkdir "$run/state"
cd "$root"
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
dataset = Path("data/tts/ruslan-1h")
for split in ("train", "holdout"):
    with (dataset / f"{split}.jsonl").open() as source, (run / f"{split}.tsv").open("w") as out:
        for line in source:
            row = json.loads(line)
            text = " ".join(row["text"].split())
            frames = row["audio_codes"]
            if not frames or any(len(frame) != 16 for frame in frames):
                raise ValueError(f"Bad frame: {row['id']}")
            codes = " ".join(str(code) for frame in frames for code in frame)
            out.write(f"{text}\t{codes}\n")
PY
source env/12L-768-sft-wide.env
unset JGPT_REEVAL JGPT_STOP_FILE JGPT_EXIT_AFTER_STEP
export JGPT_CUDA_LIB="$root/build/libjgpt_cuda.so" JGPT_DROPOUT=0
export JGPT_DECODER_LAYER_CUDA_GRAPH=0 JGPT_TRAIN_PERF=0 JGPT_EVAL_MODE=full
export JGPT_EVAL_EVERY_STEPS=435 JGPT_SAVE_EVERY_STEPS=10000
classpath=$(mktemp)
trap 'rm -f -- "$classpath"' EXIT
mvn -q -DskipTests compile dependency:build-classpath "-Dmdep.outputFile=$classpath"
cp="$root/target/classes:$(cat "$classpath")"
cd "$run"
java --enable-preview --source 25 --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector \
  -Xmx4g "-Djgpt.cuda.extra.lib=$root/build/libjgpt_cuda_extra.so" \
  -cp "$cp" "$root/experiments/tts/TrainRawAudioCodes.java" "${JGPT_TTS_EPOCHS:-12}" 2>&1 | tee train.log
