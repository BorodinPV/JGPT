#!/usr/bin/env bash
# Train on the isolated RUSLAN subset with the existing SFT loader.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dataset="$root/data/tts/ruslan-1h"
run="$root/checkpoints/tts-ruslan-1h-v1"
printf '[TTS] Проверка данных RUSLAN: %s\n' "$dataset"
test -s "$dataset/train.jsonl"
test -s "$dataset/holdout.jsonl"
mkdir -p "$run/train"
if [[ ! -s "$run/train/speech.jsonl" ]]; then
    printf '[TTS] Подготовка аудиотокенов для тренера…\n'
    python3 - "$dataset" "$run" <<'PY'
import json
import sys
from pathlib import Path

dataset, run = map(Path, sys.argv[1:])
output = run / "train/speech.jsonl"
temporary = output.with_suffix(".tmp")
with (dataset / "train.jsonl").open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as out:
    for line in source:
        row = json.loads(line)
        frames = row["audio_codes"]
        if not frames or any(len(f) != 16 or any(type(c) is not int or not 0 <= c < 2048 for c in f) for f in frames):
            raise ValueError(f"Invalid frame in {row['id']}")
        packed = "".join(chr(0xE000 + code) for frame in frames for code in frame)
        dialog = {"messages": [{"role": "user", "content": row["text"]},
                               {"role": "assistant", "content": packed}]}
        out.write(json.dumps(dialog, ensure_ascii=False) + "\n")
temporary.replace(output)
print(f"[TTS] Готово: {output}", flush=True)
PY
else
    printf '[TTS] Использую готовые данные: %s/train/speech.jsonl\n' "$run"
fi
export JGPT_TTS_SEQ_LEN=1536 JGPT_TTS_VOCAB_SIZE=8192 JGPT_TTS_TRAIN_ONLY=1
export JGPT_TTS_EPOCHS="${JGPT_TTS_EPOCHS:-12}"
exec "$root/experiments/tts/smoke.sh" "$run"
