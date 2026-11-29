#!/usr/bin/env bash
# Переоценка реальных чекпоинтов (best/step_17800/final) на одном val методами legacy64/sample/full.
# RAM-безопасно: val-only упаковка (без train-окон). Результаты инкрементально в reeval_results.jsonl.
# Запуск detached: setsid nohup bash scripts/linux/jgpt-reeval.sh > logs/reeval.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a
source env/12L-768-pretrain.env
set +a
export JGPT_REEVAL=1
export JGPT_REEVAL_MODES="${JGPT_REEVAL_MODES:-legacy64,sample,full}"
export JGPT_REEVAL_NAMES="${JGPT_REEVAL_NAMES:-best,step_17800,final}"
export JGPT_CUDA_LIB="$PWD/build/libjgpt_cuda.so"
export LD_LIBRARY_PATH="$PWD/third_party/cudnn/nvidia/cudnn/lib:/usr/local/cuda-12.6/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$PWD/build:$PATH"

echo "[reeval] compile + classpath"
mvn -q compile dependency:build-classpath -Dmdep.outputFile=target/reeval_cp.txt

echo "[reeval] start: modes=$JGPT_REEVAL_MODES names=$JGPT_REEVAL_NAMES"
exec java --enable-preview --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  --sun-misc-unsafe-memory-access=allow -Xmx16g \
  -Djgpt.cuda.lib="$JGPT_CUDA_LIB" -Djgpt.cuda.extra.lib="$PWD/build/libjgpt_cuda_extra.so" \
  -cp "target/classes:$(cat target/reeval_cp.txt)" \
  com.veles.llm.jgpt.app.AllBooksTrain
