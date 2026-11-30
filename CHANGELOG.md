# Changelog / История изменений

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Reliability and Linux training updates

- Consistent checkpoint generations with SHA-256 manifests, synchronous streaming saves, recovery fallback and bounded best/final retention (`8b17925`). Tokenizer and v5 checkpoint compatibility are preserved.
- Reusable full-vocab backward workspace and isolated test working directories (`8b17925`).
- Configurable sample/full/legacy64 eval, loss-only CE, wall-time benchmarks and best-loss comparability on resume (`8b981a2`, `c8a3202`).
- Half-input GEMM avoids backward activation round trips (`8726b4d`).
- Content-addressed uint16/uint32 token cache, mapped batches, Linux 12L-768 heap limit and opt-in FP16 weight mirrors (`28c4685`).
- Documentation defaults and preset descriptions synchronized with current code. Historical benchmark values remain labelled as historical measurements.


### Added / Добавлено
- GUI chat keeps the model's line breaks and spaces (selectable monospace bubble) and each reply has a Copy button.
  - Чат GUI больше не схлопывает пробелы и переносы; ответ можно выделить и скопировать.
- Wider 12L SFT set `data/sft/wide` (~35k dialogs, answers up to 900 characters, plus 2500 markdown-stripped Grandmaster explanations up to 1200 characters) and launcher `jgpt-train-12L-768-sft-wide`. Seeds the chat SFT into `checkpoints/wide_12L_768_sft_wide`. Roleplay stays excluded. Chat that run from `model_best.bin` (val 1.5284); `model_final` is worse.
  - Широкий SFT: ~35k диалогов, отдельный каталог. В чат — `model_best`, не `model_final`.
- 12L-768 core SFT stage (`scripts/windows/jgpt-train-12L-768-sft-core.cmd`, `data/sft/core`): drops bare «Да.»/«Нет.» and repeats the chat probes 24 times. Seeds `checkpoints/wide_12L_768_sft_facts/model_best.bin` into `checkpoints/wide_12L_768_sft_core`. Dropout off, LR 2e-5, 3 epochs.
  - Третий этап SFT: редкие вопросы повторены, голые «Да.»/«Нет.» убраны, отдельный каталог.
- 12L-768 factual SFT stage (`scripts/windows/jgpt-train-12L-768-sft-facts.cmd`, `env/12L-768-sft-facts.env`): `data/sft/facts`, LR 3e-5, 2 epochs, fresh Adam. Seeds `checkpoints/wide_12L_768_sft/model_best.bin` into `checkpoints/wide_12L_768_sft_facts`.
  - Второй этап SFT на коротких фактах, отдельный каталог, chat-SFT не перезаписывается.
- 12L-768 SFT launcher (`scripts/windows/jgpt-train-12L-768-sft.cmd`, `env/12L-768-sft.env`): same geometry, `data/sft/clean`, one dialog per window, LR 5e-5, 2 epochs. Seeds `checkpoints/wide_12L_768_16k_1024/model_best.bin` into `checkpoints/wide_12L_768_sft` with a fresh Adam. Refuses to write the pretrain directory or `checkpoints/wide_28L_sft`.
  - Запускатель SFT для 12L: новый каталог, сид только `model_best`, претрейн и `wide_28L_sft` не трогает.
- 12L-768 from-scratch pretrain (`env/12L-768-pretrain.env`, `jgpt-train-12L-768`): GPT-2-small-like geometry (~139M, d=768, 12 heads / d_head=64, SwiGLU 3072), same 16k tokenizer as 28L-wide.
  - Претрейн 12L-768 с нуля: шире и короче 28L, голова 64, тот же токенизатор.
- cuDNN FlashAttention accepts runtime `d_head` 8..256 (multiple of 8); WMMA custom kernels remain `d_head=16` only.
  - cuDNN FA больше не требует `d_head=16`; без cuDNN по-прежнему только 16.
- Optional 28L SFT stages: short factual Q&A (`sft-make-facts.py`) and clean+facts mix (`sft-make-mix.py`) with their own checkpoint dirs.
  - Доп. стадии 28L SFT: короткие факты и смесь с clean, отдельные каталоги чекпоинтов.

- JavaFX desktop GUI (`scripts/windows/jgpt-gui.cmd`, package `com.veles.llm.jgpt.gui`): start/stop training, live loss/perplexity charts from `state/stats.json`, filtered log tail, checkpoint browser, in-process chat with any `model_*.bin`. Replaces the python-served `docs/dashboard.html` (kept, still works).
  - Десктопный GUI на JavaFX: обучение, графики, лог, чекпоинты, чат. Старый HTML-дашборд сохранён.
- GPU dropout on residual branches and embeddings (`JGPT_DROPOUT`, LLMConfig training default 0.1; explicit 0 disables it): deterministic per-step/per-layer masks, no mask storage; `stepSeed` lives in a device buffer so decoder CUDA Graph can replay with a fresh mask.
  - GPU dropout (residual + embedding); seed шага в VRAM — CUDA Graph не запекает маску.
- Fused SwiGLU backward and RMSNorm+residual in one kernel; Q/K/V input grads accumulate with GEMM beta=1 (fewer full-plane round trips).
  - Backward SwiGLU и RMSNorm+residual в одном кернеле; градиенты входа Q/K/V складываются через beta=1.
- Activation recomputation (`JGPT_ACTIVATION_CHECKPOINT=1`): forward keeps only each layer input; backward replays that layer into one scratch cache with the same dropout seed. 12L-768 preset leaves it off (batch 4 × accum 16): batch 6 was slower (~15k tok/s vs ~19k).
  - Пересчёт активаций есть, в пресете 12L-768 выключен: батч 6 был медленнее (~15k ток/с против ~19k).
- Launcher flag `--restart-plan` (= `JGPT_FINETUNE=1` for one run): keep weights + Adam, reset step / LR schedule / epoch / best.
  - Флаг `--restart-plan`: веса и Adam остаются, план обучения с нуля.
- `JGPT_SAVE_EVERY_STEPS` / `JGPT_EVAL_EVERY_STEPS` (periodic `checkpoint_step_N`), `JGPT_DROPOUT`, `JGPT_FP16_AUX_SOFTEN_SAMPLE`.

### Changed / Изменено
- SFT dialogs longer than the window are split on user-turn boundaries. A single answer that still does not fit is repeated with the same user turn and the assistant header; EOS is only on the last slice. An unknown role drops the whole example. A `system` message after the first turn drops the example instead of being moved to the front. A leading `system` is still prepended to the first user. Assistant-only CE is unchanged.
  - Длинный SFT-диалог режется по реплике user, а не по хвосту токенов. Неизвестная role выбрасывает пример. system не в начале тоже. Лосс по-прежнему только на ассистенте.
- Decoder CUDA graph replay no longer synchronizes the stream or trims the memory pool before/after each layer. A `cudaErrorInvalidValue` retries once after a sync; three in a row turn the barrier back on for the process (`JGPT_DECODER_CUDA_GRAPH_NO_PRELAUNCH_SYNC=0` keeps the old barrier). Residual dropout and the residual add are one kernel.
  - Запуск графа слоя больше не синхронизирует поток и не отдаёт пул памяти. Dropout и residual-add — одно ядро.
- Full-vocab device CE no longer syncs the stream on every microbatch. Targets are copied H2D asynchronously into a host ring, the CE kernel overwrites ∂logits (no `clear`), and loss/valid accumulate on the GPU until one D2H at the optimizer step. `JGPT_CE_ASYNC` does not select this path.
  - Полный device CE больше не делает sync на каждый microbatch: цели уходят async, loss копится на GPU, один D2H перед clip.
- 28L-wide presets train with full-vocab CE (`JGPT_TRAIN_LOSS_MODE=full`): sampled CE with uniform negatives never pushed down plausible wrong tokens and was slower (~6k → ~12k tok/s on RTX 3080).
  - Wide-пресеты учатся полным CE: корректнее и вдвое быстрее sampled.
- Pretrain packs documents into one stream via `<eos>` (short docs and tails are no longer dropped) and splits train/val by document instead of by window.
  - Претрейн упаковывает документы через `<eos>`, val — по документам.
- Checkpoints: format v5 stores the FP16 loss-scaler state; checkpoint/model/tokenizer files are now published as consistent generations with SHA-256 verification; resume selects the newest intact generation by `globalStep`, with flat-pair fallback only when generations are absent.
  - Чекпоинты v5, согласованные поколения, resume по самому свежему целому поколению.
- AdamW weight decay applies only to rank ≥ 2 tensors (no decay on RMSNorm gains / 1-D params).
  - Weight decay только на матрицы.
- SFT preset no longer generates samples mid-run (`JGPT_INTERACTIVE_EVERY=0`): each sample divided the FP16 loss scale by 64 and drove it to 1.
  - В SFT выключены промежуточные сэмплы — они обваливали FP16 scale.
- Generation stops on `<user>`/`<assistant>` role tokens; sliding-window KV re-prefill uses position 0; BPE decode no longer inserts spaces before closing punctuation or inside hyphenated words.
  - Генерация останавливается на ролевых токенах; исправлены sliding KV и пробелы при декодировании.
- `jgpt-chat-28L-wide.cmd`: `--model <path>` and `--raw` are honoured (no forced chat template for the pretrain).
- Launch scripts are split by OS: `scripts/linux/*.sh`, `scripts/windows/*.ps1` (shared Python stays in `scripts/`). See `scripts/README.md`.
  - Скрипты запуска разделены: Linux `scripts/linux/`, Windows `scripts/windows/`.
- Native CUDA build is cross-platform: CMake uses `native` GPU arch, Windows builds one `jgpt_cuda.dll`, Linux still two `.so`. Scripts: `scripts/linux/build-cuda.sh`, `scripts/windows/build-cuda.ps1`.
  - Сборка CUDA и на Windows, и на Linux: arch `native`, на Windows одна DLL.
- Canonical model geometry (~34.9M): 12 layers, seq 1024, d_model 384, 24 heads, SwiGLU 1536. `LLMConfig.canonical()`; `smart50M()` is an alias. Preset `02-stable` no longer uses 20 layers.
  - Каноническая геометрия ~34.9M (12 слоёв, seq 1024, FFN 1536); пресет 02 больше не ставит 20 слоёв.
- Canonical GPU-train: CUDA implies resident weights, decoder pipeline, device logits and device decoder backward. Legacy `JGPT_TRAIN_GPU_RESIDENT` / `JGPT_FULL_GPU_TRAIN` / `JGPT_GPU_E2E_TRAIN` / `JGPT_DEVICE_LOGITS_TRAIN` / `JGPT_DEVICE_DECODER_BWD` / `JGPT_DECODER_GPU_PIPELINE` no longer select a path.
  - Канонический GPU-train: при CUDA полный путь без пяти env-флагов; старые `JGPT_*` GPU-переключатели игнорируются.
- Periodic VRAM cleanup/trim off by default (`JGPT_VRAM_CLEANUP_EVERY_STEPS=0`, `JGPT_CUDA_TRIM_EVERY_STEPS=0`). Eval/sample fences remain.
  - Периодический VRAM cleanup/trim выключены по умолчанию; барьеры после eval/sample сохранены.

### Added / Добавлено
- FlashAttention tile size configurable via `JGPT_FA_TILE_SIZE` environment variable
  - Размер плитки FlashAttention настраивается через переменную окружения `JGPT_FA_TILE_SIZE`
- Optimized Cross-Entropy kernel with block-per-row approach (12x faster)
  - Оптимизированное ядро Cross-Entropy с подходом block-per-row (в 12 раз быстрее)
- Warp-level reduction for embedding backward kernels
  - Редукция на уровне warp для embedding backward ядер
- CUDA Graph support for decoder layers
  - Поддержка CUDA Graph для слоёв декодера

### Changed / Изменено
- Improved training throughput from ~11k to ~26k tokens/s on RTX 3080
  - Повышена производительность обучения с ~11k до ~26k токенов/сек на RTX 3080
- Updated default FlashAttention tile size from 128 to 144 (reverted to 128 for RTX 3080 compatibility)
  - Обновлён размер плитки FlashAttention с 128 на 144 (возвращено на 128 для совместимости с RTX 3080)

### Fixed / Исправлено
- VRAM memory leak in LM head computation (cached buffer instead of malloc/free per step)
  - Утечка памяти VRAM в вычислении LM head (кэшированный буфер вместо malloc/free на каждом шаге)
- Embedding backward atomic contention reduced 32x with warp-level reduction
  - Конкуренция атомарных операций в embedding backward снижена в 32 раза с помощью warp-level редукции

---

## [1.0.0] - 2024-04-17

### Added / Добавлено
- Initial release of JGPT
  - Первоначальный релиз JGPT
- Full GPU training pipeline (forward, backward, optimizer on GPU)
  - Полный конвейер обучения на GPU (forward, backward, оптимизатор на GPU)
- FlashAttention-2 implementation
  - Реализация FlashAttention-2
- FP16 Tensor Cores support
  - Поддержка FP16 Tensor Cores
- cuBLAS integration for GEMM operations
  - Интеграция cuBLAS для GEMM операций
- 5 training presets (00-max-throughput to 04-minimal)
  - 5 пресетов обучения (от 00-max-throughput до 04-minimal)
- Auto-adaptive training script (jgpt-smart.sh)
  - Скрипт авто-адаптивного обучения (jgpt-smart.sh)
- BPE tokenizer
  - BPE токенизатор
- Checkpointing and resume functionality
  - Функциональность чекпоинтов и возобновления обучения
