# JGPT scripts

Launchers are split by OS. Shared helpers (Python) stay in this directory.

| Path | OS | Role |
|------|----|------|
| `windows/jgpt-gui.ps1` | Windows | **Desktop GUI** (`windows/jgpt-gui.cmd`): start/stop any `jgpt-train-*`, live charts from `state/stats.json`, log tail, checkpoint browser, in-process chat. Needs a JavaFX JDK (Liberica Full). `--mvn` = full Maven compile first; default compiles only the `gui` package with javac (safe while a trainer runs) |
| `windows/jgpt-stop-train.cmd` | Windows | Soft stop: creates `state/STOP`, trainer writes `checkpoint_final.bin` and exits. Use instead of Ctrl+C |
| `windows/jgpt-train-12L-768.ps1` | Windows | 12L d=768 d_head=64 pretrain (`env/12L-768-pretrain.env`); flags `--no-build`, `--fresh`, `--restart-plan` |
| `windows/jgpt-train-12L-768-sft.ps1` | Windows | 12L SFT (`env/12L-768-sft.env`, `data/sft/clean`); seeds `wide_12L_768_16k_1024/model_best.bin` into `checkpoints/wide_12L_768_sft` (fresh Adam). Refuses the pretrain dir and `wide_28L_sft` |
| `windows/jgpt-train-12L-768-sft-facts.ps1` | Windows | Second-stage factual SFT (`env/12L-768-sft-facts.env`, `data/sft/facts`); seeds `wide_12L_768_sft/model_best.bin` into `checkpoints/wide_12L_768_sft_facts` |
| `windows/jgpt-train-12L-768-sft-core.ps1` | Windows | Third stage (`env/12L-768-sft-core.env`, `data/sft/core`): facts without bare yes/no, probe questions repeated 24×. Seeds `wide_12L_768_sft_facts/model_best.bin` into `checkpoints/wide_12L_768_sft_core` |
| `windows/jgpt-train-12L-768-sft-wide.ps1` | Windows | Wider SFT (`env/12L-768-sft-wide.env`, `data/sft/wide`, ~35k dialogs including 2500 grandmaster explanations). Seeds chat `wide_12L_768_sft/model_best.bin` into `checkpoints/wide_12L_768_sft_wide`. Chat from that dir's `model_best.bin` |
| `linux/jgpt-train-12L-768.sh` | Linux | 12L-768 pretrain, token cache, heap 8 GiB; `--data-dir`, `--check`, `--no-build` |
| `linux/jgpt-gui.sh` | Linux | JavaFX monitoring and chat using compiled classes |
| `linux/jgpt-reeval.sh` | Linux | Checkpoint evaluation with legacy64/sample/full; incremental JSONL |
| `prepare-ru-wiki.py` | Python | Verify Parquet SHA-256 and export each article as UTF-8 TXT |
| `linux/jgpt-train-28L-wide.sh` | Linux | Wide 28L pretrain (`env/28L-wide-pretrain.env`: full CE, `<eos>`-packed docs, doc-level val, dropout 0.1) |
| `linux/jgpt-train-28L-wide-sft.sh` | Linux | SFT after 28L-wide (`env/28L-wide-sft.env`, data `data/sft/clean`) |
| `windows/jgpt-train-28L-wide.ps1` | Windows | Same pretrain (`windows/jgpt-train-28L-wide.cmd`); flags `--no-build`, `--fresh`, `--restart-plan` |
| `windows/jgpt-train-28L-wide-sft.ps1` | Windows | Same SFT (`windows/jgpt-train-28L-wide-sft.cmd`); seeds from `wide_28L_16k_1024/model_best.bin`, builds `data/sft/clean` from `raw` if empty |
| `windows/jgpt-chat-28L-wide.ps1` | Windows | InferChat on 28L-wide SFT `model_best` (default) or `--model <path> --raw` for the pretrain |
| `linux/jgpt-train-20L-wide.sh` | Linux | Wide 20L books pretrain (`env/20L-wide-pretrain.env`) |
| `linux/jgpt-train-20L-wide-sft.sh` | Linux | SFT after 20L-wide (`env/20L-wide-sft.env`) |
| `windows/jgpt-train-20L-wide.ps1` | Windows | Same pretrain (`windows/jgpt-train-20L-wide.cmd`) |
| `windows/jgpt-train-20L-wide-sft.ps1` | Windows | Same SFT (`windows/jgpt-train-20L-wide-sft.cmd`) |
| `windows/jgpt-chat-20L-wide.ps1` | Windows | InferChat on 20L-wide SFT/pretrain |
| `linux/jgpt-train-37L-sft.sh` | Linux | 37L ~100M SFT (JSONL, resume from checkpoint) |
| `linux/jgpt-train-37L-sft-short.sh` | Linux | Short Q&A finetune from `model_best.bin` (`env/37L-sft-short-ft.env`) |
| `linux/jgpt-train-37L-sft-exam.sh` | Linux | Tiny clean exam finetune (`env/37L-sft-exam.env`) |
| `windows/jgpt-train-37L-sft.ps1` | Windows | Same preset (`windows/jgpt-train-37L-sft.cmd` wrapper) |
| `windows/jgpt-train-37L-sft-short.ps1` | Windows | Short Q&A finetune (`windows/jgpt-train-37L-sft-short.cmd`) |
| `windows/jgpt-train-37L-sft-exam.ps1` | Windows | Tiny clean exam finetune (`windows/jgpt-train-37L-sft-exam.cmd`) |
| `windows/jgpt-chat-37L-sft.ps1` | Windows | InferChat on `model_best.bin` (`windows/jgpt-chat-37L-sft.cmd`) |
| `windows/jgpt-chat-37L-sft-short.ps1` | Windows | InferChat on short-ft `model_best.bin` |
| `windows/jgpt-chat-37L-sft-exam.ps1` | Windows | InferChat on exam-ft `model_best.bin` |
| `linux/jgpt-smart.sh` | Linux | Books corpus, auto-switch `env/00`…`04` |
| `linux/jgpt-train-24L.sh` / `32L.sh` | Linux | Fixed book presets |
| `linux/jgpt-train-32L-sft.sh` | Linux | Alias → `jgpt-train-37L-sft.sh` |
| `linux/build-cuda.sh` | Linux | JNI CUDA `.so` |
| `windows/build-cuda.ps1` | Windows | JNI CUDA `.dll` |
| `linux/fetch-cudnn.sh` | Linux | pip `libcudnn.so.9` |
| `windows/fetch-cudnn.ps1` | Windows | win_amd64 wheel + `cudnn.lib` |
| `linux/jgpt-chat.sh` | Linux | Interactive chat after train |
| `sft-export-jsonl.py` | both | Optional parquet → JSONL |
| `sft-filter-clean.py` | both | Quality Russian Q&A → `data/sft/clean` (default). `--dst data/sft/wide` builds the paragraph set; `--only-grandmaster --grandmaster-cap N` adds a markup-stripped slice |
| `sft-filter-short.py` | both | Filter JSONL to short assistant replies → `data/sft/short` |
| `sft-make-exam.py` | both | Tiny clean exam JSONL → `data/sft/exam` |
| `sft-make-facts.py` | both | Short unique Russian factual Q&A → `data/sft/facts` |
| `sft-make-core.py` | both | Facts without bare «Да.»/«Нет.» plus 24× probe repeats → `data/sft/core` |
| `sft-make-mix.py` | both | Mix `data/sft/clean` + facts with core-question repeats → `data/sft/mix` |
| `fetch-ru-pretrain.py` | both | Starter corpus (ruwiki dump by default) → `data/books/pretrain_txt` |
| `clean-libru-txt.py` | both | lib.ru text cleanup |

From the repo root:

```powershell
.\scripts\windows\jgpt-train-12L-768.cmd --no-build        # current pretrain
.\scripts\windows\jgpt-train-12L-768-sft.cmd --no-build    # 12L SFT from model_best, checkpoints\wide_12L_768_sft
.\scripts\windows\jgpt-train-12L-768-sft-facts.cmd --no-build  # facts on top of that SFT, checkpoints\wide_12L_768_sft_facts
.\scripts\windows\jgpt-train-12L-768-sft-core.cmd --no-build   # probes repeated, no bare yes/no
.\scripts\windows\jgpt-train-12L-768-sft-wide.cmd --no-build   # ~35k dialogs, checkpoints\wide_12L_768_sft_wide
.\scripts\windows\jgpt-train-28L-wide.cmd --no-build       # 28L-wide pretrain (resume if checkpoints exist)
.\scripts\windows\jgpt-train-28L-wide-sft.cmd --no-build   # SFT
.\scripts\windows\jgpt-stop-train.cmd                      # soft stop
.\scripts\windows\jgpt-gui.cmd                             # GUI
```

```bash
./scripts/linux/jgpt-train-28L-wide.sh
./scripts/linux/jgpt-train-28L-wide-sft.sh
```

Common launcher flags: `--no-build` (skip CUDA rebuild), `--fresh` (archive the preset's checkpoint dir to `*_prev_backup`, start from scratch), `--restart-plan` (keep weights + Adam from the newest checkpoint, reset step / LR schedule / epoch / best; `JGPT_FINETUNE=1` for that run only). Resume needs no flags: the trainer loads the newest of `checkpoint_final / step_N / epoch_N / best` by `globalStep`.
