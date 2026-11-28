#!/usr/bin/env python3
"""Восстанавливает state/stats.json из training-лога после затирания тестами.

Учитывает перезапуски и повторяющиеся номера шагов: для каждого шага сохраняется
ПОСЛЕДНЕЕ значение (порядок строк в логе). Полностью восстановимы только поля,
присутствующие в логе (train/eval loss, lr, ток/с, эпоха, best_loss). Поля без
источника в логе (samples, overflow_steps, eval_time_ms, preset_idx) обнуляются.

Текущий stats.json сохраняется в state/stats.json.test-clobbered.bak.

Запуск: python3 scripts/restore_stats_from_log.py [лог] [stats.json]
"""
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "training_12L_768.log"
STATS = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "state" / "stats.json"

STEP = re.compile(r"шаг (\d+)\s+train_loss=([\d.,]+)\s+lr=([\deE\-,\.]+)")
EVAL = re.compile(r"val_loss=([\d.,]+)")
EPOCH = re.compile(r"эпоха (\d+/\d+)")
TOKS = re.compile(r"ток/с≈(\d+)")
TOTAL = re.compile(r"прогресс шагов \d+/(\d+)")


def num(s: str) -> float:
    return float(s.replace(",", "."))


def main() -> None:
    train: dict[int, tuple[float, float]] = {}
    evals: dict[int, float] = {}
    cur_step = 0
    epoch = "1/5"
    toks = 0
    total = 169240
    with open(LOG, encoding="utf-8", errors="replace") as f:
        for line in f:
            ms = STEP.search(line)
            if ms:
                cur_step = int(ms.group(1))
                train[cur_step] = (num(ms.group(2)), num(ms.group(3)))
            me = EVAL.search(line)
            if me and cur_step > 0:
                evals[cur_step] = num(me.group(1))
            mp = EPOCH.search(line)
            if mp:
                epoch = mp.group(1)
            mt = TOKS.search(line)
            if mt:
                toks = int(mt.group(1))
            mtot = TOTAL.search(line)
            if mtot:
                total = int(mtot.group(1))

    if not train:
        raise SystemExit("В логе не найдено строк [STEP] — нечего восстанавливать")

    train_steps = sorted(train)
    eval_steps = sorted(evals)
    best_loss = min(evals.values()) if evals else 0.0
    last_eval = evals[eval_steps[-1]] if eval_steps else 0.0
    current_step = train_steps[-1]

    stats = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "updated_ms": int(time.time() * 1000),
        "current_step": current_step,
        "total_steps": total,
        "current_epoch": epoch,
        "best_loss": round(best_loss, 4),
        "last_eval_loss": round(last_eval, 4),
        "last_perplexity": round(math.exp(last_eval), 2) if last_eval else 0.0,
        "last_train_loss": round(train[current_step][0], 4),
        "tokens_per_sec": toks,
        "lr": f"{train[current_step][1]:.2e}",
        # счётчики ошибок не логируются как величины — опущены (GUI покажет «н/д», не подтверждённый 0)
        "preset": "12L-768-pretrain",
        "preset_idx": "-",
        "train_steps": train_steps,
        "train_loss": [round(train[s][0], 4) for s in train_steps],
        "eval_steps": eval_steps,
        "eval_loss": [round(evals[s], 4) for s in eval_steps],
        "lr_steps": train_steps,
        "lr_values": [train[s][1] for s in train_steps],
        "samples": [],
        "overflow_steps": [],
        "skipped_overflow_steps": [],
        "eval_time_ms": [],
        "_reconstructed": "из training_12L_768.log; только поля из лога; дедуп по шагу (последнее значение)",
    }

    STATS.parent.mkdir(parents=True, exist_ok=True)
    if STATS.exists():
        bak = STATS.with_suffix(".json.test-clobbered.bak")
        shutil.copy2(STATS, bak)
        print(f"backup: {bak}")
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"restored: {STATS}\n"
        f"  train points: {len(train_steps)} (шаг {train_steps[0]}..{current_step})\n"
        f"  eval points:  {len(eval_steps)} (best_loss={best_loss:.4f})\n"
        f"  total_steps={total}, epoch={epoch}, tokens/sec={toks}"
    )


if __name__ == "__main__":
    main()
