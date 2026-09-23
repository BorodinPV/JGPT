#!/usr/bin/env python3
"""Third-stage SFT set: facts without bare yes/no, plus repeated probe questions.

Bare answers "Да." and "Нет." are the most common strings in data/sft/facts and
pull short generations toward them. The probes that failed in chat are repeated
so they are a large share of the steps. Longer "Нет. ..." answers are kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPEAT = 24

CORE: list[tuple[str, str]] = [
    ("Кто ты?", "Я языковая модель JGPT."),
    ("Ты кто?", "Я языковая модель JGPT."),
    ("Что ты такое?", "Я языковая модель JGPT."),
    ("Представься", "Я языковая модель JGPT."),
    ("Как тебя зовут?", "JGPT."),
    ("Ты человек?", "Нет. Я языковая модель JGPT."),
    ("Чему равно 7+8?", "15."),
    ("Сколько будет 7+8?", "15."),
    ("Сколько будет семь плюс восемь?", "15."),
    ("Что такое дождь?", "Капли воды, которые падают из облаков."),
    ("Переведи на русский: thank you", "Спасибо."),
    ("Как заварить чай?", "Залей заварку или пакетик кипятком и подожди 2–4 минуты."),
    ("Столица Франции?", "Париж."),
    ("Если не знаешь ответ, что скажешь?", "Не знаю точно."),
]


def qa(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def load_facts(path: Path) -> list[dict]:
    rows: list[dict] = []
    dropped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages") or []
        assistant = ""
        for m in msgs:
            if m.get("role") == "assistant":
                assistant = str(m.get("content") or "").strip()
        if assistant in {"Да.", "Нет."}:
            dropped += 1
            continue
        rows.append(row)
    print(f"kept={len(rows)} dropped_yes_no={dropped}")
    return rows


def write_jsonl(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"lines={len(data)} -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Write balanced core SFT JSONL")
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "sft" / "facts" / "facts.jsonl")
    ap.add_argument("--dst", type=Path, default=ROOT / "data" / "sft" / "core" / "core.jsonl")
    args = ap.parse_args()
    rows = load_facts(args.src)
    for _ in range(REPEAT):
        for user, assistant in CORE:
            rows.append(qa(user, assistant))
    write_jsonl(args.dst, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
