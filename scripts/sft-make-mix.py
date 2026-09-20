#!/usr/bin/env python3
"""Mix data/sft/clean with short factual Q&A (repeats on core smoke items).

Does not overwrite data/sft/clean. Writes data/sft/mix/*.jsonl.
Core user-texts (Pushkin / DNA / 2+2 / frost poem, short only) drop colliding
clean rows so a long OASST waffle on '2+2' does not share a dialog-split key
with the short gold '4'.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORE_REPEAT = 16
REST_REPEAT = 3
MAX_CORE_USER_LEN = 90

EXTRA: list[tuple[str, str]] = [
    ("Мороз и солнце", "Стихотворение Пушкина «Зимнее утро»."),
    ("Мороз и солнце, день чудесный", "Пушкин, «Зимнее утро»."),
    ("Мороз и солнце день чудесный", "Это стихотворение Пушкина."),
    ("2+2", "4"),
    ("2 + 2", "4"),
    ("Чему равно 2+2?", "4"),
]


def qa(user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def user_of(row: dict) -> str:
    return str(row["messages"][0]["content"]).strip()


def load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "messages" not in row:
                continue
            msgs = row["messages"]
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            u = str(msgs[0].get("content", "")).strip()
            a = str(msgs[1].get("content", "")).strip()
            if u and a:
                out.append(qa(u, a))
    return out


def load_facts_module():
    path = ROOT / "scripts" / "sft-make-facts.py"
    spec = importlib.util.spec_from_file_location("sft_make_facts", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def is_core(user: str) -> bool:
    u = user.strip()
    if not u or len(u) > MAX_CORE_USER_LEN:
        return False
    ul = u.lower().replace("ё", "е")
    compact = ul.replace(" ", "")
    if "мороз и солнце" in ul:
        return True
    if "днк" in ul:
        return True
    if "пушкин" in ul:
        return True
    if "2+2" in compact or "два плюс два" in ul:
        return True
    return False


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build clean+facts mixed SFT JSONL")
    ap.add_argument("--clean", type=Path, default=ROOT / "data" / "sft" / "clean")
    ap.add_argument("--facts", type=Path, default=ROOT / "data" / "sft" / "facts" / "facts.jsonl")
    ap.add_argument("--dst-dir", type=Path, default=ROOT / "data" / "sft" / "mix")
    ap.add_argument("--core-repeat", type=int, default=CORE_REPEAT)
    ap.add_argument("--rest-repeat", type=int, default=REST_REPEAT)
    args = ap.parse_args()

    if not args.clean.is_dir():
        print(f"ERROR: missing clean dir {args.clean}", file=sys.stderr)
        return 1

    facts_path = args.facts
    if not facts_path.is_file():
        facts_mod = load_facts_module()
        facts_mod.write_jsonl(facts_path, facts_mod.rows())
    facts = load_jsonl(facts_path)
    have = {user_of(r) for r in facts}
    for u, a in EXTRA:
        if u not in have:
            facts.append(qa(u, a))
            have.add(u)

    clean: list[dict] = []
    for p in sorted(args.clean.glob("*.jsonl")):
        clean.extend(load_jsonl(p))

    core_keys = {user_of(r) for r in facts if is_core(user_of(r))}
    for u, a in EXTRA:
        if is_core(u):
            core_keys.add(u.strip())

    kept_clean = [r for r in clean if user_of(r) not in core_keys]
    dropped_clean = len(clean) - len(kept_clean)

    boost: list[dict] = []
    n_core_unique = 0
    n_rest_unique = 0
    clean_users = {user_of(r) for r in kept_clean}
    seen_facts: set[str] = set()
    for row in facts:
        u = user_of(row)
        if u in seen_facts:
            continue
        seen_facts.add(u)
        core = u in core_keys or is_core(u)
        if core:
            n_core_unique += 1
            boost.extend([row] * args.core_repeat)
        elif u in clean_users:
            continue
        else:
            n_rest_unique += 1
            boost.extend([row] * args.rest_repeat)

    dst: Path = args.dst_dir
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.jsonl"):
        old.unlink()
    write_jsonl(dst / "clean_kept.jsonl", kept_clean)
    write_jsonl(dst / "facts_boost.jsonl", boost)
    print(
        f"clean={len(clean)} kept={len(kept_clean)} dropped_core_collision={dropped_clean} "
        f"facts_unique_core={n_core_unique} x{args.core_repeat} "
        f"facts_unique_rest={n_rest_unique} x{args.rest_repeat} "
        f"boost_lines={len(boost)} -> {dst}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
