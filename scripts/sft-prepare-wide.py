#!/usr/bin/env python3
"""Build a deterministic Russian SFT corpus and a separate holdout."""
import argparse
import hashlib
import json
import runpy
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN = runpy.run_path(str(ROOT / "scripts/sft-filter-clean.py"))
CAPS = {
    "ru_instruct_gpt4": 12000,
    "ru_turbo_alpaca": 10000,
    "ru_turbo_saiga": 10000,
    "oasst1_ru_main_branch": 600,
    "oasst2_ru_main_branch": 1200,
    "ru_sharegpt_cleaned": 300,
    "grandmaster_pro_max_ru": 6000,
    "ru_turbo_alpaca_evol_instruct": 6000,
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare(obj):
    if not isinstance(obj, dict) or str(obj.get("answer_lang") or "ru").lower() != "ru":
        return None, "schema"
    pairs = []
    for field in ("messages", "conversation", "conversations"):
        pairs = CLEAN["_turns_from_array"](obj.get(field))
        if pairs:
            break
    if not pairs:
        pair = CLEAN["first_pair"](obj)
        if pair:
            pairs = [pair[:2]]
    if not 1 <= len(pairs) <= 6:
        return None, "turn_count"
    normalized = []
    for user, answer in pairs:
        user = CLEAN["norm_ws"](user, keep_breaks=True)
        answer = CLEAN["norm_ws"](answer, keep_breaks=True)
        if not (2 <= len(user) <= 900 and 2 <= len(answer) <= 1200):
            return None, "turn_length"
        if any(tag in (user + answer).lower() for tag in
               ("<user>", "<assistant>", "<system>", "<bos>", "<eos>", "<pad>")):
            return None, "role_marker"
        reason = CLEAN["reject"](user, answer, max_newlines=18, max_numbered=12)
        if reason == "too_latin" and answer.casefold() in {"да", "нет"}:
            reason = None
        if reason:
            return None, reason
        normalized.append((user, answer))
    if sum(len(user) + len(answer) for user, answer in normalized) > 2800:
        return None, "dialog_length"
    keys = tuple(CLEAN["user_key"](user) for user, _ in normalized)
    if not all(keys):
        return None, "empty_key"
    messages = [
        {"role": role, "content": content}
        for user, answer in normalized
        for role, content in (("user", user), ("assistant", answer))
    ]
    return (keys, messages), None


def build(src, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    split_by_prompt = {}
    seen_dialogs = set()
    report = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "dataset"
        for split in ("train", "holdout"):
            (staged / split).mkdir(parents=True)
        for source, cap in CAPS.items():
            counts = Counter()
            candidates = []
            with (src / f"{source}.jsonl").open(encoding="utf-8") as raw:
                for line in raw:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        counts["invalid_json"] += 1
                        continue
                    item, reason = prepare(obj)
                    if reason:
                        counts[reason] += 1
                        continue
                    keys, messages = item
                    payload = json.dumps({"messages": messages}, ensure_ascii=False)
                    candidates.append((digest(payload), keys, payload))
            counts["eligible"] = len(candidates)
            with (staged / "train" / f"{source}.jsonl").open("w", encoding="utf-8") as train, (
                staged / "holdout" / f"{source}.jsonl"
            ).open("w", encoding="utf-8") as holdout:
                for _, keys, payload in sorted(candidates):
                    if counts["train"] + counts["holdout"] >= cap:
                        break
                    if keys in seen_dialogs:
                        counts["duplicate_dialog"] += 1
                        continue
                    split = "holdout" if int(digest(keys[0])[:8], 16) % 20 == 0 else "train"
                    if any(split_by_prompt.get(key, split) != split for key in keys):
                        counts["split_overlap"] += 1
                        continue
                    (holdout if split == "holdout" else train).write(payload + "\n")
                    counts[split] += 1
                    if len(keys) > 1:
                        counts[f"{split}_multiturn"] += 1
                    seen_dialogs.add(keys)
                    split_by_prompt.update(dict.fromkeys(keys, split))
            report[source] = dict(counts)
            print(source, dict(counts), flush=True)
        (staged / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "data/sft/raw")
    parser.add_argument("--dst", type=Path, default=ROOT / "data/sft/wide-v2")
    args = parser.parse_args()
    build(args.src, args.dst)
