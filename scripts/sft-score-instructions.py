#!/usr/bin/env python3
"""Score fixed short-answer instructions against an InferChat batch log."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def normalize(text):
    return re.sub(r"\s*,\s*", ", ", " ".join(text.casefold().split())).rstrip(".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines()]
    responses = re.findall(
        r"^----- PROMPT -----\n(.*?)\n----- ANSWER -----\n(.*?)\n----- END -----$",
        args.log.read_text(encoding="utf-8"),
        flags=re.M | re.S,
    )
    if [prompt for prompt, _ in responses] != [row["prompt"] for row in rows]:
        parser.error("InferChat output is incomplete or prompts differ from the dataset")

    total = Counter()
    correct = Counter()
    details = []
    for row, (_, response) in zip(rows, responses, strict=True):
        task = row["task"]
        passed = normalize(response) == normalize(row["answer"])
        total[task] += 1
        correct[task] += passed
        details.append({**row, "response": response, "correct": passed})

    print(json.dumps({
        "total": len(rows),
        "correct": sum(correct.values()),
        "by_task": {
            task: {"correct": correct[task], "total": count}
            for task, count in total.items()
        },
        "details": details,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
