#!/usr/bin/env python3
"""Export the Wikimedia 20231101.ru Parquet shards as JGPT documents."""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq


def convert(source, target, expected_hash):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"SHA-256 mismatch: {source}")

    count = size = 0
    with tempfile.TemporaryDirectory(prefix=".wiki-export-", dir=target.parent.parent) as staging:
        documents = Path(staging) / "documents"
        documents.mkdir()
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(columns=["id", "title", "text"], batch_size=1024):
            for row in batch.to_pylist():
                text = (row["text"] or "").strip()
                if len(text) < 300:
                    continue
                doc_id = str(row["id"])
                if not doc_id.isascii() or not doc_id.isdecimal():
                    raise ValueError(f"Invalid article ID: {doc_id!r}")
                body = f'{row["title"] or ""}\n\n{text}\n'.encode("utf-8")
                with (documents / f"{doc_id}.txt").open("xb") as out:
                    out.write(body)
                count += 1
                size += len(body)
        (documents / "stats.json").write_text(json.dumps({"documents": count, "utf8_bytes": size}) + "\n")
        documents.rename(target)
    return count, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--wait-minutes", type=float, default=0, help="Wait for concurrent downloads")
    args = parser.parse_args()
    root = args.corpus_dir.resolve()
    manifest = json.loads((root / "wiki-manifest.json").read_text())
    pending = {Path(item["path"]).name: item for item in manifest if item["path"].endswith(".parquet")}
    if len(pending) != 21:
        raise ValueError("Expected 21 Russian Wikipedia shards")
    output = root / "pretrain_txt"
    output.mkdir(exist_ok=True)
    deadline = time.monotonic() + args.wait_minutes * 60
    while pending:
        for name, item in list(pending.items()):
            source = root / "parquet" / name
            target = output / source.stem
            if (target / "stats.json").is_file():
                del pending[name]
                continue
            if not source.is_file():
                continue
            if source.stat().st_size != item["size"]:
                raise ValueError(f"Unexpected file size: {source}")
            if shutil.disk_usage(root).free < 3 * 1024**3:
                raise RuntimeError("Less than 3 GiB free before export")
            count, size = convert(source, target, item["lfs"]["oid"])
            print(f"{name}: {count:,} documents, {size:,} UTF-8 bytes", flush=True)
            del pending[name]
        if pending:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Waiting for {len(pending)} Parquet shards")
            time.sleep(10)
    stats = [json.loads(path.read_text()) for path in output.glob("train-*/stats.json")]
    summary = {key: sum(row[key] for row in stats) for key in ("documents", "utf8_bytes")}
    (root / "wiki-stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
