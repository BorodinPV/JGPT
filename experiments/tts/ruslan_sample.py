"""Read a small RUSLAN subset by HTTP range and evaluate Mimi reconstruction."""
import argparse
import io
import json
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import torch

from codec import BOOKS, load_codec, wav_input, write_wav

ZIP_URL = "https://drive.usercontent.google.com/download?id=1Y6vv--gcDx-S8DieSGaD7WnB86kZLgc_&export=download&confirm=t"
METADATA_URL = "https://drive.usercontent.google.com/download?id=11TD_ZwIOo-Wo75GYv-OWWOS3ABmwmAdK&export=download&confirm=t"
BLOCK = 1024 * 1024


class RemoteZip:
    def __init__(self):
        self.position = 0
        with urllib.request.urlopen(urllib.request.Request(ZIP_URL, headers={"Range": "bytes=0-0"}), timeout=30) as r:
            if r.status != 206:
                raise IOError("Server did not honor Range")
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if self.position < 0:
            raise OSError("Negative seek")
        return self.position

    @lru_cache(maxsize=12)
    def block(self, start):
        end = min(start + BLOCK, self.size) - 1
        req = urllib.request.Request(ZIP_URL, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise IOError(f"Unexpected response for bytes {start}-{end}")
            data = r.read(BLOCK + 1)
        if len(data) != end - start + 1:
            raise IOError("Incomplete range response")
        return data

    def read(self, length=-1):
        end = self.size if length < 0 else min(self.position + length, self.size)
        pieces = []
        while self.position < end:
            start = self.position // BLOCK * BLOCK
            block = self.block(start)
            index = self.position - start
            piece = block[index:index + end - self.position]
            pieces.append(piece)
            self.position += len(piece)
        return b"".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=24, choices=range(1, 101), metavar="1–100")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.output / "reference"
    reference.mkdir(exist_ok=True)
    with urllib.request.urlopen(METADATA_URL, timeout=30) as r:
        metadata = r.read(10_000_001)
    if len(metadata) > 10_000_000:
        raise ValueError("Unexpected metadata size")
    texts = dict(line.split("|", 1) for line in metadata.decode("utf-8-sig").splitlines() if line)
    model = load_codec(args.codec)
    results_path = args.output / "results.json"
    rows = json.loads(results_path.read_text()) if results_path.exists() else []
    completed = {row["id"] for row in rows}
    with zipfile.ZipFile(RemoteZip()) as archive, torch.inference_mode():
        files = {Path(p).stem: p for p in archive.namelist() if p.lower().endswith(".wav")}
        for key in sorted(set(texts) & set(files))[:args.count * 12]:
            if len(rows) == args.count:
                break
            if key in completed:
                continue
            try:
                payload = archive.read(files[key])
            except zipfile.BadZipFile as exc:
                print(f"Skipping {key}: {exc}", flush=True)
                continue
            i = len(rows)
            src = reference / f"source-{i}.wav"
            src.write_bytes(payload)
            codes = model.encode(wav_input(src), num_quantizers=BOOKS).audio_codes
            wav = f"mimi-{i:02}.wav"
            write_wav(args.output / wav, model.decode(codes).audio_values)
            rows.append({"split": "heldout", "id": key, "text": texts[key], "wav": wav})
            (reference / f"source-{i}.txt").write_text(texts[key] + "\n", encoding="utf-8")
            results_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(i + 1, key, texts[key], flush=True)
    if len(rows) != args.count:
        raise ValueError(f"Only {len(rows)} matching clips")
    (args.output / "heldout.txt").write_text("".join(row["text"] + "\n" for row in rows), encoding="utf-8")
    (args.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
