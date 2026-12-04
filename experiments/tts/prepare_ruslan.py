"""Stream a bounded RUSLAN subset and prepare aligned WAV, transcripts and Mimi codes."""
import argparse
import io
import json
import tarfile
import urllib.request
import wave
from pathlib import Path

import torch

from codec import load_codec, wav_input
from ruslan_sample import METADATA_URL

TAR_URL = "https://drive.usercontent.google.com/download?id=1Ye9IqnOvCjDc8NdMQol-bu-gWJGJjbB1&export=download&confirm=t"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "clips"
    raw.mkdir()
    with urllib.request.urlopen(METADATA_URL, timeout=60) as response:
        metadata = response.read(10_000_001)
    if len(metadata) > 10_000_000:
        raise ValueError("Unexpected metadata size")
    texts = dict(line.split("|", 1) for line in metadata.decode("utf-8-sig").splitlines() if line)
    rows = []
    seconds = 0.0
    prompts = set()
    with urllib.request.urlopen(TAR_URL, timeout=60) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                item = Path(member.name)
                text = texts.get(item.stem, "").strip()
                key = " ".join(text.casefold().replace("ё", "е").split())
                if (not member.isfile() or item.suffix.lower() != ".wav" or not key or key in prompts
                        or not 1 <= member.size <= 2_500_000):
                    continue
                audio = archive.extractfile(member).read()
                with wave.open(io.BytesIO(audio), "rb") as wav:
                    duration = wav.getnframes() / wav.getframerate()
                if not 1.5 <= duration <= 6.0:
                    continue
                dest = raw / f"{item.stem}.wav"
                dest.write_bytes(audio)
                dest.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
                rows.append(dict(id=item.stem, text=text, wav=str(dest.relative_to(args.output)),
                                 seconds=duration))
                prompts.add(key)
                seconds += duration
                if len(rows) % 100 == 0:
                    print(f"{len(rows)} pairs, {seconds / 60:.1f} minutes", flush=True)
                if seconds >= 3780:
                    break
    if seconds < 3780:
        raise ValueError(f"Only {seconds:.1f} seconds extracted")
    rows.sort(key=lambda row: row["id"])
    holdout = []
    while sum(row["seconds"] for row in holdout) < 180:
        holdout.append(rows.pop())
    model = load_codec(args.codec)
    with torch.inference_mode():
        for name, split in (("train", rows), ("holdout", list(reversed(holdout)))):
            with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as out:
                for index, row in enumerate(split, 1):
                    codes = model.encode(wav_input(args.output / row["wav"]), num_quantizers=16).audio_codes
                    if codes.shape[1] != 16 or not codes.shape[-1] or int(codes.min()) < 0 or int(codes.max()) >= 2048:
                        raise ValueError(f"Invalid Mimi codes for {row['id']}")
                    row["audio_codes"] = codes[0].T.tolist()
                    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if index % 100 == 0:
                        print(name, "encoded", index, flush=True)
            print(name, len(split), round(sum(row["seconds"] for row in split), 2), "seconds", flush=True)


if __name__ == "__main__":
    main()
