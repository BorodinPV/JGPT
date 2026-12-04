"""Pack aligned mel data and a JGPT vocabulary into the Java trainer's binary input."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("acoustic_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    vocab = torch.load(args.acoustic_checkpoint, weights_only=True, map_location="cpu")["vocabulary"]
    rows = json.loads(args.manifest.read_text())
    rows = [row for row in rows if row["split"] == "train"][:args.limit]
    if not rows:
        raise ValueError("No training examples")
    with args.output.open("xb") as stream:
        stream.write(struct.pack(">II", 0x4A475431, len(rows)))
        for row in rows:
            ids = [vocab[symbol] for symbol in row["phones"]]
            spans = row["durations"]
            mel = np.load(args.manifest.parent / row["mel"], allow_pickle=False)
            if not ids or len(ids) != len(spans) or min(spans) < 1 or mel.shape != (sum(spans), 80):
                raise ValueError(f"Invalid frame alignment for {row['id']}")
            stream.write(struct.pack(">I", len(ids)))
            stream.write(np.asarray(ids, dtype=">i4").tobytes())
            stream.write(np.asarray(spans, dtype=">i4").tobytes())
            stream.write(mel.astype(">f4").tobytes())


if __name__ == "__main__":
    main()
