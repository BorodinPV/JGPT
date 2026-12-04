"""Export the local Silero word-level stress exceptions as UTF-8 TSV."""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    teacher = torch.package.PackageImporter(str(args.teacher)).load_pickle("tts_models", "model")
    package = teacher.packages[teacher.speaker_to_package["aidar"]]
    exceptions = package.accentor.accentor.exceptions
    with args.output.open("x", encoding="utf-8") as stream:
        for word, (stress, yo) in sorted(exceptions.items()):
            stream.write(f"{word}\t{stress}\t{yo}\n")


if __name__ == "__main__":
    main()
