"""Export the vocabulary and pronunciation tables used by Java TTS."""
import argparse
from pathlib import Path
import re

import torch


def save_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            text = [str(x) for x in row]
            assert not any("\n" in x or "\t" in x for x in text)
            stream.write("\t".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("acoustic", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    teacher = torch.package.PackageImporter(str(args.teacher)).load_pickle("tts_models", "model")
    package = teacher.packages[teacher.speaker_to_package["aidar"]]
    solver = package.accentor.homosolver
    tokenizer = solver.tokenizer
    args.output.mkdir()
    save_rows(args.output / "wordpieces.tsv", sorted(tokenizer.vocab.items(), key=lambda p: p[1]))
    save_rows(args.output / "special-tokens.tsv", ((token,) for token in sorted(tokenizer.never_split)))
    save_rows(args.output / "homographs.tsv",
              [(word, *sorted(forms)) for word, forms in sorted(solver.homodict.items())])
    rows = []
    for word, pattern in sorted(solver.compiled_phrases.items()):
        names = sorted(pattern.groupindex, key=pattern.groupindex.get)
        variants = [re.sub(r"[А-ЯЁ]", lambda m: "+" + m[0].lower(), name) for name in names]
        regular = re.sub(r"\(\?P<[^>]+>", "(", pattern.pattern)
        rows.append((word, regular, *variants))
    save_rows(args.output / "homograph-phrases.tsv", rows)
    checkpoint = torch.load(args.acoustic, weights_only=True, map_location="cpu")
    save_rows(args.output / "acoustic-symbols.tsv", sorted(checkpoint["vocabulary"].items(), key=lambda p: p[1]))


if __name__ == "__main__":
    main()
