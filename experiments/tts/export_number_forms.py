"""Generate Russian inflection tables for the Java text normalizer."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normalizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.normalizer.parent))
    from ru_numbers import spell

    with args.output.open("x", encoding="utf-8") as stream:
        for value in range(1000):
            row = [spell(value, case, gender) for case in "ng" for gender in "mf"]
            stream.write("\t".join(row) + "\n")
        for value in range(1, 32):
            row = [spell(value, case, "n", True) for case in "ga"]
            stream.write("\t".join(row) + "\n")
        for value in range(10_000):
            row = [spell(value, case, ordinal=True) for case in "ngdip"]
            stream.write("\t".join(row) + "\n")
        for magnitude in (1000, 1000000, 1000000000):
            for case in "ng":
                words = [spell(magnitude * value, case).split()[-1] for value in (1, 2, 5)]
                stream.write("\t".join(words) + "\n")


if __name__ == "__main__":
    main()
