"""Decode the numeric JSON sequences from GenerateAudioCodes into WAV."""
import argparse
import json
from pathlib import Path

import torch

from codec import SIZE, load_codec, write_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codec", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--books", type=int, default=16)
    args = parser.parse_args()
    model = load_codec(args.codec)
    with torch.inference_mode():
        for path in sorted(args.directory.glob("[0-9][0-9].json")):
            codes = json.loads(path.read_text())
            if (args.books <= 0 or not codes or len(codes) % args.books
                    or any(type(c) is not int or not 0 <= c < SIZE for c in codes)):
                raise ValueError(f"{path}: invalid codes or incomplete frame")
            frames = torch.tensor(codes).reshape(1, -1, args.books).transpose(1, 2).contiguous()
            wav = path.with_suffix(".wav")
            write_wav(wav, model.decode(frames).audio_values)
            print(wav, frames.shape[-1], "frames")


if __name__ == "__main__":
    main()
