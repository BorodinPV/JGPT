"""One-time conversion of the existing TTS duration checkpoint for Java inference."""
import argparse
from pathlib import Path
import struct

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    state = saved["model"]
    vocabulary, width = state["embedding.weight"].shape
    if width != 64:
        raise ValueError(f"Unsupported duration width: {width}")
    tensors = {"embedding.weight": (vocabulary, width)}
    for index in range(3):
        tensors[f"layers.{index}.weight"] = (width, width, 3)
        tensors[f"layers.{index}.bias"] = (width,)
    tensors["output.weight"] = (1, width)
    tensors["output.bias"] = (1,)
    if any(tuple(state[key].shape) != shape for key, shape in tensors.items()):
        raise ValueError("Unexpected duration architecture")
    with args.output.open("xb") as stream:
        stream.write(struct.pack(">IIf", 0x4A474431, vocabulary, saved["scale"]))
        for key in tensors:
            stream.write(state[key].numpy().astype(">f4").tobytes())


if __name__ == "__main__":
    main()
