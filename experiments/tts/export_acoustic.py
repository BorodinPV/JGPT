"""One-time conversion of aligned JGPT acoustic weights for Java inference."""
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
    symbols, width = state["embedding.weight"].shape
    if width not in (256, 512):
        raise ValueError(f"Unsupported acoustic width: {width}")
    tensors = [
        (state["embedding.weight"], (symbols, width)),
        (state["position.weight"], (width, 3)),
        (state["position.bias"], (width,)),
    ]
    for layer in range(6):
        tensors.extend((
            (state[f"layers.{layer}.weight"].transpose(1, 2), (width, 5, width)),
            (state[f"layers.{layer}.bias"], (width,)),
        ))
    tensors.extend((
        (state["output.weight"], (80, width)),
        (state["output.bias"], (80,)),
        (saved["mean"], (80,)),
        (saved["scale"], (80,)),
    ))
    if any(tuple(tensor.shape) != shape for tensor, shape in tensors):
        raise ValueError("Unexpected acoustic architecture")
    with args.output.open("xb") as stream:
        stream.write(struct.pack(">III", 0x4A474131, symbols, width))
        for tensor, _ in tensors:
            stream.write(tensor.contiguous().numpy().astype(">f4").tobytes())


if __name__ == "__main__":
    main()
