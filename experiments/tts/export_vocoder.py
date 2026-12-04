"""One-time export of local SpeechT5 HiFi-GAN weights for JGPT's Java runtime."""
import argparse
from pathlib import Path

import onnx
import torch
from transformers import SpeechT5HifiGan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(4)
    vocoder = SpeechT5HifiGan.from_pretrained(
        args.checkpoint, local_files_only=True, use_safetensors=False
    ).eval()
    with torch.inference_mode():
        torch.onnx.export(
            vocoder, (torch.zeros(1, 24, 80),), str(args.output),
            dynamo=False, opset_version=17, input_names=["mel"], output_names=["audio"],
            dynamic_axes={"mel": {1: "frames"}, "audio": {1: "samples"}},
        )
    onnx.checker.check_model(str(args.output))


if __name__ == "__main__":
    main()
