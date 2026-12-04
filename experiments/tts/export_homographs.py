"""Export the contextual Russian homograph model from the local Silero teacher."""
import argparse
from pathlib import Path

import onnx
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")

    teacher = torch.package.PackageImporter(str(args.teacher)).load_pickle("tts_models", "model")
    package = teacher.packages[teacher.speaker_to_package["aidar"]]
    if not package.q_model_unpacked:
        package.unpack_q_model()
    solver = package.accentor.homosolver
    tokenizer = solver.tokenizer
    ids = tokenizer("На горе стоит [HOMO] замок [/HOMO] .")
    start = ids.index(tokenizer.homo_start_id)
    end = ids.index(tokenizer.homo_end_id)
    with torch.inference_mode():
        torch.onnx.export(
            solver.model, (torch.tensor([ids]), torch.tensor([start]), torch.tensor([end])),
            str(args.output), dynamo=False, opset_version=17,
            input_names=["ids", "start", "end"], output_names=["logits"],
            dynamic_axes={"ids": {0: "batch", 1: "sequence"}, "start": {0: "batch"},
                          "end": {0: "batch"}, "logits": {0: "batch"}},
        )
    onnx.checker.check_model(str(args.output))


if __name__ == "__main__":
    main()
