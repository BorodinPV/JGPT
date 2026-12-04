"""Export the word-level stress and ё models from the local Silero teacher."""
import argparse
from pathlib import Path
import struct

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    teacher = torch.package.PackageImporter(str(args.teacher)).load_pickle("tts_models", "model")
    package = teacher.packages[teacher.speaker_to_package["aidar"]]
    if not package.q_model_unpacked:
        package.unpack_q_model()
    accentor = package.accentor.accentor
    model = accentor.model
    ordered = sorted(model.embedding.ngram_dict.items(), key=lambda pair: pair[1])
    embedding = model.embedding.weight.detach()
    if embedding.shape != (len(ordered), 16):
        raise ValueError("Unexpected accent embedding shape")

    def write_string(stream, value):
        utf8 = value.encode("utf-8")
        stream.write(struct.pack(">I", len(utf8)))
        stream.write(utf8)

    with args.output.open("xb") as stream:
        stream.write(struct.pack(">II", 0x4A475331, len(ordered)))
        for index, (gram, row) in enumerate(ordered):
            assert index == row
            write_string(stream, gram)
        stream.write(embedding.numpy().astype(">f4").tobytes())
        for classifier, size in ((model.stress_clf, 10), (model.yo_clf, 7)):
            state = classifier.state_dict()
            for layer, shape in zip((0, 2, 4, 6), ((64, 16), (128, 64), (64, 128), (size, 64)), strict=True):
                weight = state[f"{layer}.weight"]
                bias = state[f"{layer}.bias"]
                assert tuple(weight.shape) == shape and tuple(bias.shape) == (shape[0],)
                for tensor in (weight, bias):
                    stream.write(tensor.detach().numpy().astype(">f4").tobytes())


if __name__ == "__main__":
    main()
