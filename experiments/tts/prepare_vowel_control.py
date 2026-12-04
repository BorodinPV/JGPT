"""Build a controlled sequence of independently synthesized vowel sounds."""
import itertools
import json
import random
import sys
from pathlib import Path

import torch

from codec import load_codec, synthesize, wav_input, write_wav


def main():
    codec_dir, output = map(Path, sys.argv[1:])
    output.mkdir()
    vowels = tuple("аоуиэы")
    model = load_codec(codec_dir)
    audio = {}
    with torch.inference_mode():
        for vowel in vowels:
            original = output / f"source-{vowel}.wav"
            synthesize(vowel, original)
            signal = wav_input(original)
            active = (signal.abs().flatten() > 0.015).nonzero().flatten()
            if len(active) == 0:
                raise ValueError(f"No audible signal for {vowel}")
            signal = signal[:, :, max(0, int(active[0]) - 240):int(active[-1]) + 241]
            codes = model.encode(signal, num_quantizers=16).audio_codes
            audio[vowel] = codes[0].T.flatten().tolist()
        pairs = list(itertools.permutations(vowels, 2))
        random.Random(423).shuffle(pairs)
        split = {"train": pairs[6:], "holdout": pairs[:6]}
        for variant in ("plain", "aligned"):
            run = output / variant
            (run / "state").mkdir(parents=True)
            for name, sequences in split.items():
                with (run / f"{name}.tsv").open("w") as stream:
                    for pair in sequences:
                        text = " ".join(pair)
                        values = audio[pair[0]] + audio[pair[1]]
                        schedule = " ".join(f"{v}:{len(audio[v]) // 16}" for v in pair)
                        fields = [text, " ".join(map(str, values))]
                        if variant == "aligned":
                            fields.append(schedule)
                        stream.write("\t".join(fields) + "\n")
            prompts = [split["train"][0], *split["holdout"]]
            with (run / "prompts.tsv").open("w") as stream:
                for pair in prompts:
                    lengths = [len(audio[v]) // 16 for v in pair]
                    schedule = " ".join(f"{v}:{n}" for v, n in zip(pair, lengths, strict=True))
                    stream.write(f"{' '.join(pair)}\t{sum(lengths)}\t{schedule}\n")
        expected = []
        for i, pair in enumerate(prompts):
            values = audio[pair[0]] + audio[pair[1]]
            codes = torch.tensor(values).reshape(1, -1, 16).transpose(1, 2).contiguous()
            write_wav(output / f"reference-{i:02}.wav", model.decode(codes).audio_values)
            expected.append({"text": " ".join(pair), "codes": values,
                             "segments": [len(audio[v]) for v in pair], "seen": i == 0})
    (output / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))
    print("24 train sequences, 6 unseen sequences; frame lengths:",
          {v: len(c) // 16 for v, c in audio.items()}, flush=True)


if __name__ == "__main__":
    main()
