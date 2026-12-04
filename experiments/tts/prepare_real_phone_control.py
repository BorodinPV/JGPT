"""Align intact short RUSLAN recordings with CTC phonetic labels for an oracle test."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from codec import load_codec, write_wav

BOOKS = 16


def phonetic_schedule(audio, num_frames, model, extractor, labels):
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(audio),
        "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
    ])
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    features = extractor(signal, sampling_rate=16000, return_tensors="pt")
    ids = model(features.input_values).logits[0].argmax(dim=-1).tolist()
    events = []
    previous = None
    for i, index in enumerate(ids):
        label = labels.get(index, "")
        if index != previous and index != model.config.pad_token_id:
            if label and not label.startswith(("<", "[")) and label != "|":
                events.append((i, label))
        previous = index
    if not events or len(events) > num_frames:
        return None
    boundaries = [0]
    for n, ((left, _), (right, _)) in enumerate(zip(events, events[1:]), 1):
        estimate = round((left + right) * num_frames / (2 * len(ids)))
        boundaries.append(min(num_frames - len(events) + n, max(boundaries[-1] + 1, estimate)))
    boundaries.append(num_frames)
    return [(label, b - a) for (_, label), a, b in zip(events, boundaries[:-1], boundaries[1:], strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "phonetic_model", "codec", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(6)
    processor_config = json.loads((args.phonetic_model / "processor_config.json").read_text())
    extractor = Wav2Vec2FeatureExtractor(**processor_config["feature_extractor"])
    model = Wav2Vec2ForCTC.from_pretrained(args.phonetic_model, local_files_only=True).eval()
    labels = {idx: token for token, idx in json.loads((args.phonetic_model / "vocab.json").read_text()).items()}
    label_ids = {label: idx for idx, label in labels.items()}
    codec = load_codec(args.codec)
    rows = {}
    with torch.inference_mode():
        for split, count in (("train", 60), ("holdout", 8)):
            candidates = list(map(json.loads, (args.dataset / f"{split}.jsonl").read_text().splitlines()))
            candidates.sort(key=lambda r: (r["seconds"], r["id"]))
            selected = []
            for row in candidates:
                if len(selected) == count:
                    break
                text = " ".join(row["text"].split())
                if not 1 <= len(re.findall(r"[А-Яа-яЁё]+", text)) <= (6 if split == "train" else 14):
                    continue
                source = (args.dataset / row["wav"]).resolve()
                frames = row["audio_codes"]
                schedule = phonetic_schedule(source, len(frames), model, extractor, labels)
                if schedule is None:
                    continue
                # ASCII cue names prevent collisions with the text tokenizer's punctuation.
                cues = [("ф" + str(label_ids[label]), duration) for label, duration in schedule]
                if split == "holdout" and any(cue not in train_cues for cue, _ in cues):
                    continue
                selected.append(dict(text=text, source=str(source), schedule=cues,
                                     phones=schedule, codes=[c for frame in frames for c in frame]))
            if len(selected) != count:
                raise ValueError(f"{split}: found only {len(selected)} usable recordings")
            rows[split] = selected
            if split == "train":
                train_cues = {cue for sample in selected for cue, _ in sample["schedule"]}
            print(f"{split}: {len(selected)} intact recordings", flush=True)
        for variant in ("plain", "aligned"):
            run = args.output / variant
            (run / "state").mkdir(parents=True)
            (run / "reference").mkdir()
            (run / "cue_vocab.txt").write_text("\n".join(sorted(train_cues)) + "\n")
            for split, samples in rows.items():
                with (run / f"{split}.tsv").open("w") as stream:
                    for sample in samples:
                        fields = [sample["text"], " ".join(map(str, sample["codes"]))]
                        if variant == "aligned":
                            fields.append(schedule_string(sample))
                        stream.write("\t".join(fields) + "\n")
            prompts = rows["train"][:1] + rows["holdout"]
            with (run / "prompts.tsv").open("w") as stream:
                for sample in prompts:
                    stream.write(f"{sample['text']}\t{len(sample['codes']) // BOOKS}\t{schedule_string(sample)}\n")
            report = []
            for i, sample in enumerate(prompts):
                (run / "reference" / f"source-{i}.wav").hardlink_to(sample["source"])
                report.append(dict(text=sample["text"], split="heldout", seen=i == 0, wav=f"{i:02}.wav",
                                   phones=sample["phones"]))
                if variant == "plain":
                    frames = torch.tensor(sample["codes"]).reshape(1, -1, BOOKS).transpose(1, 2).contiguous()
                    write_wav(args.output / f"codec-{i:02}.wav", codec.decode(frames).audio_values)
            (run / "heldout.txt").write_text("".join(item["text"] + "\n" for item in report))
            (run / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (args.output / "alignment.json").write_text(json.dumps(rows, ensure_ascii=False))


def schedule_string(sample):
    return " ".join(f"{cue}:{frames}" for cue, frames in sample["schedule"])


if __name__ == "__main__":
    main()
