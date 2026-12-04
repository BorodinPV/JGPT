"""Transcribe experimental TTS outputs and report exact text accuracy and WER."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def words(text):
    return re.findall(r"[а-я0-9]+", text.casefold().replace("ё", "е"))


def edit_distance(target, predicted):
    previous = list(range(len(predicted) + 1))
    for i, left in enumerate(target, 1):
        current = [i]
        for j, right in enumerate(predicted, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--report-name", default="asr-results.json",
                        help="Output JSON filename inside each run directory")
    args = parser.parse_args()
    if Path(args.report_name).name != args.report_name or not args.report_name.endswith(".json"):
        parser.error("--report-name must be a JSON filename")
    torch.set_num_threads(6)
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, local_files_only=True).eval()

    @torch.inference_mode()
    def transcribe(paths):
        waveforms = []
        for path in paths:
            pcm = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(path),
                "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
            ])
            waveforms.append(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
        outputs = []
        for start in range(0, len(waveforms), 4):
            features = processor(waveforms[start:start + 4], sampling_rate=16000,
                                 return_tensors="pt", return_attention_mask=True)
            generated = model.generate(**features, language="russian", task="transcribe",
                                       do_sample=False)
            outputs.extend(processor.batch_decode(generated, skip_special_tokens=True))
        return outputs

    def summary(texts, recognized):
        errors = sum(edit_distance(words(expected), words(actual))
                     for expected, actual in zip(texts, recognized, strict=True))
        return {"exact": sum(words(a) == words(b) for a, b in zip(texts, recognized, strict=True)),
                "total": len(texts), "wer": errors / sum(len(words(t)) for t in texts)}

    reference_cache = {}
    for run in args.runs:
        heldout = (run / "heldout.txt").read_text().splitlines()
        predictions = [r for r in json.loads((run / "results.json").read_text()) if r["split"] == "heldout"]
        if [r["text"] for r in predictions] != heldout:
            raise ValueError(f"Unexpected test prompts in {run}")
        ref_paths = [run / "reference" / f"source-{i}.wav" for i in range(len(heldout))]
        ref_key = tuple((path.stat().st_dev, path.stat().st_ino) for path in ref_paths)
        if ref_key not in reference_cache:
            reference_cache[ref_key] = transcribe(ref_paths)
        rendered = [r for r in predictions if "wav" in r]
        decoded = iter(transcribe([run / r["wav"] for r in rendered]))
        recognized = [next(decoded) if "wav" in r else "" for r in predictions]
        reference_texts = reference_cache[ref_key]
        report = {"reference_asr": summary(heldout, reference_texts),
                  "generated_asr": summary(heldout, recognized),
                  "decodable": len(rendered),
                  "details": [
                      {**row, "asr": actual, "reference_asr": control}
                      for row, actual, control in zip(predictions, recognized, reference_texts, strict=True)
                  ]}
        (run / args.report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(run, {k: v for k, v in report.items() if k != "details"}, flush=True)


if __name__ == "__main__":
    main()
