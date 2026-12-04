"""Estimate word boundaries from a known transcript using Whisper cross-attention."""
import json
import re
import sys
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.generation_whisper import _dynamic_time_warping, _median_filter

from codec import wav_input


def main():
    source, pilot, whisper, output = map(Path, sys.argv[1:])
    output.mkdir()
    torch.set_num_threads(6)
    processor = WhisperProcessor.from_pretrained(whisper, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        whisper, local_files_only=True, attn_implementation="eager"
    ).eval()
    sources = {
        row["text"]: source / "reference" / f"source-{i}.wav"
        for i, row in enumerate(json.loads((source / "results.json").read_text()))
    }
    prefix = [model.config.decoder_start_token_id, processor.tokenizer.convert_tokens_to_ids("<|ru|>"),
              processor.tokenizer.convert_tokens_to_ids("<|transcribe|>"),
              processor.tokenizer.convert_tokens_to_ids("<|notimestamps|>")]
    for split, path in (("train", pilot / "train/speech.jsonl"), ("holdout", pilot / "reference/speech.jsonl")):
        aligned = []
        for line in path.read_text().splitlines():
            user, assistant = json.loads(line)["messages"]
            text = user["content"]
            values = [ord(c) - 0xE000 for c in assistant["content"]]
            total = len(values) // 16
            matches = list(re.finditer(r"\S+", text))
            encoded = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            indices = [next(i for i, (_, end) in enumerate(encoded.offset_mapping) if end > m.start()) for m in matches]
            waveform = wav_input(sources[text]).flatten()
            import torch.nn.functional as F
            # 24 kHz to 16 kHz for Whisper. Mimi frames remain at 12.5 Hz.
            audio = F.interpolate(waveform[None, None], size=round(len(waveform) * 2 / 3),
                                  mode="linear", align_corners=False).flatten().numpy()
            features = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
            decoder = torch.tensor([prefix + encoded.input_ids])
            with torch.inference_mode():
                out = model(input_features=features, decoder_input_ids=decoder, output_attentions=True, use_cache=False)
                weights = torch.stack([out.cross_attentions[layer][0, head, len(prefix)-1:len(prefix)-1+len(encoded.input_ids), :max(1, round(len(audio)/320))]
                                       for layer, head in model.generation_config.alignment_heads])
                weights = (weights - weights.mean(dim=-2, keepdim=True)) / weights.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-8)
                matrix = _median_filter(weights, model.config.median_filter_width).mean(dim=0).cpu().numpy()
            token_path, time_path = _dynamic_time_warping(-matrix)
            starts = [0]
            for i, index in enumerate(indices[1:], 1):
                positions = time_path[token_path == index]
                estimate = round(int(positions[0]) / 4) if len(positions) else starts[-1]+1
                starts.append(min(total - len(indices) + i, max(starts[-1]+1, estimate)))
            starts.append(total)
            segments = [{"word":m.group(), "frames": end-start, "codes": values[start*16:end*16]}
                        for m,start,end in zip(matches,starts[:-1],starts[1:],strict=True)]
            aligned.append({"text":text,"segments":segments,"codes":values,"wav":str(sources[text].resolve())})
        (output/f"{split}.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in aligned))
        print(split,len(aligned),sum(len(row["segments"]) for row in aligned),flush=True)


if __name__ == "__main__":
    main()
