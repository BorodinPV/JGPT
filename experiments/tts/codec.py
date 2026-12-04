"""Experimental WAV/audio-token bridge for JGPT. Run with torch + transformers."""
import argparse
import ctypes as C
import json
import re
import subprocess
import wave
from pathlib import Path

import torch
from transformers import MimiModel

RATE = 24000
BOOKS = 4
SIZE = 2048
OFFSET = 0xE000


def load_codec(path):
    torch.set_num_threads(4)
    model = MimiModel.from_pretrained(path, local_files_only=True).eval()
    if model.config.codebook_size != SIZE or model.config.sampling_rate != RATE:
        raise ValueError("This experiment expects Mimi with 2048 codes and 24 kHz")
    return model


def synthesize(text, path):
    library = C.CDLL("libespeak-ng.so.1")
    rate = library.espeak_Initialize(2, 0, None, 0)
    if rate <= 0 or library.espeak_SetVoiceByName(b"ru") != 0:
        raise RuntimeError("Cannot initialize the eSpeak NG Russian voice")
    chunks = []
    callback_type = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)

    @callback_type
    def receive(samples, count, _):
        if samples and count:
            chunks.append(C.string_at(samples, count * 2))
        return 0

    library.espeak_SetSynthCallback.argtypes = [callback_type]
    library.espeak_SetSynthCallback(receive)
    library.espeak_Synth.argtypes = [
        C.c_char_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint,
        C.c_uint, C.c_void_p, C.c_void_p,
    ]
    encoded = text.encode("utf-8")
    if library.espeak_Synth(encoded, len(encoded) + 1, 0, 1, 0, 1, None, None) != 0:
        raise RuntimeError("eSpeak NG synthesis failed")
    library.espeak_Synchronize()
    library.espeak_Terminate()
    if not chunks:
        raise RuntimeError("No audio from eSpeak NG")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(b"".join(chunks))


def wav_input(path):
    pcm = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1",
    ])
    return torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()[None, None] / 32768


def write_wav(path, samples):
    if not torch.isfinite(samples).all() or samples.abs().max().item() == 0:
        raise ValueError("Codec produced invalid or silent audio")
    pcm = (samples.flatten().clamp(-1, 1) * 32767).short().numpy().tobytes()
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def pack(codes):
    return "".join(chr(OFFSET + v) for v in codes[0].T.flatten().tolist())


def unpack(text, books=BOOKS):
    symbols = "".join(text.split())
    values = [ord(c) - OFFSET for c in symbols]
    if not values or len(values) % books or any(not 0 <= v < SIZE for v in values):
        raise ValueError("Invalid generated audio codes or incomplete frame")
    return torch.tensor(values).reshape(1, -1, books).transpose(1, 2).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codec", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("run", type=Path)
    prepare.add_argument("--phrases", type=Path)
    decode = sub.add_parser("decode")
    decode.add_argument("log", type=Path)
    decode.add_argument("wav", type=Path)
    args = parser.parse_args()
    model = load_codec(args.codec)
    with torch.inference_mode():
        if args.action == "decode":
            answers = re.findall(r"^----- ANSWER -----\n(.*?)\n----- END -----$", args.log.read_text(), re.M | re.S)
            if len(answers) != 1:
                raise ValueError("Expected one InferChat batch answer")
            write_wav(args.wav, model.decode(unpack(answers[0])).audio_values)
            return
        destination = args.run / "train"
        destination.mkdir(parents=True, exist_ok=True)
        phrases = ("Доброе утро.", "Как ваши дела?", "До скорой встречи.",
                   "Сегодня тепло.", "Закройте окно.", "Спасибо за помощь.",
                   "Приятного дня.", "Я скоро вернусь.")
        if args.phrases:
            phrases = tuple(line.strip() for line in args.phrases.read_text().splitlines() if line.strip())
        if not phrases or len(set(phrases)) != len(phrases):
            raise ValueError("Expected distinct nonempty phrases")
        for i, text in enumerate(phrases):
            original = args.run / f"source-{i}.wav"
            synthesize(text, original)
            codes = model.encode(wav_input(original), num_quantizers=BOOKS).audio_codes
            body = pack(codes)
            if not torch.equal(unpack(body), codes):
                raise ValueError("Codec token transport is not reversible")
            if i == 0:
                write_wav(args.run / "codec-roundtrip.wav", model.decode(codes).audio_values)
            row = {"messages": [{"role": "user", "content": text},
                                {"role": "assistant", "content": body}]}
            with (destination / "speech.jsonl").open("a" if i else "w", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(text, codes.shape[-1], "frames", flush=True)


if __name__ == "__main__":
    main()
