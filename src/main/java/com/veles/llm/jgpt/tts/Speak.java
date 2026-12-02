package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OrtException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** JGPT command-line entry point for Russian text-to-speech. */
public final class Speak {
    private Speak() {
    }

    public static void main(String[] args) throws IOException, OrtException {
        if (args.length < 4 || !(args[2].equals("--text") || args[2].equals("--text-file"))) {
            throw usage();
        }
        Path directory = Path.of(args[0]);
        String text = args[2].equals("--text") ? args[3] : Files.readString(Path.of(args[3]));
        Path acoustic = directory.resolve("acoustic-java.bin");
        Path corrector = null;
        boolean modelOption = false;
        boolean clearK = false;
        String style = "neutral";
        for (int i = 4; i < args.length; i++) {
            switch (args[i]) {
                case "--clear-k" -> clearK = true;
                case "--intonation" -> {
                    if (++i == args.length) throw usage();
                    style = args[i];
                }
                case "--correction", "--correction-attention", "--acoustic" -> {
                    if (modelOption) throw usage();
                    modelOption = true;
                    switch (args[i]) {
                        case "--correction" -> corrector = directory.resolve("low-band-correction.onnx");
                        case "--correction-attention" -> corrector = directory.resolve("attention-correction-60.onnx");
                        default -> {
                            if (++i == args.length) throw usage();
                            acoustic = Path.of(args[i]);
                        }
                    }
                }
                default -> throw usage();
            }
        }
        SpeechIntonation intonation;
        try {
            intonation = SpeechIntonation.valueOf(style.toUpperCase(java.util.Locale.ROOT));
        } catch (IllegalArgumentException error) {
            throw usage();
        }
        try (var frontend = new RussianSpeechFrontend(directory);
             var synthesizer = new SpeechSynthesizer(directory.resolve("duration-java.bin"),
                     acoustic, directory.resolve("vocoder-java.onnx"),
                     corrector)) {
            SpeechSynthesizer.saveWave(synthesizer.pcm(frontend, text, intonation, clearK), Path.of(args[1]));
        }
    }

    private static IllegalArgumentException usage() {
        return new IllegalArgumentException(
                "Usage: Speak MODEL_DIR OUTPUT.wav (--text TEXT | --text-file PATH) "
                        + "[--acoustic CHECKPOINT | --correction | --correction-attention] "
                        + "[--clear-k] [--intonation neutral|question|exclamation|calm]");
    }
}
