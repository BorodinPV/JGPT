package com.veles.llm.jgpt.gui;

import com.veles.llm.jgpt.tts.RussianSpeechFrontend;
import com.veles.llm.jgpt.tts.SpeechSynthesizer;

import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.SourceDataLine;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/** Synthesizes and plays one chat reply at a time off the JavaFX thread. */
final class ChatSpeech {
    private final Path directory;
    private final AtomicBoolean cancelled = new AtomicBoolean();
    private volatile SourceDataLine output;

    ChatSpeech(ProjectPaths paths) {
        directory = modelDirectory(paths);
    }

    static Path modelDirectory(ProjectPaths paths) {
        String configured = System.getenv("JGPT_TTS_MODEL_DIR");
        return configured == null || configured.isBlank()
                ? paths.checkpointsDir().resolve("tts-java") : Path.of(configured);
    }

    void play(String text, Consumer<Throwable> finished) {
        start(() -> synthesize(text), finished);
    }

    void play(byte[] pcm, Consumer<Throwable> finished) {
        start(() -> pcm, finished);
    }

    private void start(java.util.concurrent.Callable<byte[]> source, Consumer<Throwable> finished) {
        cancelled.set(false);
        Thread.ofPlatform().daemon().name("jgpt-speech").start(() -> {
            Throwable failure = null;
            try {
                byte[] audio = source.call();
                if (!cancelled.get()) playPcm(audio);
            } catch (Exception | LinkageError error) {
                if (!cancelled.get()) failure = error;
            } finally {
                finished.accept(failure);
            }
        });
    }

    void stop() {
        cancelled.set(true);
        var line = output;
        if (line != null) line.close();
    }

    private byte[] synthesize(String text) throws Exception {
        try (var frontend = new RussianSpeechFrontend(directory);
             var synthesizer = new SpeechSynthesizer(directory.resolve("duration-java.bin"),
                     directory.resolve("acoustic-java.bin"), directory.resolve("vocoder-java.onnx"))) {
            return synthesizer.pcm(frontend.encode(text));
        }
    }

    private void playPcm(byte[] samples) throws Exception {
        try (var line = AudioSystem.getSourceDataLine(SpeechSynthesizer.FORMAT)) {
            line.open(SpeechSynthesizer.FORMAT);
            output = line;
            if (cancelled.get()) return;
            line.start();
            for (int position = 0; position < samples.length && !cancelled.get();) {
                int written = line.write(samples, position, Math.min(4096, samples.length - position));
                if (written <= 0) break;
                position += written;
            }
            if (!cancelled.get()) line.drain();
        } finally {
            output = null;
        }
    }
}
