package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OrtException;

import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.function.Consumer;

/** Synthesize prepared symbol IDs as 16 kHz, mono speech. */
public final class SpeechSynthesizer implements AutoCloseable {
    public static final AudioFormat FORMAT = new AudioFormat(16_000, 16, 1, true, false);
    private final DurationPredictor duration;
    private final AcousticPredictor acoustic;
    private final HiFiGanVocoder vocoder;
    private final MelCorrector corrector;

    public SpeechSynthesizer(Path durationWeights, Path acousticWeights, Path vocoderWeights)
            throws IOException, OrtException {
        this(durationWeights, acousticWeights, vocoderWeights, null);
    }

    public SpeechSynthesizer(Path durationWeights, Path acousticWeights, Path vocoderWeights, Path correctionWeights)
            throws IOException, OrtException {
        duration = new DurationPredictor(durationWeights);
        acoustic = new AcousticPredictor(acousticWeights);
        vocoder = new HiFiGanVocoder(vocoderWeights);
        try {
            corrector = correctionWeights == null ? null : new MelCorrector(correctionWeights);
        } catch (OrtException | RuntimeException error) {
            try {
                vocoder.close();
            } catch (OrtException closeError) {
                error.addSuppressed(closeError);
            }
            throw error;
        }
    }

    public float[] waveform(int[] symbols) throws OrtException {
        return waveform(symbols, spans -> {});
    }

    private float[] waveform(int[] symbols, Consumer<int[]> adjustDurations) throws OrtException {
        int[] spans = duration.frames(symbols);
        adjustDurations.accept(spans);
        float[][] mel = acoustic.mel(symbols, spans);
        return vocoder.waveform(corrector == null ? mel : corrector.apply(mel, symbols, spans));
    }

    public void writeWave(int[] symbols, Path destination) throws IOException, OrtException {
        saveWave(pcm(symbols), destination);
    }

    public byte[] pcm(RussianSpeechFrontend frontend, String text, SpeechIntonation intonation, boolean clearK)
            throws IOException, OrtException {
        int[] symbols = frontend.encode(intonation.applyTo(text));
        return toPcm(waveform(symbols, spans -> {
            intonation.adjustDurations(spans);
            if (clearK) frontend.clarifyPrepositionK(symbols, spans);
        }));
    }

    public static void saveWave(byte[] pcm, Path destination) throws IOException {
        try (var audio = new AudioInputStream(new ByteArrayInputStream(pcm), FORMAT, pcm.length / 2)) {
            AudioSystem.write(audio, AudioFileFormat.Type.WAVE, destination.toFile());
        }
    }

    /** Signed, little-endian 16-bit mono samples for playback or WAV serialization. */
    public byte[] pcm(int[] symbols) throws IOException, OrtException {
        return toPcm(waveform(symbols));
    }

    private static byte[] toPcm(float[] samples) throws IOException {
        byte[] pcm = new byte[Math.multiplyExact(samples.length, 2)];
        boolean audible = false;
        for (int i = 0; i < samples.length; i++) {
            float sample = samples[i];
            if (!Float.isFinite(sample)) throw new IOException("Non-finite speech sample");
            int value = (int) (Math.clamp(sample, -1.0f, 32767 / 32768.0f) * 32768);
            audible |= value != 0;
            pcm[2 * i] = (byte) value;
            pcm[2 * i + 1] = (byte) (value >>> 8);
        }
        if (!audible) throw new IOException("Speech waveform is silent");
        return pcm;
    }

    @Override
    public void close() throws OrtException {
        if (corrector == null) {
            vocoder.close();
        } else {
            try (var ignored = vocoder) {
                corrector.close();
            }
        }
    }
}
