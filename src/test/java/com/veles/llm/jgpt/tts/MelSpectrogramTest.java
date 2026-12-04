package com.veles.llm.jgpt.tts;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class MelSpectrogramTest {
    @TempDir Path temp;

    @Test
    void rejectsDigitalSilenceButKeepsQuietRecordings() throws IOException {
        var silent = wave("silent.wav", 16_000, 1000, 0);
        assertThrows(IOException.class, () -> PrepareRecordedSpeech.recordedMel(silent));
        var quiet = wave("quiet.wav", 16_000, 1000, 2);
        assertTrue(PrepareRecordedSpeech.recordedMel(quiet).length > 1);
    }

    @Test
    void rejectsAliasingOfOutOfBandToneAndPreservesPassband() throws IOException {
        var low = MelSpectrogram.readWave(wave("pass.wav", 44_100, 1000, 16384));
        var high = MelSpectrogram.readWave(wave("stop.wav", 44_100, 9000, 16384));
        assertEquals(16_000, high.length);
        assertEquals(.5, amplitude(low, 1000), .002);
        assertTrue(amplitude(high, 7000) < .0005, "Out-of-band tone leaked into the mel passband");
    }

    private Path wave(String name, int sampleRate, int frequency, int amplitude) throws IOException {
        byte[] pcm = new byte[sampleRate * 2];
        for (int frame = 0; frame < sampleRate; frame++) {
            int sample = (int) Math.round(amplitude * Math.sin(2 * Math.PI * frequency * frame / sampleRate));
            pcm[2 * frame] = (byte) sample;
            pcm[2 * frame + 1] = (byte) (sample >> 8);
        }
        Path path = temp.resolve(name);
        try (var stream = new AudioInputStream(new ByteArrayInputStream(pcm),
                new AudioFormat(sampleRate, 16, 1, true, false), sampleRate)) {
            AudioSystem.write(stream, AudioFileFormat.Type.WAVE, path.toFile());
        }
        return path;
    }

    private static double amplitude(float[] x, int frequency) {
        double real = 0, imaginary = 0;
        for (int i = 256; i < x.length - 256; i++) {
            double phase = 2 * Math.PI * frequency * i / 16000;
            real += x[i] * Math.cos(phase);
            imaginary += x[i] * Math.sin(phase);
        }
        return 2 * Math.hypot(real, imaginary) / (x.length - 512);
    }
}
