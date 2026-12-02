package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Map;

/** Runs the exported SpeechT5 HiFi-GAN vocoder on CPU. */
public final class HiFiGanVocoder implements AutoCloseable {
    private static final int MELS = 80;
    private static final int HOP = 256;
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession session;

    public HiFiGanVocoder(Path model) throws OrtException {
        try (var options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(Runtime.getRuntime().availableProcessors(), 5));
            session = environment.createSession(model.toString(), options);
        }
    }

    public float[] waveform(float[][] mel) throws OrtException {
        if (mel.length == 0) throw new IllegalArgumentException("Expected at least one mel frame");
        float[] input = new float[Math.multiplyExact(mel.length, MELS)];
        for (int frame = 0; frame < mel.length; frame++) {
            if (mel[frame].length != MELS) throw new IllegalArgumentException("Invalid mel width");
            System.arraycopy(mel[frame], 0, input, frame * MELS, MELS);
        }
        try (var tensor = OnnxTensor.createTensor(
                environment, FloatBuffer.wrap(input), new long[]{1, mel.length, MELS});
             var result = session.run(Map.of("mel", tensor))) {
            if (!(result.get(0).getValue() instanceof float[][] samples)
                    || samples.length != 1 || samples[0].length != Math.multiplyExact(mel.length, HOP)) {
                throw new IllegalStateException("Unexpected HiFi-GAN waveform shape");
            }
            return samples[0];
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
