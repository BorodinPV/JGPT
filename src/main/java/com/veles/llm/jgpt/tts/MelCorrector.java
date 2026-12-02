package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.file.Path;
import java.util.Map;

/** An optional low-band correction model for the standard JGPT acoustic weights. */
final class MelCorrector implements AutoCloseable {
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession session;

    MelCorrector(Path weights) throws OrtException {
        try (var options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(Runtime.getRuntime().availableProcessors(), 4));
            session = environment.createSession(weights.toString(), options);
        }
    }

    float[][] apply(float[][] mel, int[] symbols, int[] durations) throws OrtException {
        long[][] ids = new long[1][mel.length];
        float[][] positions = new float[mel.length][3];
        int frame = 0;
        for (int i = 0; i < symbols.length; i++) {
            int length = durations[i];
            float logDuration = (float) (Math.log(length) / 4);
            for (int j = 0; j < length; j++, frame++) {
                double phase = (j + .5) / length;
                ids[0][frame] = symbols[i];
                positions[frame][0] = (float) phase;
                positions[frame][1] = (float) (1 - phase);
                positions[frame][2] = logDuration;
            }
        }
        try (var input = OnnxTensor.createTensor(environment, new float[][][]{mel});
             var tokens = OnnxTensor.createTensor(environment, ids);
             var position = OnnxTensor.createTensor(environment, new float[][][]{positions});
             var result = session.run(Map.of("mel", input, "symbols", tokens, "positions", position))) {
            if (!(result.get(0).getValue() instanceof float[][][] adjusted)
                    || adjusted.length != 1 || adjusted[0].length != mel.length) {
                throw new IllegalStateException("Unexpected mel correction output shape");
            }
            return adjusted[0];
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
