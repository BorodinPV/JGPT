package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.file.Path;
import java.util.Map;

/** Inference for the contextual model used to choose between two pronunciations. */
public final class HomographModel implements AutoCloseable {
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession session;

    public HomographModel(Path path) throws OrtException {
        try (var options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(Runtime.getRuntime().availableProcessors(), 4));
            session = environment.createSession(path.toString(), options);
        }
    }

    /** Token sequences are padded to the same length by the caller. */
    public float[] logits(long[][] ids, long[] starts, long[] ends) throws OrtException {
        if (ids.length == 0 || ids.length != starts.length || ids.length != ends.length) {
            throw new IllegalArgumentException("Invalid homograph batch dimensions");
        }
        int width = ids[0].length;
        for (int i = 0; i < ids.length; i++) {
            if (ids[i].length != width || starts[i] < 0 || ends[i] - starts[i] < 2 || ends[i] >= width) {
                throw new IllegalArgumentException("Invalid homograph marker indices");
            }
        }
        try (var tokens = OnnxTensor.createTensor(environment, ids);
             var start = OnnxTensor.createTensor(environment, starts);
             var end = OnnxTensor.createTensor(environment, ends);
             var results = session.run(Map.of("ids", tokens, "start", start, "end", end))) {
            if (results.get(0).getValue() instanceof float[][] columns && columns.length == ids.length) {
                float[] output = new float[ids.length];
                for (int i = 0; i < output.length; i++) {
                    if (columns[i].length != 1) throw new IllegalStateException("Invalid homograph output");
                    output[i] = columns[i][0];
                }
                return output;
            }
            throw new IllegalStateException("Unexpected homograph output shape");
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
