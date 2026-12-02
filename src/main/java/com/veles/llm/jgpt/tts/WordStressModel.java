package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

/** Word-level stress and ё predictions used by the JGPT Russian frontend. */
public final class WordStressModel {
    private static final int WIDTH = 16;
    private static final int[] HIDDEN = {64, 128, 64};
    private final Map<String, Integer> vocabulary;
    private final int unknown;
    private final float[] embedding;
    private final DenseLayer[] stress;
    private final DenseLayer[] yo;

    public WordStressModel(Path path) throws IOException {
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (input.readInt() != 0x4a475331) throw new IOException("Invalid JGPT stress model header");
            int count = input.readInt();
            if (count < 1 || count > 1_000_000) throw new IOException("Invalid n-gram vocabulary size");
            vocabulary = HashMap.newHashMap(count);
            for (int id = 0; id < count; id++) {
                int bytes = input.readInt();
                if (bytes < 1 || bytes > 512) throw new IOException("Invalid n-gram length");
                byte[] key = input.readNBytes(bytes);
                if (key.length != bytes) throw new EOFException("Incomplete n-gram");
                if (vocabulary.put(new String(key, StandardCharsets.UTF_8), id) != null) {
                    throw new IOException("Duplicate n-gram");
                }
            }
            Integer fallback = vocabulary.get("UNK");
            if (fallback == null) throw new IOException("Missing unknown n-gram");
            unknown = fallback;
            embedding = DurationPredictor.read(input, count * WIDTH);
            stress = readClassifier(input, 10);
            yo = readClassifier(input, 7);
            if (input.read() != -1) throw new IOException("Unexpected trailing stress model data");
        }
    }

    /** Clean lowercase Russian word in, unnormalized classifier outputs out. */
    public Prediction predict(String word) {
        float[] features = new float[WIDTH];
        String padded = "<" + word + ">";
        int matches = 0;
        for (int length = 1; length <= padded.length(); length++) {
            for (int start = 0; start + length <= padded.length(); start++) {
                Integer id = vocabulary.get(padded.substring(start, start + length));
                if (id == null) continue;
                int offset = id * WIDTH;
                for (int i = 0; i < WIDTH; i++) features[i] += embedding[offset + i];
                matches++;
            }
        }
        if (matches == 0) {
            System.arraycopy(embedding, unknown * WIDTH, features, 0, WIDTH);
        } else {
            for (int i = 0; i < WIDTH; i++) features[i] /= matches;
        }
        return new Prediction(classify(stress, features), classify(yo, features));
    }

    private static DenseLayer[] readClassifier(DataInputStream input, int classes) throws IOException {
        DenseLayer[] layers = new DenseLayer[HIDDEN.length + 1];
        int channels = WIDTH;
        for (int i = 0; i < layers.length; i++) {
            int output = i < HIDDEN.length ? HIDDEN[i] : classes;
            layers[i] = new DenseLayer(DurationPredictor.read(input, output * channels),
                    DurationPredictor.read(input, output));
            channels = output;
        }
        return layers;
    }

    private static float[] classify(DenseLayer[] layers, float[] activation) {
        for (int layer = 0; layer < layers.length; layer++) {
            DenseLayer dense = layers[layer];
            float[] next = new float[dense.bias.length];
            for (int row = 0; row < next.length; row++) {
                float value = dense.bias[row];
                for (int x = 0; x < activation.length; x++) {
                    value += activation[x] * dense.weight[row * activation.length + x];
                }
                next[row] = layer == layers.length - 1 ? value : Math.max(0, value);
            }
            activation = next;
        }
        return activation;
    }

    public record Prediction(float[] stressLogits, float[] yoLogits) {}
    private record DenseLayer(float[] weight, float[] bias) {}
}
