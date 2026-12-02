package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** CPU inference for the three convolution layers of the JGPT TTS duration model. */
public final class DurationPredictor {
    private static final int WIDTH = 64;
    private static final int[] DILATIONS = {1, 2, 1};
    private final float scale;
    private final float[][] embedding;
    private final float[][] kernels = new float[DILATIONS.length][];
    private final float[][] biases = new float[DILATIONS.length][];
    private final float[] output;
    private final float outputBias;

    public DurationPredictor(Path path) throws IOException {
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (input.readInt() != 0x4a474431) {
                throw new IOException("Invalid JGPT duration model header");
            }
            int vocabularySize = input.readInt();
            scale = input.readFloat();
            if (vocabularySize < 2 || vocabularySize > 65536 || !Float.isFinite(scale) || scale <= 0) {
                throw new IOException("Invalid JGPT duration model dimensions or scale");
            }
            embedding = new float[vocabularySize][];
            for (int id = 0; id < vocabularySize; id++) {
                embedding[id] = read(input, WIDTH);
            }
            for (int layer = 0; layer < kernels.length; layer++) {
                kernels[layer] = read(input, WIDTH * WIDTH * 3);
                biases[layer] = read(input, WIDTH);
            }
            output = read(input, WIDTH);
            outputBias = input.readFloat();
            if (!Float.isFinite(outputBias) || input.read() != -1) {
                throw new IOException("Invalid JGPT duration model footer");
            }
        }
    }

    static float[] read(DataInputStream input, int length) throws IOException {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = input.readFloat();
            if (!Float.isFinite(values[i])) {
                throw new IOException("Non-finite JGPT duration weight");
            }
        }
        return values;
    }

    public int[] frames(int[] ids) {
        float[][] hidden = new float[ids.length][];
        for (int time = 0; time < ids.length; time++) {
            int id = ids[time];
            if (id < 0 || id >= embedding.length) {
                throw new IllegalArgumentException("Invalid TTS symbol ID: " + id);
            }
            hidden[time] = embedding[id];
        }
        for (int layer = 0; layer < DILATIONS.length; layer++) {
            float[][] next = new float[ids.length][WIDTH];
            int dilation = DILATIONS[layer];
            float[] kernel = kernels[layer];
            for (int time = 0; time < ids.length; time++) {
                if (ids[time] == 0) {
                    continue;
                }
                for (int out = 0; out < WIDTH; out++) {
                    float value = biases[layer][out];
                    for (int in = 0; in < WIDTH; in++) {
                        int offset = (out * WIDTH + in) * 3;
                        for (int tap = 0; tap < 3; tap++) {
                            int source = time + (tap - 1) * dilation;
                            if (source >= 0 && source < ids.length) {
                                value += hidden[source][in] * kernel[offset + tap];
                            }
                        }
                    }
                    next[time][out] = hidden[time][out] + 0.5f * gelu(value);
                }
            }
            hidden = next;
        }
        int[] frames = new int[ids.length];
        for (int time = 0; time < ids.length; time++) {
            float value = outputBias;
            for (int channel = 0; channel < WIDTH; channel++) {
                value += hidden[time][channel] * output[channel];
            }
            float scaled = (float) Math.exp(value) * scale;
            frames[time] = (int) Math.clamp(Math.rint(scaled), 1, 20);
        }
        return frames;
    }

    static float gelu(float value) {
        // Evaluate erf via a rational approximation with absolute error below 1.5e-7.
        double x = Math.abs(value) / Math.sqrt(2);
        double t = 1 / (1 + 0.3275911 * x);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        double erf = Math.copySign(1 - polynomial * Math.exp(-x * x), value);
        return (float) (0.5 * value * (1 + erf));
    }
}
