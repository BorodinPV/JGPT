package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/** CPU inference for the aligned JGPT text-to-mel acoustic model. */
public final class AcousticPredictor {
    private static final int MELS = 80;
    private static final int[] DILATIONS = {1, 2, 4, 8, 1, 2};
    private static final int TAPS = 5;
    private final int width;
    private final float[][] embedding;
    private final float[] positionWeights;
    private final float[] positionBias;
    private final float[][] kernels = new float[DILATIONS.length][];
    private final float[][] biases = new float[DILATIONS.length][];
    private final float[] projection;
    private final float[] projectionBias;
    private final float[] mean;
    private final float[] scale;

    public AcousticPredictor(Path path) throws IOException {
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (input.readInt() != 0x4a474131) {
                throw new IOException("Invalid JGPT acoustic model header");
            }
            int symbols = input.readInt();
            width = input.readInt();
            if (symbols < 2 || symbols > 65536 || (width != 256 && width != 512)) {
                throw new IOException("Unsupported JGPT acoustic dimensions");
            }
            embedding = new float[symbols][];
            for (int id = 0; id < symbols; id++) {
                embedding[id] = DurationPredictor.read(input, width);
            }
            positionWeights = DurationPredictor.read(input, width * 3);
            positionBias = DurationPredictor.read(input, width);
            for (int layer = 0; layer < kernels.length; layer++) {
                kernels[layer] = DurationPredictor.read(input, width * TAPS * width);
                biases[layer] = DurationPredictor.read(input, width);
            }
            projection = DurationPredictor.read(input, MELS * width);
            projectionBias = DurationPredictor.read(input, MELS);
            mean = DurationPredictor.read(input, MELS);
            scale = DurationPredictor.read(input, MELS);
            for (float value : scale) {
                if (value <= 0) throw new IOException("Non-positive JGPT acoustic scale");
            }
            if (input.read() != -1) {
                throw new IOException("Unexpected trailing JGPT acoustic model data");
            }
        }
    }

    /** Returns frame-major mel coefficients in the vocoder's original scale. */
    public float[][] mel(int[] symbols, int[] durations) {
        return forward(symbols, durations, null);
    }

    private float[][] forward(int[] symbols, int[] durations, Activations training) {
        if (symbols.length != durations.length) {
            throw new IllegalArgumentException("Expected one duration per symbol");
        }
        int total = 0;
        for (int i = 0; i < durations.length; i++) {
            if (symbols[i] < 0 || symbols[i] >= embedding.length || durations[i] < 1) {
                throw new IllegalArgumentException("Invalid TTS symbol or duration at " + i);
            }
            total = Math.addExact(total, durations[i]);
        }
        float[][] hidden = new float[total][width];
        boolean[] active = new boolean[total];
        int frame = 0;
        for (int i = 0; i < symbols.length; i++) {
            float[] token = embedding[symbols[i]];
            int count = durations[i];
            float logDuration = (float) (Math.log(count) / 4);
            for (int step = 0; step < count; step++, frame++) {
                if (symbols[i] == 0) continue;
                active[frame] = true;
                double fraction = (step + 0.5) / count;
                float phase = (float) fraction;
                float complement = (float) (1 - fraction);
                for (int channel = 0; channel < width; channel++) {
                    int offset = channel * 3;
                    float position = positionWeights[offset] * phase
                            + positionWeights[offset + 1] * complement
                            + positionWeights[offset + 2] * logDuration + positionBias[channel];
                    hidden[frame][channel] = token[channel] + position;
                }
            }
        }
        for (int layer = 0; layer < DILATIONS.length; layer++) {
            float[][] next = new float[total][width];
            if (training != null) {
                training.inputs[layer] = hidden;
                training.preactivations[layer] = new float[total][width];
            }
            int dilation = DILATIONS[layer];
            float[] kernel = kernels[layer];
            for (int time = 0; time < total; time++) {
                if (!active[time]) continue;
                for (int channel = 0; channel < width; channel++) {
                    float value = biases[layer][channel];
                    int offset = channel * TAPS * width;
                    for (int tap = 0; tap < TAPS; tap++) {
                        int source = time + (tap - TAPS / 2) * dilation;
                        if (source >= 0 && source < total) {
                            value += dot(hidden[source], kernel, offset + tap * width);
                        }
                    }
                    if (training != null) training.preactivations[layer][time][channel] = value;
                    next[time][channel] = hidden[time][channel] + .5f * DurationPredictor.gelu(value);
                }
            }
            hidden = next;
        }
        float[][] mel = new float[total][MELS];
        for (int time = 0; time < total; time++) {
            for (int bin = 0; bin < MELS; bin++) {
                float value = dot(hidden[time], projection, bin * width) + projectionBias[bin];
                mel[time][bin] = value * scale[bin] + mean[bin];
            }
        }
        if (training != null) {
            training.inputs[DILATIONS.length] = hidden;
            training.active = active;
        }
        return mel;
    }

    /** One full-model gradient step using L1 on normalized mel coefficients. */
    public double trainStep(int[] symbols, int[] durations, float[][] target, float learningRate) {
        if (!Float.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("Expected a positive finite learning rate");
        }
        var training = new Activations();
        float[][] prediction = forward(symbols, durations, training);
        int frames = prediction.length;
        if (target.length != frames) throw new IllegalArgumentException("Target frame count mismatch");
        long count = 0;
        for (boolean active : training.active) if (active) count += MELS;
        if (count == 0) throw new IllegalArgumentException("No active training frames");
        for (int time = 0; time < frames; time++) {
            if (target[time].length != MELS) throw new IllegalArgumentException("Target mel width mismatch");
            for (float value : target[time]) {
                if (!Float.isFinite(value)) throw new IllegalArgumentException("Non-finite target coefficient");
            }
        }

        double loss = 0;
        float[][] gradient = new float[frames][width];
        float[] weightGradient = new float[projection.length];
        float[] biasGradient = new float[MELS];
        float[][] finalHidden = training.inputs[DILATIONS.length];
        for (int time = 0; time < frames; time++) {
            if (!training.active[time]) continue;
            for (int bin = 0; bin < MELS; bin++) {
                float residual = prediction[time][bin] - target[time][bin];
                loss += Math.abs(residual / scale[bin]);
                float upstream = Math.signum(residual) / count;
                biasGradient[bin] += upstream;
                int offset = bin * width;
                addScaled(weightGradient, offset, finalHidden[time], 0, width, upstream);
                addScaled(gradient[time], 0, projection, offset, width, upstream);
            }
        }
        addScaled(projection, 0, weightGradient, 0, projection.length, -learningRate);
        addScaled(projectionBias, 0, biasGradient, 0, MELS, -learningRate);

        for (int layer = DILATIONS.length - 1; layer >= 0; layer--) {
            float[] kernel = kernels[layer];
            float[][] hidden = training.inputs[layer];
            float[][] preactivation = training.preactivations[layer];
            float[][] previousGradient = new float[frames][width];
            weightGradient = new float[kernel.length];
            biasGradient = new float[width];
            for (int time = 0; time < frames; time++) {
                if (!training.active[time]) continue;
                for (int channel = 0; channel < width; channel++) {
                    float pass = gradient[time][channel];
                    previousGradient[time][channel] += pass;
                    float upstream = .5f * pass * geluDerivative(preactivation[time][channel]);
                    biasGradient[channel] += upstream;
                    int offset = channel * TAPS * width;
                    for (int tap = 0; tap < TAPS; tap++) {
                        int source = time + (tap - TAPS / 2) * DILATIONS[layer];
                        if (source < 0 || source >= frames || !training.active[source]) continue;
                        int block = offset + tap * width;
                        addScaled(weightGradient, block, hidden[source], 0, width, upstream);
                        addScaled(previousGradient[source], 0, kernel, block, width, upstream);
                    }
                }
            }
            addScaled(kernel, 0, weightGradient, 0, kernel.length, -learningRate);
            addScaled(biases[layer], 0, biasGradient, 0, width, -learningRate);
            gradient = previousGradient;
        }

        float[][] tokenGradient = new float[embedding.length][width];
        float[] positionWeightGradient = new float[positionWeights.length];
        float[] positionBiasGradient = new float[width];
        int time = 0;
        for (int i = 0; i < symbols.length; i++) {
            int countForSymbol = durations[i];
            float logDuration = (float) (Math.log(countForSymbol) / 4);
            for (int step = 0; step < countForSymbol; step++, time++) {
                if (!training.active[time]) continue;
                double fraction = (step + .5) / countForSymbol;
                addScaled(tokenGradient[symbols[i]], 0, gradient[time], 0, width, 1);
                addScaled(positionBiasGradient, 0, gradient[time], 0, width, 1);
                for (int channel = 0; channel < width; channel++) {
                    float change = gradient[time][channel];
                    int offset = channel * 3;
                    positionWeightGradient[offset] += change * (float) fraction;
                    positionWeightGradient[offset + 1] += change * (float) (1 - fraction);
                    positionWeightGradient[offset + 2] += change * logDuration;
                }
            }
        }
        for (int id = 1; id < embedding.length; id++) {
            addScaled(embedding[id], 0, tokenGradient[id], 0, width, -learningRate);
        }
        addScaled(positionWeights, 0, positionWeightGradient, 0, positionWeights.length, -learningRate);
        addScaled(positionBias, 0, positionBiasGradient, 0, width, -learningRate);
        return loss / count;
    }

    public void save(Path path) throws IOException {
        try (var stream = new DataOutputStream(new BufferedOutputStream(
                Files.newOutputStream(path, java.nio.file.StandardOpenOption.CREATE_NEW,
                        java.nio.file.StandardOpenOption.WRITE)))) {
            stream.writeInt(0x4a474131);
            stream.writeInt(embedding.length);
            stream.writeInt(width);
            for (float[] row : embedding) write(stream, row);
            write(stream, positionWeights);
            write(stream, positionBias);
            for (int layer = 0; layer < kernels.length; layer++) {
                write(stream, kernels[layer]);
                write(stream, biases[layer]);
            }
            write(stream, projection);
            write(stream, projectionBias);
            write(stream, mean);
            write(stream, scale);
        }
    }

    private static void write(DataOutputStream stream, float[] values) throws IOException {
        for (float value : values) stream.writeFloat(value);
    }

    private static float geluDerivative(float value) {
        double x = Math.abs(value) / Math.sqrt(2);
        double t = 1 / (1 + 0.3275911 * x);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        double decay = Math.exp(-x * x);
        double erf = Math.copySign(1 - polynomial * decay, value);
        return (float) (.5 * (1 + erf) + value * decay / Math.sqrt(2 * Math.PI));
    }

    private static void addScaled(float[] to, int start, float[] from, int offset,
                                  int length, float scale) {
        var species = FloatVector.SPECIES_PREFERRED;
        var factor = FloatVector.broadcast(species, scale);
        int i = 0;
        for (; i < species.loopBound(length); i += species.length()) {
            var a = FloatVector.fromArray(species, from, offset + i);
            var b = FloatVector.fromArray(species, to, start + i);
            a.fma(factor, b).intoArray(to, start + i);
        }
        for (; i < length; i++) to[start + i] += from[offset + i] * scale;
    }

    private static final class Activations {
        private final float[][][] inputs = new float[DILATIONS.length + 1][][];
        private final float[][][] preactivations = new float[DILATIONS.length][][];
        private boolean[] active;
    }

    private static float dot(float[] vector, float[] weights, int offset) {
        var species = FloatVector.SPECIES_PREFERRED;
        var accum = FloatVector.zero(species);
        int i = 0;
        for (; i < species.loopBound(vector.length); i += species.length()) {
            var a = FloatVector.fromArray(species, vector, i);
            var b = FloatVector.fromArray(species, weights, offset + i);
            accum = a.fma(b, accum);
        }
        float value = accum.reduceLanes(VectorOperators.ADD);
        for (; i < vector.length; i++) value += vector[i] * weights[offset + i];
        return value;
    }
}
