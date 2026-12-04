package com.veles.llm.jgpt.tts;

import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.training.AdamOptimizer;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import java.util.Arrays;
import java.util.IdentityHashMap;

/** Aligned JGPT text-to-mel acoustic model. */
public final class AcousticPredictor {
    private static final int MELS = 80;
    private static final int[] DILATIONS = {1, 2, 4, 8, 1, 2};
    private static final int TAPS = 5;
    private final boolean cuda = TtsCudaConvolution.configured();
    private final int width;
    private AcousticAdam adam;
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

    static AcousticPredictor randomInitialization(int symbols, int width, float[] mean, float[] scale, long seed) {
        return new AcousticPredictor(symbols, width, mean, scale, new java.util.Random(seed));
    }

    private AcousticPredictor(int symbols, int width, float[] mean, float[] scale, java.util.Random random) {
        this.width = width;
        this.mean = mean.clone();
        this.scale = scale.clone();
        embedding = new float[symbols][width];
        for (int id = 1; id < symbols; id++) {
            for (int channel = 0; channel < width; channel++) {
                embedding[id][channel] = (float) (.1 * random.nextGaussian());
            }
        }
        positionWeights = randomWeights(width * 3, 3, random);
        positionBias = new float[width];
        for (int layer = 0; layer < kernels.length; layer++) {
            kernels[layer] = randomWeights(width * TAPS * width, TAPS * width, random);
            biases[layer] = new float[width];
        }
        projection = randomWeights(MELS * width, width, random);
        projectionBias = new float[MELS];
    }

    private static float[] randomWeights(int size, int fanIn, java.util.Random random) {
        double bound = 1 / Math.sqrt(fanIn);
        float[] values = new float[size];
        for (int i = 0; i < size; i++) values[i] = (float) (bound * (2 * random.nextDouble() - 1));
        return values;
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
        byte[] cudaMask = cuda ? mask(active) : null;
        if (cuda && training != null) training.cudaStep = TtsCudaConvolution.beginStep();
        for (int layer = 0; layer < DILATIONS.length; layer++) {
            float[][] next = new float[total][width];
            int dilation = DILATIONS[layer];
            float[] kernel = kernels[layer];
            if (cuda && total > 0) {
                float[] output = new float[total * width];
                TtsCudaConvolution.run(training == null ? 0 : training.cudaStep, layer,
                        total, width, dilation, cudaMask, flatten(hidden), kernel, biases[layer],
                        null, output, null, null, null);
                copyFrames(output, next);
                hidden = next;
                continue;
            }
            if (training != null) {
                training.inputs[layer] = hidden;
                training.preactivations[layer] = new float[total][width];
            }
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

    /** Updates the acoustic model and returns the mean normalized mel L1. */
    public double trainStep(int[] symbols, int[] durations, float[][] target, float learningRate) {
        return trainStepWithMetrics(symbols, durations, target, learningRate).melL1();
    }

    public record TrainingLoss(double melL1, double boundaryDetailL1, double objective) {}

    /** One gradient step on normalized mel L1 plus a local spectral-detail loss. */
    public TrainingLoss trainStepWithMetrics(int[] symbols, int[] durations, float[][] target, float learningRate) {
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

        if (adam == null && Boolean.getBoolean("jgpt.tts.adamw")) adam = new AcousticAdam();
        if (adam != null) {
            adam.optimizer.setLearningRate(learningRate);
            adam.optimizer.beginStep();
        }

        boolean[] near = AcousticBoundaryLoss.windows(durations, training.active);
        long boundaryCoefficients = 0;
        for (boolean selected : near) if (selected) boundaryCoefficients += MELS;
        double boundaryError = 0;
        float[] residuals = new float[MELS];
        double[] boundaryGradient = new double[MELS];
        double loss = 0;
        float[][] gradient = new float[frames][width];
        float[] weightGradient = new float[projection.length];
        float[] biasGradient = new float[MELS];
        float[][] finalHidden = training.inputs[DILATIONS.length];
        for (int time = 0; time < frames; time++) {
            if (!training.active[time]) continue;
            for (int bin = 0; bin < MELS; bin++) {
                residuals[bin] = prediction[time][bin] - target[time][bin];
                loss += Math.abs(residuals[bin] / scale[bin]);
            }
            if (near[time]) {
                Arrays.fill(boundaryGradient, 0);
                boundaryError += AcousticBoundaryLoss.frame(residuals, boundaryGradient, boundaryCoefficients);
            }
            for (int bin = 0; bin < MELS; bin++) {
                float upstream = Math.signum(residuals[bin]) / count;
                if (near[time]) upstream += (float) (boundaryGradient[bin] * scale[bin]);
                biasGradient[bin] += upstream;
                int offset = bin * width;
                addScaled(weightGradient, offset, finalHidden[time], 0, width, upstream);
                addScaled(gradient[time], 0, projection, offset, width, upstream);
            }
        }
        update(projection, weightGradient, learningRate, true);
        update(projectionBias, biasGradient, learningRate, false);

        byte[] cudaMask = cuda ? mask(training.active) : null;
        for (int layer = DILATIONS.length - 1; layer >= 0; layer--) {
            float[] kernel = kernels[layer];
            float[][] hidden = training.inputs[layer];
            float[][] preactivation = training.preactivations[layer];
            float[][] previousGradient = new float[frames][width];
            weightGradient = new float[kernel.length];
            biasGradient = new float[width];
            if (cuda) {
                float[] dx = new float[frames * width];
                TtsCudaConvolution.run(training.cudaStep, layer, frames, width, DILATIONS[layer],
                        cudaMask, null, null, null, flatten(gradient), null, dx, weightGradient, biasGradient);
                copyFrames(dx, previousGradient);
            } else {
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
            }
            update(kernel, weightGradient, learningRate, true);
            update(biases[layer], biasGradient, learningRate, false);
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
            update(embedding[id], tokenGradient[id], learningRate, true);
        }
        update(positionWeights, positionWeightGradient, learningRate, true);
        update(positionBias, positionBiasGradient, learningRate, false);
        double melL1 = loss / count;
        double detailL1 = boundaryCoefficients == 0 ? 0 : boundaryError / boundaryCoefficients;
        return new TrainingLoss(melL1, detailL1, melL1 + AcousticBoundaryLoss.WEIGHT * detailL1);
    }

    private void update(float[] values, float[] gradient, float rate, boolean decay) {
        if (adam == null) {
            addScaled(values, 0, gradient, 0, values.length, -rate);
            return;
        }
        Tensor parameter = adam.parameters.computeIfAbsent(values, data -> {
            Tensor tensor = Tensor.wrap(data, decay ? new int[]{data.length, 1} : new int[]{data.length});
            tensor.zeroGrad();
            return tensor;
        });
        System.arraycopy(gradient, 0, parameter.gradBuffer(), 0, values.length);
        adam.optimizer.stepWithParamGrad(parameter);
    }

    private static final class AcousticAdam {
        private final AdamOptimizer optimizer = AdamOptimizer.defaultLLM();
        private final IdentityHashMap<float[], Tensor> parameters = new IdentityHashMap<>();
    }

    private static byte[] mask(boolean[] active) {
        byte[] mask = new byte[active.length];
        for (int i = 0; i < active.length; i++) mask[i] = (byte) (active[i] ? 1 : 0);
        return mask;
    }

    private float[] flatten(float[][] frames) {
        float[] flat = new float[frames.length * width];
        for (int i = 0; i < frames.length; i++) {
            System.arraycopy(frames[i], 0, flat, i * width, width);
        }
        return flat;
    }

    private void copyFrames(float[] flat, float[][] frames) {
        for (int i = 0; i < frames.length; i++) {
            System.arraycopy(flat, i * width, frames[i], 0, width);
        }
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

    static float geluDerivative(float value) {
        double x = Math.abs(value) / Math.sqrt(2);
        double t = 1 / (1 + 0.3275911 * x);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        double decay = Math.exp(-x * x);
        double erf = Math.copySign(1 - polynomial * decay, value);
        return (float) (.5 * (1 + erf) + value * decay / Math.sqrt(2 * Math.PI));
    }

    static void addScaled(float[] to, int start, float[] from, int offset,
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
        private long cudaStep;
        private final float[][][] inputs = new float[DILATIONS.length + 1][][];
        private final float[][][] preactivations = new float[DILATIONS.length][][];
        private boolean[] active;
    }

    static float dot(float[] vector, float[] weights, int offset) {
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
