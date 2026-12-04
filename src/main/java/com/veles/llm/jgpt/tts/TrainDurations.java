package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

import static com.veles.llm.jgpt.tts.AcousticPredictor.addScaled;
import static com.veles.llm.jgpt.tts.AcousticPredictor.dot;
import static com.veles.llm.jgpt.tts.AcousticPredictor.geluDerivative;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAGIC;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAX_FRAMES;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MELS;

/** Fits the Java duration predictor to aligned frame counts, without reading pretrained weights. */
public final class TrainDurations {
    private static final int WIDTH = 64;
    private static final int TAPS = 3;
    private static final int[] DILATIONS = {1, 2, 1};
    private static final float RATE = .025f;
    private final float scale;
    private final float[][] embedding;
    // Tap-major within each output row for vectorized training.
    private final float[][] kernels = new float[DILATIONS.length][];
    private final float[][] biases = new float[DILATIONS.length][WIDTH];
    private final float[] output;
    private float outputBias;

    private record Sample(int[] ids, int[] spans) {}

    private TrainDurations(int symbols, float scale) {
        this.scale = scale;
        var random = new Random(730);
        embedding = new float[symbols][WIDTH];
        for (int id = 1; id < symbols; id++) embedding[id] = weights(random, WIDTH, WIDTH);
        for (int layer = 0; layer < kernels.length; layer++) {
            kernels[layer] = weights(random, WIDTH * WIDTH * TAPS, WIDTH * TAPS);
        }
        output = weights(random, WIDTH, WIDTH);
    }

    private static float[] weights(Random random, int length, int fanIn) {
        float[] values = new float[length];
        float bound = (float) (1 / Math.sqrt(fanIn));
        for (int i = 0; i < length; i++) values[i] = (2 * random.nextFloat() - 1) * bound;
        return values;
    }

    private static DataInputStream input(Path path) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(path)));
    }

    private static List<Sample> read(Path file, int symbols) throws IOException {
        var result = new ArrayList<Sample>();
        try (var in = input(file)) {
            if (in.readInt() != MAGIC) throw new IOException("Invalid duration data header");
            int records = in.readInt();
            if (records < 1) throw new IOException("Empty duration data");
            for (int record = 0; record < records; record++) {
                int count = in.readInt();
                if (count < 1 || count > MAX_FRAMES) throw new IOException("Invalid symbol count");
                int[] ids = new int[count];
                int[] spans = new int[count];
                for (int i = 0; i < count; i++) {
                    ids[i] = in.readInt();
                    if (ids[i] < 0 || ids[i] >= symbols) throw new IOException("Unknown duration symbol");
                }
                int frames = 0;
                for (int i = 0; i < count; i++) {
                    spans[i] = in.readInt();
                    if (spans[i] < 1 || spans[i] > MAX_FRAMES - frames) {
                        throw new IOException("Invalid duration frame count");
                    }
                    frames += spans[i];
                }
                in.skipNBytes((long) frames * MELS * Float.BYTES);
                result.add(new Sample(ids, spans));
            }
            if (in.read() != -1) throw new IOException("Unexpected trailing duration data");
        }
        return result;
    }

    private float[][] forward(int[] ids, float[][][] states, float[][][] preactivation) {
        float[][] hidden = new float[ids.length][];
        for (int t = 0; t < ids.length; t++) hidden[t] = embedding[ids[t]];
        states[0] = hidden;
        for (int layer = 0; layer < DILATIONS.length; layer++) {
            int dilation = DILATIONS[layer];
            float[][] next = new float[ids.length][WIDTH];
            for (int t = 0; t < ids.length; t++) {
                if (ids[t] == 0) continue;
                for (int channel = 0; channel < WIDTH; channel++) {
                    float value = biases[layer][channel];
                    int block = channel * TAPS * WIDTH;
                    for (int tap = 0; tap < TAPS; tap++) {
                        int from = t + (tap - 1) * dilation;
                        if (from >= 0 && from < ids.length) {
                            value += dot(hidden[from], kernels[layer], block + tap * WIDTH);
                        }
                    }
                    if (preactivation != null) preactivation[layer][t][channel] = value;
                    next[t][channel] = hidden[t][channel] + .5f * DurationPredictor.gelu(value);
                }
            }
            states[layer + 1] = hidden = next;
        }
        return hidden;
    }

    private void update(Sample sample, float rate) {
        int[] ids = sample.ids;
        int count = 0;
        for (int id : ids) if (id != 0) count++;
        if (count == 0) return;
        float[][][] states = new float[DILATIONS.length + 1][][];
        float[][][] preactivation = new float[DILATIONS.length][ids.length][WIDTH];
        float[][] hidden = forward(ids, states, preactivation);
        float[][] gradient = new float[ids.length][WIDTH];
        float[] dOutput = new float[WIDTH];
        float dOutputBias = 0;
        for (int t = 0; t < ids.length; t++) {
            if (ids[t] == 0) continue;
            float difference = outputBias + dot(hidden[t], output, 0)
                    - (float) Math.log(sample.spans[t] / scale);
            float dy = Math.clamp(difference / .25f, -1, 1) / count;
            dOutputBias += dy;
            addScaled(dOutput, 0, hidden[t], 0, WIDTH, dy);
            addScaled(gradient[t], 0, output, 0, WIDTH, dy);
        }
        addScaled(output, 0, dOutput, 0, WIDTH, -rate);
        outputBias -= rate * dOutputBias;

        for (int layer = DILATIONS.length - 1; layer >= 0; layer--) {
            float[][] dx = new float[ids.length][WIDTH];
            float[] dw = new float[kernels[layer].length];
            float[] db = new float[WIDTH];
            for (int t = 0; t < ids.length; t++) {
                if (ids[t] == 0) continue;
                for (int channel = 0; channel < WIDTH; channel++) {
                    float dy = gradient[t][channel];
                    dx[t][channel] += dy;
                    float upstream = .5f * dy * geluDerivative(preactivation[layer][t][channel]);
                    db[channel] += upstream;
                    int start = channel * TAPS * WIDTH;
                    for (int tap = 0; tap < TAPS; tap++) {
                        int from = t + (tap - 1) * DILATIONS[layer];
                        if (from < 0 || from >= ids.length || ids[from] == 0) continue;
                        int block = start + tap * WIDTH;
                        addScaled(dw, block, states[layer][from], 0, WIDTH, upstream);
                        addScaled(dx[from], 0, kernels[layer], block, WIDTH, upstream);
                    }
                }
            }
            addScaled(kernels[layer], 0, dw, 0, dw.length, -rate);
            addScaled(biases[layer], 0, db, 0, WIDTH, -rate);
            gradient = dx;
        }
        for (int t = 0; t < ids.length; t++) {
            if (ids[t] != 0) addScaled(embedding[ids[t]], 0, gradient[t], 0, WIDTH, -rate);
        }
    }

    private double evaluate(List<Sample> holdout) {
        long frames = 0;
        long symbols = 0;
        for (Sample sample : holdout) {
            float[][] hidden = forward(sample.ids, new float[DILATIONS.length + 1][][], null);
            for (int t = 0; t < sample.ids.length; t++) {
                if (sample.ids[t] == 0) continue;
                float value = outputBias + dot(hidden[t], output, 0);
                if (!Float.isFinite(value)) throw new IllegalStateException("Non-finite duration prediction");
                int estimate = (int) Math.clamp(Math.rint(Math.exp(value) * scale), 1, 20);
                frames += Math.abs(estimate - sample.spans[t]);
                symbols++;
            }
        }
        if (symbols == 0) throw new IllegalArgumentException("Empty duration validation");
        return (double) frames / symbols;
    }

    private void save(Path path) throws IOException {
        Path pending = Files.createTempFile(path.toAbsolutePath().getParent(), "duration-", ".tmp");
        try {
            try (var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(pending)))) {
                out.writeInt(0x4a474431);
                out.writeInt(embedding.length);
                out.writeFloat(scale);
                for (float[] row : embedding) for (float value : row) out.writeFloat(value);
                for (int layer = 0; layer < DILATIONS.length; layer++) {
                    for (int channel = 0; channel < WIDTH; channel++) {
                        int start = channel * WIDTH * TAPS;
                        for (int in = 0; in < WIDTH; in++) {
                            for (int tap = 0; tap < TAPS; tap++) {
                                out.writeFloat(kernels[layer][start + tap * WIDTH + in]);
                            }
                        }
                    }
                    for (float value : biases[layer]) out.writeFloat(value);
                }
                for (float value : output) out.writeFloat(value);
                out.writeFloat(outputBias);
            }
            Files.move(pending, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(pending);
        }
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 2) throw new IllegalArgumentException("TrainDurations RUN_DIR EPOCHS");
        Path run = Path.of(args[0]);
        int epochs = Integer.parseInt(args[1]);
        if (epochs < 1) throw new IllegalArgumentException("Expected a positive epoch count");
        Path output = run.resolve("duration-java.bin");
        if (Files.exists(output)) throw new IOException("Duration checkpoint already exists");
        int symbols;
        try (var shape = input(run.resolve("shape.bin"))) {
            if (shape.readInt() != 0x4a474131) throw new IOException("Invalid acoustic shape");
            symbols = shape.readInt();
        }
        var training = read(run.resolve("train.bin"), symbols);
        var holdout = read(run.resolve("holdout.bin"), symbols);
        double total = 0;
        long count = 0;
        for (Sample row : training) {
            for (int t = 0; t < row.ids.length; t++) {
                if (row.ids[t] == 0) continue;
                total += Math.log(row.spans[t]);
                count++;
            }
        }
        if (count == 0) throw new IOException("No aligned duration labels");
        var model = new TrainDurations(symbols, (float) Math.exp(total / count));
        System.out.printf(Locale.ROOT, "Duration initialization: seed 730, train %d, holdout %d, initial MAE %.4f frames%n",
                training.size(), holdout.size(), model.evaluate(holdout));
        double best = Double.POSITIVE_INFINITY;
        var rng = new Random(731);
        for (int epoch = 1; epoch <= epochs; epoch++) {
            java.util.Collections.shuffle(training, rng);
            for (Sample row : training) model.update(row, RATE);
            double mae = model.evaluate(holdout);
            System.out.printf(Locale.ROOT, "Duration epoch %d/%d, holdout MAE %.4f frames%n", epoch, epochs, mae);
            if (mae < best) {
                best = mae;
                model.save(output);
            }
        }
        // Verify that the training output is readable by the production inference path.
        var restored = new DurationPredictor(output);
        long error = 0;
        long evaluated = 0;
        for (Sample row : holdout) {
            int[] predicted = restored.frames(row.ids);
            for (int t = 0; t < predicted.length; t++) {
                if (row.ids[t] == 0) continue;
                error += Math.abs(predicted[t] - row.spans[t]);
                evaluated++;
            }
        }
        System.out.printf(Locale.ROOT, "Saved duration checkpoint: holdout MAE %.4f frames (%d symbols)%n",
                (double) error / evaluated, evaluated);
    }
}
