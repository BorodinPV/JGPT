package com.veles.llm.jgpt.tts;

import java.util.Random;

/** Manual hardware check. Run with scripts/linux/jgpt-test-tts-cuda.sh. */
public final class CudaConvPilot {
    private static final int TAPS = 5;

    public static void main(String[] args) throws java.io.IOException {
        System.setProperty("jgpt.tts.cuda.library", args[0]);
        for (int dilation : new int[]{1, 2, 4, 8}) {
            verify(1, 7, dilation);
            verify(13, 7, dilation);
            verify(320, 256, dilation);
        }
        verifyTrainingStep(java.nio.file.Path.of(args[1]));
    }

    private static void verifyTrainingStep(java.nio.file.Path directory) throws java.io.IOException {
        var seed = new Random(42);
        float[] scale = new float[80];
        java.util.Arrays.fill(scale, 1);
        int[] symbols = {1, 3, 0, 7, 2, 9};
        int[] durations = {27, 21, 4, 40, 30, 30};
        float[][] target = new float[152][];
        for (int i = 0; i < target.length; i++) target[i] = fixture(seed, 80);

        String library = System.clearProperty("jgpt.tts.cuda.library");
        var cpu = AcousticPredictor.randomInitialization(12, 256, new float[80], scale, 730);
        System.setProperty("jgpt.tts.cuda.library", library);
        var gpu = AcousticPredictor.randomInitialization(12, 256, new float[80], scale, 730);
        var cpuLoss = cpu.trainStepWithMetrics(symbols, durations, target, .003f);
        var gpuLoss = gpu.trainStepWithMetrics(symbols, durations, target, .003f);
        if (!Double.isFinite(gpuLoss.objective()) || Math.abs(cpuLoss.objective() - gpuLoss.objective()) > 1e-6) {
            throw new AssertionError("Training objective mismatch: " + cpuLoss + " vs " + gpuLoss);
        }
        var expected = directory.resolve("cpu.bin");
        var actual = directory.resolve("gpu.bin");
        cpu.save(expected);
        gpu.save(actual);
        float max = 0;
        try (var a = new java.io.DataInputStream(new java.io.BufferedInputStream(java.nio.file.Files.newInputStream(expected)));
             var b = new java.io.DataInputStream(new java.io.BufferedInputStream(java.nio.file.Files.newInputStream(actual)))) {
            for (int i = 0; i < 3; i++) if (a.readInt() != b.readInt()) throw new AssertionError("Checkpoint header mismatch");
            long bytes = java.nio.file.Files.size(expected);
            for (long offset = 12; offset < bytes; offset += Float.BYTES) {
                float error = Math.abs(a.readFloat() - b.readFloat());
                if (!Float.isFinite(error) || error > 2e-6f) throw new AssertionError("Weight mismatch at " + offset + ": " + error);
                max = Math.max(max, error);
            }
            if (b.read() != -1) throw new AssertionError("GPU checkpoint has extra content");
        }
        System.out.printf(java.util.Locale.ROOT, "Acoustic step: CPU objective=%.9f CUDA objective=%.9f max updated weight delta=%.3g%n",
                cpuLoss.objective(), gpuLoss.objective(), max);
    }

    private static void verify(int frames, int width, int dilation) {
        int matrixSize = frames * width;
        int kernelSize = TAPS * width * width;
        var random = new Random(730);
        byte[] active = new byte[frames];
        for (int time = 0; time < frames; time++) {
            active[time] = (byte) (time % 9 == 4 ? 0 : 1);
        }
        float[] input = fixture(random, matrixSize);
        float[] weights = fixture(random, kernelSize);
        float[] upstream = fixture(random, matrixSize);
        float[] expected = new float[matrixSize];
        float[] expectedDx = new float[matrixSize];
        float[] expectedDw = new float[kernelSize];
        long start = System.nanoTime();
        reference(frames, width, dilation, active, input, weights, upstream, expected, expectedDx, expectedDw);
        double cpuMs = (System.nanoTime() - start) / 1e6;

        float[] output = new float[matrixSize];
        float[] dx = new float[matrixSize];
        float[] dw = new float[kernelSize];
        // Warm the CUDA runtime before timing this shape.
        runCuda(frames, width, dilation, active, input, weights, upstream, output, dx, dw);
        start = System.nanoTime();
        runCuda(frames, width, dilation, active, input, weights, upstream, output, dx, dw);
        double cudaMs = (System.nanoTime() - start) / 1e6;
        System.out.printf(java.util.Locale.ROOT,
                "frames=%d width=%d dilation=%d max error y/dX/dW=%.3g/%.3g/%.3g Java=%.2f ms CUDA=%.2f ms%n",
                frames, width, dilation, compare(expected, output), compare(expectedDx, dx),
                compare(expectedDw, dw), cpuMs, cudaMs);
    }

    private static void runCuda(int frames, int width, int dilation, byte[] active,
                                float[] input, float[] weights, float[] upstream,
                                float[] output, float[] dx, float[] dw) {
        TtsCudaConvolution.run(frames, width, dilation, active, input, weights, upstream, output, dx, dw);
    }

    private static void reference(int frames, int width, int dilation, byte[] active,
                                  float[] input, float[] weights, float[] upstream,
                                  float[] output, float[] dx, float[] dw) {
        for (int time = 0; time < frames; time++) {
            if (active[time] == 0) continue;
            for (int out = 0; out < width; out++) {
                int row = time * width + out;
                for (int tap = 0; tap < TAPS; tap++) {
                    int source = time + (tap - TAPS / 2) * dilation;
                    if (source < 0 || source >= frames || active[source] == 0) continue;
                    int block = (out * TAPS + tap) * width;
                    for (int in = 0; in < width; in++) {
                        int column = source * width + in;
                        output[row] += input[column] * weights[block + in];
                        dx[column] += upstream[row] * weights[block + in];
                        dw[block + in] += upstream[row] * input[column];
                    }
                }
            }
        }
    }

    private static float[] fixture(Random random, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = random.nextFloat() - .5f;
        return values;
    }

    private static float compare(float[] expected, float[] actual) {
        float max = 0;
        for (int i = 0; i < expected.length; i++) {
            float error = Math.abs(expected[i] - actual[i]);
            if (!Float.isFinite(error) || error > 1e-4f) {
                throw new AssertionError("Mismatch at " + i + " expected=" + expected[i] + " actual=" + actual[i]);
            }
            max = Math.max(max, error);
        }
        return max;
    }
}
