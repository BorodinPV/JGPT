package com.veles.llm.jgpt.tts;

/** Fine log-mel structure in the two frames on either side of a symbol boundary. */
final class AcousticBoundaryLoss {
    static final double WEIGHT = .5;
    private static final int BINS = 80;
    private static final int RADIUS = 12;
    private static final double[][] DETAIL = detailOperator();

    private AcousticBoundaryLoss() {}

    static boolean[] windows(int[] durations, boolean[] active) {
        boolean[] near = new boolean[active.length];
        int boundary = 0;
        for (int i = 0; i + 1 < durations.length; i++) {
            boundary += durations[i];
            if (!active[boundary - 1] || !active[boundary]) continue;
            for (int frame = Math.max(0, boundary - 2); frame < Math.min(active.length, boundary + 2); frame++) {
                near[frame] = active[frame];
            }
        }
        return near;
    }

    /** Adds the weighted, frame-normalized gradient w.r.t. the raw log-mel residual. */
    static double frame(float[] residual, double[] gradient, long coefficients) {
        double absoluteError = 0;
        double factor = WEIGHT / coefficients;
        for (double[] row : DETAIL) {
            double coefficient = 0;
            for (int bin = 0; bin < BINS; bin++) coefficient += row[bin] * residual[bin];
            absoluteError += Math.abs(coefficient);
            double sign = Math.signum(coefficient) * factor;
            for (int bin = 0; bin < BINS; bin++) gradient[bin] += row[bin] * sign;
        }
        return absoluteError;
    }

    private static double[][] detailOperator() {
        double[] kernel = new double[2 * RADIUS + 1];
        double sum = 0;
        for (int i = 0; i < kernel.length; i++) {
            double offset = (i - RADIUS) / 4.0;
            kernel[i] = Math.exp(-.5 * offset * offset);
            sum += kernel[i];
        }
        double[][] smooth = new double[BINS][BINS];
        double[] smoothMean = new double[BINS];
        for (int bin = 0; bin < BINS; bin++) {
            for (int i = 0; i < kernel.length; i++) {
                int source = Math.clamp(bin + i - RADIUS, 0, BINS - 1);
                double weight = kernel[i] / sum;
                smooth[bin][source] += weight;
                smoothMean[source] += weight / BINS;
            }
        }
        double[][] result = new double[BINS][BINS];
        for (int bin = 0; bin < BINS; bin++) {
            for (int source = 0; source < BINS; source++) {
                result[bin][source] = (bin == source ? 1 : 0) - smooth[bin][source]
                        + smoothMean[source] - 1.0 / BINS;
            }
        }
        return result;
    }
}
