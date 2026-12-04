package com.veles.llm.jgpt.tts;

import java.util.Arrays;

/** Transfers model-predicted sound boundaries onto a time-aligned recording. */
final class AcousticAlignment {
    private static final int CEPSTRA = 14;
    private static final int MEL_BINS = 80;
    private static final double LEVEL_WEIGHT = 4.0;
    private static final double[][] DCT = cosineBasis();

    private AcousticAlignment() {
    }

    static Result transfer(float[][] reference, int[] spans, float[][] recording) {
        int n = reference.length;
        int m = recording.length;
        if (n < 2 || m < 2 || spans.length == 0 || m < spans.length
                || n != Arrays.stream(spans).sum() || (long) n * m > 8_000_000) {
            throw new IllegalArgumentException("Invalid lengths for acoustic alignment");
        }
        double[][] a = features(reference);
        double[][] b = features(recording);
        int cells = n * m;
        double[] scores = new double[cells];
        Arrays.fill(scores, Double.POSITIVE_INFINITY);
        byte[] history = new byte[cells];
        scores[0] = distance(a[0], b[0]);
        for (int i = 1; i < n; i++) {
            for (int j = 1; j < m; j++) {
                int cell = i * m + j;
                double best = scores[cell - m - 1];
                byte step = 0;
                if (j >= 2 && Double.isFinite(scores[cell - m - 2])) {
                    double change = scores[cell - m - 2] + distance(a[i], b[j - 1]);
                    if (change < best) {
                        best = change;
                        step = 1;
                    }
                }
                if (i >= 2 && Double.isFinite(scores[cell - 2 * m - 1])) {
                    double change = scores[cell - 2 * m - 1] + distance(a[i - 1], b[j]);
                    if (change < best) {
                        best = change;
                        step = 2;
                    }
                }
                if (Double.isFinite(best)) {
                    scores[cell] = best + distance(a[i], b[j]);
                    history[cell] = step;
                }
            }
        }
        double score = scores[cells - 1] / Math.max(n, m);
        if (!Double.isFinite(score)) throw new IllegalArgumentException("No valid alignment path");
        int[] firstRecordingFrame = new int[n];
        int[] lastRecordingFrame = new int[n];
        for (int i = n - 1, j = m - 1; i != 0 || j != 0;) {
            byte step = history[i * m + j];
            firstRecordingFrame[i] = step == 1 ? j - 1 : j;
            lastRecordingFrame[i] = j;
            if (step == 2) {
                firstRecordingFrame[i - 1] = j;
                lastRecordingFrame[i - 1] = j;
            }
            i -= step == 2 ? 2 : 1;
            j -= step == 1 ? 2 : 1;
        }
        int[] aligned = new int[spans.length];
        int boundary = 0;
        int cumulative = 0;
        for (int i = 0; i < aligned.length - 1; i++) {
            cumulative += spans[i];
            // The boundary is before the first frame of the right-hand span.
            // If two reference frames share a recording frame, assign it to the right span.
            int edge = (lastRecordingFrame[cumulative - 1] + firstRecordingFrame[cumulative] + 1) / 2;
            int next = Math.clamp(edge, boundary + 1, m - aligned.length + i + 1);
            aligned[i] = next - boundary;
            boundary = next;
        }
        aligned[aligned.length - 1] = m - boundary;
        return new Result(aligned, score);
    }

    private static double[][] features(float[][] mel) {
        int frames = mel.length;
        double[][] result = new double[frames][2 * CEPSTRA + 2];
        for (int k = 0; k < CEPSTRA; k++) {
            double mean = 0;
            for (int t = 0; t < frames; t++) {
                double value = 0;
                for (int m = 0; m < MEL_BINS; m++) value += mel[t][m] * DCT[k][m];
                result[t][k] = value;
                mean += value;
            }
            mean /= frames;
            double variance = 0;
            for (double[] frame : result) {
                frame[k] -= mean;
                variance += frame[k] * frame[k];
            }
            double scale = Math.max(.1, Math.sqrt(variance / frames));
            for (double[] frame : result) frame[k] /= scale;
            for (int t = 0; t < frames; t++) {
                int left = Math.max(0, t - 1);
                int right = Math.min(frames - 1, t + 1);
                result[t][CEPSTRA + k] = .5 * (result[right][k] - result[left][k]) / (right - left);
            }
        }
        // A uniform change in log-mel level vanishes from the nonzero DCT bins.
        double[] level = new double[frames];
        for (int t = 0; t < frames; t++) {
            for (float bin : mel[t]) level[t] += bin / MEL_BINS;
        }
        double center = Arrays.stream(level).average().orElseThrow();
        double scale = Math.max(.15, Math.sqrt(Arrays.stream(level)
                .map(v -> (v - center) * (v - center)).average().orElseThrow()));
        for (int t = 0; t < frames; t++) {
            int left = Math.max(0, t - 1);
            int right = Math.min(frames - 1, t + 1);
            result[t][2 * CEPSTRA] = LEVEL_WEIGHT * (level[t] - center) / scale;
            result[t][2 * CEPSTRA + 1] = LEVEL_WEIGHT * .5 * (level[right] - level[left])
                    / ((right - left) * scale);
        }
        return result;
    }

    private static double distance(double[] a, double[] b) {
        double sum = 0;
        for (int k = 0; k < a.length; k++) {
            double delta = a[k] - b[k];
            sum += delta * delta;
        }
        return Math.sqrt(sum);
    }

    private static double[][] cosineBasis() {
        double[][] matrix = new double[CEPSTRA][MEL_BINS];
        for (int k = 0; k < CEPSTRA; k++) {
            for (int m = 0; m < MEL_BINS; m++) {
                matrix[k][m] = Math.cos(Math.PI * (k + 1) * (m + .5) / MEL_BINS)
                        * Math.sqrt(2.0 / MEL_BINS);
            }
        }
        return matrix;
    }

    record Result(int[] durations, double cost) {}
}
