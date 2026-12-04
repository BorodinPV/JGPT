package com.veles.llm.jgpt.tts;

import java.util.Arrays;
import java.util.Random;

import static com.veles.llm.jgpt.tts.MelSpectrogram.*;

/** Reference-free WAV reconstruction from the Java log-mel frontend. */
final class GriffinLimVocoder {
    private static final int BANDS = 80;
    private static final int[] REVERSE = new int[FFT];

    static {
        for (int i = 0; i < FFT; i++) REVERSE[i] = Integer.reverse(i) >>> (32 - Integer.numberOfTrailingZeros(FFT));
    }

    private GriffinLimVocoder() {}

    static float[] waveform(float[][] mel, int iterations) {
        if (mel.length < 2 || iterations < 1) throw new IllegalArgumentException("Expected mel and positive iterations");
        int length = (mel.length - 1) * HOP;
        int paddedLength = length + FFT;
        double[][] magnitude = new double[mel.length][BINS];
        double[][] phase = new double[mel.length][BINS];
        Random random = new Random(730);
        for (int frame = 0; frame < mel.length; frame++) {
            magnitude[frame] = invert(mel[frame]);
            for (int bin = 1; bin < BINS - 1; bin++) phase[frame][bin] = random.nextDouble() * 2 * Math.PI;
        }
        double[] signal = new double[paddedLength];
        double[] envelope = new double[paddedLength];
        double[] real = new double[FFT];
        double[] imaginary = new double[FFT];
        for (int frame = 0; frame < mel.length; frame++) {
            for (int i = 0; i < FFT; i++) envelope[frame * HOP + i] += WINDOW[i] * WINDOW[i];
        }
        for (int it = 0; it <= iterations; it++) {
            Arrays.fill(signal, 0);
            for (int frame = 0; frame < mel.length; frame++) {
                for (int bin = 0; bin < BINS; bin++) {
                    double a = magnitude[frame][bin] * Math.cos(phase[frame][bin]);
                    double b = magnitude[frame][bin] * Math.sin(phase[frame][bin]);
                    real[REVERSE[bin]] = a;
                    imaginary[REVERSE[bin]] = -b;
                    if (bin != 0 && bin != FFT / 2) {
                        real[REVERSE[FFT - bin]] = a;
                        imaginary[REVERSE[FFT - bin]] = b;
                    }
                }
                fft(real, imaginary);
                for (int i = 0; i < FFT; i++) signal[frame * HOP + i] += real[i] * WINDOW[i] / FFT;
            }
            for (int i = 0; i < signal.length; i++) signal[i] /= Math.max(1e-8, envelope[i]);
            if (it == iterations) break;
            for (int frame = 0; frame < mel.length; frame++) {
                for (int i = 0; i < FFT; i++) {
                    int sample = frame * HOP + i - FFT / 2;
                    real[REVERSE[i]] = signal[FFT / 2 + reflected(sample, length)] * WINDOW[i];
                    imaginary[REVERSE[i]] = 0;
                }
                fft(real, imaginary);
                for (int bin = 0; bin < BINS; bin++) phase[frame][bin] = Math.atan2(imaginary[bin], real[bin]);
            }
        }
        float[] audio = new float[length];
        double peak = 1;
        for (int i = 0; i < length; i++) peak = Math.max(peak, Math.abs(signal[FFT / 2 + i]) / .98);
        for (int i = 0; i < length; i++) audio[i] = (float) (signal[FFT / 2 + i] / peak);
        return audio;
    }

    private static double[] invert(float[] logMel) {
        // At any FFT bin a triangular mel bank has at most two nonzero weights.
        double[] bins = new double[BINS];
        double[] sums = new double[BINS];
        int[][] active = new int[BANDS][];
        double[] target = new double[BANDS];
        for (int band = 0; band < BANDS; band++) {
            target[band] = Math.pow(10, Math.clamp(logMel[band], -10, 4));
            int[] indices = new int[BINS];
            int used = 0;
            double norm = 0;
            for (int bin = 0; bin < BINS; bin++) {
                double weight = FILTERS[band][bin];
                if (weight == 0) continue;
                indices[used++] = bin;
                sums[bin] += weight;
                norm += weight;
            }
            active[band] = Arrays.copyOf(indices, used);
            for (int bin : active[band]) bins[bin] += FILTERS[band][bin] * target[band] / norm;
        }
        for (int bin = 0; bin < BINS; bin++) if (sums[bin] > 0) bins[bin] /= sums[bin];
        double[] update = new double[BINS];
        for (int it = 0; it < 24; it++) {
            Arrays.fill(update, 0);
            for (int band = 0; band < BANDS; band++) {
                double estimate = 0;
                for (int bin : active[band]) estimate += FILTERS[band][bin] * bins[bin];
                double ratio = target[band] / Math.max(1e-10, estimate);
                for (int bin : active[band]) update[bin] += FILTERS[band][bin] * ratio;
            }
            for (int bin = 0; bin < BINS; bin++) if (sums[bin] > 0) bins[bin] *= update[bin] / sums[bin];
        }
        return bins;
    }
}
