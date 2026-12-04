package com.veles.llm.jgpt.tts;

import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioSystem;
import javax.sound.sampled.UnsupportedAudioFileException;
import java.io.IOException;
import java.nio.file.Path;

/** SpeechT5-compatible log-mel analysis for training data. */
public final class MelSpectrogram {
    static final int RATE = 16_000;
    static final int HOP = 256;
    static final int FFT = 1024;
    static final int BINS = FFT / 2 + 1;
    private static final int MELS = 80;
    private static final double LOG_STEP = Math.log(6.4) / 27;
    static final double[] WINDOW = new double[FFT];
    private static final double[] COSINE = new double[FFT / 2];
    private static final double[] SINE = new double[FFT / 2];
    static final double[][] FILTERS = filterbank();

    static {
        for (int i = 0; i < FFT; i++) {
            double angle = 2 * Math.PI * i / FFT;
            WINDOW[i] = 0.5 - 0.5 * Math.cos(angle);
            if (i < FFT / 2) {
                COSINE[i] = Math.cos(angle);
                SINE[i] = -Math.sin(angle);
            }
        }
    }

    private MelSpectrogram() {
    }

    /** Reads mono or stereo 16-bit PCM, downmixing and resampling to 16 kHz. */
    public static float[] readWave(Path path) throws IOException {
        try (var source = AudioSystem.getAudioInputStream(path.toFile())) {
            AudioFormat format = source.getFormat();
            int channels = format.getChannels();
            int rate = (int) format.getSampleRate();
            if (!format.getEncoding().equals(AudioFormat.Encoding.PCM_SIGNED)
                    || rate < 8_000 || rate > 192_000 || format.getSampleSizeInBits() != 16
                    || channels < 1 || channels > 2 || format.getFrameSize() != channels * 2) {
                throw new IOException("Expected 16-bit PCM mono or stereo WAV: " + path);
            }
            int frameSize = format.getFrameSize();
            int maxSamples = (int) ((long) PrepareAcousticDataset.MAX_FRAMES * HOP * rate / RATE);
            byte[] pcm = source.readNBytes((maxSamples + 1) * frameSize);
            if (pcm.length == 0 || pcm.length % frameSize != 0
                    || pcm.length / frameSize >= maxSamples) {
                throw new IOException("Invalid or oversized WAV: " + path);
            }
            float[] waveform = new float[pcm.length / frameSize];
            for (int i = 0; i < waveform.length; i++) {
                int sum = 0;
                for (int c = 0; c < channels; c++) {
                    int offset = i * frameSize + 2 * c;
                    int low = format.isBigEndian() ? offset + 1 : offset;
                    int high = format.isBigEndian() ? offset : offset + 1;
                    sum += (short) ((pcm[high] << 8) | Byte.toUnsignedInt(pcm[low]));
                }
                waveform[i] = sum / (32768.0f * channels);
            }
            return rate == RATE ? waveform : resample(waveform, rate);
        } catch (UnsupportedAudioFileException error) {
            throw new IOException("Unsupported WAV audio: " + path, error);
        }
    }

    private static float[] resample(float[] input, int rate) {
        int gcd = RATE;
        for (int divisor = rate; divisor != 0;) {
            int remainder = gcd % divisor;
            gcd = divisor;
            divisor = remainder;
        }
        int numerator = rate / gcd;
        int phases = RATE / gcd;
        double ratio = Math.min(1.0, (double) RATE / rate);
        int radius = ratio < 1 ? (int) Math.ceil(48 / ratio) : 32;
        double cutoff = ratio < 1 ? .98 * ratio : 1;
        // Bound the table for unusual sample rates with large coprime phase counts.
        int grid = Math.min(phases, 256);
        double[][] filters = new double[grid + (phases > grid ? 1 : 0)][2 * radius];
        for (int phase = 0; phase < filters.length; phase++) {
            double fraction = (double) phase / grid;
            double sum = 0;
            for (int k = 0; k < filters[phase].length; k++) {
                double offset = k - radius + 1 - fraction;
                if (Math.abs(offset) >= radius) continue;
                double x = Math.PI * offset * cutoff;
                double sinc = x == 0 ? 1 : Math.sin(x) / x;
                double angle = Math.PI * offset / radius;
                double window = .42 + .5 * Math.cos(angle) + .08 * Math.cos(2 * angle);
                filters[phase][k] = cutoff * sinc * window;
                sum += filters[phase][k];
            }
            for (int k = 0; k < filters[phase].length; k++) filters[phase][k] /= sum;
        }
        int samples = Math.toIntExact(((long) input.length * RATE + rate - 1) / rate);
        float[] output = new float[samples];
        for (int i = 0; i < samples; i++) {
            long position = (long) i * numerator;
            int center = (int) (position / phases);
            int phase = (int) ((position % phases * grid + phases / 2) / phases);
            double[] coefficients = filters[phase];
            double value = 0;
            for (int k = 0; k < coefficients.length; k++) {
                value += input[reflected(center + k - radius + 1, input.length)] * coefficients[k];
            }
            output[i] = (float) value;
        }
        return output;
    }

    public static float[][] extract(float[] waveform) {
        if (waveform.length == 0) throw new IllegalArgumentException("Expected a non-empty waveform");
        float[][] result = new float[waveform.length / HOP + 1][MELS];
        double[] real = new double[FFT];
        double[] imaginary = new double[FFT];
        double[] magnitude = new double[BINS];
        int bits = Integer.numberOfTrailingZeros(FFT);
        for (int frame = 0; frame < result.length; frame++) {
            for (int i = 0; i < FFT; i++) {
                int offset = frame * HOP + i - FFT / 2;
                int index = Integer.reverse(i) >>> (Integer.SIZE - bits);
                real[index] = waveform[reflected(offset, waveform.length)] * WINDOW[i];
                imaginary[index] = 0;
            }
            fft(real, imaginary);
            for (int bin = 0; bin < BINS; bin++) {
                // SpeechT5 stores each FFT coefficient as complex64 before taking magnitude.
                magnitude[bin] = Math.hypot((float) real[bin], (float) imaginary[bin]);
            }
            for (int mel = 0; mel < MELS; mel++) {
                double energy = 0;
                for (int bin = 0; bin < BINS; bin++) energy += FILTERS[mel][bin] * magnitude[bin];
                result[frame][mel] = (float) Math.log10(Math.max(1e-10, energy));
            }
        }
        return result;
    }

    static int reflected(int index, int size) {
        if (size == 1) return 0;
        int period = 2 * (size - 1);
        int position = Math.floorMod(index, period);
        return position < size ? position : period - position;
    }

    static void fft(double[] real, double[] imaginary) {
        for (int width = 2; width <= FFT; width *= 2) {
            int half = width / 2;
            int increment = FFT / width;
            for (int group = 0; group < FFT; group += width) {
                for (int tap = 0; tap < half; tap++) {
                    int left = group + tap;
                    int right = left + half;
                    int angle = tap * increment;
                    double re = real[right] * COSINE[angle] - imaginary[right] * SINE[angle];
                    double im = real[right] * SINE[angle] + imaginary[right] * COSINE[angle];
                    real[right] = real[left] - re;
                    imaginary[right] = imaginary[left] - im;
                    real[left] += re;
                    imaginary[left] += im;
                }
            }
        }
    }

    private static double[][] filterbank() {
        double[][] filters = new double[MELS][BINS];
        double min = toMel(80);
        double max = toMel(7600);
        double[] centers = new double[MELS + 2];
        for (int i = 0; i < centers.length; i++) centers[i] = toHz(min + (max - min) * i / (MELS + 1));
        for (int mel = 0; mel < MELS; mel++) {
            double left = centers[mel];
            double center = centers[mel + 1];
            double right = centers[mel + 2];
            for (int bin = 0; bin < BINS; bin++) {
                double hz = bin * (double) RATE / FFT;
                double rise = (hz - left) / (center - left);
                double fall = (right - hz) / (right - center);
                filters[mel][bin] = Math.max(0, Math.min(rise, fall)) * 2 / (right - left);
            }
        }
        return filters;
    }

    private static double toMel(double hz) {
        return hz < 1000 ? hz * 3 / 200 : 15 + Math.log(hz / 1000) / LOG_STEP;
    }

    private static double toHz(double mel) {
        return mel < 15 ? mel * 200 / 3 : 1000 * Math.exp(LOG_STEP * (mel - 15));
    }
}
