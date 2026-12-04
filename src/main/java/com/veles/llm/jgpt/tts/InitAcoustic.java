package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAGIC;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAX_FRAMES;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MELS;

/** Initializes acoustic parameters from a seed, using only training data for mel statistics. */
public final class InitAcoustic {
    private InitAcoustic() {}

    public static void main(String[] args) throws IOException {
        if (args.length != 4) {
            throw new IllegalArgumentException("Usage: InitAcoustic SHAPE.bin DATASET.bin OUTPUT.bin SEED");
        }
        int symbols;
        int width;
        try (var shape = new DataInputStream(Files.newInputStream(Path.of(args[0])))) {
            if (shape.readInt() != 0x4a474131) throw new IOException("Invalid acoustic model header");
            symbols = shape.readInt();
            width = shape.readInt();
        }
        if (symbols < 2 || symbols > 65536 || (width != 256 && width != 512)) {
            throw new IOException("Unsupported JGPT acoustic dimensions");
        }

        double[] sum = new double[MELS];
        double[] square = new double[MELS];
        long count = 0;
        try (var samples = new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(args[1]))))) {
            if (samples.readInt() != MAGIC) throw new IOException("Invalid JGPT TTS dataset header");
            int entries = samples.readInt();
            if (entries < 1) throw new IOException("Empty JGPT TTS dataset");
            for (int entry = 0; entry < entries; entry++) {
                int phones = samples.readInt();
                if (phones < 1 || phones > MAX_FRAMES) throw new IOException("Invalid symbol count");
                for (int i = 0; i < phones; i++) {
                    int id = samples.readInt();
                    if (id < 0 || id >= symbols) throw new IOException("Out-of-range symbol");
                }
                int frames = 0;
                for (int i = 0; i < phones; i++) {
                    int span = samples.readInt();
                    if (span < 1 || span > MAX_FRAMES - frames) throw new IOException("Invalid duration");
                    frames += span;
                }
                for (int frame = 0; frame < frames; frame++) {
                    for (int bin = 0; bin < MELS; bin++) {
                        double mel = samples.readFloat();
                        if (!Double.isFinite(mel)) throw new IOException("Non-finite training mel");
                        sum[bin] += mel;
                        square[bin] += mel * mel;
                    }
                }
                count += frames;
            }
            if (samples.read() != -1) throw new IOException("Unexpected trailing dataset data");
        }
        float[] mean = new float[MELS];
        float[] scale = new float[MELS];
        for (int bin = 0; bin < MELS; bin++) {
            double average = sum[bin] / count;
            mean[bin] = (float) average;
            scale[bin] = (float) Math.sqrt(Math.max(.0025, square[bin] / count - average * average));
        }
        long seed = Long.parseLong(args[3]);
        AcousticPredictor.randomInitialization(symbols, width, mean, scale, seed).save(Path.of(args[2]));
        System.out.printf("Random acoustic initialization: width %d, symbols %d, seed %d, training mel frames %d%n",
                width, symbols, seed, count);
    }
}
