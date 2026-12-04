package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/** Offline acoustic and rendered-audio comparison for two scratch TTS runs. */
public final class CompareAcoustic {
    private static final String[] PHRASES = {
        "Таким образом, это вторая старейшая организация такого рода после Менсы.",
        "Над рекой медленно поднимался утренний туман.",
        "В каком направлении двигаться дальше?",
        "Сначала проверьте запись, а затем сохраните результат."
    };

    public static void main(String[] args) throws IOException {
        if (args.length != 3) throw new IllegalArgumentException("RUN_A RUN_B NEW_OUTPUT_DIR");
        Path a = Path.of(args[0]);
        Path b = Path.of(args[1]);
        Path output = Path.of(args[2]);
        for (String file : new String[]{"initial.bin", "train.bin", "holdout.bin", "duration-table.bin"}) {
            Path left = a.resolve(file);
            Path right = b.resolve(file);
            if (!Files.isSameFile(left, right) && Files.mismatch(left, right) != -1) {
                throw new IOException("Training inputs differ: " + file);
            }
        }
        String checkpoint = Files.readString(a.resolve("best.txt")).strip();
        if (!checkpoint.equals(Files.readString(b.resolve("best.txt")).strip())) {
            throw new IOException("Best checkpoints come from different epochs");
        }
        Files.createDirectory(output);
        System.out.println("Checkpoint: " + checkpoint);
        compareHoldout(a.resolve(checkpoint), b.resolve(checkpoint), a.resolve("holdout.bin"));
        for (int i = 0; i < PHRASES.length; i++) {
            Path first = output.resolve("phrase-" + (i + 1) + "-a.wav");
            Path second = output.resolve("phrase-" + (i + 1) + "-b.wav");
            ScratchSpeech.main(new String[]{"speak", a.toString(), first.toString(), PHRASES[i]});
            ScratchSpeech.main(new String[]{"speak", b.toString(), second.toString(), PHRASES[i]});
            compareWave(first, second, PHRASES[i]);
        }
    }

    private static void compareHoldout(Path first, Path second, Path holdout) throws IOException {
        var cpu = new AcousticPredictor(first);
        var gpu = new AcousticPredictor(second);
        try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(holdout)))) {
            if (in.readInt() != PrepareAcousticDataset.MAGIC) throw new IllegalStateException("Prepared data header mismatch");
            int records = in.readInt();
            long cells = 0;
            double cpuError = 0, gpuError = 0, difference = 0, worst = 0;
            for (int record = 0; record < records; record++) {
                int symbols = in.readInt();
                int[] ids = new int[symbols];
                int[] durations = new int[symbols];
                for (int i = 0; i < symbols; i++) ids[i] = in.readInt();
                for (int i = 0; i < symbols; i++) durations[i] = in.readInt();
                float[][] a = cpu.mel(ids, durations);
                float[][] b = gpu.mel(ids, durations);
                for (int time = 0; time < a.length; time++) {
                    for (int bin = 0; bin < a[time].length; bin++) {
                        float target = in.readFloat();
                        double delta = Math.abs((double) a[time][bin] - b[time][bin]);
                        cpuError += Math.abs((double) a[time][bin] - target);
                        gpuError += Math.abs((double) b[time][bin] - target);
                        difference += delta;
                        worst = Math.max(worst, delta);
                        cells++;
                    }
                }
            }
            if (in.read() != -1) throw new IllegalStateException("Extra records in holdout");
            System.out.printf(Locale.ROOT,
                    "records=%d cells=%d A L1=%.9f B L1=%.9f mean |delta mel|=%.9g max |delta mel|=%.9g%n",
                    records, cells, cpuError / cells, gpuError / cells, difference / cells, worst);
        }
    }
    private static void compareWave(Path first, Path second, String text) throws IOException {
        // ScratchSpeech writes a fixed 44-byte PCM16 RIFF header.
        byte[] left = Files.readAllBytes(first);
        byte[] right = Files.readAllBytes(second);
        if (left.length <= 44 || left.length != right.length || (left.length & 1) != 0
                || !java.util.Arrays.equals(left, 0, 44, right, 0, 44)) {
            throw new IOException("Incompatible WAV files: " + first + " and " + second);
        }
        var a = ByteBuffer.wrap(left).order(ByteOrder.LITTLE_ENDIAN).position(44);
        var b = ByteBuffer.wrap(right).order(ByteOrder.LITTLE_ENDIAN).position(44);
        int max = 0;
        long signal = 0;
        long difference = 0;
        while (a.hasRemaining()) {
            int value = a.getShort();
            int delta = value - b.getShort();
            max = Math.max(max, Math.abs(delta));
            signal += (long) value * value;
            difference += (long) delta * delta;
        }
        if (signal == 0) throw new IOException("Silent reference WAV: " + first);
        double snr = difference == 0 ? Double.POSITIVE_INFINITY : 10 * Math.log10((double) signal / difference);
        System.out.printf(Locale.ROOT, "WAV max PCM16 delta=%d SNR=%.2f dB (%s)%n", max, snr, text);
    }

}
