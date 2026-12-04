package com.veles.llm.jgpt.tts;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAGIC;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAX_FRAMES;
import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MELS;

/** Train the acoustic model on pre-aligned frame-major mel data. */
public final class TrainAcoustic {
    private TrainAcoustic() {
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 5) {
            throw new IllegalArgumentException(
                    "Usage: TrainAcoustic INITIAL.bin DATASET.bin OUTPUT.bin EPOCHS LEARNING_RATE");
        }
        var model = new AcousticPredictor(Path.of(args[0]));
        Path dataset = Path.of(args[1]);
        Path output = Path.of(args[2]);
        int epochs = Integer.parseInt(args[3]);
        float learningRate = Float.parseFloat(args[4]);
        if (epochs < 1 || Files.exists(output)) {
            throw new IllegalArgumentException("Expected positive epochs and a new checkpoint path");
        }
        for (int epoch = 0; epoch < epochs; epoch++) {
            double loss = 0;
            double detail = 0;
            double objective = 0;
            try (var stream = new DataInputStream(new BufferedInputStream(Files.newInputStream(dataset)))) {
                if (stream.readInt() != MAGIC) throw new IOException("Invalid JGPT TTS dataset header");
                int entries = stream.readInt();
                if (entries < 1) throw new IOException("Empty JGPT TTS dataset");
                for (int sample = 0; sample < entries; sample++) {
                    int count = stream.readInt();
                    if (count < 1 || count > MAX_FRAMES) throw new IOException("Invalid symbol count");
                    int[] ids = new int[count];
                    int[] spans = new int[count];
                    for (int i = 0; i < count; i++) ids[i] = stream.readInt();
                    int frames = 0;
                    for (int i = 0; i < count; i++) {
                        int span = stream.readInt();
                        if (span < 1 || span > MAX_FRAMES - frames) {
                            throw new IOException("Invalid acoustic frame count");
                        }
                        frames += span;
                        spans[i] = span;
                    }
                    float[][] target = new float[frames][];
                    for (int i = 0; i < frames; i++) target[i] = DurationPredictor.read(stream, MELS);
                    var metrics = model.trainStepWithMetrics(ids, spans, target, learningRate);
                    loss += metrics.melL1();
                    detail += metrics.boundaryDetailL1();
                    objective += metrics.objective();
                }
                if (stream.read() != -1) throw new IOException("Unexpected trailing JGPT TTS dataset data");
                System.out.printf(Locale.ROOT, "epoch %d/%d, examples %d, mean mel L1 %.8f, boundary detail L1 %.8f, objective %.8f%n",
                        epoch + 1, epochs, entries, loss / entries, detail / entries, objective / entries);
            }
        }
        model.save(output);
    }
}
