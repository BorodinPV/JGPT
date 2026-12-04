package com.veles.llm.jgpt.tts;

import ai.onnxruntime.OrtException;
import com.veles.llm.jgpt.data.SftJson;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;

import static com.veles.llm.jgpt.tts.PrepareAcousticDataset.MAGIC;

/** Builds training data from JSONL records with text and PCM WAV paths. */
public final class PrepareRecordedSpeech {
    private PrepareRecordedSpeech() {
    }

    public static void main(String[] args) throws IOException, OrtException {
        if (args.length < 3 || args.length > 4) {
            throw new IllegalArgumentException("Usage: PrepareRecordedSpeech MODEL_DIR RECORDINGS.jsonl OUTPUT.bin [LIMIT]");
        }
        Path model = Path.of(args[0]);
        Path list = Path.of(args[1]).toAbsolutePath();
        Path output = Path.of(args[2]).toAbsolutePath();
        int limit = args.length == 4 ? Integer.parseInt(args[3]) : Integer.MAX_VALUE;
        if (limit < 1 || Files.exists(output)) {
            throw new IllegalArgumentException("Expected a positive limit and a new output file");
        }
        int accepted = 0;
        int rejected = 0;
        Path pending = Files.createTempFile(output.getParent(), ".recorded-speech-", ".tmp");
        try {
            var duration = new DurationPredictor(model.resolve("duration-java.bin"));
            var acoustic = new AcousticPredictor(model.resolve("acoustic-java.bin"));
            try (var frontend = new RussianSpeechFrontend(model);
                 var reader = Files.newBufferedReader(list);
                 var stream = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(pending)))) {
                stream.writeInt(MAGIC);
                stream.writeInt(0);
                String line;
                while (accepted + rejected < limit && (line = reader.readLine()) != null) {
                    if (line.isBlank()) continue;
                    if (!(SftJson.parseDocument(line) instanceof Map<?, ?> row)
                            || !(row.get("text") instanceof String text)
                            || !(row.get("wav") instanceof String wav)) {
                        throw new IOException("Expected text and wav fields in each JSONL row");
                    }
                    if (row.containsKey("split") && !"train".equals(row.get("split"))) continue;
                    Sample sample;
                    try {
                        int[] ids = frontend.encode(text);
                        int[] initial = duration.frames(ids);
                        float[][] recording = recordedMel(list.getParent().resolve(wav));
                        var alignment = AcousticAlignment.transfer(acoustic.mel(ids, initial), initial, recording);
                        sample = new Sample(ids, alignment.durations(), recording);
                        System.out.printf(Locale.ROOT, "%s alignment cost %.4f%n", wav, alignment.cost());
                    } catch (IllegalArgumentException | IOException error) {
                        rejected++;
                        System.err.printf("Skipped %s: %s%n", wav, error.getMessage());
                        continue;
                    }
                    stream.writeInt(sample.ids.length);
                    for (int id : sample.ids) stream.writeInt(id);
                    for (int length : sample.durations) stream.writeInt(length);
                    for (float[] frame : sample.mel) {
                        for (float coefficient : frame) stream.writeFloat(coefficient);
                    }
                    accepted++;
                }
            }
            if (accepted == 0) throw new IOException("No recordings could be aligned");
            try (var header = new RandomAccessFile(pending.toFile(), "rw")) {
                header.seek(Integer.BYTES);
                header.writeInt(accepted);
            }
            Files.move(pending, output);
        } finally {
            Files.deleteIfExists(pending);
        }
        System.out.printf("Prepared %d recordings, skipped %d%n", accepted, rejected);
    }

    static float[][] recordedMel(Path path) throws IOException {
        float[] waveform = MelSpectrogram.readWave(path);
        for (float sample : waveform) {
            if (sample != 0f) return MelSpectrogram.extract(waveform);
        }
        throw new IOException("Recording contains only digital silence");
    }

    private record Sample(int[] ids, int[] durations, float[][] mel) {}
}
