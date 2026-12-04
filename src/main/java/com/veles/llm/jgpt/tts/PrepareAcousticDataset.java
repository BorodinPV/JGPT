package com.veles.llm.jgpt.tts;

import com.veles.llm.jgpt.data.SftJson;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/** Packs aligned NumPy mel features for the Java acoustic trainer. */
public final class PrepareAcousticDataset {
    private static final Pattern TYPE = Pattern.compile("['\"]descr['\"]\\s*:\\s*['\"]([<>]f4)['\"]");
    private static final Pattern ORDER = Pattern.compile("['\"]fortran_order['\"]\\s*:\\s*False\\b");
    private static final Pattern SHAPE = Pattern.compile("['\"]shape['\"]\\s*:\\s*\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,?\\s*\\)");
    static final int MELS = 80;
    static final int MAX_FRAMES = 16384;
    static final int MAGIC = 0x4a475431;

    private PrepareAcousticDataset() {
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 3 || args.length > 4) {
            throw new IllegalArgumentException("Usage: PrepareAcousticDataset MANIFEST.json SYMBOLS.tsv OUTPUT.bin [LIMIT]");
        }
        int limit = args.length == 4 ? Integer.parseInt(args[3]) : Integer.MAX_VALUE;
        int entries = pack(Path.of(args[0]), Path.of(args[1]), Path.of(args[2]), limit);
        System.out.printf("Prepared %d acoustic examples%n", entries);
    }

    public static int pack(Path manifest, Path vocabulary, Path output, int limit) throws IOException {
        if (limit < 1) throw new IllegalArgumentException("Expected a positive example limit");
        if (!(SftJson.parseDocument(Files.readString(manifest)) instanceof List<?> records)) {
            throw new IOException("Expected an acoustic manifest array");
        }
        Map<String, Integer> ids = loadVocabulary(vocabulary);
        Path root = manifest.toAbsolutePath().getParent().toRealPath();
        List<Entry> entries = new ArrayList<>();
        for (Object value : records) {
            if (!(value instanceof Map<?, ?> row)) throw new IOException("Expected an acoustic row object");
            if (!"train".equals(row.get("split"))) continue;
            entries.add(toEntry(row, ids, root));
            if (entries.size() == limit) break;
        }
        if (entries.isEmpty()) throw new IOException("No training examples in " + manifest);
        Path destination = output.toAbsolutePath();
        Path pending = Files.createTempFile(destination.getParent(), ".acoustic-dataset-", ".tmp");
        try {
            try (var stream = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(pending)))) {
                stream.writeInt(MAGIC);
                stream.writeInt(entries.size());
                for (Entry entry : entries) {
                    stream.writeInt(entry.ids.length);
                    for (int id : entry.ids) stream.writeInt(id);
                    for (int span : entry.spans) stream.writeInt(span);
                    if (entry.wave) {
                        float[][] mel = MelSpectrogram.extract(MelSpectrogram.readWave(entry.path));
                        if (mel.length != entry.frames) {
                            throw new IOException("WAV frame count differs from alignment: " + entry.path);
                        }
                        for (float[] frame : mel) {
                            for (float value : frame) stream.writeFloat(value);
                        }
                    } else {
                        writeMel(entry.path, entry.frames, stream);
                    }
                }
            }
            Files.move(pending, destination);
        } finally {
            Files.deleteIfExists(pending);
        }
        return entries.size();
    }

    private static Map<String, Integer> loadVocabulary(Path path) throws IOException {
        var ids = new HashMap<String, Integer>();
        for (String line : Files.readAllLines(path)) {
            String[] fields = line.split("\t", -1);
            if (fields.length != 2 || fields[0].isEmpty()) throw new IOException("Malformed acoustic vocabulary");
            int id = Integer.parseInt(fields[1]);
            if (id < 2 || ids.put(fields[0], id) != null) throw new IOException("Invalid acoustic symbol ID");
        }
        return ids;
    }

    private static Entry toEntry(Map<?, ?> row, Map<String, Integer> vocabulary, Path root) throws IOException {
        if (!(row.get("phones") instanceof List<?> symbols) || !(row.get("durations") instanceof List<?> durations)
                || symbols.isEmpty() || symbols.size() != durations.size()
                || symbols.size() > MAX_FRAMES) {
            throw new IOException("Invalid acoustic alignment: " + row.get("id"));
        }
        int[] ids = new int[symbols.size()];
        int[] spans = new int[ids.length];
        int frames = 0;
        for (int i = 0; i < ids.length; i++) {
            Integer id = vocabulary.get(symbols.get(i));
            int span = Integer.parseInt(String.valueOf(durations.get(i)));
            if (id == null || span < 1 || span > MAX_FRAMES - frames) {
                throw new IOException("Unknown symbol or invalid duration: " + row.get("id"));
            }
            ids[i] = id;
            spans[i] = span;
            frames += span;
        }
        boolean wave = !(row.get("mel") instanceof String);
        Object source = row.get(wave ? "wav" : "mel");
        if (!(source instanceof String name)) {
            throw new IOException("Missing WAV or mel path: " + row.get("id"));
        }
        Path path = root.resolve(name).toRealPath();
        return new Entry(ids, spans, frames, path, wave);
    }

    private static void writeMel(Path path, int frames, DataOutputStream output) throws IOException {
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (input.readInt() != 0x934e554d || input.readUnsignedShort() != 0x5059) {
                throw new IOException("Invalid NumPy signature: " + path);
            }
            int major = input.readUnsignedByte();
            int minor = input.readUnsignedByte();
            if (major < 1 || major > 3 || minor != 0) throw new IOException("Unsupported NumPy header version");
            int length = major == 1 ? Short.toUnsignedInt(Short.reverseBytes(input.readShort()))
                    : Integer.reverseBytes(input.readInt());
            if (length < 1 || length > 65536) throw new IOException("Invalid NumPy header length");
            byte[] metadata = input.readNBytes(length);
            if (metadata.length != length) throw new IOException("Incomplete NumPy header");
            String header = new String(metadata, StandardCharsets.UTF_8);
            var dtype = TYPE.matcher(header);
            var shape = SHAPE.matcher(header);
            if (!dtype.find() || !ORDER.matcher(header).find() || !shape.find()
                    || Integer.parseInt(shape.group(1)) != frames || Integer.parseInt(shape.group(2)) != MELS) {
                throw new IOException("Unexpected NumPy mel shape, type or layout: " + path);
            }
            boolean littleEndian = dtype.group(1).equals("<f4");
            for (int i = 0; i < frames * MELS; i++) {
                int bits = input.readInt();
                if (littleEndian) bits = Integer.reverseBytes(bits);
                if (!Float.isFinite(Float.intBitsToFloat(bits))) {
                    throw new IOException("Non-finite mel coefficient: " + path);
                }
                output.writeInt(bits);
            }
            if (input.read() != -1) throw new IOException("Unexpected trailing mel data: " + path);
        }
    }

    private record Entry(int[] ids, int[] spans, int frames, Path path, boolean wave) {}
}
