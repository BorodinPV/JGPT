package com.veles.llm.jgpt.data;

import java.io.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.concurrent.*;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Immutable, content-addressed LM token streams. Document boundaries and packing match loadPackedDocuments. */
public final class PackedTokenCache {
    private static final Logger log = LoggerFactory.getLogger(PackedTokenCache.class);
    private static final ThreadLocal<byte[]> HASH_BUFFER = ThreadLocal.withInitial(() -> new byte[65536]);
    private static final String VERSION = "jgpt-packed-tokens-v1";

    private PackedTokenCache() {}

    public record Prepared(Path train, Path validation, int tokenBytes, long trainTokens, long valTokens,
                           int trainDocs, int valDocs, boolean reused) {}

    public static synchronized Prepared openOrBuild(Path cache, Path corpus, List<Path> files,
            BPETokenizer tokenizer, Path tokenizerFile, int seqLen, int batchSize, double valFraction,
            long seed) throws IOException {
        if (seqLen <= 0 || batchSize <= 0 || !Double.isFinite(valFraction)
                || valFraction < 0 || valFraction > 1) {
            throw new IllegalArgumentException("Invalid packing configuration");
        }
        Files.createDirectories(cache);
        String source = corpusHash(corpus, files);
        String config = VERSION + ":" + hashFile(tokenizerFile) + ":" + source + ":"
                + seqLen + ":" + batchSize + ":" + valFraction + ":" + seed;
        String key = HexFormat.of().formatHex(digest().digest(config.getBytes(java.nio.charset.StandardCharsets.UTF_8)));
        Path target = cache.resolve(key);
        try (var lockChannel = FileChannel.open(cache.resolve(key + ".lock"),
                StandardOpenOption.CREATE, StandardOpenOption.WRITE);
                var lock = lockChannel.lock()) {
            String pendingPrefix = ".pending-" + key + "-";
            try (var entries = Files.list(cache)) {
                for (Path stale : entries.filter(p -> p.getFileName().toString().startsWith(pendingPrefix)).toList()) {
                    deleteTree(stale);
                }
            }
            if (Files.isDirectory(target)) {
                try {
                    Prepared ready = read(target, key, true);
                    log.info("[CACHE] reused {} (train={} val={} tokens)", target, ready.trainTokens, ready.valTokens);
                    return ready;
                } catch (IOException | IllegalArgumentException | ArithmeticException e) {
                    log.warn("[CACHE] invalid cache {}, rebuilding: {}", target, e.toString());
                    Files.move(target, cache.resolve(key + ".invalid-" + UUID.randomUUID()));
                }
            }
            Path pending = Files.createTempDirectory(cache, pendingPrefix);
            try {
                build(pending, corpus, files, tokenizer, seqLen, batchSize, valFraction, seed, key, source);
                try {
                    Files.move(pending, target, StandardCopyOption.ATOMIC_MOVE);
                } catch (AtomicMoveNotSupportedException e) {
                    // Manifest and hashes still prevent an incomplete cache from being accepted.
                    Files.move(pending, target);
                }
                Prepared ready = read(target, key, false);
                log.info("[CACHE] built {} (train_docs={} val_docs={} train_tokens={} val_tokens={})",
                        target, ready.trainDocs, ready.valDocs, ready.trainTokens, ready.valTokens);
                return ready;
            } finally {
                if (Files.exists(pending)) deleteTree(pending);
            }
        }
    }

    private static void deleteTree(Path dir) throws IOException {
        try (var paths = Files.walk(dir)) {
            for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(path);
        }
    }

    private record Encoded(int[] tokens, byte[] hash) {}

    private static void build(Path pending, Path corpus, List<Path> files, BPETokenizer tokenizer,
            int seqLen, int batchSize, double fraction, long seed, String key, String source) throws IOException {
        int width = tokenizer.getVocabSize() <= 65536 ? 2 : 4;
        int[] lengths = new int[files.size()];
        int count = 0;
        MessageDigest encodedSource = digest();
        Path spool = pending.resolve("documents.tmp");
        int threads = Math.max(1, Math.min(16, Runtime.getRuntime().availableProcessors() - 1));
        var futures = new ArrayDeque<Future<Encoded>>(threads);
        int submitted = 0;
        int completed = 0;
        byte[] buffer = new byte[65536];
        try (var pool = Executors.newFixedThreadPool(threads);
                var out = new BufferedOutputStream(Files.newOutputStream(spool), 1024 * 1024)) {
            while (submitted < files.size() || !futures.isEmpty()) {
                while (submitted < files.size() && futures.size() < threads) {
                    Path file = files.get(submitted++);
                    futures.addLast(pool.submit(() -> {
                        byte[] bytes = Files.readAllBytes(file);
                        return new Encoded(tokenizer.encode(new String(bytes,
                                java.nio.charset.StandardCharsets.UTF_8), true), digest().digest(bytes));
                    }));
                }
                Encoded doc;
                try {
                    doc = futures.removeFirst().get();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted encoding corpus", e);
                } catch (ExecutionException e) {
                    throw new IOException("Cannot encode corpus", e.getCause());
                }
                int fileIndex = completed++;
                addDocumentHash(encodedSource, corpus, files.get(fileIndex), doc.hash);
                if (doc.tokens.length > 2) {
                    lengths[count++] = doc.tokens.length;
                    writeTokens(out, buffer, doc.tokens, width, tokenizer.getVocabSize());
                }
                if ((fileIndex + 1) % 100_000 == 0 || fileIndex + 1 == files.size()) {
                    log.info("[CACHE] encoded {} / {} documents", fileIndex + 1, files.size());
                }
            }
        }
        if (!source.equals(HexFormat.of().formatHex(encodedSource.digest()))) {
            throw new IOException("Corpus changed while building token cache");
        }
        if (count == 0) throw new IOException("No nonempty documents in corpus");
        boolean[] validation = validationDocuments(lengths, count, fraction, seed, seqLen, batchSize);
        long trainTokens = 0, valTokens = 0;
        int valDocs = 0;
        Path train = pending.resolve("train.bin");
        Path val = pending.resolve("val.bin");
        try (var in = new BufferedInputStream(Files.newInputStream(spool), 1024 * 1024);
                var trainOut = new BufferedOutputStream(Files.newOutputStream(train), 1024 * 1024);
                var valOut = new BufferedOutputStream(Files.newOutputStream(val), 1024 * 1024)) {
            for (int i = 0; i < count; i++) {
                OutputStream out = validation[i] ? valOut : trainOut;
                long remaining = (long) lengths[i] * width;
                while (remaining > 0) {
                    int n = in.read(buffer, 0, (int) Math.min(buffer.length, remaining));
                    if (n < 0) throw new EOFException("Incomplete token spool");
                    out.write(buffer, 0, n);
                    remaining -= n;
                }
                if (validation[i]) {
                    valTokens += lengths[i];
                    valDocs++;
                } else {
                    trainTokens += lengths[i];
                }
            }
        }
        Files.delete(spool);
        var properties = new Properties();
        properties.setProperty("key", key);
        properties.setProperty("tokenBytes", Integer.toString(width));
        properties.setProperty("trainTokens", Long.toString(trainTokens));
        properties.setProperty("valTokens", Long.toString(valTokens));
        properties.setProperty("trainDocs", Integer.toString(count - valDocs));
        properties.setProperty("valDocs", Integer.toString(valDocs));
        properties.setProperty("trainHash", hashFile(train));
        properties.setProperty("valHash", hashFile(val));
        for (Path path : List.of(train, val)) {
            try (var channel = FileChannel.open(path, StandardOpenOption.WRITE)) { channel.force(true); }
        }
        try (var out = new FileOutputStream(pending.resolve("manifest.properties").toFile())) {
            properties.store(out, VERSION);
            out.getFD().sync();
        }
    }

    private static boolean[] validationDocuments(int[] lengths, int count, double fraction, long seed,
            int seqLen, int batchSize) {
        boolean[] validation = new boolean[count];
        if (fraction > 0 && count >= 2) {
            int[] order = new int[count];
            for (int i = 0; i < count; i++) order[i] = i;
            // Same Fisher-Yates swaps and RNG calls as Collections.shuffle(ArrayList, Random).
            Random random = new Random(seed);
            for (int i = count; i > 1; i--) {
                int j = random.nextInt(i);
                int swap = order[i - 1];
                order[i - 1] = order[j];
                order[j] = swap;
            }
            int n = Math.clamp((int) Math.round(count * fraction), 0, count - 1);
            long tokens = 0;
            for (int i = 0; i < n; i++) {
                validation[order[i]] = true;
                tokens += lengths[order[i]];
            }
            if (tokens < (long) batchSize * seqLen + 1) Arrays.fill(validation, false);
        }
        return validation;
    }

    private static void writeTokens(OutputStream out, byte[] buffer, int[] tokens, int width, int vocab)
            throws IOException {
        int position = 0;
        for (int token : tokens) {
            if (token < 0 || token >= vocab) throw new IOException("Invalid token ID: " + token);
            if (position + width > buffer.length) {
                out.write(buffer, 0, position);
                position = 0;
            }
            if (width == 4) {
                buffer[position++] = (byte) (token >>> 24);
                buffer[position++] = (byte) (token >>> 16);
            }
            buffer[position++] = (byte) (token >>> 8);
            buffer[position++] = (byte) token;
        }
        out.write(buffer, 0, position);
    }

    private static Prepared read(Path dir, String key, boolean reused) throws IOException {
        var p = new Properties();
        try (var in = Files.newInputStream(dir.resolve("manifest.properties"))) { p.load(in); }
        if (!key.equals(p.getProperty("key"))) throw new IOException("Wrong cache identity");
        int width = Integer.parseInt(p.getProperty("tokenBytes"));
        long trainTokens = Long.parseLong(p.getProperty("trainTokens"));
        long valTokens = Long.parseLong(p.getProperty("valTokens"));
        int trainDocs = Integer.parseInt(p.getProperty("trainDocs"));
        int valDocs = Integer.parseInt(p.getProperty("valDocs"));
        if ((width != 2 && width != 4) || trainTokens < 0 || valTokens < 0 || trainDocs < 0 || valDocs < 0) {
            throw new IOException("Invalid token cache metadata");
        }
        Path train = dir.resolve("train.bin"), val = dir.resolve("val.bin");
        if (Files.size(train) != Math.multiplyExact(trainTokens, width)
                || Files.size(val) != Math.multiplyExact(valTokens, width)
                || !hashFile(train).equals(p.getProperty("trainHash"))
                || !hashFile(val).equals(p.getProperty("valHash"))) {
            throw new IOException("Token cache checksum/size mismatch");
        }
        return new Prepared(train, val, width, trainTokens, valTokens, trainDocs, valDocs, reused);
    }

    private static String corpusHash(Path corpus, List<Path> files) throws IOException {
        MessageDigest digest = digest();
        int i = 0;
        for (Path file : files) {
            addDocumentHash(digest, corpus, file, HexFormat.of().parseHex(hashFile(file)));
            if (++i % 100_000 == 0 || i == files.size()) log.info("[CACHE] verified source {} / {}", i, files.size());
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static void addDocumentHash(MessageDigest digest, Path corpus, Path file, byte[] hash) {
        digest.update(corpus.toAbsolutePath().normalize().relativize(file.toAbsolutePath().normalize())
                .toString().replace('\\', '/').getBytes(java.nio.charset.StandardCharsets.UTF_8));
        digest.update((byte) 0);
        digest.update(hash);
    }

    private static String hashFile(Path path) throws IOException {
        MessageDigest hash = digest();
        byte[] buffer = HASH_BUFFER.get();
        try (var in = Files.newInputStream(path)) {
            int n;
            while ((n = in.read(buffer)) != -1) hash.update(buffer, 0, n);
        }
        return HexFormat.of().formatHex(hash.digest());
    }

    private static MessageDigest digest() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
}
