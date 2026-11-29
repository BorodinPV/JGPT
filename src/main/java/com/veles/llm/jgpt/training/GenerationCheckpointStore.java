package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.util.LogFmt;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.channels.FileChannel;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Согласованные поколения чекпоинтов: {@code <checkpointDir>/gen/<name>.g<seq>/} содержит {@code checkpoint.bin}
 * (v5), {@code model.bin}, {@code tokenizer.bin} и {@code manifest.json}.
 *
 * <p>Инварианты (фаза A — синхронная запись на потоке обучения, одна точка снимка):
 * <ul>
 *   <li>все файлы поколения пишутся из одного снимка состояния, затем fsync;</li>
 *   <li>манифест публикуется последним; каталог поколения появляется атомарным rename из {@code .pending-*};</li>
 *   <li>resume читает поколения напрямую, проверяет размеры и SHA-256 и при повреждении выбирает предыдущее
 *       согласованное поколение;</li>
 *   <li>плоские {@code checkpoint_<name>.bin} / {@code model_<name>.bin} / {@code tokenizer_<name>.bin} — только
 *       hardlink-shim для старых инструментов (GUI, чат, скрипты, {@link BookCheckpointPaths}); новый resume их
 *       не использует. Hardlink не создаёт второй независимо обновляемой копии.</li>
 * </ul>
 *
 * <p><b>Инвариант shim:</b> потребители только ЧИТАют плоские файлы. Запись в hardlink (открытие на запись,
 * truncate) изменила бы само «неизменяемое» поколение — все писатели обязаны писать во временный файл и делать
 * rename (замена ссылки), а не открывать shim на запись. Две плоские ссылки ({@code checkpoint_} и {@code model_})
 * обновляются раздельно, поэтому старые потребители в окне обновления могут видеть рассогласованную пару; новый
 * resume от этого защищён — при наличии поколений он никогда не уходит к плоским файлам
 * ({@link #hasPublishedGenerations(Path)}).
 *
 * <p>Legacy-плоские чекпоинты (без {@code gen/}) остаются читаемыми через fallback в
 * {@link com.veles.llm.jgpt.app.AllBooksTrain}.
 */
public final class GenerationCheckpointStore {

    private static final Logger log = LoggerFactory.getLogger(GenerationCheckpointStore.class);

    static final String GEN_DIR = "gen";
    static final String MANIFEST_FILE = "manifest.json";
    static final String CHECKPOINT_FILE = "checkpoint.bin";
    static final String MODEL_FILE = "model.bin";
    static final String TOKENIZER_FILE = "tokenizer.bin";

    private static final String PENDING_PREFIX = ".pending-";
    private static final Pattern GEN_NAME = Pattern.compile("^(.+)\\.g(\\d+)$");
    private static volatile boolean shimWarned;

    private GenerationCheckpointStore() {}

    /** Снимок одного завершённого шага: писатели файлов поколения (байты форматов не меняются). */
    record Spec(
            String name,
            int globalStep,
            int epochIndex,
            int seqIndex,
            float bestLoss,
            Map<String, LlmTrainerCheckpointIo.IoWriter> files,
            String evalSampling,
            String evalValIdentity) {
        Spec(
                String name,
                int globalStep,
                int epochIndex,
                int seqIndex,
                float bestLoss,
                Map<String, LlmTrainerCheckpointIo.IoWriter> files) {
            this(name, globalStep, epochIndex, seqIndex, bestLoss, files, null, null);
        }
    }

    /** Целостное поколение, выбранное для resume. Публичный фасад без утечки внутреннего манифеста. */
    public static final class Generation {
        private final Path dir;
        private final GenerationManifest manifest;

        Generation(Path dir, GenerationManifest manifest) {
            this.dir = dir;
            this.manifest = manifest;
        }

        public Path dir() {
            return dir;
        }

        public Path checkpointFile() {
            return dir.resolve(CHECKPOINT_FILE);
        }

        public Path modelFile() {
            return dir.resolve(MODEL_FILE);
        }

        public Path tokenizerFile() {
            return dir.resolve(TOKENIZER_FILE);
        }

        public int globalStep() {
            return manifest.globalStep;
        }

        public String name() {
            return manifest.name;
        }

        /** Описание eval, которым получен bestLoss поколения (null — неизвестно, legacy). */
        public String evalSampling() {
            return manifest.evalSampling;
        }

        public String evalValIdentity() {
            return manifest.evalValIdentity;
        }

        GenerationManifest manifest() {
            return manifest;
        }
    }

    /**
     * Публикует поколение: запись файлов → fsync → манифест последним → атомарный rename каталога → hardlink-shim.
     * Вызывается на потоке обучения после завершённого шага (обновления приостановлены на время снимка).
     */
    static Path publish(Path checkpointDir, Spec spec) throws IOException {
        Path genRoot = checkpointDir.resolve(GEN_DIR);
        Files.createDirectories(genRoot);
        cleanStalePending(genRoot);
        int seq = nextSequence(genRoot);
        Path pending = genRoot.resolve(PENDING_PREFIX + UUID.randomUUID());
        Files.createDirectories(pending);
        try {
            Map<String, GenerationManifest.FileEntry> entries = new LinkedHashMap<>();
            for (Map.Entry<String, LlmTrainerCheckpointIo.IoWriter> e : spec.files().entrySet()) {
                Path f = pending.resolve(e.getKey());
                durableWrite(f, e.getValue());
                entries.put(e.getKey(), new GenerationManifest.FileEntry(Files.size(f), sha256Hex(f)));
            }
            GenerationManifest manifest =
                    new GenerationManifest(
                            spec.name(),
                            spec.globalStep(),
                            spec.epochIndex(),
                            spec.seqIndex(),
                            spec.bestLoss(),
                            System.currentTimeMillis(),
                            entries,
                            spec.evalSampling(),
                            spec.evalValIdentity());
            Path manifestTmp = pending.resolve(MANIFEST_FILE + ".tmp");
            durableWrite(manifestTmp, out -> out.write(manifest.toJson().getBytes(java.nio.charset.StandardCharsets.UTF_8)));
            atomicMove(manifestTmp, pending.resolve(MANIFEST_FILE));
            fsyncDir(pending);

            Path finalDir = genRoot.resolve(spec.name() + ".g" + String.format(Locale.ROOT, "%06d", seq));
            atomicMove(pending, finalDir);
            fsyncDir(genRoot);

            updateShim(checkpointDir, "checkpoint_" + spec.name() + ".bin", finalDir.resolve(CHECKPOINT_FILE));
            updateShim(checkpointDir, "model_" + spec.name() + ".bin", finalDir.resolve(MODEL_FILE));
            updateShim(checkpointDir, "tokenizer_" + spec.name() + ".bin", finalDir.resolve(TOKENIZER_FILE));
            return finalDir;
        } catch (IOException | RuntimeException e) {
            deleteRecursively(pending);
            throw e;
        }
    }

    /**
     * Выбирает поколение для resume: максимальный {@code globalStep} среди целостных, при равенстве — {@code final}.
     * {@code emergency} — только если других нет. Повреждённые поколения пропускаются с предупреждением.
     */
    public static Optional<Generation> findResume(Path checkpointDir) throws IOException {
        Path genRoot = checkpointDir.resolve(GEN_DIR);
        if (!Files.isDirectory(genRoot)) {
            return Optional.empty();
        }
        List<Generation> valid = new ArrayList<>();
        Generation emergency = null;
        try (Stream<Path> s = Files.list(genRoot)) {
            for (Path dir : s.filter(Files::isDirectory).toList()) {
                String dn = dir.getFileName().toString();
                if (dn.startsWith(PENDING_PREFIX) || !GEN_NAME.matcher(dn).matches()) {
                    continue;
                }
                GenerationManifest m;
                try {
                    m = GenerationManifest.read(dir.resolve(MANIFEST_FILE));
                } catch (IOException | RuntimeException e) {
                    log.warn("{} поколение без читаемого манифеста пропущено: {} ({})",
                            LogFmt.badge("CKPT"), dn, e.toString());
                    continue;
                }
                Generation g = new Generation(dir, m);
                if (!verify(g)) {
                    log.warn("{} поколение повреждено (размер/SHA-256) пропущено: {}", LogFmt.badge("CKPT"), dn);
                    continue;
                }
                if ("emergency".equals(m.name)) {
                    if (emergency == null || m.globalStep > emergency.manifest().globalStep) {
                        emergency = g;
                    }
                } else {
                    valid.add(g);
                }
            }
        }
        if (valid.isEmpty()) {
            if (emergency != null) {
                log.warn("{} resume только из emergency-поколения (других целостных нет)", LogFmt.badge("CKPT"));
                return Optional.of(emergency);
            }
            return Optional.empty();
        }
        valid.sort(
                Comparator.comparingInt((Generation g) -> g.manifest().globalStep)
                        .reversed()
                        .thenComparingInt(g -> namePriority(g.manifest().name))
                        .thenComparing(Comparator.comparingLong((Generation g) -> g.manifest().createdMs).reversed()));
        Generation best = valid.get(0);
        if (valid.size() > 1) {
            log.info("{} resume: поколение {} (globalStep={}) из {} целостных",
                    LogFmt.badge("CKPT"), best.dir().getFileName(), best.manifest().globalStep, valid.size());
        }
        return Optional.of(best);
    }

    /** Проверка целостности: все файлы манифеста на месте, размер и SHA-256 совпадают. */
    static boolean verify(Generation g) {
        try {
            for (Map.Entry<String, GenerationManifest.FileEntry> e : g.manifest().files.entrySet()) {
                Path f = g.dir().resolve(e.getKey());
                if (!Files.isRegularFile(f) || Files.size(f) != e.getValue().size()) {
                    return false;
                }
                if (!sha256Hex(f).equalsIgnoreCase(e.getValue().sha256())) {
                    return false;
                }
            }
            return true;
        } catch (IOException | RuntimeException _) {
            return false;
        }
    }

    /**
     * Ограниченная история поколений. step_/epoch_ — последние N по номеру (удаляются каталог и их уникальный
     * shim). best/final — последние N по времени (общий shim всегда указывает на новейшее поколение, поэтому
     * удаляется только каталог старого поколения, shim не трогается). emergency не прунится. Предыдущая целая
     * пара сохраняется для отката (N≥2 по умолчанию).
     */
    public static void pruneGenerations(Path checkpointDir, int keepStep, int keepEpoch) throws IOException {
        Path genRoot = checkpointDir.resolve(GEN_DIR);
        if (!Files.isDirectory(genRoot)) {
            return;
        }
        List<Generation> step = new ArrayList<>();
        List<Generation> epoch = new ArrayList<>();
        List<Generation> best = new ArrayList<>();
        List<Generation> fin = new ArrayList<>();
        try (Stream<Path> s = Files.list(genRoot)) {
            for (Path dir : s.filter(Files::isDirectory).toList()) {
                String dn = dir.getFileName().toString();
                if (dn.startsWith(PENDING_PREFIX)) {
                    continue;
                }
                GenerationManifest m;
                try {
                    m = GenerationManifest.read(dir.resolve(MANIFEST_FILE));
                } catch (IOException | RuntimeException _) {
                    continue;
                }
                if (m.name.startsWith("step_")) {
                    step.add(new Generation(dir, m));
                } else if (m.name.startsWith("epoch_")) {
                    epoch.add(new Generation(dir, m));
                } else if ("best".equals(m.name)) {
                    best.add(new Generation(dir, m));
                } else if ("final".equals(m.name)) {
                    fin.add(new Generation(dir, m));
                }
            }
        }
        pruneNumbered(checkpointDir, step, keepStep);
        pruneNumbered(checkpointDir, epoch, keepEpoch);
        pruneSharedName(best, keepBestSnapshots());
        pruneSharedName(fin, keepFinalSnapshots());
    }

    /**
     * Есть ли опубликованные поколения (каталоги gen/&lt;name&gt;.g&lt;seq&gt;, независимо от целостности).
     * Resume использует это, чтобы НИКОГДА не откатываться к плоским файлам, когда поколения уже есть:
     * плоская пара обновляется двумя раздельными ссылками и может быть рассогласована.
     */
    public static boolean hasPublishedGenerations(Path checkpointDir) throws IOException {
        Path genRoot = checkpointDir.resolve(GEN_DIR);
        if (!Files.isDirectory(genRoot)) {
            return false;
        }
        try (Stream<Path> s = Files.list(genRoot)) {
            return s.anyMatch(
                    p -> Files.isDirectory(p) && GEN_NAME.matcher(p.getFileName().toString()).matches());
        }
    }

    static int keepBestSnapshots() {
        return readNonNegativeIntEnv("JGPT_CKPT_KEEP_BEST_SNAPSHOTS", 2);
    }

    static int keepFinalSnapshots() {
        return readNonNegativeIntEnv("JGPT_CKPT_KEEP_FINAL_SNAPSHOTS", 2);
    }

    private static int readNonNegativeIntEnv(String name, int defaultValue) {
        String e = System.getenv(name);
        if (e == null || e.isBlank()) {
            return defaultValue;
        }
        try {
            return Math.max(0, Integer.parseInt(e.trim()));
        } catch (NumberFormatException _) {
            return defaultValue;
        }
    }

    /** best/final: общий shim указывает на новейшее поколение — удаляем только каталоги старых, shim не трогаем. */
    private static void pruneSharedName(List<Generation> gens, int keepLast) throws IOException {
        if (keepLast <= 0 || gens.size() <= keepLast) {
            return;
        }
        gens.sort(Comparator.comparingLong(g -> g.manifest().createdMs));
        int deleted = 0;
        for (int i = 0; i < gens.size() - keepLast; i++) {
            deleteRecursively(gens.get(i).dir());
            deleted++;
        }
        if (deleted > 0) {
            log.info("{} удалено старых поколений best/final: {} (оставлено последних {})",
                    LogFmt.badge("CKPT"), deleted, keepLast);
        }
    }

    private static void pruneNumbered(Path checkpointDir, List<Generation> gens, int keepLast) throws IOException {
        if (keepLast <= 0 || gens.size() <= keepLast) {
            return;
        }
        gens.sort(Comparator.comparingLong(g -> numberedSuffix(g.manifest().name)));
        int deleted = 0;
        for (int i = 0; i < gens.size() - keepLast; i++) {
            Generation g = gens.get(i);
            deleteRecursively(g.dir());
            for (String stem : List.of("checkpoint_", "model_", "tokenizer_")) {
                Files.deleteIfExists(checkpointDir.resolve(stem + g.manifest().name + ".bin"));
            }
            deleted++;
        }
        if (deleted > 0) {
            log.info("{} удалено устаревших поколений: {} (оставлено последних {})",
                    LogFmt.badge("CKPT"), deleted, keepLast);
        }
    }

    static void cleanStalePending(Path genRoot) throws IOException {
        if (!Files.isDirectory(genRoot)) {
            return;
        }
        try (Stream<Path> s = Files.list(genRoot)) {
            for (Path p : s.filter(x -> x.getFileName().toString().startsWith(PENDING_PREFIX)).toList()) {
                deleteRecursively(p);
            }
        }
    }

    private static long numberedSuffix(String name) {
        int us = name.lastIndexOf('_');
        if (us < 0 || us == name.length() - 1) {
            return -1;
        }
        try {
            return Long.parseLong(name.substring(us + 1));
        } catch (NumberFormatException _) {
            return -1;
        }
    }

    private static int namePriority(String name) {
        return switch (name) {
            case "final" -> 0;
            case "best" -> 1;
            default -> {
                if (name.startsWith("epoch_")) {
                    yield 2;
                }
                yield 3;
            }
        };
    }

    private static int nextSequence(Path genRoot) throws IOException {
        int max = 0;
        try (Stream<Path> s = Files.list(genRoot)) {
            for (Path p : s.toList()) {
                Matcher m = GEN_NAME.matcher(p.getFileName().toString());
                if (m.matches()) {
                    try {
                        max = Math.max(max, Integer.parseInt(m.group(2)));
                    } catch (NumberFormatException _) {
                        // ignore
                    }
                }
            }
        }
        return max + 1;
    }

    private static void durableWrite(Path target, LlmTrainerCheckpointIo.IoWriter writer) throws IOException {
        try (FileOutputStream fos = new FileOutputStream(target.toFile());
                BufferedOutputStream bos = new BufferedOutputStream(fos, 1 << 20);
                DataOutputStream out = new DataOutputStream(bos)) {
            writer.write(out);
            out.flush();
            bos.flush();
            fos.getFD().sync();
        }
    }

    private static void atomicMove(Path from, Path to) throws IOException {
        try {
            Files.move(from, to, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException _) {
            Files.move(from, to);
        }
    }

    private static void fsyncDir(Path dir) {
        try (FileChannel ch = FileChannel.open(dir, StandardOpenOption.READ)) {
            ch.force(true);
        } catch (IOException | UnsupportedOperationException _) {
            // Windows: fsync каталога не поддерживается; durability файлов обеспечена getFD().sync().
        }
    }

    private static void updateShim(Path checkpointDir, String flatName, Path target) {
        Path link = checkpointDir.resolve(flatName);
        try {
            Files.deleteIfExists(link);
            Files.createLink(link, target);
        } catch (IOException | UnsupportedOperationException e) {
            if (!shimWarned) {
                shimWarned = true;
                log.warn("{} hardlink-shim недоступен ({}): старые инструменты не увидят {}; новый resume читает gen/ напрямую",
                        LogFmt.badge("CKPT"), e.toString(), flatName);
            }
        }
    }

    private static String sha256Hex(Path file) throws IOException {
        MessageDigest md;
        try {
            md = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IOException("SHA-256 недоступен", e);
        }
        byte[] buf = new byte[1 << 20];
        try (InputStream in = Files.newInputStream(file)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                md.update(buf, 0, n);
            }
        }
        return HexFormat.of().formatHex(md.digest());
    }

    private static void deleteRecursively(Path root) throws IOException {
        if (!Files.exists(root)) {
            return;
        }
        Files.walkFileTree(
                root,
                new SimpleFileVisitor<>() {
                    @Override
                    public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) throws IOException {
                        Files.deleteIfExists(file);
                        return FileVisitResult.CONTINUE;
                    }

                    @Override
                    public FileVisitResult postVisitDirectory(Path dir, IOException exc) throws IOException {
                        Files.deleteIfExists(dir);
                        return FileVisitResult.CONTINUE;
                    }
                });
    }
}
