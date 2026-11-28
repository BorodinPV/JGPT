package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

/**
 * Фаза B: замер памяти/длительности сохранения на РЕАЛЬНОЙ геометрии 139M (12L-768, vocab 16000, seq 1024).
 * Сравнивает прежний путь (полный CPU-снимок моментов {@code writeMomentBuffers} + ByteBuffer на весь параметр)
 * и потоковый ({@code writeMomentBuffersStreaming} + чанковая запись весов) при одинаковом состоянии процесса.
 * Снимает временной ряд heap/RSS/page cache вокруг записи (ru_maxrss не используется — он за всю жизнь процесса).
 * Проверяет побайтовую идентичность файлов и roundtrip: загрузка весов/Adam/scaler/позиции + одинаковый следующий
 * шаг у исходного и восстановленного тренеров.
 *
 * <p>Запуск: {@code mvn exec:java -Dexec.mainClass=com.veles.llm.jgpt.training.CheckpointSaveBenchmark}
 * (аргументы: [workDir] [batchSize]). Результат — stdout + CSV временных рядов в workDir.
 */
public final class CheckpointSaveBenchmark {

    private static final int VOCAB = 16000;
    private static final int SEQ = 1024;
    private static final int DMODEL = 768;
    private static final int HEADS = 12;
    private static final int LAYERS = 12;
    private static final int DFF = 3072;

    public static void main(String[] args) throws Exception {
        Path work = Path.of(args.length > 0 ? args[0] : "target/ckpt-bench").toAbsolutePath();
        int batch = args.length > 1 ? Integer.parseInt(args[1]) : 2;
        Files.createDirectories(work);
        if (!TensorOpsGPU.isGpuAvailable()) {
            System.out.println("GPU недоступен — бенчмарк пропущен");
            return;
        }
        System.setProperty("jgpt.decoder.gpu.pipeline", "true");
        GpuPendingGradients.cleanupThreadLocal();

        GPTModel model = new GPTModel(VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, true);
        TrainingConfig cfg = cfg(work.resolve("new"), batch);
        LLMTrainer trainer = new LLMTrainer(model, cfg, loader());

        // Один шаг оптимизатора на реальной геометрии — наполняет GPU-моменты Adam.
        DataLoader.Batch b = fixedBatch(VOCAB, batch, SEQ);
        LLMTrainer.TestMicrobatchResult r = trainer.testHarnessForwardCeBackward(b, true);
        if (!trainer.testHarnessClipAndOptimizerStep(r.logits, r.ceLoss, 1f)) {
            throw new IllegalStateException("optimizer step skipped (overflow)");
        }
        // Осмысленные скаляры для проверки roundtrip.
        trainer.globalStep = 5;
        trainer.bestLoss = 2.5f;
        trainer.pendingCheckpointEpochIndex = 0;
        if (trainer.dataLoader.hasMore()) {
            trainer.dataLoader.nextBatch(); // ненулевая позиция данных для проверки roundtrip
        }
        int expectedPos = Math.clamp(trainer.dataLoader.getCurrentIndex(), 0, trainer.dataLoader.numSequences());
        if (trainer.dynamicLossScaler != null) {
            trainer.dynamicLossScaler.restoreState(32768f, 10);
        }
        trainer.optimizer.setStep(5);
        TensorOpsGPU.synchronizeStream();
        model.syncWeightsFromGpu(model.gpuTensorByTrainableParameter());

        Path oldDir = work.resolve("old");
        Files.createDirectories(oldDir);

        System.out.println("=== OLD path (полный снимок моментов + ByteBuffer на параметр) ===");
        System.gc();
        MemSeries oldMem = measure(() -> oldSave(trainer, oldDir), work.resolve("mem_old.csv"));
        // Освобождаем heap от снимка прежнего пути, чтобы база NEW была сопоставима (порядок иначе confound'ит пик).
        System.gc();
        try { Thread.sleep(200); } catch (InterruptedException _) { Thread.currentThread().interrupt(); }
        System.out.println("=== NEW path (потоковые моменты + чанковые веса) ===");
        MemSeries newMem = measure(() -> trainer.saveCheckpoint("bench"), work.resolve("mem_new.csv"));

        Optional<GenerationCheckpointStore.Generation> gen = GenerationCheckpointStore.findResume(work.resolve("new"));
        if (gen.isEmpty()) {
            throw new IllegalStateException("поколение не опубликовано");
        }
        Path newCk = gen.get().checkpointFile();
        Path newModel = gen.get().modelFile();

        boolean ckSame = sha256(oldDir.resolve("checkpoint.bin")).equals(sha256(newCk));
        boolean modelSame = sha256(oldDir.resolve("model.bin")).equals(sha256(newModel));
        System.out.printf(Locale.ROOT, "checkpoint.bin идентичен: %s%nmodel.bin идентичен: %s%n", ckSame, modelSame);

        printSummary("OLD", oldMem);
        printSummary("NEW", newMem);
        System.out.printf(Locale.ROOT,
                "Δ пик heap: %+.1f МиБ, Δ пик RSS: %+.1f МиБ, длительность old/new: %.2f / %.2f с%n",
                (newMem.peakHeap - oldMem.peakHeap) / 1048576.0,
                (newMem.peakRssKb - oldMem.peakRssKb) / 1024.0,
                oldMem.durationMs / 1000.0, newMem.durationMs / 1000.0);

        // Roundtrip на 139M в ОДНОЙ GPU-модели (две полные не помещаются в 10 ГБ): следующий шаг исходного
        // состояния → host-эталон весов → перезагрузка весов/Adam/scaler/позиции из поколения → тот же шаг повторно.
        // Детерминизм: одинаковый батч, замороженный dropout seed, очищенные временные градиенты перед каждым шагом.
        com.veles.llm.jgpt.ops.GpuDropout.configure(0.1f, 0.1f);
        com.veles.llm.jgpt.ops.GpuDropout.freezeStepSeedForTests(0x5EEDL);
        DataLoader.Batch b2 = fixedBatch(VOCAB, batch, SEQ);
        GpuPendingGradients.cleanupThreadLocal();
        LLMTrainer.TestMicrobatchResult ra = trainer.testHarnessForwardCeBackward(b2, true);
        trainer.testHarnessClipAndOptimizerStep(ra.logits, ra.ceLoss, 1f);
        TensorOpsGPU.synchronizeStream();
        model.syncWeightsFromGpu(model.gpuTensorByTrainableParameter());
        float[][] reference = snapshotWeights(model);

        model.loadWeights(newModel.toString());
        trainer.loadCheckpoint(newCk.toString());
        boolean scalarsOk = trainer.globalStep == 5
                && trainer.loadedResumeDataLoaderIndex == expectedPos
                && trainer.bestLoss == 2.5f;
        System.out.println("roundtrip скаляры (step/pos/bestLoss): " + scalarsOk);

        GpuPendingGradients.cleanupThreadLocal();
        LLMTrainer.TestMicrobatchResult rb = trainer.testHarnessForwardCeBackward(b2, true);
        trainer.testHarnessClipAndOptimizerStep(rb.logits, rb.ceLoss, 1f);
        com.veles.llm.jgpt.ops.GpuDropout.unfreezeStepSeedForTests();
        com.veles.llm.jgpt.ops.GpuDropout.configure(0f, 0f);
        TensorOpsGPU.synchronizeStream();
        model.syncWeightsFromGpu(model.gpuTensorByTrainableParameter());
        float diff = maxAbsDiff(reference, model.getParameters());
        System.out.printf(Locale.ROOT, "одинаковый следующий шаг: max|Δвесов| = %.3e (порог 1e-5)%n", diff);

        model.closeGpuResidentWeights();
        GpuPendingGradients.cleanupThreadLocal();

        if (!ckSame || !modelSame || !scalarsOk || diff >= 1e-5f) {
            throw new IllegalStateException("ПРОВЕРКА НЕ ПРОЙДЕНА");
        }
        System.out.println("БЕНЧМАРК: все проверки пройдены");
    }

    /** Прежний путь: полный снимок моментов + ByteBuffer на весь параметр (как до фазы B). */
    private static void oldSave(LLMTrainer t, Path dir) throws IOException {
        TensorOpsGPU.synchronizeStream();
        t.model.syncWeightsFromGpu(t.model.gpuTensorByTrainableParameter());
        // Тот же побочный эффект, что в saveCheckpoint: захват текущей позиции данных для не-epoch имён.
        t.pendingCheckpointDataLoaderIndex = t.dataLoader.getCurrentIndex();
        List<Tensor> params = t.model.getParameters();
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(dir.resolve("checkpoint.bin").toFile()), 1 << 20))) {
            out.writeUTF(LlmTrainerCheckpointIo.CHECKPOINT_FORMAT_V5);
            out.writeInt(t.globalStep);
            out.writeFloat(t.bestLoss);
            out.writeInt(Math.clamp(t.pendingCheckpointEpochIndex, 0, t.config.epochs));
            out.writeInt(Math.clamp(t.pendingCheckpointDataLoaderIndex, 0, t.dataLoader.numSequences()));
            float scale = t.dynamicLossScaler != null ? t.dynamicLossScaler.getScale() : 0f;
            int good = t.dynamicLossScaler != null ? t.dynamicLossScaler.getConsecutiveNonOverflowSteps() : 0;
            out.writeFloat(scale);
            out.writeInt(good);
            t.optimizer.setStep(t.globalStep);
            t.optimizer.writeMomentBuffers(out, params);
        }
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(dir.resolve("model.bin").toFile()), 1 << 20))) {
            out.writeUTF(GPTModel.MODEL_WEIGHTS_FORMAT_V1);
            out.writeInt(params.size());
            for (Tensor p : params) {
                int[] shape = p.getShape();
                out.writeInt(shape.length);
                for (int d : shape) {
                    out.writeInt(d);
                }
                LlmTrainerCheckpointIo.writeFloatArrayBigEndian(out, p.internalBuffer());
            }
        }
    }

    private static MemSeries measure(IoAction action, Path csv) throws Exception {
        MemSampler sampler = new MemSampler(csv);
        Thread th = new Thread(sampler, "mem-sampler");
        th.setDaemon(true);
        long t0 = System.nanoTime();
        th.start();
        try {
            action.run();
        } finally {
            sampler.stop();
            th.join(1000);
        }
        long t1 = System.nanoTime();
        sampler.series.durationMs = (t1 - t0) / 1_000_000;
        sampler.series.finish();
        return sampler.series;
    }

    @FunctionalInterface
    private interface IoAction {
        void run() throws Exception;
    }

    private static final class MemSeries {
        final List<long[]> rows = new ArrayList<>(); // tMs, heapUsed, rssKb, cachedKb
        long startNs;
        long durationMs;
        long peakHeap;
        long peakRssKb;
        long baseHeap;
        long baseRssKb;

        void add(long tMs, long heap, long rssKb, long cachedKb) {
            if (rows.isEmpty()) {
                baseHeap = heap;
                baseRssKb = rssKb;
            }
            rows.add(new long[] {tMs, heap, rssKb, cachedKb});
            peakHeap = Math.max(peakHeap, heap);
            peakRssKb = Math.max(peakRssKb, rssKb);
        }

        void finish() {
            // CSV уже пишется сэмплером; здесь только итог.
        }
    }

    private static final class MemSampler implements Runnable {
        private final MemSeries series = new MemSeries();
        private final Path csv;
        private volatile boolean run = true;

        MemSampler(Path csv) {
            this.csv = csv;
        }

        void stop() {
            run = false;
        }

        @Override
        public void run() {
            series.startNs = System.nanoTime();
            try (java.io.PrintWriter w = new java.io.PrintWriter(Files.newBufferedWriter(csv))) {
                w.println("t_ms,heap_used_bytes,rss_kb,cached_kb");
                while (run) {
                    long tMs = (System.nanoTime() - series.startNs) / 1_000_000;
                    long heap = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed();
                    long rss = readProcKb("/proc/self/status", "VmRSS:");
                    long cached = readProcKb("/proc/meminfo", "Cached:");
                    series.add(tMs, heap, rss, cached);
                    w.printf(Locale.ROOT, "%d,%d,%d,%d%n", tMs, heap, rss, cached);
                    Thread.sleep(20);
                }
            } catch (InterruptedException _) {
                Thread.currentThread().interrupt();
            } catch (IOException e) {
                System.err.println("mem sampler: " + e);
            }
        }
    }

    private static long readProcKb(String file, String key) {
        try {
            for (String line : Files.readAllLines(Path.of(file))) {
                if (line.startsWith(key)) {
                    String[] parts = line.trim().split("\\s+");
                    return Long.parseLong(parts[1]);
                }
            }
        } catch (IOException | RuntimeException _) {
            // ignore
        }
        return 0;
    }

    private static void printSummary(String tag, MemSeries s) {
        System.out.printf(Locale.ROOT,
                "%s: длительность %.2f с, пик heap %.1f МиБ (база %.1f, Δ %+.1f), пик RSS %.1f МиБ (база %.1f, Δ %+.1f), точек %d%n",
                tag, s.durationMs / 1000.0,
                s.peakHeap / 1048576.0, s.baseHeap / 1048576.0, (s.peakHeap - s.baseHeap) / 1048576.0,
                s.peakRssKb / 1024.0, s.baseRssKb / 1024.0, (s.peakRssKb - s.baseRssKb) / 1024.0,
                s.rows.size());
    }

    private static String sha256(Path f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[1 << 20];
        try (java.io.InputStream in = Files.newInputStream(f)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                md.update(buf, 0, n);
            }
        }
        return HexFormat.of().formatHex(md.digest());
    }

    private static float[][] snapshotWeights(GPTModel m) {
        List<Tensor> ps = m.getParameters();
        float[][] out = new float[ps.size()][];
        for (int i = 0; i < ps.size(); i++) {
            out[i] = ps.get(i).internalBuffer().clone();
        }
        return out;
    }

    private static float maxAbsDiff(float[][] ref, List<Tensor> ps) {
        float m = 0f;
        for (int i = 0; i < ref.length; i++) {
            float[] x = ps.get(i).internalBuffer();
            for (int j = 0; j < x.length; j++) {
                m = Math.max(m, Math.abs(ref[i][j] - x[j]));
            }
        }
        return m;
    }

    private static TrainingConfig cfg(Path ckptDir, int batch) {
        return new TrainingConfig(
                VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, batch, 1, 1, 0.0005f, 0f, 0.1f, 1.0f,
                100_000, 100_000, LearningRateSchedule.CONSTANT, 0f, ckptDir.toString(),
                100_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader loader() {
        DataLoader dl = new DataLoader(BPETokenizer.train(List.of("hello world foo bar baz qux"), VOCAB), SEQ, 2);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 4000; i++) {
            sb.append(" hello world foo bar baz qux");
        }
        dl.loadText(sb.toString());
        return dl;
    }

    private static DataLoader.Batch fixedBatch(int vocab, int batch, int seq) {
        Tensor input = new Tensor(new int[] {batch, seq});
        Tensor target = new Tensor(new int[] {batch, seq});
        float[] in = input.internalBuffer();
        float[] tg = target.internalBuffer();
        for (int i = 0; i < in.length; i++) {
            in[i] = (i * 13 + 7) % vocab;
        }
        for (int i = 0; i < tg.length; i++) {
            tg[i] = (i * 5 + 3) % vocab;
        }
        return new DataLoader.Batch(input, target);
    }
}
