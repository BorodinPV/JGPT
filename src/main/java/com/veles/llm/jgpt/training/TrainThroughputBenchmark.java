package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * Шаг 3: wall-time скорость на реальной геометрии 139M. Раздельно:
 * (1) обычные шаги после прогрева (без eval/save), (2) общая скорость с eval, сохранениями и записью stats.
 * GPU-работа на границах замера завершается (synchronizeStream до/после таймера). PERF-фазы не используются —
 * измеряется реальное wall-time.
 *
 * <p>Запуск: {@code mvn exec:java -Dexec.mainClass=...TrainThroughputBenchmark} (args: [workDir] [batch] [steps] [evalEvery] [saveEvery] [accum] [uint16TokenFile] [memory|mapped]).
 */
public final class TrainThroughputBenchmark {

    private static final int VOCAB = 16000;
    private static final int SEQ = 1024;
    private static final int DMODEL = 768;
    private static final int HEADS = 12;
    private static final int LAYERS = 12;
    private static final int DFF = 3072;

    public static void main(String[] args) throws Exception {
        Path work = Path.of(args.length > 0 ? args[0] : "target/throughput-bench").toAbsolutePath();
        int batch = args.length > 1 ? Integer.parseInt(args[1]) : 4;
        int steps = args.length > 2 ? Integer.parseInt(args[2]) : 200;
        int evalEvery = args.length > 3 ? Integer.parseInt(args[3]) : 100;
        int saveEvery = args.length > 4 ? Integer.parseInt(args[4]) : 200;
        int accum = args.length > 5 ? Integer.parseInt(args[5]) : 1;
        Files.createDirectories(work);
        if (!TensorOpsGPU.isGpuAvailable()) {
            System.out.println("GPU недоступен — бенчмарк пропущен");
            return;
        }
        System.setProperty("jgpt.decoder.gpu.pipeline", "true");
        GpuPendingGradients.cleanupThreadLocal();
        DataLoader.Batch b = fixedBatch(VOCAB, batch, SEQ);
        DataLoader input = args.length > 6 ? cacheInput(Path.of(args[6]), batch,
                args.length > 7 && args[7].equals("memory")) : null;
        long tokensPerStep = (long) batch * SEQ * accum;

        // (1) Обычные шаги после прогрева.
        GPTModel m1 = new GPTModel(VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, true);
        LLMTrainer t1 = new LLMTrainer(m1, cfg(work.resolve("steady"), batch, accum), loader(batch));
        for (int i = 0; i < 3; i++) {
            harnessStep(t1, b, accum, input);
        }
        TensorOpsGPU.synchronizeStream();
        long peakVramMb = TensorOpsGPU.getGpuMemoryAllocated() / (1024 * 1024);
        long s0 = System.nanoTime();
        for (int i = 0; i < steps; i++) {
            harnessStep(t1, b, accum, input);
        }
        TensorOpsGPU.synchronizeStream();
        long s1 = System.nanoTime();
        double steadySec = (s1 - s0) / 1e9;
        double steadyTps = steps * tokensPerStep / steadySec;
        m1.closeGpuResidentWeights();
        t1.optimizer.releaseGpuMomentBuffers();
        GpuPendingGradients.cleanupThreadLocal();

        if (input != null) input.reset();
        // (2) Общая скорость: eval каждые 4 шага, сохранение каждые 6, запись stats каждый шаг.
        GPTModel m2 = new GPTModel(VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, true);
        LLMTrainer t2 = new LLMTrainer(m2, cfg(work.resolve("overall"), batch, accum), loader(batch), loader(batch));
        for (int i = 0; i < 3; i++) {
            harnessStep(t2, b, accum, input);
        }
        TensorOpsGPU.synchronizeStream();
        long o0 = System.nanoTime();
        for (int i = 0; i < steps; i++) {
            harnessStep(t2, b, accum, input);
            if (t2.trainingStatsWriter != null) {
                t2.trainingStatsWriter.onStep(i + 1, 0, 1, 2.4f, 5e-4f, (int) steadyTps);
            }
            if ((i + 1) % evalEvery == 0) {
                LlmTrainerEvalAndSample.evaluate(t2);
                t2.synchronizeTrainingPipelineAfterGpuAuxiliaryInfer("eval");
            }
            if ((i + 1) % saveEvery == 0) {
                t2.saveCheckpoint("step_" + (i + 1));
            }
        }
        TensorOpsGPU.synchronizeStream();
        long o1 = System.nanoTime();
        double overallSec = (o1 - o0) / 1e9;
        double overallTps = steps * tokensPerStep / overallSec;
        m2.closeGpuResidentWeights();
        GpuPendingGradients.cleanupThreadLocal();

        if (input != null) input.close();
        System.out.printf(Locale.ROOT,
                "геометрия 139M, batch=%d, accum=%d, seq=%d, steps=%d, evalEvery=%d, saveEvery=%d, пик VRAM=%d МиБ%n"
                        + "обычные шаги (после прогрева): %.2f с, %.0f ток/с, %.3f с/шаг%n"
                        + "общая (eval+save+stats):       %.2f с, %.0f ток/с, %.3f с/шаг%n"
                        + "накладные расходы: %.1f%% времени (%.3f с/шаг дополнительно)%n",
                batch, accum, SEQ, steps, evalEvery, saveEvery, peakVramMb,
                steadySec, steadyTps, steadySec / steps,
                overallSec, overallTps, overallSec / steps,
                100.0 * (overallSec - steadySec) / overallSec, (overallSec - steadySec) / steps);
    }

    private static void harnessStep(LLMTrainer t, DataLoader.Batch b, int accum, DataLoader input) throws Exception {
        GpuPendingGradients.cleanupThreadLocal();
        float sum = 0f;
        LLMTrainer.TestMicrobatchResult last = null;
        for (int m = 0; m < accum; m++) {
            DataLoader.Batch microbatch = b;
            if (input != null) {
                if (!input.hasMore()) input.reset();
                microbatch = input.nextBatch();
            }
            last = t.testHarnessForwardCeBackward(microbatch, m == 0);
            sum += last.ceLoss;
        }
        t.testHarnessClipAndOptimizerStep(last.logits, sum / accum, 1f);
    }

    /** Optional real uint16 token file; compare mmap against the same prefix held in RAM. */
    private static DataLoader cacheInput(Path file, int batch, boolean memory) throws Exception {
        DataLoader source = loader(batch);
        source.clear();
        if (!memory) {
            source.loadTokenCache(file, 2);
        } else {
            int windows = (int) Math.min(4096, (Files.size(file) / 2 - 1) / SEQ);
            int[] tokens = new int[windows * SEQ + 1];
            try (var in = new java.io.DataInputStream(new java.io.BufferedInputStream(Files.newInputStream(file)))) {
                for (int i = 0; i < tokens.length; i++) tokens[i] = in.readUnsignedShort();
            }
            source.loadTokens(tokens);
        }
        return source;
    }

    private static TrainingConfig cfg(Path dir, int batch, int accum) {
        return new TrainingConfig(
                VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, batch, accum, 1, 0.0005f, 0f, 0.1f, 1.0f,
                100_000, 100_000, LearningRateSchedule.CONSTANT, 0f, dir.toString(),
                100_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader loader(int batch) {
        DataLoader dl = new DataLoader(BPETokenizer.train(List.of("hello world foo bar baz qux"), VOCAB), SEQ, batch);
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
        for (int i = 0; i < input.size(); i++) {
            input.internalBuffer()[i] = (i * 13 + 7) % vocab;
            target.internalBuffer()[i] = (i * 5 + 3) % vocab;
        }
        return new DataLoader.Batch(input, target);
    }
}
