package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.ops.GpuDropout;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Сквозная проверка фазы A: реальное обучение → согласованное поколение → resume в свежий тренер.
 * Веса, моменты Adam, globalStep и токенизатор должны совпасть; плоский shim присутствует для старых инструментов.
 */
final class GenerationResumeRoundtripTest {

    @AfterEach
    void tearDownPending() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    private static TrainingConfig cfg(Path ckptDir) {
        return new TrainingConfig(
                48, 8, 32, 4, 2, 64, 2, 1, 1, 0.001f, 0f, 0.01f, 1.0f,
                10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, ckptDir.toString(),
                10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader.Batch fixedBatch(int vocabSize, int batchSize, int seqLen) {
        Tensor input = new Tensor(new int[] {batchSize, seqLen});
        Tensor target = new Tensor(new int[] {batchSize, seqLen});
        float[] in = input.internalBuffer();
        float[] tg = target.internalBuffer();
        for (int i = 0; i < in.length; i++) {
            in[i] = (i * 13 + 7) % vocabSize;
        }
        for (int i = 0; i < tg.length; i++) {
            tg[i] = (i * 5 + 3) % vocabSize;
        }
        return new DataLoader.Batch(input, target);
    }

    private static float maxAbsWeightDiff(GPTModel a, GPTModel b) {
        List<Tensor> pa = a.getParameters();
        List<Tensor> pb = b.getParameters();
        float m = 0f;
        for (int i = 0; i < pa.size(); i++) {
            float[] xa = pa.get(i).internalBuffer();
            float[] xb = pb.get(i).internalBuffer();
            for (int j = 0; j < xa.length; j++) {
                m = Math.max(m, Math.abs(xa[j] - xb[j]));
            }
        }
        return m;
    }

    private static DataLoader loader() {
        DataLoader dl = new DataLoader(BPETokenizer.train(List.of("hello world foo bar baz qux"), 48), 8, 2);
        dl.setMaxSequences(6);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 50000; i++) {
            sb.append(" hello world foo bar");
        }
        dl.loadText(sb.toString());
        return dl;
    }

    @Test
    void saveGenerationThenResume_weightsAdamStepAndTokenizerMatch(@TempDir Path dir) throws Exception {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuPendingGradients.cleanupThreadLocal();
        String prevPipe = System.getProperty("jgpt.decoder.gpu.pipeline");
        GPTModel modelA = null;
        GPTModel modelB = null;
        try {
            System.setProperty("jgpt.decoder.gpu.pipeline", "true");

            modelA = new GPTModel(48, 8, 32, 4, 2, 64, true);
            LLMTrainer a = new LLMTrainer(modelA, cfg(dir), loader());
            a.train();
            assertEquals(3, a.getGlobalStep());
            a.saveCheckpoint("final");

            Optional<GenerationCheckpointStore.Generation> gen = GenerationCheckpointStore.findResume(dir);
            assertTrue(gen.isPresent());
            assertEquals("final", gen.get().name());
            assertEquals(3, gen.get().globalStep());
            assertTrue(Files.isRegularFile(gen.get().modelFile()));
            assertTrue(Files.isRegularFile(gen.get().checkpointFile()));
            assertTrue(Files.exists(dir.resolve("model_final.bin")), "плоский shim для старых инструментов");
            assertTrue(Files.exists(dir.resolve("checkpoint_final.bin")));

            modelB = new GPTModel(48, 8, 32, 4, 2, 64, true);
            LLMTrainer b = new LLMTrainer(modelB, cfg(dir), loader());
            modelB.loadWeights(gen.get().modelFile().toString());
            b.loadCheckpoint(gen.get().checkpointFile().toString());

            assertEquals(a.getGlobalStep(), b.getGlobalStep());

            List<Tensor> pa = modelA.getParameters();
            List<Tensor> pb = modelB.getParameters();
            assertEquals(pa.size(), pb.size());
            float maxDiff = 0f;
            for (int i = 0; i < pa.size(); i++) {
                float[] xa = pa.get(i).internalBuffer();
                float[] xb = pb.get(i).internalBuffer();
                for (int j = 0; j < xa.length; j++) {
                    maxDiff = Math.max(maxDiff, Math.abs(xa[j] - xb[j]));
                }
            }
            assertTrue(maxDiff < 1e-6f, "расхождение весов после resume: " + maxDiff);

            BPETokenizer tok = BPETokenizer.load(gen.get().tokenizerFile().toString());
            assertEquals(a.dataLoader.getTokenizer().getVocabSize(), tok.getVocabSize());

            // Детерминизм повторного шага: одинаковый батч, ЗАМОРОЖЕННЫЙ dropout seed (одинаковые маски),
            // очищенные временные градиенты перед каждым шагом. Включаем dropout, чтобы тест ловил и рассинхрон масок.
            // Порог 1e-5 обоснован повторными прогонами (шум ≈1.2e-7, запас ~100×) и ловит малые ошибки восстановления.
            GpuDropout.configure(0.1f, 0.1f);
            GpuDropout.freezeStepSeedForTests(0x5EEDL);
            DataLoader.Batch batch = fixedBatch(48, 2, 8);
            GpuPendingGradients.cleanupThreadLocal();
            LLMTrainer.TestMicrobatchResult ra = a.testHarnessForwardCeBackward(batch, true);
            assertTrue(a.testHarnessClipAndOptimizerStep(ra.logits, ra.ceLoss, 1f));
            GpuPendingGradients.cleanupThreadLocal();
            LLMTrainer.TestMicrobatchResult rb = b.testHarnessForwardCeBackward(batch, true);
            assertTrue(b.testHarnessClipAndOptimizerStep(rb.logits, rb.ceLoss, 1f));
            GpuDropout.unfreezeStepSeedForTests();
            GpuDropout.configure(0f, 0f);
            float stepDiff = maxAbsWeightDiff(modelA, modelB);
            System.out.printf("roundtrip identical-step max|Δвесов| = %.3e%n", stepDiff);
            assertTrue(stepDiff < 1e-5f, "расхождение весов после одинакового Adam-шага: " + stepDiff);
        } finally {
            if (modelA != null) {
                modelA.closeGpuResidentWeights();
            }
            if (modelB != null) {
                modelB.closeGpuResidentWeights();
            }
            if (prevPipe == null) {
                System.clearProperty("jgpt.decoder.gpu.pipeline");
            } else {
                System.setProperty("jgpt.decoder.gpu.pipeline", prevPipe);
            }
            GpuPendingGradients.cleanupThreadLocal();
        }
    }
}
