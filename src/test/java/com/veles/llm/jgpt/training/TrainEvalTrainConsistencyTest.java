package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;
import com.veles.llm.jgpt.ops.GpuDropout;

import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Шаг 2: переход train → eval → train не должен расходиться с train → train. Базовый тест работает С НЫНЕШНИМИ
 * мерами (purge workspace/graphs + soften loss scale после eval, {@code synchronizeTrainingPipelineAfterGpuAuxiliaryInfer}).
 *
 * <p>Два идентичных тренера: A делает eval между шагами, B — нет. После второго шага веса обязаны совпасть
 * (в пределах FP-шума). Детерминизм: замороженный dropout seed, одинаковый батч, очищенные временные градиенты.
 *
 * <p>Снятие purge/soften — отдельный шаг расследования ПОСЛЕ выявления причины расхождения; этот тест фиксирует,
 * что текущие меры обеспечивают согласованность, и служит точкой отсчёта для локализации первой расходящейся величины.
 */
final class TrainEvalTrainConsistencyTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    @Test
    void trainEvalTrainMatchesTrainTrainWithCurrentPurgeSoften() throws Exception {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuPendingGradients.cleanupThreadLocal();
        String prev = System.getProperty("jgpt.decoder.gpu.pipeline");
        GPTModel modelA = null;
        GPTModel modelB = null;
        try {
            System.setProperty("jgpt.decoder.gpu.pipeline", "true");
            modelA = new GPTModel(48, 8, 32, 4, 2, 64, true);
            modelB = new GPTModel(48, 8, 32, 4, 2, 64, true);
            copyAllParameters(modelA, modelB);
            TrainingConfig cfg = cfg();
            LLMTrainer a = new LLMTrainer(modelA, cfg, loader());
            LLMTrainer b = new LLMTrainer(modelB, cfg, loader());

            GpuDropout.configure(0.1f, 0.1f);
            GpuDropout.freezeStepSeedForTests(0xE7A1L);
            DataLoader.Batch batch = fixedBatch(48, 2, 8);

            // Шаг 1 — оба одинаково.
            step(a, batch);
            step(b, batch);
            assertTrue(maxAbsDiff(modelA, modelB) < 1e-6f, "после шага 1 веса должны совпадать");

            // A: eval (infer forward + device CE) затем НЫНЕШНИЕ меры purge/soften.
            modelA.forward(batch.input, false, true, true);
            LlmTrainerCrossEntropy.evaluateCrossEntropyLossDevice(
                    a, batch.target, modelA.deviceLogitsBuffer(), 2, 8, 48);
            TensorOpsGPU.synchronizeStream();
            a.synchronizeTrainingPipelineAfterGpuAuxiliaryInfer("eval");

            // Шаг 2 — A после eval, B без eval.
            step(a, batch);
            step(b, batch);
            float diff = maxAbsDiff(modelA, modelB);
            System.out.printf("train→eval→train vs train→train: max|Δвесов| = %.3e%n", diff);
            assertTrue(diff < 1e-5f, "расхождение после eval (текущие purge/soften): " + diff);

            GpuDropout.unfreezeStepSeedForTests();
            GpuDropout.configure(0f, 0f);
        } finally {
            if (modelA != null) {
                modelA.closeGpuResidentWeights();
            }
            if (modelB != null) {
                modelB.closeGpuResidentWeights();
            }
            if (prev == null) {
                System.clearProperty("jgpt.decoder.gpu.pipeline");
            } else {
                System.setProperty("jgpt.decoder.gpu.pipeline", prev);
            }
            GpuPendingGradients.cleanupThreadLocal();
        }
    }

    private static void step(LLMTrainer t, DataLoader.Batch batch) throws Exception {
        GpuPendingGradients.cleanupThreadLocal();
        LLMTrainer.TestMicrobatchResult r = t.testHarnessForwardCeBackward(batch, true);
        assertTrue(t.testHarnessClipAndOptimizerStep(r.logits, r.ceLoss, 1f));
    }

    private static TrainingConfig cfg() {
        return new TrainingConfig(
                48, 8, 32, 4, 2, 64, 2, 1, 1, 0.001f, 0f, 0.01f, 1.0f,
                10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_train_eval_train",
                10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader loader() {
        return new DataLoader(BPETokenizer.train(List.of("a b"), 48), 8, 2);
    }

    private static void copyAllParameters(GPTModel src, GPTModel dst) {
        List<Tensor> a = src.getParameters();
        List<Tensor> b = dst.getParameters();
        for (int i = 0; i < a.size(); i++) {
            System.arraycopy(a.get(i).internalBuffer(), 0, b.get(i).internalBuffer(), 0, a.get(i).size());
        }
        dst.syncGpuResidentWeightsFromHost();
    }

    private static float maxAbsDiff(GPTModel a, GPTModel b) {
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
