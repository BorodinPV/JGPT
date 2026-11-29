package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Шаг 3: сопоставимость best_loss при resume. Совпадающий метод eval/val → baseline принимается без переоценки;
 * несовпадающий или неизвестный (legacy) → baseline переоценивается текущим методом.
 */
final class BestLossComparabilityTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    @Test
    void matchingEvalAdoptsBaselineStaleReevaluates() throws Exception {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuPendingGradients.cleanupThreadLocal();
        String prev = System.getProperty("jgpt.decoder.gpu.pipeline");
        GPTModel model = null;
        try {
            System.setProperty("jgpt.decoder.gpu.pipeline", "true");
            model = new GPTModel(48, 8, 32, 4, 2, 64, true);
            DataLoader train = loader();
            DataLoader val = loader();
            LLMTrainer trainer = new LLMTrainer(model, cfg(), train, val);

            String currentSampling = EvalSampling.resolve(val.numBatches()).label();
            String currentValIdentity = LLMTrainer.evalValIdentity(val);

            // Совпадение → baseline 2.5 сохраняется, метод принимается.
            trainer.bestLoss = 2.5f;
            trainer.reevaluateBestBaselineIfStale(currentSampling, currentValIdentity, null);
            assertEquals(2.5f, trainer.bestLoss, 0.0f, "совпадающий eval не должен переоценивать baseline");
            assertEquals(currentSampling, trainer.bestLossEvalSampling);

            // Legacy (метод неизвестен) → переоценка текущим методом (bestWeights null → текущие веса).
            trainer.bestLoss = 2.5f;
            trainer.reevaluateBestBaselineIfStale(null, null, null);
            assertTrue(Float.isFinite(trainer.bestLoss));
            assertNotEquals(2.5f, trainer.bestLoss, "legacy best должен быть переоценён");
            assertEquals(currentSampling, trainer.bestLossEvalSampling);

            // Несовпадающий метод → переоценка.
            trainer.bestLoss = 2.5f;
            trainer.reevaluateBestBaselineIfStale("legacy64:1/999999", "tok=x;n=999999;seed=0;frac=0.5", null);
            assertNotEquals(2.5f, trainer.bestLoss, "несовпадающий eval должен переоценивать baseline");
        } finally {
            if (model != null) {
                model.closeGpuResidentWeights();
            }
            if (prev == null) {
                System.clearProperty("jgpt.decoder.gpu.pipeline");
            } else {
                System.setProperty("jgpt.decoder.gpu.pipeline", prev);
            }
            GpuPendingGradients.cleanupThreadLocal();
        }
    }

    private static TrainingConfig cfg() {
        return new TrainingConfig(
                48, 8, 32, 4, 2, 64, 2, 1, 1, 0.001f, 0f, 0.01f, 1.0f,
                10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_best_comparability",
                10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader loader() {
        DataLoader dl = new DataLoader(BPETokenizer.train(List.of("a b c d"), 48), 8, 2);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 500; i++) {
            sb.append(" a b c d");
        }
        dl.loadText(sb.toString());
        return dl;
    }
}
