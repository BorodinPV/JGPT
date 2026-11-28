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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Шаг 2: full-vocab backward на workspace численно совпадает после цикла смены размера батча
 * (batch2 → batch4 → batch2). Детерминизм: замороженный dropout seed, очищенные временные градиенты.
 */
final class FullVocabBackwardBatchChangeTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    @Test
    void batchChangeCyclePreservesLossAndGradients() throws Exception {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuPendingGradients.cleanupThreadLocal();
        String prev = System.getProperty("jgpt.decoder.gpu.pipeline");
        GPTModel model = null;
        try {
            System.setProperty("jgpt.decoder.gpu.pipeline", "true");
            model = new GPTModel(48, 8, 32, 4, 2, 64, true);
            TrainingConfig cfg = new TrainingConfig(
                    48, 8, 32, 4, 2, 64, 2, 1, 1, 0.001f, 0f, 0.01f, 1.0f,
                    10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_bwd_batch_change",
                    10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
            DataLoader dl = new DataLoader(BPETokenizer.train(List.of("a b"), 48), 8, 2);
            LLMTrainer trainer = new LLMTrainer(model, cfg, dl);

            GpuDropout.configure(0.1f, 0.1f);
            GpuDropout.freezeStepSeedForTests(0xBA7C4L);
            DataLoader.Batch b2 = fixedBatch(48, 2, 8);
            DataLoader.Batch b4 = fixedBatch(48, 4, 8);

            GpuPendingGradients.cleanupThreadLocal();
            LLMTrainer.TestMicrobatchResult r1 = trainer.testHarnessForwardCeBackward(b2, true);
            float loss1 = r1.ceLoss;
            assertTrue(Float.isFinite(loss1));

            // Больший батч: workspace растёт, проход корректен.
            GpuPendingGradients.cleanupThreadLocal();
            LLMTrainer.TestMicrobatchResult r2 = trainer.testHarnessForwardCeBackward(b4, true);
            assertTrue(Float.isFinite(r2.ceLoss), "loss на большем батче должен быть конечным");

            // Возврат к исходному батчу: переиспользование выросшего workspace даёт тот же результат.
            // Численную эквивалентность backward отдельно подтверждают DeviceDecoderBackwardParityTest /
            // DeviceLogitsTrainParityTest; здесь — сквозной CE после цикла смены батча.
            GpuPendingGradients.cleanupThreadLocal();
            LLMTrainer.TestMicrobatchResult r3 = trainer.testHarnessForwardCeBackward(b2, true);
            // Фиксированная форма даёт точный 0 (см. GenerationResumeRoundtripTest); цикл смены батча растит
            // workspace и меняет выравнивание/выбор kernel cuBLAS → FP-шум ~3e-7. Допуск 1e-5 ловит реальные ошибки.
            assertEquals(loss1, r3.ceLoss, 1e-5f, "CE loss должен совпасть после цикла смены батча");

            GpuDropout.unfreezeStepSeedForTests();
            GpuDropout.configure(0f, 0f);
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
