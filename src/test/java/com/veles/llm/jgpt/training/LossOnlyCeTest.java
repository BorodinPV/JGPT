package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Шаг 3: loss-only eval CE численно идентичен полному (grad) CE по итоговому loss и числу токенов,
 * но не аллоцирует/не чистит/не пишет grad-буфер ∂logits.
 */
final class LossOnlyCeTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    @Test
    void lossOnlyMatchesFullGradCe() throws Exception {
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
                    10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_loss_only_ce",
                    10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
            DataLoader dl = new DataLoader(BPETokenizer.train(List.of("a b"), 48), 8, 2);
            LLMTrainer trainer = new LLMTrainer(model, cfg, dl);

            Tensor input = new Tensor(new int[] {2, 8});
            Tensor target = new Tensor(new int[] {2, 8});
            for (int i = 0; i < input.size(); i++) {
                input.internalBuffer()[i] = (i * 13 + 7) % 48;
                target.internalBuffer()[i] = (i * 5 + 3) % 48;
            }
            model.forward(input, false, true, true);
            GpuFloatBuffer logitsGpu = model.deviceLogitsBuffer();

            float full = LlmTrainerCrossEntropy.evaluateCrossEntropyLossDevice(trainer, target, logitsGpu, 2, 8, 48);
            float lossOnly = LlmTrainerCrossEntropy.evaluateCrossEntropyLossDeviceLossOnly(trainer, target, logitsGpu, 2, 8, 48);
            assertTrue(Float.isFinite(full) && full > 0f);
            assertEquals(full, lossOnly, 1e-6f, "loss-only CE должен совпадать с полным по loss");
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
}
