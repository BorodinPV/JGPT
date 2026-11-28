package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Фаза B: потоковая запись моментов/весов обязана быть байт-в-байт совместима с прежним полным снимком
 * (формат v5 / MODEL_WEIGHTS_FORMAT_V1 не меняется). Малый чанк форсирует несколько partial-чанков.
 */
final class StreamingCheckpointWriteTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
    }

    @Test
    void streamingMomentsByteIdenticalToFullSnapshot() throws Exception {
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
                    10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_stream_test",
                    10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
            DataLoader dl = new DataLoader(BPETokenizer.train(List.of("a b"), 48), 8, 2);
            LLMTrainer trainer = new LLMTrainer(model, cfg, dl);

            Tensor input = new Tensor(new int[] {2, 8});
            Tensor target = new Tensor(new int[] {2, 8});
            for (int i = 0; i < input.size(); i++) {
                input.internalBuffer()[i] = (i * 13 + 7) % 48;
                target.internalBuffer()[i] = (i * 5 + 3) % 48;
            }
            LLMTrainer.TestMicrobatchResult r =
                    trainer.testHarnessForwardCeBackward(new DataLoader.Batch(input, target), true);
            assertTrue(trainer.testHarnessClipAndOptimizerStep(r.logits, r.ceLoss, 1f));
            TensorOpsGPU.synchronizeStream();

            List<Tensor> params = model.getParameters();
            ByteArrayOutputStream full = new ByteArrayOutputStream();
            try (DataOutputStream out = new DataOutputStream(full)) {
                trainer.optimizer.writeMomentBuffers(out, params);
            }
            ByteArrayOutputStream stream = new ByteArrayOutputStream();
            try (DataOutputStream out = new DataOutputStream(stream)) {
                trainer.optimizer.writeMomentBuffersStreaming(out, params, 7);
            }
            assertArrayEquals(full.toByteArray(), stream.toByteArray(), "потоковые моменты ≠ полный снимок");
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

    @Test
    void chunkedWeightWriteByteIdentical() throws Exception {
        float[] buf = new float[1000];
        for (int i = 0; i < buf.length; i++) {
            buf[i] = (i * 0.001f) - 0.5f;
        }
        ByteArrayOutputStream full = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(full)) {
            LlmTrainerCheckpointIo.writeFloatArrayBigEndian(out, buf);
        }
        ByteArrayOutputStream chunked = new ByteArrayOutputStream();
        byte[] scratch = new byte[64 * 4];
        ByteBuffer bb = ByteBuffer.wrap(scratch).order(ByteOrder.BIG_ENDIAN);
        try (DataOutputStream out = new DataOutputStream(chunked)) {
            LlmTrainerCheckpointIo.writeFloatArrayBigEndianChunked(out, buf, 64, scratch, bb);
        }
        assertArrayEquals(full.toByteArray(), chunked.toByteArray(), "чанковые веса ≠ полная запись");
    }
}
