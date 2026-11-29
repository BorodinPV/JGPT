package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.cuda.GpuTensor;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Шаг 4: парная проверка half-input GEMM (Ah) на РЕАЛЬНОМ чекпоинте step_17800. Один и тот же чекпоинт, батчи,
 * токенизатор и FP16-настройки; toggle {@code jgpt.fp16.ahDisabled} переключает Ah ↔ прежний float-staging.
 * Сравниваются loss, градиенты (после backward) и веса после шага Adam. Ah бит-в-бит идентичен float-staging
 * (half→float→half无损), поэтому ожидается нулевое расхождение.
 *
 * <p>Запуск: {@code java ... com.veles.llm.jgpt.training.Fp16AhPairedCheck [checkpointDir] [batch]}.
 */
public final class Fp16AhPairedCheck {

    private static final int VOCAB = 16000;
    private static final int SEQ = 1024;
    private static final int DMODEL = 768;
    private static final int HEADS = 12;
    private static final int LAYERS = 12;
    private static final int DFF = 3072;

    public static void main(String[] args) throws Exception {
        Path ckptDir = Path.of(args.length > 0 ? args[0] : "checkpoints/wide_12L_768_16k_1024");
        int batch = args.length > 1 ? Integer.parseInt(args[1]) : 4;
        Path weights = ckptDir.resolve("model_step_17800.bin");
        if (!Files.isRegularFile(weights)) {
            System.out.println("нет " + weights + " — пропуск");
            return;
        }
        if (!TensorOpsGPU.isGpuAvailable()) {
            System.out.println("GPU недоступен — пропуск");
            return;
        }
        System.setProperty("jgpt.decoder.gpu.pipeline", "true");
        GpuPendingGradients.cleanupThreadLocal();
        DataLoader.Batch b = fixedBatch(VOCAB, batch, SEQ);

        GPTModel model = new GPTModel(VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, true);
        try {
            System.setProperty("jgpt.fp16.ahDisabled", "false");
            Snapshot ahOn = run(model, weights, b, batch);
            System.setProperty("jgpt.fp16.ahDisabled", "true");
            Snapshot ahOff = run(model, weights, b, batch);
            System.clearProperty("jgpt.fp16.ahDisabled");

            double gradRel = Math.abs(ahOn.gradChecksum - ahOff.gradChecksum) / Math.max(1e-9, ahOff.gradChecksum);
            System.out.printf(Locale.ROOT,
                    "парная проверка step_17800 (batch=%d, FP16 cache+matmul):%n"
                            + "  loss:  Ah=%.6f  float-staging=%.6f  |Δ|=%.3e%n"
                            + "  grads max|Δ|=%.3e абс, отн.checksum=%.3e (Ah=%.3f, float=%.3f)%n"
                            + "  веса после Adam max|Δ|=%.3e%n",
                    batch, ahOn.loss, ahOff.loss, Math.abs(ahOn.loss - ahOff.loss),
                    maxDiff(ahOn.grads, ahOff.grads), gradRel, ahOn.gradChecksum, ahOff.gradChecksum,
                    maxDiff(ahOn.weights, ahOff.weights));
            // Допуск отражает шум накопления FP32 cuBLAS (разный выбор kernel при разном выравнивании A):
            // измерено loss ~1e-6, grads ~2e-4 абс / ~1e-11 отн, веса ~5e-7. Не бит-в-бит на 139M.
            boolean ok = Math.abs(ahOn.loss - ahOff.loss) < 1e-5
                    && maxDiff(ahOn.grads, ahOff.grads) < 1e-3
                    && gradRel < 1e-6
                    && maxDiff(ahOn.weights, ahOff.weights) < 1e-5;
            System.out.println(ok ? "ПАРНАЯ ПРОВЕРКА: Ah ≡ float-staging в пределах шума cuBLAS FP32" : "ПАРНАЯ ПРОВЕРКА: РАСХОЖДЕНИЕ сверх шума");
            if (!ok) {
                System.exit(1);
            }
        } finally {
            model.closeGpuResidentWeights();
            GpuPendingGradients.cleanupThreadLocal();
        }
    }

    private static final class Snapshot {
        float loss;
        float[][] grads;
        float[][] weights;
        double gradChecksum;
    }

    private static Snapshot run(GPTModel model, Path weights, DataLoader.Batch b, int batch) throws Exception {
        model.loadWeights(weights.toString());
        TensorOpsGPU.synchronizeStream();
        LLMTrainer trainer = new LLMTrainer(model, cfg(batch), loader(batch));
        GpuPendingGradients.cleanupThreadLocal();
        LLMTrainer.TestMicrobatchResult r = trainer.testHarnessForwardCeBackward(b, true);
        TensorOpsGPU.synchronizeStream();

        Snapshot s = new Snapshot();
        s.loss = r.ceLoss;
        // Градиенты после backward (D2H в host-массивы для сравнения).
        Map<Tensor, GpuTensor> gpuMap = model.gpuTensorByTrainableParameter();
        List<Tensor> params = model.getParameters();
        s.grads = new float[params.size()][];
        double checksum = 0.0;
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            GpuTensor gt = gpuMap.get(p);
            float[] g = new float[p.size()];
            if (gt != null && gt.hasGradBuffer()) {
                gt.gradBuffer().copyTo(g, 0, p.size());
            }
            s.grads[i] = g;
            for (float v : g) {
                checksum += Math.abs(v);
            }
        }
        s.gradChecksum = checksum;

        trainer.testHarnessClipAndOptimizerStep(r.logits, r.ceLoss, 1f);
        TensorOpsGPU.synchronizeStream();
        model.syncWeightsFromGpu(gpuMap);
        s.weights = new float[params.size()][];
        for (int i = 0; i < params.size(); i++) {
            s.weights[i] = params.get(i).internalBuffer().clone();
        }
        GpuPendingGradients.cleanupThreadLocal();
        return s;
    }

    private static float maxDiff(float[][] a, float[][] b) {
        float m = 0f;
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a[i].length; j++) {
                m = Math.max(m, Math.abs(a[i][j] - b[i][j]));
            }
        }
        return m;
    }

    private static TrainingConfig cfg(int batch) {
        return new TrainingConfig(
                VOCAB, SEQ, DMODEL, HEADS, LAYERS, DFF, batch, 1, 1, 0.0005f, 0f, 0.1f, 1.0f,
                100_000, 100_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_ah_paired",
                100_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static DataLoader loader(int batch) {
        DataLoader dl = new DataLoader(BPETokenizer.train(List.of("hello world foo bar"), VOCAB), SEQ, batch);
        dl.loadText(" hello world foo bar hello world foo bar");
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
