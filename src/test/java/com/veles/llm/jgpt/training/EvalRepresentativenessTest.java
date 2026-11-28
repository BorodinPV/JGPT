package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.GpuPendingGradients;
import com.veles.llm.jgpt.data.BPETokenizer;
import com.veles.llm.jgpt.data.DataLoader;
import com.veles.llm.jgpt.model.GPTModel;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Шаг 3: фиксированный префикс (legacy64) смещён, если val неоднороден; равномерная выборка по всему val
 * репрезентативна и воспроизводима, сохраняет порядок качества чекпоинтов.
 *
 * <p>Синтетический val: сначала лёгкий предсказуемый текст (модель на нём обучена), затем случайный. Префикс
 * legacy64 видит только лёгкое → занижает loss; sample/full видят смесь.
 */
final class EvalRepresentativenessTest {

    @AfterEach
    void tearDown() {
        GpuPendingGradients.cleanupThreadLocal();
        System.clearProperty("jgpt.eval.mode");
        System.clearProperty("jgpt.eval.batches");
    }

    @Test
    void sampleIsRepresentativeAndReproducibleUnlikePrefix() throws Exception {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuPendingGradients.cleanupThreadLocal();
        String prev = System.getProperty("jgpt.decoder.gpu.pipeline");
        GPTModel model = null;
        GPTModel model2 = null;
        GPTModel bad = null;
        try {
            System.setProperty("jgpt.decoder.gpu.pipeline", "true");
            BPETokenizer tok = BPETokenizer.train(List.of("a b c d e f g h"), 16);

            DataLoader easyTrain = new DataLoader(tok, 8, 2);
            easyTrain.loadText(repeat("abababab", 80));
            model = new GPTModel(16, 8, 16, 2, 1, 32, true);
            LLMTrainer trainer = new LLMTrainer(model, cfg(), easyTrain);
            trainer.train(); // модель учится предсказывать лёгкий паттерн

            DataLoader val = new DataLoader(tok, 8, 2);
            val.loadText(repeat("abababab", 250) + hardText(2000, 42));
            assertTrue(val.numBatches() > 128, "val должен быть достаточно большим: " + val.numBatches());

            LLMTrainer ev = new LLMTrainer(model, cfg(), easyTrain, val);
            float legacy = evalMode(ev, "legacy64");
            float sample = evalMode(ev, "sample");
            float full = evalMode(ev, "full");
            System.out.printf("eval loss: legacy64=%.4f sample=%.4f full=%.4f%n", legacy, sample, full);

            assertTrue(legacy < full - 0.1f, "префикс legacy64 должен занижать loss на неоднородном val");
            assertTrue(Math.abs(sample - full) <= 0.2f * full + 0.1f,
                    "равномерная выборка должна быть близка к полному val: sample=" + sample + " full=" + full);

            // Воспроизводимость: идентичные веса → идентичный loss (eval без dropout).
            // После full-GPU train() веса на хосте устарели — синхронизируем перед копией.
            model.syncWeightsFromGpu(model.gpuTensorByTrainableParameter());
            model2 = new GPTModel(16, 8, 16, 2, 1, 32, true);
            copyWeights(model, model2);
            LLMTrainer ev2 = new LLMTrainer(model2, cfg(), easyTrain, val);
            float full2 = evalMode(ev2, "full");
            assertEquals(full, full2, 1e-6f, "одинаковые чекпоинты должны давать одинаковый eval loss");

            // Порядок качества: деградированный шумом чекпоинт хуже исходного (full и sample сохраняют порядок).
            bad = new GPTModel(16, 8, 16, 2, 1, 32, true);
            copyWeights(model, bad);
            Random noise = new Random(7);
            for (Tensor p : bad.getParameters()) {
                float[] b = p.internalBuffer();
                for (int i = 0; i < b.length; i++) {
                    b[i] += (noise.nextFloat() - 0.5f) * 1.0f;
                }
            }
            bad.syncGpuResidentWeightsFromHost();
            LLMTrainer evBad = new LLMTrainer(bad, cfg(), easyTrain, val);
            float fullBad = evalMode(evBad, "full");
            float sampleBad = evalMode(evBad, "sample");
            // Критерий сопоставимости: выборка сохраняет порядок полного val (какой бы он ни был),
            // т.е. ранжирование чекпоинтов по sample совпадает с ранжированием по full.
            assertEquals(Math.signum(full - fullBad), Math.signum(sample - sampleBad),
                    "выборка должна сохранять порядок качества полного val");
        } finally {
            if (model != null) {
                model.closeGpuResidentWeights();
            }
            if (model2 != null) {
                model2.closeGpuResidentWeights();
            }
            if (bad != null) {
                bad.closeGpuResidentWeights();
            }
            if (prev == null) {
                System.clearProperty("jgpt.decoder.gpu.pipeline");
            } else {
                System.setProperty("jgpt.decoder.gpu.pipeline", prev);
            }
            GpuPendingGradients.cleanupThreadLocal();
        }
    }

    private static float evalMode(LLMTrainer t, String mode) {
        System.setProperty("jgpt.eval.mode", mode);
        System.setProperty("jgpt.eval.batches", "64");
        return LlmTrainerEvalAndSample.evaluate(t);
    }

    private static TrainingConfig cfg() {
        return new TrainingConfig(
                16, 8, 16, 2, 1, 32, 2, 1, 1, 0.01f, 0f, 0.01f, 1.0f,
                10_000, 10_000, LearningRateSchedule.CONSTANT, 0f, "checkpoints_eval_repr",
                10_000, 0, 0, false, 0f, 0, true, true, true, true, false);
    }

    private static String repeat(String s, int times) {
        StringBuilder sb = new StringBuilder(s.length() * times);
        for (int i = 0; i < times; i++) {
            sb.append(s);
        }
        return sb.toString();
    }

    private static String hardText(int chars, long seed) {
        Random r = new Random(seed);
        String alphabet = "abcdefgh";
        StringBuilder sb = new StringBuilder(chars);
        for (int i = 0; i < chars; i++) {
            sb.append(alphabet.charAt(r.nextInt(alphabet.length())));
        }
        return sb.toString();
    }

    private static void copyWeights(GPTModel src, GPTModel dst) {
        List<Tensor> a = src.getParameters();
        List<Tensor> b = dst.getParameters();
        for (int i = 0; i < a.size(); i++) {
            System.arraycopy(a.get(i).internalBuffer(), 0, b.get(i).internalBuffer(), 0, a.get(i).size());
        }
        dst.syncGpuResidentWeightsFromHost();
    }
}
