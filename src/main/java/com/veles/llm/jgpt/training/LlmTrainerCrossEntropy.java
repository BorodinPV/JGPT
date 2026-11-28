package com.veles.llm.jgpt.training;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.GpuIntBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.core.Tensor;
import com.veles.llm.jgpt.cuda.CudaPinnedHost;
import com.veles.llm.jgpt.util.DebugGpuTrain;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.Objects;

/** CE / sampled train loss и eval CE по логитам. */
final class LlmTrainerCrossEntropy {

    private LlmTrainerCrossEntropy() {}

    static float applyTrainLossAndGrad(LLMTrainer t, Tensor logits, Tensor target) {
        if (t.config.usesSampledTrainLoss()) {
            return applySampledTrainLossAndGradDevice(t, logits, target);
        }
        return applyCrossEntropyLossAndGrad(t, logits, target);
    }

    static float applyCrossEntropyLossAndGrad(LLMTrainer t, Tensor logits, Tensor target) {
        t.model.clearSampledTrainLossGrad();
        if (t.config.deviceLogitsTrainStep && t.model.hasDeviceLogitsBuffers()) {
            return applyCrossEntropyLossAndGradDevice(t, logits, target);
        }
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int vocabSize = logitShape[2];
        int totalTokens = batch * seqLen;
        if (!logits.hasGrad()) {
            logits.zeroGrad();
        }
        float[] gradData = logits.gradBuffer();

        if (!TensorOpsGPU.shouldUseGpuCrossEntropy(logits.size())) {
            return 0f;
        }
        fillCeTargetsHostSanitized(t, target, totalTokens, vocabSize);
        float gradScaleOverTotal = ceFusedGradScaleOverTotal(t);
        if (logits.isDirectStorage() && target.isDirectStorage()) {
            return TensorOpsGPU.crossEntropySoftmaxGradLossGpuDirectEx(
                    logits.directByteBuffer(),
                    0L,
                    target.directByteBuffer(),
                    0L,
                    gradData,
                    batch,
                    seqLen,
                    vocabSize,
                    gradScaleOverTotal,
                    t.fp16Matmul);
        }
        float[] logitData = logits.internalBuffer();
        float[] targetData = target.internalBuffer();
        return TensorOpsGPU.crossEntropySoftmaxGradLossGpu(
                logitData, targetData, gradData, batch, seqLen, vocabSize, gradScaleOverTotal);
    }

    /**
     * Provisional CE denom for one optimizer window: {@code batch × seq × accum}. Backward uses
     * {@code lossScale / this} so FP16 grads stay the same order as a packed full window. After the window,
     * param grads are multiplied by {@code this / N_valid} to get the global token-mean.
     */
    static int accumWindowTokenDenom(TrainingConfig c) {
        Objects.requireNonNull(c, "config");
        return accumWindowTokenDenom(c.batchSize, c.maxSeqLen, c.accumulationSteps);
    }

    static int accumWindowTokenDenom(int batchSize, int maxSeqLen, int accumulationSteps) {
        long n =
                (long) Math.max(1, batchSize)
                        * (long) Math.max(1, maxSeqLen)
                        * (long) Math.max(1, accumulationSteps);
        return n > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) n;
    }

    /** {@code windowDenom / N_valid}; {@code 1} if {@code validTokens <= 0} (no rescale of an empty window). */
    static float tokenMeanRescale(int windowDenom, int validTokens) {
        if (validTokens <= 0) {
            return 1f;
        }
        return (float) windowDenom / (float) validTokens;
    }

    static int validCountFromScratch(LLMTrainer t, int nrows) {
        return countValidCeTargets(t.ceHostTargetScratch, nrows);
    }

    static float ceFusedGradScaleOverTotal(LLMTrainer t) {
        return ceFusedGradScaleOverTotal(t, accumWindowTokenDenom(t.config), 1f);
    }

    static float ceFusedGradScaleOverTotal(LLMTrainer t, int totalTokens, float microbatchGradScale) {
        int denom = totalTokens > 0 ? totalTokens : 1;
        return microbatchGradScale * t.lossScaleForForward() / (float) denom;
    }

    static int countValidCeTargets(int[] ids, int n) {
        if (ids == null || n <= 0) {
            return 0;
        }
        int v = 0;
        int lim = Math.min(n, ids.length);
        for (int i = 0; i < lim; i++) {
            if (ids[i] >= 0) {
                v++;
            }
        }
        return v;
    }

    static int ceTokenIdOrInvalid(float v, int vocabSize) {
        if (!Float.isFinite(v) || v < 0f || v >= (float) vocabSize) {
            return -1;
        }
        int ti = (int) v;
        if ((float) ti != v) {
            return -1;
        }
        return ti;
    }

    static void fillCeTargetsHostSanitized(LLMTrainer t, Tensor target, int nrows, int vocabSize) {
        if (t.ceHostTargetScratch == null || t.ceHostTargetScratch.length < nrows) {
            t.ceHostTargetScratch = new int[nrows];
        }
        int invalid = 0;
        if (target.isDirectStorage()) {
            ByteBuffer bb = target.directByteBuffer();
            FloatBuffer fb = bb.asFloatBuffer();
            fb.clear();
            int capFloats = fb.limit();
            if (nrows > capFloats) {
                throw new IllegalArgumentException(
                        "CE targets: need " + nrows + " float ids, direct buffer has " + capFloats);
            }
            for (int i = 0; i < nrows; i++) {
                int ti = ceTokenIdOrInvalid(fb.get(), vocabSize);
                t.ceHostTargetScratch[i] = ti;
                if (ti < 0) {
                    invalid++;
                }
            }
        } else {
            float[] td = target.internalBuffer();
            if (td.length < nrows) {
                throw new IllegalArgumentException(
                        "CE targets: need " + nrows + " floats, host buffer has " + td.length);
            }
            for (int i = 0; i < nrows; i++) {
                int ti = ceTokenIdOrInvalid(td[i], vocabSize);
                t.ceHostTargetScratch[i] = ti;
                if (ti < 0) {
                    invalid++;
                }
            }
        }
        if (invalid > 0 && DebugGpuTrain.isEnabled()) {
            LlmTrainerDebugLog.b39372(
                    "H_targets",
                    "LLMTrainer.fillCeTargetsDeviceSanitized",
                    "invalid_ce_targets",
                    "{\"globalStep\":"
                            + t.globalStep
                            + ",\"invalid\":"
                            + invalid
                            + ",\"nrows\":"
                            + nrows
                            + ",\"vocabSize\":"
                            + vocabSize
                            + "}");
        }
    }

    static void fillCeTargetsDeviceSanitized(LLMTrainer t, Tensor target, int nrows, int vocabSize) {
        fillCeTargetsHostSanitized(t, target, nrows, vocabSize);
        t.ceTargetsDevice.copyFrom(t.ceHostTargetScratch, 0, nrows);
    }

    static float applyCrossEntropyLossAndGradDevice(LLMTrainer t, Tensor logits, Tensor target) {
        t.model.clearSampledTrainLossGrad();
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int vocabSize = logitShape[2];
        int totalTokens = batch * seqLen;
        GpuFloatBuffer logitsGpu = t.model.deviceLogitsBuffer();
        GpuFloatBuffer gradGpu = t.model.ensureDeviceLogitsGradBuffer(batch * seqLen * vocabSize);
        gradGpu.clear();
        int nrows = totalTokens;
        if (t.ceTargetsDevice == null || t.ceTargetsCapRows < nrows) {
            if (t.ceTargetsDevice != null) {
                t.ceTargetsDevice.close();
            }
            t.ceTargetsDevice = GpuIntBuffer.allocate(nrows);
            t.ceTargetsCapRows = nrows;
        }
        fillCeTargetsDeviceSanitized(t, target, nrows, vocabSize);
        float gradScaleOverTotal = ceFusedGradScaleOverTotal(t);
        return TensorOpsGPU.crossEntropySoftmaxGradLossGpuDeviceTargetsDevice(
                logitsGpu,
                t.ceTargetsDevice,
                gradGpu,
                batch,
                seqLen,
                vocabSize,
                gradScaleOverTotal,
                t.fp16Matmul);
    }

    static void applyCrossEntropyLossAndGradDeviceAsync(LLMTrainer t, Tensor logits, Tensor target) {
        t.model.clearSampledTrainLossGrad();
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int vocabSize = logitShape[2];
        int totalTokens = batch * seqLen;
        GpuFloatBuffer logitsGpu = t.model.deviceLogitsBuffer();
        GpuFloatBuffer gradGpu = t.model.ensureDeviceLogitsGradBuffer(batch * seqLen * vocabSize);
        gradGpu.clear();
        int nrows = totalTokens;
        if (t.ceTargetsDevice == null || t.ceTargetsCapRows < nrows) {
            if (t.ceTargetsDevice != null) {
                t.ceTargetsDevice.close();
            }
            t.ceTargetsDevice = GpuIntBuffer.allocate(nrows);
            t.ceTargetsCapRows = nrows;
        }
        fillCeTargetsDeviceSanitized(t, target, nrows, vocabSize);
        float gradScaleOverTotal = ceFusedGradScaleOverTotal(t);
        TensorOpsGPU.crossEntropySoftmaxGradLossGpuDeviceTargetsDeviceAsync(
                logitsGpu,
                t.ceTargetsDevice,
                gradGpu,
                batch,
                seqLen,
                vocabSize,
                gradScaleOverTotal,
                t.fp16Matmul);
    }

    /** Full-vocab device CE в горячем цикле: окно accumulation, без per-micro sync. */
    static boolean usesDeviceCeWindow(LLMTrainer t) {
        return !t.config.usesSampledTrainLoss()
                && t.config.deviceLogitsTrainStep
                && t.model.hasDeviceLogitsBuffers();
    }

    static void freeCeTargetRing(LLMTrainer t) {
        if (t.ceTargetHostPinned != null) {
            for (long p : t.ceTargetHostPinned) {
                if (p != 0L) {
                    CudaPinnedHost.free(p);
                }
            }
        }
        t.ceTargetHostPinned = null;
        t.ceTargetHostView = null;
        t.ceTargetRingSlots = 0;
        t.ceTargetRingRows = 0;
    }

    /**
     * Кольцо pinned-целей длины {@code accumulationSteps}. Слот не перезаписывается, пока окно не синхронизировано.
     * Рост буфера синхронизирует стрим: в полёте могут быть копии предыдущего размера.
     */
    static void ensureCeTargetRing(LLMTrainer t, int slots, int rows) {
        if (slots < 1) {
            slots = 1;
        }
        if (t.ceTargetHostView != null && t.ceTargetRingSlots == slots && t.ceTargetRingRows >= rows) {
            return;
        }
        if (t.ceTargetHostView != null && TensorOpsGPU.isGpuAvailable()) {
            TensorOpsGPU.synchronizeStream();
        }
        freeCeTargetRing(t);
        long[] ptrs = new long[slots];
        IntBuffer[] views = new IntBuffer[slots];
        long bytes = (long) rows * 4L;
        try {
            for (int i = 0; i < slots; i++) {
                long p = CudaPinnedHost.allocBytes(bytes);
                if (p == 0L) {
                    throw new IllegalStateException("cudaHostAlloc CE target ring failed, rows=" + rows);
                }
                ptrs[i] = p;
                ByteBuffer raw = CudaPinnedHost.directBuffer(p, bytes);
                if (raw == null) {
                    throw new IllegalStateException("CE target ring direct buffer is null");
                }
                raw.clear();
                raw.order(ByteOrder.nativeOrder());
                views[i] = raw.asIntBuffer();
            }
        } catch (RuntimeException ex) {
            for (long p : ptrs) {
                if (p != 0L) {
                    CudaPinnedHost.free(p);
                }
            }
            throw ex;
        }
        t.ceTargetHostPinned = ptrs;
        t.ceTargetHostView = views;
        t.ceTargetRingSlots = slots;
        t.ceTargetRingRows = rows;
    }

    /**
     * Поставить H2D целей и CE в стрим. {@code gradGpu.clear()} не нужен: ядро пишет каждый элемент ∂logits.
     * Сумма loss обнуляется только при {@code resetWindow} (первый microbatch окна).
     */
    static void enqueueDeviceCeWindow(
            LLMTrainer t, Tensor logits, Tensor target, boolean resetWindow, int ringSlot) {
        t.model.releaseSampledTrainLossBinding();
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int vocabSize = logitShape[2];
        int nrows = batch * seqLen;
        long need = (long) nrows * (long) vocabSize;
        GpuFloatBuffer existingGrad = t.model.deviceLogitsGradBuffer();
        if (existingGrad != null && !existingGrad.isClosed() && existingGrad.numFloats() < need
                && TensorOpsGPU.isGpuAvailable()) {
            TensorOpsGPU.synchronizeStream();
        }
        GpuFloatBuffer logitsGpu = t.model.deviceLogitsBuffer();
        GpuFloatBuffer gradGpu = t.model.ensureDeviceLogitsGradBuffer(nrows * vocabSize);
        if (t.ceTargetsDevice == null || t.ceTargetsCapRows < nrows) {
            if (t.ceTargetsDevice != null && TensorOpsGPU.isGpuAvailable()) {
                TensorOpsGPU.synchronizeStream();
            }
            if (t.ceTargetsDevice != null) {
                t.ceTargetsDevice.close();
            }
            t.ceTargetsDevice = GpuIntBuffer.allocate(nrows);
            t.ceTargetsCapRows = nrows;
        }
        int slots = Math.max(1, t.config.accumulationSteps);
        ensureCeTargetRing(t, slots, Math.max(nrows, 1));
        if (ringSlot < 0 || ringSlot >= t.ceTargetRingSlots) {
            throw new IllegalStateException(
                    "CE ring slot " + ringSlot + " outside 0.." + (t.ceTargetRingSlots - 1));
        }
        fillCeTargetsHostSanitized(t, target, nrows, vocabSize);
        IntBuffer view = t.ceTargetHostView[ringSlot];
        view.clear();
        view.put(t.ceHostTargetScratch, 0, nrows);
        t.ceTargetsDevice.copyFromPinnedAsync(t.ceTargetHostPinned[ringSlot], nrows);
        if (resetWindow) {
            TensorOpsGPU.ceLossWindowReset();
        }
        float gradScaleOverTotal = ceFusedGradScaleOverTotal(t);
        TensorOpsGPU.crossEntropySoftmaxGradLossGpuDeviceTargetsDeviceAccumulate(
                logitsGpu,
                t.ceTargetsDevice,
                gradGpu,
                batch,
                seqLen,
                vocabSize,
                gradScaleOverTotal,
                t.fp16Matmul);
    }

    static int effectiveSampledCandidateCount(LLMTrainer t, int vocabSize) {
        return Math.clamp(t.config.sampledCeCandidates, 2, Math.max(2, vocabSize));
    }

    static boolean canDeviceSampledTrainForward(LLMTrainer t) {
        return t.config.usesSampledTrainLoss()
                && t.config.deviceLogitsTrainStep
                && t.config.deviceDecoderBackward
                && t.model.canFullGpuTrain()
                && t.model.isDeviceLogitsEnabled();
    }

    private static long mix64(long z) {
        z = (z ^ (z >>> 33)) * 0xff51afd7ed558ccdL;
        z = (z ^ (z >>> 33)) * 0xc4ceb9fe1a85ec53L;
        return z ^ (z >>> 33);
    }

    private static int deterministicCandidateIndex(long key, int vocabSize) {
        return (int) Long.remainderUnsigned(mix64(key), vocabSize);
    }

    private static boolean containsCandidate(int[] ids, int base, int used, int candidate) {
        for (int i = 0; i < used; i++) {
            if (ids[base + i] == candidate) {
                return true;
            }
        }
        return false;
    }

    private static int nextDistinctCandidate(
            int vocabSize, int excludedTarget, int[] ids, int base, int used, long key) {
        if (vocabSize <= 1) {
            return -1;
        }
        int candidate = deterministicCandidateIndex(key, vocabSize);
        for (int tries = 0; tries < vocabSize; tries++) {
            if (candidate != excludedTarget && !containsCandidate(ids, base, used, candidate)) {
                return candidate;
            }
            candidate++;
            if (candidate >= vocabSize) {
                candidate = 0;
            }
        }
        return -1;
    }

    static void ensureSampledCandidateDeviceBuffers(LLMTrainer t, int totalCandidateElems) {
        if (t.sampledCandidateIdsDevice == null || t.sampledCandidateIdsCapElems < totalCandidateElems) {
            if (t.sampledCandidateIdsDevice != null) {
                t.sampledCandidateIdsDevice.close();
            }
            t.sampledCandidateIdsDevice = GpuIntBuffer.allocate(totalCandidateElems);
            t.sampledCandidateIdsCapElems = totalCandidateElems;
        }
        if (t.sampledCandidateLogitsDevice == null || t.sampledCandidateFloatCapElems < totalCandidateElems) {
            if (t.sampledCandidateLogitsDevice != null) {
                t.sampledCandidateLogitsDevice.close();
            }
            if (t.sampledCandidateGradDevice != null) {
                t.sampledCandidateGradDevice.close();
            }
            t.sampledCandidateLogitsDevice = GpuFloatBuffer.allocate(totalCandidateElems);
            t.sampledCandidateGradDevice = GpuFloatBuffer.allocate(totalCandidateElems);
            t.sampledCandidateFloatCapElems = totalCandidateElems;
        }
    }

    static int prepareSampledCandidateIds(LLMTrainer t, Tensor target, int rows, int vocabSize, int candidates) {
        fillCeTargetsHostSanitized(t, target, rows, vocabSize);
        int total = rows * candidates;
        if (t.sampledCandidateIdsHostScratch == null || t.sampledCandidateIdsHostScratch.length < total) {
            t.sampledCandidateIdsHostScratch = new int[total];
        }
        int negativeCount = candidates - 1;
        if (t.sampledSharedNegativeScratch == null || t.sampledSharedNegativeScratch.length < negativeCount) {
            t.sampledSharedNegativeScratch = new int[negativeCount];
        }
        long sharedSeed =
                mix64((((long) t.globalStep + 1L) << 32) ^ ((long) rows << 8) ^ ((long) vocabSize << 1) ^ candidates);
        for (int j = 0; j < negativeCount; j++) {
            t.sampledSharedNegativeScratch[j] =
                    nextDistinctCandidate(
                            vocabSize,
                            -1,
                            t.sampledSharedNegativeScratch,
                            0,
                            j,
                            sharedSeed ^ ((long) (j + 1) * 0x9E3779B97F4A7C15L));
        }
        for (int row = 0; row < rows; row++) {
            int base = row * candidates;
            int targetId = t.ceHostTargetScratch[row];
            t.sampledCandidateIdsHostScratch[base] = targetId;
            if (targetId < 0) {
                for (int j = 1; j < candidates; j++) {
                    t.sampledCandidateIdsHostScratch[base + j] = -1;
                }
                continue;
            }
            int used = 1;
            for (int j = 0; j < negativeCount; j++) {
                int neg = t.sampledSharedNegativeScratch[j];
                if (neg == targetId || containsCandidate(t.sampledCandidateIdsHostScratch, base, used, neg)) {
                    neg =
                            nextDistinctCandidate(
                                    vocabSize,
                                    targetId,
                                    t.sampledCandidateIdsHostScratch,
                                    base,
                                    used,
                                    sharedSeed
                                            ^ ((long) (row + 1) * 0xD1B54A32D192ED03L)
                                            ^ ((long) (j + 1) * 0x94D049BB133111EBL));
                }
                t.sampledCandidateIdsHostScratch[base + used] = neg;
                used++;
            }
        }
        ensureSampledCandidateDeviceBuffers(t, total);
        t.sampledCandidateIdsDevice.copyFrom(t.sampledCandidateIdsHostScratch, 0, total);
        t.sampledTrainCandidatesPerRow = candidates;
        return candidates;
    }

    static float applySampledTrainLossAndGradDevice(LLMTrainer t, Tensor logits, Tensor target) {
        if (!t.config.deviceLogitsTrainStep || !t.model.hasDeviceSampledTrainLmHeadActivations()) {
            throw new IllegalStateException(
                    "sampled train loss requires sampled device forward (LM activations without full logits)");
        }
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int rows = batch * seqLen;
        int candidates = t.sampledTrainCandidatesPerRow;
        if (candidates <= 0) {
            throw new IllegalStateException("sampled train loss: candidates not prepared before forward");
        }
        Objects.requireNonNull(target, "target");
        if (t.sampledCandidateLogitsDevice == null
                || t.sampledCandidateGradDevice == null
                || t.sampledCandidateIdsDevice == null) {
            throw new IllegalStateException("sampled train buffers missing");
        }
        long need = (long) rows * candidates;
        if (t.sampledCandidateLogitsDevice.numFloats() < need
                || t.sampledCandidateGradDevice.numFloats() < need
                || t.sampledCandidateIdsDevice.numInts() < need) {
            throw new IllegalStateException("sampled train buffers too small for logits shape");
        }
        t.sampledCandidateGradDevice.clear();
        t.model.clearSampledTrainLossGrad();
        float loss =
                TensorOpsGPU.sampledCrossEntropyGradLossGpuDeviceFirstSlot(
                        t.sampledCandidateLogitsDevice,
                        t.sampledCandidateIdsDevice,
                        t.sampledCandidateGradDevice,
                        rows,
                        candidates,
                        ceFusedGradScaleOverTotal(t));
        t.model.setSampledTrainLossGrad(t.sampledCandidateIdsDevice, t.sampledCandidateGradDevice, candidates);
        return loss;
    }

    static float evaluateCrossEntropyLoss(LLMTrainer t, Tensor logits, Tensor target) {
        int len = logits.size();
        if (!TensorOpsGPU.shouldUseGpuCrossEntropy(len)) {
            return 0f;
        }
        int[] logitShape = logits.getShape();
        int batch = logitShape[0];
        int seqLen = logitShape[1];
        int vocabSize = logitShape[2];
        float[] logitData = logits.internalBuffer();
        float[] targetData = target.internalBuffer();
        if (t.evalCeGradScratch == null || t.evalCeGradScratch.length < len) {
            t.evalCeGradScratch = new float[len];
        }
        return TensorOpsGPU.crossEntropySoftmaxGradLossGpu(
                logitData, targetData, t.evalCeGradScratch, batch, seqLen, vocabSize, 0f);
    }

    static float evaluateCrossEntropyLossDevice(
            LLMTrainer t, Tensor target, GpuFloatBuffer logitsGpu, int batch, int seqLen, int vocabSize) {
        int len = batch * seqLen * vocabSize;
        if (!TensorOpsGPU.shouldUseGpuCrossEntropy(len)) {
            return 0f;
        }
        GpuFloatBuffer grad = t.model.ensureDeviceLogitsGradBuffer(len);
        grad.clear();
        return TensorOpsGPU.crossEntropySoftmaxGradLossGpuDevice(
                logitsGpu,
                target.internalBuffer(),
                grad,
                batch,
                seqLen,
                vocabSize,
                0f,
                t.fp16Matmul);
    }

    /**
     * Loss-only eval CE (шаг 3): без grad-буфера (аллокация/clear/запись ∂logits не нужны для eval).
     * Численно идентичен {@link #evaluateCrossEntropyLossDevice} (тот же расчёт loss), но без памяти/трафика градиента.
     */
    static float evaluateCrossEntropyLossDeviceLossOnly(
            LLMTrainer t, Tensor target, GpuFloatBuffer logitsGpu, int batch, int seqLen, int vocabSize) {
        int len = batch * seqLen * vocabSize;
        if (!TensorOpsGPU.shouldUseGpuCrossEntropy(len)) {
            return 0f;
        }
        return TensorOpsGPU.crossEntropySoftmaxGradLossGpuDeviceLossOnly(
                logitsGpu, target.internalBuffer(), batch, seqLen, vocabSize, t.fp16Matmul);
    }
}
