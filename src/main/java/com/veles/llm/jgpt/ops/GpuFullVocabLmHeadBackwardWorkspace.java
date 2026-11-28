package com.veles.llm.jgpt.ops;

import com.veles.llm.jgpt.GpuFloatBuffer;

/**
 * Thread-local scratch для {@link TransformerBackward#backwardFullVocabLmHeadDevice}: четыре буфера
 * ({@code dHidden}, {@code dWLmHead}, {@code dGradBeforeNorm}, {@code dGGamma}) без {@code cudaMalloc} на каждый
 * микробатч (шаг 2: прежний full-vocab путь выделял ~75 МБ на микробатч и падал по VRAM OOM под давлением).
 *
 * <p><b>Память:</b> grow-only через {@link GpuBufferUtils#ensure}; при смене {@code (rows, dModel, vocabSize)}
 * перевыделяется только выросший буфер. Корректно переживает смену размера батча.
 *
 * <p><b>Потокобезопасность:</b> один экземпляр на поток; не передавать между потоками.
 *
 * <p><b>Жизненный цикл:</b> {@link GpuWorkspaceCleanup#releaseAllGpuWorkspacesThreadLocal()} или
 * {@link #releaseThreadLocal()} после {@link com.veles.llm.jgpt.TensorOpsGPU#synchronizeStream()}.
 */
final class GpuFullVocabLmHeadBackwardWorkspace {

    private static final ThreadLocal<GpuFullVocabLmHeadBackwardWorkspace> LOCAL =
            ThreadLocal.withInitial(GpuFullVocabLmHeadBackwardWorkspace::new);

    /** ∂L/∂normedHidden из LM head: [rows * dModel]. */
    private GpuFloatBuffer dHidden;
    /** ∂L/∂W LM head: [dModel * vocabSize]. */
    private GpuFloatBuffer dWLmHead;
    /** ∂L/∂x перед финальным RMSNorm: [rows * dModel]. */
    private GpuFloatBuffer dGradBeforeNorm;
    /** ∂L/∂gamma финального RMSNorm: [dModel]. */
    private GpuFloatBuffer dGGamma;

    GpuFullVocabLmHeadBackwardWorkspace() {}

    static GpuFullVocabLmHeadBackwardWorkspace local() {
        return LOCAL.get();
    }

    static void releaseThreadLocal() {
        GpuFullVocabLmHeadBackwardWorkspace w = LOCAL.get();
        if (w != null) {
            w.closeAllGpuBuffers();
        }
        LOCAL.remove();
    }

    /** Grow-only: не пересоздаёт при уменьшении; при смене размера батча растёт только нужный буфер. */
    void ensure(int rows, int dModel, int vocabSize) {
        if (rows <= 0 || dModel <= 0 || vocabSize <= 0) {
            throw new IllegalArgumentException(
                    "rows/dModel/vocabSize must be positive: rows=" + rows + ", dModel=" + dModel + ", vocab=" + vocabSize);
        }
        long flat = GpuBufferUtils.mulExact("rows*dModel", (long) rows, (long) dModel);
        long head = GpuBufferUtils.mulExact("dModel*vocabSize", (long) dModel, (long) vocabSize);
        dHidden = GpuBufferUtils.ensure(dHidden, flat);
        dWLmHead = GpuBufferUtils.ensure(dWLmHead, head);
        dGradBeforeNorm = GpuBufferUtils.ensure(dGradBeforeNorm, flat);
        dGGamma = GpuBufferUtils.ensure(dGGamma, dModel);
    }

    GpuFloatBuffer getDHidden() {
        return dHidden;
    }

    GpuFloatBuffer getDWLmHead() {
        return dWLmHead;
    }

    GpuFloatBuffer getDGradBeforeNorm() {
        return dGradBeforeNorm;
    }

    GpuFloatBuffer getDGGamma() {
        return dGGamma;
    }

    private void closeAllGpuBuffers() {
        dHidden = GpuBufferUtils.closeAndNull(dHidden);
        dWLmHead = GpuBufferUtils.closeAndNull(dWLmHead);
        dGradBeforeNorm = GpuBufferUtils.closeAndNull(dGradBeforeNorm);
        dGGamma = GpuBufferUtils.closeAndNull(dGGamma);
    }
}
