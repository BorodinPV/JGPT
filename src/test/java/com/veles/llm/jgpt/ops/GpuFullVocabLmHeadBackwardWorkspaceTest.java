package com.veles.llm.jgpt.ops;

import com.veles.llm.jgpt.TensorOpsGPU;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

/**
 * Шаг 2: workspace full-vocab backward переиспользует буферы после прогрева (без cudaMalloc на вызов) и
 * корректно переживает смену размера батча (grow-only: растёт только нужный буфер, при уменьшении не пересоздаёт).
 */
final class GpuFullVocabLmHeadBackwardWorkspaceTest {

    @Test
    void reuseAfterWarmupAndGrowOnlyAcrossBatchChange() {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        GpuFullVocabLmHeadBackwardWorkspace ws = GpuFullVocabLmHeadBackwardWorkspace.local();
        try {
            ws.ensure(16, 32, 48);
            long h = ws.getDHidden().devicePointer();
            long w = ws.getDWLmHead().devicePointer();
            long g = ws.getDGradBeforeNorm().devicePointer();
            long gg = ws.getDGGamma().devicePointer();

            // Повторный вызов той же формы — те же буферы (переиспользование, без реаллокации).
            ws.ensure(16, 32, 48);
            assertEquals(h, ws.getDHidden().devicePointer(), "dHidden должен переиспользоваться");
            assertEquals(w, ws.getDWLmHead().devicePointer(), "dWLmHead должен переиспользоваться");
            assertEquals(g, ws.getDGradBeforeNorm().devicePointer(), "dGradBeforeNorm должен переиспользоваться");
            assertEquals(gg, ws.getDGGamma().devicePointer(), "dGGamma должен переиспользоваться");

            // Рост числа строк (смена батча) — растут только rows-зависимые буферы.
            ws.ensure(32, 32, 48);
            assertNotEquals(h, ws.getDHidden().devicePointer(), "dHidden должен вырасти");
            assertNotEquals(g, ws.getDGradBeforeNorm().devicePointer(), "dGradBeforeNorm должен вырасти");
            assertEquals(w, ws.getDWLmHead().devicePointer(), "dWLmHead не зависит от rows");
            assertEquals(gg, ws.getDGGamma().devicePointer(), "dGGamma не зависит от rows");

            // Уменьшение обратно — grow-only сохраняет выросшие буферы (без реаллокации).
            long hBig = ws.getDHidden().devicePointer();
            ws.ensure(16, 32, 48);
            assertEquals(hBig, ws.getDHidden().devicePointer(), "grow-only: при уменьшении буфер не пересоздаётся");
        } finally {
            GpuFullVocabLmHeadBackwardWorkspace.releaseThreadLocal();
        }
    }
}
