package com.veles.llm.jgpt.training;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Шаг 3: выборка eval воспроизводима и покрывает весь val (не фиксированный префикс). */
final class EvalSamplingTest {

    @Test
    void legacy64IsPrefix() {
        EvalSampling s = EvalSampling.of(EvalSampling.Mode.LEGACY64, 64, 28525);
        assertEquals(64, s.batchIndices.length);
        assertEquals(0, s.batchIndices[0]);
        assertEquals(63, s.batchIndices[63]);
    }

    @Test
    void sampleSpreadsAcrossWholeVal() {
        EvalSampling s = EvalSampling.of(EvalSampling.Mode.SAMPLE, 64, 28525);
        assertEquals(64, s.batchIndices.length);
        assertEquals(0, s.batchIndices[0]);
        // последний индекс близок к концу val, а не к 63
        assertTrue(s.batchIndices[63] > 28000, "выборка должна доходить до конца val");
        // строго возрастает (без повторов)
        for (int i = 1; i < s.batchIndices.length; i++) {
            assertTrue(s.batchIndices[i] > s.batchIndices[i - 1]);
        }
    }

    @Test
    void sampleIsReproducible() {
        int[] a = EvalSampling.evenlySpaced(64, 28525);
        int[] b = EvalSampling.evenlySpaced(64, 28525);
        assertArrayEquals(a, b);
    }

    @Test
    void fullCoversAll() {
        EvalSampling s = EvalSampling.of(EvalSampling.Mode.FULL, 64, 100);
        assertEquals(100, s.batchIndices.length);
        assertEquals(99, s.batchIndices[99]);
    }

    @Test
    void sampleClampsToAvailable() {
        EvalSampling s = EvalSampling.of(EvalSampling.Mode.SAMPLE, 64, 10);
        assertEquals(10, s.batchIndices.length);
    }

    @Test
    void labelRecordsMethodAndSize() {
        EvalSampling s = EvalSampling.of(EvalSampling.Mode.SAMPLE, 64, 28525);
        assertEquals("sample:64/28525", s.label());
    }
}
