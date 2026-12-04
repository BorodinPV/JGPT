package com.veles.llm.jgpt.tts;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class AcousticBoundaryLossTest {
    @Test
    void deduplicatesOverlappingWindowsAndSkipsPaddingBoundaries() {
        int[] spans = {3, 1, 3, 2};
        boolean[] active = {true, true, true, true, true, true, true, false, false};
        assertArrayEquals(new boolean[]{false, true, true, true, true, true, false, false, false},
                AcousticBoundaryLoss.windows(spans, active));
    }

    @Test
    void ignoresCommonLevelAndMatchesFiniteDifferencesIncludingReplicatedEdges() {
        float[] residual = new float[80];
        for (int i = 0; i < residual.length; i++) residual[i] = (float) Math.sin(.71 * i);
        double[] gradient = new double[80];
        double original = AcousticBoundaryLoss.frame(residual, gradient, 80);
        for (int bin : new int[]{0, 1, 32, 78, 79}) {
            float v = residual[bin];
            residual[bin] = v + 1e-3f;
            double plus = AcousticBoundaryLoss.frame(residual, new double[80], 80);
            residual[bin] = v - 1e-3f;
            double minus = AcousticBoundaryLoss.frame(residual, new double[80], 80);
            residual[bin] = v;
            assertEquals((plus - minus) * AcousticBoundaryLoss.WEIGHT / (.002 * 80), gradient[bin], 1e-5);
        }
        for (int bin = 0; bin < residual.length; bin++) residual[bin] += 2;
        assertEquals(original, AcousticBoundaryLoss.frame(residual, new double[80], 80), 1e-5);
    }
}
