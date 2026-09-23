package com.veles.llm.jgpt.ops;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import java.util.Random;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

/**
 * Device {@code stepSeed} + mix(layer, site) должен совпадать с явным {@link GpuDropout#seedFor} (граф читает
 * буфер, backward — тот же mix).
 */
class GpuDropoutStepSeedTest {

    private static final int N = 1 << 16;
    private static final float P = 0.1f;

    @AfterEach
    void tearDown() {
        GpuDropout.unfreezeStepSeedForTests();
        GpuDropout.configure(0f, 0f);
    }

    @Test
    void fromStepSeed_matchesExplicitSeedFor() {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        float[] src = new float[N];
        Random r = new Random(7);
        for (int i = 0; i < N; i++) {
            src[i] = (float) r.nextGaussian();
        }
        long step = 0x1234_5678_9ABC_DEF0L;
        int layer = 3;
        int site = GpuDropout.SITE_FFN;
        GpuDropout.configure(P, 0f);
        GpuDropout.freezeStepSeedForTests(step);
        GpuDropout.setCurrentLayer(layer);
        long mixed = GpuDropout.seedFor(layer, site);

        float[] viaBuf = new float[N];
        float[] viaArg = new float[N];
        try (GpuFloatBuffer a = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer b = GpuFloatBuffer.allocate(N)) {
            a.copyFrom(src, 0, N);
            GpuDropout.applyResidualBranchInPlace(a, N, site);
            a.copyTo(viaBuf, 0, N);

            a.copyFrom(src, 0, N);
            TensorOpsGPU.dropoutGpuDevice(a, b, N, P, mixed);
            b.copyTo(viaArg, 0, N);
        }
        assertArrayEquals(viaArg, viaBuf, 0f);

        GpuDropout.freezeStepSeedForTests(step + 1);
        float[] other = new float[N];
        try (GpuFloatBuffer a = GpuFloatBuffer.allocate(N)) {
            a.copyFrom(src, 0, N);
            GpuDropout.applyResidualBranchInPlace(a, N, site);
            a.copyTo(other, 0, N);
        }
        int diff = 0;
        for (int i = 0; i < N; i++) {
            if ((viaBuf[i] == 0f) != (other[i] == 0f)) {
                diff++;
            }
        }
        assertTrue(diff > 0, "new stepSeed must change the mask");
    }
}
