package com.veles.llm.jgpt.cuda;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** Fused SwiGLU act/backward matches the old sigmoid + mul chain. */
class SwigluFusedGpuTest {

    private static final int N = 1 << 16;

    private static float sigmoid(float x) {
        if (x >= 20f) {
            return 1f;
        }
        if (x <= -20f) {
            return 0f;
        }
        return 1f / (1f + (float) Math.exp(-x));
    }

    @Test
    void actAndBackwardMatchDecomposed() {
        if (!TensorOpsGPU.isGpuAvailable()) {
            return;
        }
        Random r = new Random(3);
        float[] h1 = new float[N];
        float[] gate = new float[N];
        float[] dHact = new float[N];
        for (int i = 0; i < N; i++) {
            h1[i] = (float) r.nextGaussian();
            gate[i] = (float) r.nextGaussian() * 4f;
            dHact[i] = (float) r.nextGaussian();
        }
        float[] hActF = new float[N];
        float[] dH1F = new float[N];
        float[] dGateF = new float[N];
        float[] hActR = new float[N];
        float[] dH1R = new float[N];
        float[] dGateR = new float[N];
        try (GpuFloatBuffer bh1 = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bg = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bAct = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bDh = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bDh1 = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bDg = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bSig = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bSw = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bDsw = GpuFloatBuffer.allocate(N);
                GpuFloatBuffer bDsig = GpuFloatBuffer.allocate(N)) {
            bh1.copyFrom(h1, 0, N);
            bg.copyFrom(gate, 0, N);
            TensorOpsGPU.swigluActGpuDevice(bh1, bg, bAct, N);
            bAct.copyTo(hActF, 0, N);

            bDh.copyFrom(dHact, 0, N);
            bDh1.clear();
            bDg.clear();
            TensorOpsGPU.swigluBackwardGpuDevice(bDh, bh1, bg, bDh1, bDg, N);
            bDh1.copyTo(dH1F, 0, N);
            bDg.copyTo(dGateF, 0, N);

            TensorOpsGPU.sigmoidGpuDevice(bg, bSig, N);
            TensorOpsGPU.multiplyGpuDevice(bg, bSig, bSw, N);
            TensorOpsGPU.multiplyGpuDevice(bh1, bSw, bAct, N);
            bAct.copyTo(hActR, 0, N);
            bDh1.clear();
            bDg.clear();
            bDsw.clear();
            bDsig.clear();
            TensorOpsGPU.multiplyBackwardGpuDevice(bDh, bh1, bSw, bDh1, bDsw, N);
            TensorOpsGPU.multiplyBackwardGpuDevice(bDsw, bg, bSig, bDg, bDsig, N);
            TensorOpsGPU.sigmoidBackwardGpuDevice(bDsig, bg, bDg, N);
            bDh1.copyTo(dH1R, 0, N);
            bDg.copyTo(dGateR, 0, N);
        }
        for (int i = 0; i < N; i++) {
            float s = sigmoid(gate[i]);
            float silu = gate[i] * s;
            assertEquals(h1[i] * silu, hActF[i], 1e-4f, "act " + i);
            assertEquals(hActR[i], hActF[i], 1e-4f, "act vs chain " + i);
            assertEquals(dH1R[i], dH1F[i], 2e-4f, "dH1 " + i);
            assertEquals(dGateR[i], dGateF[i], 2e-4f, "dGate " + i);
        }
    }
}
