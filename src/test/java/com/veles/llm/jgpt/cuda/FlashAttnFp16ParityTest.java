package com.veles.llm.jgpt.cuda;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.GpuHalfBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;

import java.util.Random;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * FlashAttention native vs causal softmax reference. При {@code JGPT_FP16_MATMUL=1} — WMMA QK^T + FP16 I/O.
 */
class FlashAttnFp16ParityTest {

    private static final int DH = TensorOpsGPU.FLASH_ATTENTION_D_HEAD;

    @Test
    void forwardMatchesCausalSoftmax() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable(), "CUDA");
        compareForward(2, 64, 0x61);
        compareForward(1, 128, 0x62);
        compareForwardHeads(2, 4, 64, 0x63);
    }

    @Test
    void forwardMatchesCausalSoftmax_dHead32And64() {
        Assumptions.assumeTrue(
                TensorOpsGPU.isGpuAvailable() && TensorOpsGPU.cudnnSdpaAvailable(), "cuDNN SDPA");
        Assumptions.assumeTrue(TensorOpsGPU.flashAttentionKernelSupportsHeadDim(32), "FA d_head=32");
        Assumptions.assumeTrue(TensorOpsGPU.flashAttentionKernelSupportsHeadDim(64), "FA d_head=64");
        compareForwardHeadsDh(2, 2, 64, 32, 0x91);
        compareForwardHeadsDh(1, 2, 64, 64, 0x92);
    }

    @Test
    void backwardMatchesReference() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable(), "CUDA");
        compareBackward(2, 64, 0x71);
        compareBackwardHeads(2, 4, 64, 0x72);
    }

    @Test
    void customFlashForwardAndBackwardCanReplayFromCudaGraph() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable() && !TensorOpsGPU.cudnnSdpaAvailable(),
                "Custom FlashAttention (set JGPT_CUDNN_SDPA=0)");
        int s = 129;
        int n = s * DH;
        float scale = 1f / (float) Math.sqrt(DH);
        try (GpuFloatBuffer q = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer k = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer v = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer output = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer lse = GpuFloatBuffer.allocate(s);
                GpuFloatBuffer dOutput = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dq = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dk = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dv = GpuFloatBuffer.allocate(n)) {
            q.copyFrom(randn(n, 0xC1), 0, n);
            k.copyFrom(randn(n, 0xC2), 0, n);
            v.copyFrom(randn(n, 0xC3), 0, n);
            dOutput.copyFrom(randn(n, 0xC4), 0, n);
            Runnable flash = () -> {
                TensorOpsGPU.flashAttentionForwardGpuDeviceResident(q, k, v, output, lse, 1, s, DH, scale, 1);
                TensorOpsGPU.flashAttentionBackwardGpuDeviceResident(
                        q, k, v, output, dOutput, lse, dq, dk, dv, 1, s, DH, scale, 1);
            };
            flash.run(); // Preallocate the backward scratch before capture.
            GpuFloatBuffer[] buffers = {output, lse, dq, dk, dv};
            int[] lengths = {n, s, n, n, n};
            float[][] expected = new float[buffers.length][];
            for (int i = 0; i < buffers.length; i++) {
                expected[i] = new float[lengths[i]];
                buffers[i].copyTo(expected[i], 0, lengths[i]);
                float[] poison = new float[lengths[i]];
                java.util.Arrays.fill(poison, Float.NaN);
                buffers[i].copyFrom(poison, 0, lengths[i]);
            }
            long graph = 0;
            try {
                assertTrue(TensorOpsGPU.cudaStreamBeginCapture(), "begin FlashAttention graph");
                flash.run();
                graph = TensorOpsGPU.cudaStreamEndCaptureAndInstantiate();
                assertTrue(graph != 0, "instantiate FlashAttention graph");
                assertTrue(TensorOpsGPU.cudaGraphExecLaunch(graph), "replay FlashAttention graph");
                for (int i = 0; i < buffers.length; i++) {
                    float[] actual = new float[lengths[i]];
                    buffers[i].copyTo(actual, 0, lengths[i]);
                    assertClose(expected[i], actual, 1e-6f, "captured FlashAttention output " + i);
                }
            } finally {
                TensorOpsGPU.abortCudaStreamCaptureIfActive();
                if (graph != 0) {
                    TensorOpsGPU.cudaGraphExecDestroy(graph);
                }
            }
        }
    }

    @Test
    void backwardMatchesReference_dHead32() {
        Assumptions.assumeTrue(
                TensorOpsGPU.isGpuAvailable() && TensorOpsGPU.cudnnSdpaAvailable(), "cuDNN SDPA");
        Assumptions.assumeTrue(TensorOpsGPU.flashAttentionKernelSupportsHeadDim(32), "FA d_head=32");
        compareBackwardHeadsDh(2, 2, 64, 32, 0x93);
    }

    @Test
    void packedHalfForwardMatchesFloatPath() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable() && TensorOpsGPU.cudnnSdpaAvailable(), "cuDNN");
        int batch = 2;
        int heads = 4;
        int s = 64;
        int bh = batch * heads;
        int n = bh * s * DH;
        float[] q = randn(n, 0x81);
        float[] k = randn(n, 0x82);
        float[] v = randn(n, 0x83);
        float scale = 1f / (float) Math.sqrt(DH);
        try (GpuFloatBuffer dQ = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dK = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dV = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dO = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dLse = GpuFloatBuffer.allocate(bh * s);
                GpuHalfBuffer hQ = GpuHalfBuffer.allocate(n);
                GpuHalfBuffer hK = GpuHalfBuffer.allocate(n);
                GpuHalfBuffer hV = GpuHalfBuffer.allocate(n);
                GpuHalfBuffer hO = GpuHalfBuffer.allocate(n);
                GpuFloatBuffer dOHalf = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dLseHalf = GpuFloatBuffer.allocate(bh * s)) {
            dQ.copyFrom(q, 0, n);
            dK.copyFrom(k, 0, n);
            dV.copyFrom(v, 0, n);
            TensorOpsGPU.flashAttentionForwardGpuDeviceResident(dQ, dK, dV, dO, dLse, bh, s, DH, scale, heads);
            TensorOpsGPU.convertFloatDeviceToHalfDevice(dQ.devicePointer(), hQ.devicePointer(), n);
            TensorOpsGPU.convertFloatDeviceToHalfDevice(dK.devicePointer(), hK.devicePointer(), n);
            TensorOpsGPU.convertFloatDeviceToHalfDevice(dV.devicePointer(), hV.devicePointer(), n);
            assertTrue(
                    TensorOpsGPU.flashAttentionForwardGpuDeviceResidentHalf(
                            hQ.devicePointer(),
                            hK.devicePointer(),
                            hV.devicePointer(),
                            hO.devicePointer(),
                            dLseHalf,
                            bh,
                            s,
                            DH,
                            scale,
                            heads));
            TensorOpsGPU.convertHalfDeviceToFloatDevice(hO.devicePointer(), dOHalf.devicePointer(), n);
            TensorOpsGPU.synchronizeStream();
            float[] fromFloat = new float[n];
            float[] fromHalf = new float[n];
            dO.copyTo(fromFloat, 0, n);
            dOHalf.copyTo(fromHalf, 0, n);
            assertClose(fromFloat, fromHalf, 2e-3f, "O packed-half");
        }
    }

    private static void compareForward(int bh, int s, int seed) {
        compareForwardHeads(bh, 1, s, seed);
    }

    private static void compareForwardHeads(int batch, int heads, int s, int seed) {
        compareForwardHeadsDh(batch, heads, s, DH, seed);
    }

    private static void compareForwardHeadsDh(int batch, int heads, int s, int dh, int seed) {
        int bh = batch * heads;
        int n = bh * s * dh;
        float[] q = randn(n, seed);
        float[] k = randn(n, seed + 1);
        float[] v = randn(n, seed + 2);
        float scale = 1f / (float) Math.sqrt(dh);
        float[] expO = new float[n];
        float[] expLse = new float[bh * s];
        cpuForward(q, k, v, expO, expLse, bh, s, dh, scale);

        try (GpuFloatBuffer dQ = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dK = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dV = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dO = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer dLse = GpuFloatBuffer.allocate(bh * s)) {
            dQ.copyFrom(q, 0, n);
            dK.copyFrom(k, 0, n);
            dV.copyFrom(v, 0, n);
            TensorOpsGPU.flashAttentionForwardGpuDeviceResident(dQ, dK, dV, dO, dLse, bh, s, dh, scale, heads);
            TensorOpsGPU.synchronizeStream();
            float[] gotO = new float[n];
            float[] gotLse = new float[bh * s];
            dO.copyTo(gotO, 0, n);
            dLse.copyTo(gotLse, 0, bh * s);
            float tol = TensorOpsGPU.cudnnSdpaAvailable() || TensorOpsGPU.useFp16Matmul() ? 4e-2f : 2e-3f;
            assertClose(expO, gotO, tol, "O");
            assertClose(expLse, gotLse, tol, "LSE");
        }
    }

    private static void compareBackward(int bh, int s, int seed) {
        compareBackwardHeads(bh, 1, s, seed);
    }

    private static void compareBackwardHeads(int batch, int heads, int s, int seed) {
        compareBackwardHeadsDh(batch, heads, s, DH, seed);
    }

    private static void compareBackwardHeadsDh(int batch, int heads, int s, int dh, int seed) {
        int bh = batch * heads;
        int n = bh * s * dh;
        float[] q = randn(n, seed);
        float[] k = randn(n, seed + 1);
        float[] v = randn(n, seed + 2);
        float[] dO = randn(n, seed + 3);
        float scale = 1f / (float) Math.sqrt(dh);
        float[] o = new float[n];
        float[] lse = new float[bh * s];
        cpuForward(q, k, v, o, lse, bh, s, dh, scale);
        float[] expDq = new float[n];
        float[] expDk = new float[n];
        float[] expDv = new float[n];
        cpuBackward(q, k, v, o, dO, lse, expDq, expDk, expDv, bh, s, dh, scale);

        try (GpuFloatBuffer gQ = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gK = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gV = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gO = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gDo = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gLse = GpuFloatBuffer.allocate(bh * s);
                GpuFloatBuffer gDq = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gDk = GpuFloatBuffer.allocate(n);
                GpuFloatBuffer gDv = GpuFloatBuffer.allocate(n)) {
            gQ.copyFrom(q, 0, n);
            gK.copyFrom(k, 0, n);
            gV.copyFrom(v, 0, n);
            gO.copyFrom(o, 0, n);
            gDo.copyFrom(dO, 0, n);
            gLse.copyFrom(lse, 0, bh * s);
            TensorOpsGPU.flashAttentionBackwardGpuDeviceResident(
                    gQ, gK, gV, gO, gDo, gLse, gDq, gDk, gDv, bh, s, dh, scale, heads);
            TensorOpsGPU.synchronizeStream();
            float[] gotDq = new float[n];
            float[] gotDk = new float[n];
            float[] gotDv = new float[n];
            gDq.copyTo(gotDq, 0, n);
            gDk.copyTo(gotDk, 0, n);
            gDv.copyTo(gotDv, 0, n);
            float tol = TensorOpsGPU.cudnnSdpaAvailable() || TensorOpsGPU.useFp16Matmul() ? 8e-2f : 3e-3f;
            assertClose(expDq, gotDq, tol, "dQ");
            assertClose(expDk, gotDk, tol, "dK");
            assertClose(expDv, gotDv, tol, "dV");
        }
    }

    private static void cpuForward(
            float[] q, float[] k, float[] v, float[] o, float[] lse, int bh, int s, int dh, float scale) {
        for (int b = 0; b < bh; b++) {
            for (int i = 0; i < s; i++) {
                float max = Float.NEGATIVE_INFINITY;
                float[] scores = new float[s];
                for (int j = 0; j <= i; j++) {
                    float dot = 0f;
                    for (int d = 0; d < dh; d++) {
                        dot += q[(b * s + i) * dh + d] * k[(b * s + j) * dh + d];
                    }
                    scores[j] = dot * scale;
                    max = Math.max(max, scores[j]);
                }
                float sum = 0f;
                for (int j = 0; j <= i; j++) {
                    scores[j] = (float) Math.exp(scores[j] - max);
                    sum += scores[j];
                }
                float inv = 1f / sum;
                lse[b * s + i] = max + (float) Math.log(sum);
                for (int d = 0; d < dh; d++) {
                    float acc = 0f;
                    for (int j = 0; j <= i; j++) {
                        acc += scores[j] * inv * v[(b * s + j) * dh + d];
                    }
                    o[(b * s + i) * dh + d] = acc;
                }
            }
        }
    }

    private static void cpuBackward(
            float[] q,
            float[] k,
            float[] v,
            float[] o,
            float[] dO,
            float[] lse,
            float[] dQ,
            float[] dK,
            float[] dV,
            int bh,
            int s,
            int dh,
            float scale) {
        for (int b = 0; b < bh; b++) {
            for (int i = 0; i < s; i++) {
                float di = 0f;
                for (int d = 0; d < dh; d++) {
                    di += dO[(b * s + i) * dh + d] * o[(b * s + i) * dh + d];
                }
                for (int j = 0; j <= i; j++) {
                    float dot = 0f;
                    for (int t = 0; t < dh; t++) {
                        dot += q[(b * s + i) * dh + t] * k[(b * s + j) * dh + t];
                    }
                    float p = (float) Math.exp(dot * scale - lse[b * s + i]);
                    float dp = 0f;
                    for (int t = 0; t < dh; t++) {
                        dp += dO[(b * s + i) * dh + t] * v[(b * s + j) * dh + t];
                    }
                    float ds = p * (dp - di) * scale;
                    for (int t = 0; t < dh; t++) {
                        dQ[(b * s + i) * dh + t] += ds * k[(b * s + j) * dh + t];
                        dK[(b * s + j) * dh + t] += ds * q[(b * s + i) * dh + t];
                        dV[(b * s + j) * dh + t] += p * dO[(b * s + i) * dh + t];
                    }
                }
            }
        }
    }

    private static float[] randn(int n, int seed) {
        Random r = new Random(seed);
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = r.nextFloat() * 2f - 1f;
        }
        return a;
    }

    private static void assertClose(float[] expected, float[] actual, float eps, String name) {
        float maxAbs = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxAbs = Math.max(maxAbs, Math.abs(expected[i] - actual[i]));
            assertEquals(expected[i], actual[i], eps, name + "[" + i + "]");
        }
        assertTrue(maxAbs < eps * 8f || maxAbs < 0.2f, name + " maxAbs=" + maxAbs);
    }
}
