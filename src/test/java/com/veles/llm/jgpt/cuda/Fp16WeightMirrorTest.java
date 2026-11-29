package com.veles.llm.jgpt.cuda;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.veles.llm.jgpt.GpuFloatBuffer;
import com.veles.llm.jgpt.TensorOpsGPU;
import com.veles.llm.jgpt.training.AdamOptimizer;
import java.util.List;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

class Fp16WeightMirrorTest {
    @Test
    void mirrorsFollowUploadAndBothAdamPaths() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable() && TensorOpsGPU.useFp16Matmul());
        try (GpuTensor weight = GpuTensor.allocate(new int[] {16, 16});
                GpuTensor m = GpuTensor.allocate(new int[] {16, 16});
                GpuTensor v = GpuTensor.allocate(new int[] {16, 16});
                GpuTensor other = GpuTensor.allocate(new int[] {16, 16});
                GpuTensor otherM = GpuTensor.allocate(new int[] {16, 16});
                GpuTensor otherV = GpuTensor.allocate(new int[] {16, 16});
                GpuFloatBuffer input = GpuFloatBuffer.allocate(256);
                GpuFloatBuffer reference = GpuFloatBuffer.allocate(256);
                GpuFloatBuffer actual = GpuFloatBuffer.allocate(256);
                GpuFloatBuffer plain = GpuFloatBuffer.allocate(256)) {
            float[] values = new float[256];
            for (int i = 0; i < values.length; i++) values[i] = (i % 17 - 8) * 0.01f;
            input.copyFrom(values, 0, values.length);
            weight.uploadFrom(values);
            assertTrue(TensorOpsGPU.registerFp16Weight(weight.devicePointer(), 256));
            compare(weight, input, plain, actual, reference);
            for (int i = 0; i < values.length; i++) values[i] += 0.25f;
            weight.uploadFrom(values);
            compare(weight, input, plain, actual, reference);
            weight.zeroGrad();
            weight.gradBuffer().copyFrom(values, 0, values.length);
            other.zeroGrad();
            other.gradBuffer().copyFrom(values, 0, values.length);
            AdamOptimizer optimizer = new AdamOptimizer(0.01f, 0.9f, 0.999f, 1e-8f, 0.1f);
            optimizer.beginStep();
            optimizer.stepGpu(weight, m, v);
            compare(weight, input, plain, actual, reference);
            optimizer.beginStep();
            optimizer.stepAllGpu(List.of(weight, other), List.of(m, otherM), List.of(v, otherV));
            compare(weight, input, plain, actual, reference);
        }
    }

    @Test
    void capturedGemmSeesUpdatedMirror() {
        Assumptions.assumeTrue(TensorOpsGPU.isGpuAvailable() && TensorOpsGPU.useFp16Matmul());
        try (GpuTensor weight = GpuTensor.allocate(new int[] {16, 16});
                GpuFloatBuffer input = GpuFloatBuffer.allocate(256);
                GpuFloatBuffer output = GpuFloatBuffer.allocate(256)) {
            float[] values = new float[256];
            java.util.Arrays.fill(values, 1f);
            weight.uploadFrom(values);
            input.copyFrom(values, 0, values.length);
            assertTrue(TensorOpsGPU.registerFp16Weight(weight.devicePointer(), 256));
            TensorOpsGPU.matmulGpuDeviceEx(input, weight.dataBuffer(), output, 16, 16, 16, false, false);
            TensorOpsGPU.synchronizeStream();
            assertTrue(TensorOpsGPU.cudaStreamBeginCapture());
            long graph = 0;
            try {
                TensorOpsGPU.matmulGpuDeviceEx(input, weight.dataBuffer(), output, 16, 16, 16, false, false);
                graph = TensorOpsGPU.cudaStreamEndCaptureAndInstantiate();
                assertTrue(graph != 0);
                java.util.Arrays.fill(values, 2f);
                weight.uploadFrom(values);
                assertTrue(TensorOpsGPU.cudaGraphExecLaunch(graph));
                output.copyTo(values, 0, values.length);
                float[] expected = new float[256];
                java.util.Arrays.fill(expected, 32f);
                assertArrayEquals(expected, values, 0f);
            } finally {
                TensorOpsGPU.abortCudaStreamCaptureIfActive();
                if (graph != 0) TensorOpsGPU.cudaGraphExecDestroy(graph);
            }
        }
    }

    private static void compare(GpuTensor weight, GpuFloatBuffer input, GpuFloatBuffer plain,
            GpuFloatBuffer actual, GpuFloatBuffer reference) {
        float[] weights = new float[256];
        weight.downloadTo(weights, 0, weights.length);
        plain.copyFrom(weights, 0, weights.length);
        for (boolean transpose : new boolean[] {false, true}) {
            TensorOpsGPU.matmulGpuDeviceEx(input, weight.dataBuffer(), actual, 16, 16, 16, false, transpose);
            TensorOpsGPU.matmulGpuDeviceEx(input, plain, reference, 16, 16, 16, false, transpose);
            float[] got = new float[256];
            float[] expected = new float[256];
            actual.copyTo(got, 0, got.length);
            reference.copyTo(expected, 0, expected.length);
            assertArrayEquals(expected, got, 1e-6f);
        }
    }
}
