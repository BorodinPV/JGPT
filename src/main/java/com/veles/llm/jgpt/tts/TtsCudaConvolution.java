package com.veles.llm.jgpt.tts;

/** JNI entry point for the Rust/cuBLAS acoustic convolution. */
final class TtsCudaConvolution {
    static boolean configured() {
        return !System.getProperty("jgpt.tts.cuda.library", "").isBlank();
    }

    private static final class Library {
        static {
            System.load(System.getProperty("jgpt.tts.cuda.library"));
        }

        static void ensureLoaded() {}
    }

    private static final java.util.concurrent.atomic.AtomicLong TRAINING_STEPS =
            new java.util.concurrent.atomic.AtomicLong();

    static long beginStep() {
        return TRAINING_STEPS.incrementAndGet();
    }

    static void run(int frames, int width, int dilation, byte[] active, float[] input, float[] weights,
                    float[] upstream, float[] output, float[] dx, float[] dw) {
        run(0, 0, frames, width, dilation, active, input, weights, null, upstream, output, dx, dw, null);
    }

    static void run(long step, int layer, int frames, int width, int dilation,
                    byte[] active, float[] input, float[] weights, float[] bias, float[] upstream,
                    float[] output, float[] dx, float[] dw, float[] db) {
        Library.ensureLoaded();
        int status = convolution(step, layer, frames, width, dilation, active, input, weights, bias,
                upstream, output, dx, dw, db);
        if (status != 0) throw new IllegalStateException("JGPT CUDA acoustic convolution failed, status=" + status);
    }

    private static native int convolution(long step, int layer, int frames, int width, int dilation, byte[] active,
                                          float[] input, float[] weights, float[] bias, float[] upstream,
                                          float[] output, float[] dx, float[] dw, float[] db);

    private TtsCudaConvolution() {}
}
