/* JNI: OnLoad/Unload + matmul (host, fp16, batched, device, QKV/FFN)
 *
 * Included only from jgpt_cuda.cu (single translation unit).
 */

#include "jgpt_cuda_jni_raii.cuh"
#include "jgpt_cuda_fp16_device_gemm.h"

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_setDeviceFp16GemmEnabled0(
    JNIEnv* env, jclass clazz, jboolean enabled) {
    (void) env;
    (void) clazz;
    jgpt_device_fp16_gemm_set(enabled == JNI_TRUE ? 1 : 0);
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* reserved) {
    (void) vm; (void) reserved;
    printf("[TensorOpsGPU] cuBLAS will be initialized per-thread (TF32, or FP16 GemmEx if JGPT_FP16_MATMUL=1)\n");
    return JNI_VERSION_1_8;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* reserved) {
    (void) vm; (void) reserved;
    jgpt_cuda_cleanup_thread_resources();
    jgpt_cuda_destroy_stream();
}

// ========== MATMUL (SGEMM + TF32) ==========

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGPU(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_C,
    jint M, jint K, jint N) {

    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }
    if (check_size_overflow(M, K, sizeof(float)) ||
        check_size_overflow(K, N, sizeof(float)) ||
        check_size_overflow(M, N, sizeof(float))) {
        fprintf(stderr, "matmulGPU: size overflow M=%d K=%d N=%d\n", M, K, N);
        return;
    }

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    if (!A_scope || !B_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mm_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;

    float *pA = nullptr, *pB = nullptr, *pC = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, size_C, &pA, &pB, &pC);

    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr && pC != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS Sgemm error: status %d\n", (int)st);
        return;
    }

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;

    if ((pin_ok == 0 || pin_ok == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

// ========== FP16 MATMUL ==========

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGPUFp16(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_C,
    jint M, jint K, jint N) {

    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }
    if (check_size_overflow(M, K, sizeof(float)) ||
        check_size_overflow(K, N, sizeof(float)) ||
        check_size_overflow(M, N, sizeof(float))) {
        fprintf(stderr, "matmulGPUFp16: size overflow\n");
        return;
    }

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    if (!A_scope || !B_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mm_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;

    float *pA = nullptr, *pB = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, 0, &pA, &pB, nullptr);

    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    size_t nelemA = (size_t)M * K;
    size_t nelemB = (size_t)K * N;
    if (nelemA > INT_MAX || nelemB > INT_MAX) {
        fprintf(stderr, "matmulGPUFp16: buffer too large for kernel\n");
        return;
    }

    __half *d_Ah = nullptr, *d_Bh = nullptr;
    if (mm_ensure_half_AB(nelemA, nelemB, &d_Ah, &d_Bh) != 0) return;

    if (!launch_float_to_half(d_A, d_Ah, (int)nelemA) ||
        !launch_float_to_half(d_B, d_Bh, (int)nelemB)) {
        fprintf(stderr, "matmulGPUFp16: float→half conversion failed\n");
        return;
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                     d_Bh, CUDA_R_16F, N, d_Ah, CUDA_R_16F, K, &beta,
                                     d_C, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS GemmEx (FP16) error: status %d\n", (int)st);
        return;
    }

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;

    float *pC = nullptr;
    int pin_c = host_pin_ensure(0, 0, size_C, nullptr, nullptr, &pC);
    if ((pin_c == 0 || pin_c == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

// ========== BATCHED MATMUL (FULL VERSION) ==========

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulBatchedGPU(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_C,
    jint M, jint K, jint N, jint batchCount) {
    (void) clazz;
    if (batchCount <= 0 || M <= 0 || K <= 0 || N <= 0) return;

    jsize lenA = env->GetArrayLength(h_A);
    jsize lenB = env->GetArrayLength(h_B);
    jsize lenC = env->GetArrayLength(h_C);
    long long expectedA = (long long) batchCount * (long long) M * (long long) K;
    long long expectedB = (long long) batchCount * (long long) K * (long long) N;
    long long expectedC = (long long) batchCount * (long long) M * (long long) N;
    if ((long long) lenA != expectedA || (long long) lenB != expectedB || (long long) lenC != expectedC) {
        fprintf(stderr, "[TensorOpsGPU] matmulBatchedGPU: buffer size mismatch\n");
        return;
    }

    if (jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) M, (size_t) K) ||
            jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) K, (size_t) N) ||
            jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) M, (size_t) N)) {
        fprintf(stderr, "[TensorOpsGPU] matmulBatchedGPU: tensor size overflow\n");
        return;
    }

    size_t numA = (size_t) batchCount * (size_t) M * (size_t) K;
    size_t numB = (size_t) batchCount * (size_t) K * (size_t) N;
    size_t numC = (size_t) batchCount * (size_t) M * (size_t) N;

    if (check_size_overflow(numA, sizeof(float), 1) ||
        check_size_overflow(numB, sizeof(float), 1) ||
        check_size_overflow(numC, sizeof(float), 1)) {
        fprintf(stderr, "matmulBatchedGPU: size overflow\n");
        return;
    }

    size_t size_A = numA * sizeof(float);
    size_t size_B = numB * sizeof(float);
    size_t size_C = numC * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    if (!A_scope || !B_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mb_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;

    float *pA = nullptr, *pB = nullptr, *pC = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, size_C, &pA, &pB, &pC);

    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr && pC != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    long long strideA_elems = (long long) M * (long long) K;
    long long strideB_elems = (long long) K * (long long) N;
    long long strideC_elems = (long long) M * (long long) N;

    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        d_B, N, strideB_elems, d_A, K, strideA_elems, &beta, d_C, N, strideC_elems, batchCount);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS SgemmStridedBatched error: status %d\n", (int)st);
        return;
    }

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;

    if ((pin_ok == 0 || pin_ok == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulBatchedGPUFp16(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_C,
    jint M, jint K, jint N, jint batchCount) {
    (void) clazz;
    if (batchCount <= 0 || M <= 0 || K <= 0 || N <= 0) return;

    jsize lenA = env->GetArrayLength(h_A);
    jsize lenB = env->GetArrayLength(h_B);
    jsize lenC = env->GetArrayLength(h_C);
    long long expectedA = (long long) batchCount * (long long) M * (long long) K;
    long long expectedB = (long long) batchCount * (long long) K * (long long) N;
    long long expectedC = (long long) batchCount * (long long) M * (long long) N;
    if ((long long) lenA != expectedA || (long long) lenB != expectedB || (long long) lenC != expectedC) {
        fprintf(stderr, "[TensorOpsGPU] matmulBatchedGPUFp16: buffer size mismatch\n");
        return;
    }

    if (jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) M, (size_t) K) ||
            jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) K, (size_t) N) ||
            jgpt_alloc_volume3d_float_overflows((size_t) batchCount, (size_t) M, (size_t) N)) {
        fprintf(stderr, "[TensorOpsGPU] matmulBatchedGPUFp16: tensor size overflow\n");
        return;
    }

    size_t numA = (size_t) batchCount * (size_t) M * (size_t) K;
    size_t numB = (size_t) batchCount * (size_t) K * (size_t) N;
    size_t numC = (size_t) batchCount * (size_t) M * (size_t) N;

    if (check_size_overflow(numA, sizeof(float), 1) ||
        check_size_overflow(numB, sizeof(float), 1) ||
        check_size_overflow(numC, sizeof(float), 1)) {
        fprintf(stderr, "matmulBatchedGPUFp16: size overflow\n");
        return;
    }

    size_t size_A = numA * sizeof(float);
    size_t size_B = numB * sizeof(float);
    size_t size_C = numC * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    if (!A_scope || !B_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mb_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;

    float *pA = nullptr, *pB = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, 0, &pA, &pB, nullptr);

    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    if (numA > (size_t) INT_MAX || numB > (size_t) INT_MAX) {
        fprintf(stderr, "[TensorOpsGPU] matmulBatchedGPUFp16: buffer too large for int kernel count\n");
        return;
    }

    __half *d_Ah = nullptr, *d_Bh = nullptr;
    if (mb_ensure_half_AB(numA, numB, &d_Ah, &d_Bh) != 0) return;

    if (!launch_float_to_half(d_A, d_Ah, (int) numA) ||
        !launch_float_to_half(d_B, d_Bh, (int) numB)) {
        fprintf(stderr, "matmulBatchedGPUFp16: float→half conversion failed\n");
        return;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    long long strideA_elems = (long long) M * (long long) K;
    long long strideB_elems = (long long) K * (long long) N;
    long long strideC_elems = (long long) M * (long long) N;

    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        d_Bh, CUDA_R_16F, N, strideB_elems, d_Ah, CUDA_R_16F, K, strideA_elems, &beta,
        d_C, CUDA_R_32F, N, strideC_elems, batchCount,
        CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS GemmStridedBatchedEx (FP16) error: status %d\n", (int) st);
        return;
    }

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;

    float *pC = nullptr;
    int pin_c = host_pin_ensure(0, 0, size_C, nullptr, nullptr, &pC);
    if ((pin_c == 0 || pin_c == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

// ========== MATMUL + ADD + RELU ==========

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulAddReluGPU(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_bias, jfloatArray h_C,
    jint M, jint K, jint N) {
    (void) clazz;
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (env->GetArrayLength(h_bias) != N) {
        fprintf(stderr, "[TensorOpsGPU] matmulAddReluGPU: bias length must be N=%d\n", (int) N);
        return;
    }

    if (check_size_overflow(M, K, sizeof(float)) ||
        check_size_overflow(K, N, sizeof(float)) ||
        check_size_overflow(M, N, sizeof(float))) {
        fprintf(stderr, "matmulAddReluGPU: size overflow\n");
        return;
    }

    size_t size_A = (size_t) M * (size_t) K * sizeof(float);
    size_t size_B = (size_t) K * (size_t) N * sizeof(float);
    size_t size_C = (size_t) M * (size_t) N * sizeof(float);
    size_t biasBytes = (size_t) N * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    JniFloatArrayScope bias_scope(env, h_bias, JNI_ABORT);
    if (!A_scope || !B_scope || !bias_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mm_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;
    if (ensure_bias_device(biasBytes) != 0) return;

    CUDA_CHECK_VOID(cudaMemcpyAsync(tl_mm_dBias, bias_scope.ptr, biasBytes, cudaMemcpyHostToDevice, kTensorCudaStream));

    float *pA = nullptr, *pB = nullptr, *pC = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, size_C, &pA, &pB, &pC);
    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr && pC != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS Sgemm (matmulAddRelu) error: status %d\n", (int) st);
        return;
    }
    launch_bias_relu_inplace(d_C, tl_mm_dBias, M, N);
    CUDA_KERNEL_CHECK();

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;
    if ((pin_ok == 0 || pin_ok == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulAddReluGPUFp16(
    JNIEnv* env, jclass clazz,
    jfloatArray h_A, jfloatArray h_B, jfloatArray h_bias, jfloatArray h_C,
    jint M, jint K, jint N) {
    (void) clazz;
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (env->GetArrayLength(h_bias) != N) {
        fprintf(stderr, "[TensorOpsGPU] matmulAddReluGPUFp16: bias length must be N=%d\n", (int) N);
        return;
    }

    if (check_size_overflow(M, K, sizeof(float)) ||
        check_size_overflow(K, N, sizeof(float)) ||
        check_size_overflow(M, N, sizeof(float))) {
        fprintf(stderr, "matmulAddReluGPUFp16: size overflow\n");
        return;
    }

    size_t size_A = (size_t) M * (size_t) K * sizeof(float);
    size_t size_B = (size_t) K * (size_t) N * sizeof(float);
    size_t size_C = (size_t) M * (size_t) N * sizeof(float);
    size_t biasBytes = (size_t) N * sizeof(float);

    JniFloatArrayScope A_scope(env, h_A, JNI_ABORT);
    JniFloatArrayScope B_scope(env, h_B, JNI_ABORT);
    JniFloatArrayScope bias_scope(env, h_bias, JNI_ABORT);
    if (!A_scope || !B_scope || !bias_scope) return;

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    if (mm_ensure_buffers(size_A, size_B, size_C, &d_A, &d_B, &d_C) != 0) return;
    if (ensure_bias_device(biasBytes) != 0) return;

    CUDA_CHECK_VOID(cudaMemcpyAsync(tl_mm_dBias, bias_scope.ptr, biasBytes, cudaMemcpyHostToDevice, kTensorCudaStream));

    float *pA = nullptr, *pB = nullptr;
    int pin_ok = host_pin_ensure(size_A, size_B, 0, &pA, &pB, nullptr);
    if ((pin_ok == 0 || pin_ok == 1) && pA != nullptr && pB != nullptr) {
        std::memcpy(pA, A_scope.ptr, size_A);
        std::memcpy(pB, B_scope.ptr, size_B);
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, pA, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, pB, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_A, A_scope.ptr, size_A, cudaMemcpyHostToDevice, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_B, B_scope.ptr, size_B, cudaMemcpyHostToDevice, kTensorCudaStream));
    }

    size_t nelemA = (size_t) M * (size_t) K;
    size_t nelemB = (size_t) K * (size_t) N;
    if (nelemA > (size_t) INT_MAX || nelemB > (size_t) INT_MAX) {
        fprintf(stderr, "[TensorOpsGPU] matmulAddReluGPUFp16: buffer too large for int kernel count\n");
        return;
    }
    __half *d_Ah = nullptr, *d_Bh = nullptr;
    if (mm_ensure_half_AB(nelemA, nelemB, &d_Ah, &d_Bh) != 0) return;

    if (!launch_float_to_half(d_A, d_Ah, (int) nelemA) ||
        !launch_float_to_half(d_B, d_Bh, (int) nelemB)) {
        fprintf(stderr, "matmulAddReluGPUFp16: float→half conversion failed\n");
        return;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable\n");
        return;
    }
    cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                     d_Bh, CUDA_R_16F, N, d_Ah, CUDA_R_16F, K, &beta,
                                     d_C, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS GemmEx (matmulAddRelu FP16) error: status %d\n", (int) st);
        return;
    }
    launch_bias_relu_inplace(d_C, tl_mm_dBias, M, N);
    CUDA_KERNEL_CHECK();

    JniFloatArrayScope C_scope(env, h_C, 0);
    if (!C_scope) return;
    float *pC = nullptr;
    int pin_c = host_pin_ensure(0, 0, size_C, nullptr, nullptr, &pC);
    if ((pin_c == 0 || pin_c == 1) && pC != nullptr) {
        CUDA_CHECK_VOID(cudaMemcpyAsync(pC, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
        std::memcpy(C_scope.ptr, pC, size_C);
    } else {
        CUDA_CHECK_VOID(cudaMemcpyAsync(C_scope.ptr, d_C, size_C, cudaMemcpyDeviceToHost, kTensorCudaStream));
        CUDA_CHECK_VOID(cudaStreamSynchronize(kTensorCudaStream));
    }
}

// ========== DEVICE-POINTER MATMUL (zero-copy) ==========

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_addBiasBroadcastGPUDevice(
    JNIEnv* env, jclass clazz, jlong dC, jlong dBias, jint M, jint N) {
    (void) env; (void) clazz;
    if (dC == 0 || dBias == 0 || M <= 0 || N <= 0) return;
    jgpt_cuda_ensure_stream();
    float* pC = reinterpret_cast<float*>(static_cast<uintptr_t>(dC));
    const float* pB = reinterpret_cast<const float*>(static_cast<uintptr_t>(dBias));
    launch_bias_add_inplace(pC, pB, M, N);
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_sumColumnsGPUDevice(
    JNIEnv* env, jclass clazz, jlong dSrc, jlong dDst, jint M, jint N, jfloat beta) {
    (void) env; (void) clazz;
    if (dSrc == 0 || dDst == 0 || M <= 0 || N <= 0) return;
    jgpt_cuda_ensure_stream();
    const float* pS = reinterpret_cast<const float*>(static_cast<uintptr_t>(dSrc));
    float* pD = reinterpret_cast<float*>(static_cast<uintptr_t>(dDst));
    launch_sum_columns(pS, pD, M, N, static_cast<float>(beta));
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGPUDevice(
    JNIEnv* env, jclass clazz,
    jlong dA, jlong dB, jlong dC, jint M, jint K, jint N) {
    (void) env; (void) clazz;
    if (M <= 0 || K <= 0 || N <= 0 || dA == 0 || dB == 0 || dC == 0) return;

    jgpt_cuda_ensure_stream();
    float* pdA = reinterpret_cast<float*>(static_cast<uintptr_t>(dA));
    float* pdB = reinterpret_cast<float*>(static_cast<uintptr_t>(dB));
    float* pdC = reinterpret_cast<float*>(static_cast<uintptr_t>(dC));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable (matmulGPUDevice)\n");
        return;
    }
    cublasStatus_t st = jgpt_cublas_device_gemm_rowmajor(
            handle, 0, 0, M, K, N, pdA, pdB, pdC, alpha, beta);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS device GEMM error: status %d\n", (int) st);
    }
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGPUDeviceEx(
    JNIEnv* env, jclass clazz,
    jlong dA, jlong dB, jlong dC, jint M, jint K, jint N, jboolean transposeA, jboolean transposeB, jfloat betaIn) {
    (void) env; (void) clazz;
    if (M <= 0 || K <= 0 || N <= 0 || dA == 0 || dB == 0 || dC == 0) return;

    jgpt_cuda_ensure_stream();
    float* pdA = reinterpret_cast<float*>(static_cast<uintptr_t>(dA));
    float* pdB = reinterpret_cast<float*>(static_cast<uintptr_t>(dB));
    float* pdC = reinterpret_cast<float*>(static_cast<uintptr_t>(dC));

    const float alpha = 1.0f;
    const float beta = static_cast<float>(betaIn);

    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable (matmulGPUDeviceEx)\n");
        return;
    }
    cublasStatus_t st = jgpt_cublas_device_gemm_rowmajor(
            handle,
            transposeA ? 1 : 0,
            transposeB ? 1 : 0,
            M,
            K,
            N,
            pdA,
            pdB,
            pdC,
            alpha,
            beta);

    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS device GEMM Ex error: status %d\n", (int) st);
    }
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGPUDeviceExAh(
    JNIEnv* env, jclass clazz,
    jlong dAh, jlong dB, jlong dC, jint M, jint K, jint N, jboolean transposeA, jboolean transposeB, jfloat betaIn) {
    (void) env; (void) clazz;
    if (M <= 0 || K <= 0 || N <= 0 || dAh == 0 || dB == 0 || dC == 0) return;

    jgpt_cuda_ensure_stream();
    const __half* pdA = reinterpret_cast<const __half*>(static_cast<uintptr_t>(dAh));
    float* pdB = reinterpret_cast<float*>(static_cast<uintptr_t>(dB));
    float* pdC = reinterpret_cast<float*>(static_cast<uintptr_t>(dC));

    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "TensorOpsGPU: cuBLAS handle unavailable (matmulGPUDeviceExAh)\n");
        return;
    }
    cublasStatus_t st = jgpt_cublas_device_gemm_rowmajor_ah(
            handle,
            transposeA ? 1 : 0,
            transposeB ? 1 : 0,
            M,
            K,
            N,
            pdA,
            pdB,
            pdC,
            1.0f,
            static_cast<float>(betaIn));
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS device GEMM ExAh error: status %d\n", (int) st);
    }
}

#if defined(JGPT_ENABLE_RUST_KERNELS)
#define JGPT_LAUNCH_RUST_BWD(kernel, signature, blocks, threads, ...) \
    do { \
        static CUkernel function = nullptr; \
        static const auto lookup = jgpt_rust_kernel_lookup(#kernel, &function); \
        jgpt_launch_rust_kernel(static_cast<signature>(nullptr), lookup, function, #kernel, \
                blocks, threads, 0, kTensorCudaStream, __VA_ARGS__); \
    } while (0)
#endif

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_fusedFp16BackwardAvailable(
        JNIEnv*, jclass) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    return jgpt_rust_kernels_enabled() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

static cublasStatus_t ffn_backward_gemm_reuse_half(
        jlong dGrad, jlong dWeight, jlong dActivation, jlong dOut, jlong dDw,
        jint rows, jint model, jint hidden, bool outputProjection, float beta, jlong dGateHalf, float betaDw = 0.f) {
    if (!jgpt_device_fp16_gemm_enabled() || rows <= 0 || model <= 0 || hidden <= 0
            || dGrad == 0 || dWeight == 0 || dActivation == 0 || dOut == 0 || dDw == 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const size_t grad_count = (size_t) rows * (outputProjection ? model : hidden);
    const size_t weight_count = (size_t) model * hidden;
    const size_t act_count = (size_t) rows * (outputProjection ? hidden : model);
    if (grad_count > INT_MAX || weight_count > INT_MAX || act_count > INT_MAX) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    jgpt_cuda_ensure_stream();
    const auto handle = get_cublas_handle();
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    __half* grad_h = nullptr;
    __half* scratch = nullptr;
    const size_t scratch_count = outputProjection ? std::max(weight_count, act_count) : weight_count;
    if (!jgpt_dev_fp16_ensure_ab(grad_count, scratch_count, &grad_h, &scratch)) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }

    const auto grad = reinterpret_cast<const float*>(static_cast<uintptr_t>(dGrad));
    const auto weight = reinterpret_cast<const float*>(static_cast<uintptr_t>(dWeight));
    const auto out = reinterpret_cast<float*>(static_cast<uintptr_t>(dOut));
    const auto dw = reinterpret_cast<float*>(static_cast<uintptr_t>(dDw));
    const auto convert = [](const float* src, __half* dst, size_t count) {
        const int threads = jgpt_cuda_get_optimal_block_size();
        const int blocks = static_cast<int>((count + threads - 1) / threads);
        JGPT_LAUNCH_RUST(float_to_half_kernel, blocks, threads, 0, kTensorCudaStream,
                src, dst, static_cast<int>(count));
        return jgpt_cuda_last_error() == cudaSuccess;
    };

    if (!convert(grad, grad_h, grad_count)) return CUBLAS_STATUS_EXECUTION_FAILED;
    const __half* weight_h = jgpt_fp16_weight_lookup(weight, weight_count);
    if (weight_h == nullptr) {
        if (!convert(weight, scratch, weight_count)) return CUBLAS_STATUS_EXECUTION_FAILED;
        weight_h = scratch;
    }
    const auto status = jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_N, CUBLAS_OP_T,
            rows, outputProjection ? model : hidden, outputProjection ? hidden : model,
            grad_h, weight_h, out, 1.f, beta);
    if (status != CUBLAS_STATUS_SUCCESS) return status;

    const __half* activation_h;
    if (outputProjection) {
        if (dGateHalf == 0) {
            const auto activation = reinterpret_cast<const float*>(static_cast<uintptr_t>(dActivation));
            if (!convert(activation, scratch, act_count)) return CUBLAS_STATUS_EXECUTION_FAILED;
        } else {
#if defined(JGPT_ENABLE_RUST_KERNELS)
            if (!jgpt_rust_kernels_enabled()) return CUBLAS_STATUS_NOT_SUPPORTED;
            const int threads = jgpt_cuda_get_optimal_block_size();
            const int blocks = 1 + (static_cast<int>(act_count) - 1) / threads;
            using Activation = void (*)(const __half*, const __half*, __half*, int);
            JGPT_LAUNCH_RUST_BWD(swiglu_act_half_io_kernel, Activation, blocks, threads,
                    reinterpret_cast<const __half*>(dActivation), reinterpret_cast<const __half*>(dGateHalf),
                    scratch, static_cast<int>(act_count));
            if (jgpt_cuda_last_error() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
#else
            return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
        }
        activation_h = scratch;
    } else {
        activation_h = reinterpret_cast<const __half*>(static_cast<uintptr_t>(dActivation));
    }
    return jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            outputProjection ? hidden : model, rows, outputProjection ? model : hidden,
            activation_h, grad_h, dw, 1.f, betaDw);
}

static cublasStatus_t ffn_swiglu_backward_half(
        jlong dUpstream, jlong dHidden, jlong dGate,
        jlong dGradHiddenHalf, jlong dGradGateHalf, jlong dW1, jlong dW3, jlong dXNormHalf,
        jlong dXGrad, jlong dGradW1, jlong dGradW3, jint rows, jint model, jint hidden, bool halfInputs,
        float betaDw1 = 0.f, float betaDw3 = 0.f) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    if (!jgpt_rust_kernels_enabled() || !jgpt_device_fp16_gemm_enabled()) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (rows <= 0 || model <= 0 || hidden <= 0 || dUpstream == 0 || dHidden == 0
            || dGate == 0 || dGradHiddenHalf == 0 || dGradGateHalf == 0 || dW1 == 0 || dW3 == 0
            || dXNormHalf == 0 || dXGrad == 0 || dGradW1 == 0 || dGradW3 == 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const size_t count = (size_t) rows * hidden;
    const size_t weight_count = (size_t) model * hidden;
    if (count > INT_MAX || weight_count > INT_MAX) return CUBLAS_STATUS_INVALID_VALUE;

    jgpt_cuda_ensure_stream();
    const auto handle = get_cublas_handle();
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;

    const auto upstream = reinterpret_cast<const float*>(static_cast<uintptr_t>(dUpstream));
    const auto dh = reinterpret_cast<__half*>(dGradHiddenHalf);
    const auto dg = reinterpret_cast<__half*>(dGradGateHalf);
    const auto norm = reinterpret_cast<const __half*>(dXNormHalf);
    const auto dx = reinterpret_cast<float*>(dXGrad);
    const int threads = jgpt_cuda_get_optimal_block_size();
    const int blocks = 1 + (static_cast<int>(count) - 1) / threads;
    if (halfInputs) {
        using HalfInput = void (*)(const float*, const __half*, const __half*, __half*, __half*, int);
        JGPT_LAUNCH_RUST_BWD(swiglu_bwd_half_io_kernel, HalfInput, blocks, threads,
                upstream, reinterpret_cast<const __half*>(dHidden), reinterpret_cast<const __half*>(dGate),
                dh, dg, static_cast<int>(count));
    } else {
        using FloatInput = void (*)(const float*, const float*, const float*, __half*, __half*, int);
        JGPT_LAUNCH_RUST_BWD(swiglu_bwd_overwrite_half_kernel, FloatInput, blocks, threads,
                upstream, reinterpret_cast<const float*>(dHidden), reinterpret_cast<const float*>(dGate),
                dh, dg, static_cast<int>(count));
    }
    if (jgpt_cuda_last_error() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

    const auto apply_branch = [&](const __half* grad, jlong dWeight, jlong dDw, float beta, float betaDw) {
        const auto weight = reinterpret_cast<const float*>(static_cast<uintptr_t>(dWeight));
        const auto dw = reinterpret_cast<float*>(static_cast<uintptr_t>(dDw));
        const __half* weight_h = jgpt_fp16_weight_lookup(weight, weight_count);
        if (weight_h == nullptr) {
            if (!tl_dev_fp16_Bh.grow_to_fit(weight_count * sizeof(__half))) {
                return CUBLAS_STATUS_ALLOC_FAILED;
            }
            const auto scratch = static_cast<__half*>(tl_dev_fp16_Bh.ptr);
            const int cast_blocks = static_cast<int>((weight_count + threads - 1) / threads);
            JGPT_LAUNCH_RUST(float_to_half_kernel, cast_blocks, threads, 0, kTensorCudaStream,
                    weight, scratch, static_cast<int>(weight_count));
            if (jgpt_cuda_last_error() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
            weight_h = scratch;
        }
        const auto status = jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                rows, hidden, model, grad, weight_h, dx, 1.f, beta);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        return jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                model, rows, hidden, norm, grad, dw, 1.f, betaDw);
    };
    const auto status = apply_branch(dh, dW1, dGradW1, 0.f, betaDw1);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    return apply_branch(dg, dW3, dGradW3, 1.f, betaDw3);
#else
    return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
}
JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_ffnBackwardGemmReuseHalf(
        JNIEnv*, jclass, jlong dGrad, jlong dWeight, jlong dActivation, jlong dOut, jlong dDw,
        jint rows, jint model, jint hidden, jboolean outputProjection, jfloat beta) {
    return ffn_backward_gemm_reuse_half(
            dGrad, dWeight, dActivation, dOut, dDw, rows, model, hidden, outputProjection, beta, 0);
}

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_ffnSwiGluBackwardHalf(
        JNIEnv*, jclass, jlong dUpstream, jlong dHidden, jlong dGate,
        jlong dGradHiddenHalf, jlong dGradGateHalf, jlong dW1, jlong dW3, jlong dXNormHalf,
        jlong dXGrad, jlong dGradW1, jlong dGradW3, jint rows, jint model, jint hidden) {
    return ffn_swiglu_backward_half(dUpstream, dHidden, dGate, dGradHiddenHalf, dGradGateHalf,
            dW1, dW3, dXNormHalf, dXGrad, dGradW1, dGradW3, rows, model, hidden, false);
}

static cublasStatus_t ffn_backward_fp16(
        jlong dGrad, jlong dH, jlong dGate, jlong dNorm,
        jlong dW1, jlong dW2, jlong dW3, jlong dHActGrad, jlong dHiddenGrad, jlong dGateGrad,
        jlong dX, jlong dGradW1, jlong dGradW2, jlong dGradW3, jint rows, jint model, jint hidden,
        float betaDw1, float betaDw2, float betaDw3) {
    if (dGate == 0) return CUBLAS_STATUS_INVALID_VALUE;
    const auto status = ffn_backward_gemm_reuse_half(
            dGrad, dW2, dH, dHActGrad, dGradW2, rows, model, hidden, true, 0.f, dGate, betaDw2);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    return ffn_swiglu_backward_half(
            dHActGrad, dH, dGate, dHiddenGrad, dGateGrad,
            dW1, dW3, dNorm, dX, dGradW1, dGradW3, rows, model, hidden, true, betaDw1, betaDw3);
}

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_ffnBackwardFp16(
        JNIEnv*, jclass, jlong dGrad, jlong dH, jlong dGate, jlong dNorm,
        jlong dW1, jlong dW2, jlong dW3, jlong dHActGrad, jlong dHiddenGrad, jlong dGateGrad,
        jlong dX, jlong dGradW1, jlong dGradW2, jlong dGradW3, jint rows, jint model, jint hidden) {
    return ffn_backward_fp16(dGrad, dH, dGate, dNorm, dW1, dW2, dW3, dHActGrad, dHiddenGrad, dGateGrad,
            dX, dGradW1, dGradW2, dGradW3, rows, model, hidden, 0.f, 0.f, 0.f);
}

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_ffnBackwardFp16Accumulate(
        JNIEnv*, jclass, jlong dGrad, jlong dH, jlong dGate, jlong dNorm,
        jlong dW1, jlong dW2, jlong dW3, jlong dHActGrad, jlong dHiddenGrad, jlong dGateGrad,
        jlong dX, jlong dGradW1, jlong dGradW2, jlong dGradW3, jint rows, jint model, jint hidden,
        jfloat betaDw1, jfloat betaDw2, jfloat betaDw3) {
    return ffn_backward_fp16(dGrad, dH, dGate, dNorm, dW1, dW2, dW3, dHActGrad, dHiddenGrad, dGateGrad,
            dX, dGradW1, dGradW2, dGradW3, rows, model, hidden, betaDw1, betaDw2, betaDw3);
}

#if defined(JGPT_ENABLE_RUST_KERNELS)
static int attention_plane64(int batch, int seq, int heads) {
    if (batch <= 0 || seq <= 0 || heads <= 0 || heads > INT_MAX / 64) return 0;
    const long long rows = static_cast<long long>(batch) * seq;
    const int model = heads * 64;
    return rows <= INT_MAX / model ? static_cast<int>(rows) * model : 0;
}
#endif

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_attentionOutputProjectionHalfGPUDevice(
        JNIEnv* env, jclass, jlong dOHalf, jlong dConcatHalf, jlong dWo, jlong dOut,
        jint batch, jint seq, jint heads) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    const int count = attention_plane64(batch, seq, heads);
    if (!jgpt_rust_kernels_enabled() || !jgpt_device_fp16_gemm_enabled()
            || count == 0 || dOHalf == 0 || dConcatHalf == 0 || dWo == 0 || dOut == 0
            || dOHalf == dConcatHalf) {
        return JNI_FALSE;
    }
    jgpt_cuda_ensure_stream();
    const auto handle = get_cublas_handle();
    if (handle == nullptr) {
        jgpt_jni_throw_illegal_state(env, "cuBLAS handle unavailable for attention Wo");
        return JNI_FALSE;
    }
    const auto o = reinterpret_cast<const __half*>(static_cast<uintptr_t>(dOHalf));
    const auto concat = reinterpret_cast<__half*>(static_cast<uintptr_t>(dConcatHalf));
    const int threads = jgpt_cuda_get_optimal_block_size();
    const int blocks = 1 + (count - 1) / threads;
    using Concat = void (*)(const __half*, __half*, int, int, int);
    JGPT_LAUNCH_RUST_BWD(concat_heads_half64_kernel, Concat, blocks, threads, o, concat, batch, seq, heads);
    if (jgpt_cuda_last_error() != cudaSuccess) return JNI_FALSE;

    const int model = heads * 64;
    const auto status = jgpt_cublas_device_gemm_rowmajor_ah(handle, 0, 0, count / model, model, model,
            concat, reinterpret_cast<const float*>(static_cast<uintptr_t>(dWo)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(dOut)), 1.f, 0.f);
    if (status != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "attention Wo half GEMM failed (status %d)\n", (int) status);
        jgpt_jni_throw_illegal_state(env, "Attention Wo half GEMM failed");
        return JNI_FALSE;
    }
    return JNI_TRUE;
#else
    (void) env; (void) dOHalf; (void) dConcatHalf; (void) dWo; (void) dOut;
    (void) batch; (void) seq; (void) heads;
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_splitAttentionGradFp16(
        JNIEnv*, jclass, jlong src, jlong dst, jint batch, jint seq, jint heads) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    const int count = attention_plane64(batch, seq, heads);
    if (!jgpt_rust_kernels_enabled() || count == 0 || src == 0 || dst == 0) return JNI_FALSE;
    jgpt_cuda_ensure_stream();
    const int threads = jgpt_cuda_get_optimal_block_size();
    const int blocks = 1 + (count - 1) / threads;
    using Split = void (*)(const float*, __half*, int, int, int);
    JGPT_LAUNCH_RUST_BWD(split_heads_cast_half64_kernel, Split, blocks, threads,
            reinterpret_cast<const float*>(src), reinterpret_cast<__half*>(dst), batch, seq, heads);
    return jgpt_cuda_last_error() == cudaSuccess ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

static cublasStatus_t attention_qkv_backward_fp16(
        jlong dQ, jlong dK, jlong dV, jlong dNorm,
        jlong dWq, jlong dWk, jlong dWv, jlong dX, jlong dGradWq, jlong dGradWk, jlong dGradWv,
        jint batch, jint seq, jint heads, float betaDwq, float betaDwk, float betaDwv,
        jlong dConcat, jlong dGradOut, jlong dGradWo, float betaDwo) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    const int count = attention_plane64(batch, seq, heads);
    if (!jgpt_rust_kernels_enabled() || !jgpt_device_fp16_gemm_enabled()) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (count == 0 || dQ == 0 || dK == 0 || dV == 0 || dNorm == 0 || dX == 0
            || dWq == 0 || dWk == 0 || dWv == 0 || dGradWq == 0 || dGradWk == 0 || dGradWv == 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int model = heads * 64;
    const int rows = count / model;
    const size_t weight_count = static_cast<size_t>(model) * model;
    if (weight_count > INT_MAX) return CUBLAS_STATUS_INVALID_VALUE;
    jgpt_cuda_ensure_stream();
    const auto handle = get_cublas_handle();
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    __half* grad = nullptr;
    __half* scratch = nullptr;
    if (!jgpt_dev_fp16_ensure_ab(count, weight_count, &grad, &scratch)) return CUBLAS_STATUS_ALLOC_FAILED;
    const auto norm = reinterpret_cast<const __half*>(dNorm);
    const auto dx = reinterpret_cast<float*>(dX);
    const int threads = jgpt_cuda_get_optimal_block_size();
    const auto apply_branch = [&](jlong dHeads, jlong dWeight, jlong dWeightGrad, bool rotate, float beta, float betaDw) {
        using Concat = void (*)(const __half*, __half*, int, int, int);
        const auto src = reinterpret_cast<const __half*>(dHeads);
        if (rotate) {
            const int blocks = 1 + (count / 2 - 1) / threads;
            JGPT_LAUNCH_RUST_BWD(rope_concat_heads_half64_kernel, Concat, blocks, threads,
                    src, grad, batch, seq, heads);
        } else {
            const int blocks = 1 + (count - 1) / threads;
            JGPT_LAUNCH_RUST_BWD(concat_heads_half64_kernel, Concat, blocks, threads,
                    src, grad, batch, seq, heads);
        }
        if (jgpt_cuda_last_error() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
        const auto weight = reinterpret_cast<const float*>(dWeight);
        const __half* weight_h = jgpt_fp16_weight_lookup(weight, weight_count);
        if (weight_h == nullptr) {
            if (!launch_float_to_half_n(weight, scratch, weight_count)) {
                return CUBLAS_STATUS_EXECUTION_FAILED;
            }
            weight_h = scratch;
        }
        const auto status = jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                rows, model, model, grad, weight_h, dx, 1.f, beta);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        return jgpt_cublas_gemm_half_inputs(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                model, rows, model, norm, grad, reinterpret_cast<float*>(dWeightGrad), 1.f, betaDw);
    };
    auto status = apply_branch(dQ, dWq, dGradWq, true, 0.f, betaDwq);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = apply_branch(dK, dWk, dGradWk, true, 1.f, betaDwk);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = apply_branch(dV, dWv, dGradWv, false, 1.f, betaDwv);
    if (status != CUBLAS_STATUS_SUCCESS || dGradWo == 0) return status;
    status = jgpt_cublas_device_gemm_rowmajor_ah(handle, 1, 0, model, rows, model,
            reinterpret_cast<const __half*>(dConcat), reinterpret_cast<const float*>(dGradOut),
            reinterpret_cast<float*>(dGradWo), 1.f, betaDwo);
    if (jgpt_cuda_last_error() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    return status;
#else
    return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
}

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_attentionQkvBackwardFp16(
        JNIEnv*, jclass, jlong dQ, jlong dK, jlong dV, jlong dNorm,
        jlong dWq, jlong dWk, jlong dWv, jlong dX, jlong dGradWq, jlong dGradWk, jlong dGradWv,
        jint batch, jint seq, jint heads) {
    return attention_qkv_backward_fp16(dQ, dK, dV, dNorm, dWq, dWk, dWv, dX, dGradWq, dGradWk, dGradWv,
            batch, seq, heads, 0.f, 0.f, 0.f, 0, 0, 0, 0.f);
}

JNIEXPORT jint JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_attentionQkvBackwardFp16Accumulate(
        JNIEnv*, jclass, jlong dQ, jlong dK, jlong dV, jlong dNorm,
        jlong dWq, jlong dWk, jlong dWv, jlong dX, jlong dGradWq, jlong dGradWk, jlong dGradWv,
        jint batch, jint seq, jint heads, jfloat betaDwq, jfloat betaDwk, jfloat betaDwv,
        jlong dConcat, jlong dGradOut, jlong dGradWo, jfloat betaDwo) {
    if (dConcat == 0 || dGradOut == 0 || dGradWo == 0) return CUBLAS_STATUS_INVALID_VALUE;
    return attention_qkv_backward_fp16(dQ, dK, dV, dNorm, dWq, dWk, dWv, dX, dGradWq, dGradWk, dGradWv,
            batch, seq, heads, betaDwq, betaDwk, betaDwv, dConcat, dGradOut, dGradWo, betaDwo);
}

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_ops_TransformerBackward_rmsNormBackwardHalf(
        JNIEnv*, jclass, jlong dGrad, jlong dInputHalf, jlong dGamma, jfloat eps, jlong dOutput,
        jlong dGammaGrad, jlong dResidual, jint rows, jint width, jboolean residualAfterNorm) {
#if defined(JGPT_ENABLE_RUST_KERNELS)
    if (!jgpt_rust_kernels_enabled() || rows <= 0 || width <= 0 || dGrad == 0 || dInputHalf == 0
            || dGamma == 0 || dOutput == 0 || dGammaGrad == 0 || dResidual == 0) {
        return JNI_FALSE;
    }
    jgpt_cuda_ensure_stream();
    constexpr int threads = 256;
    constexpr int shared = threads / 32 * sizeof(float);
    constexpr const char* name = "rms_norm_bwd_half_residual_kernel";
    static CUkernel kernel = nullptr;
    static const auto lookup = jgpt_rust_kernel_lookup(name, &kernel);
    using NormBackward = void (*)(const float*, const __half*, const float*, float,
            float*, float*, const float*, int, int, int);
    jgpt_launch_rust_kernel(static_cast<NormBackward>(nullptr), lookup, kernel, name,
            rows, threads, shared, kTensorCudaStream,
            reinterpret_cast<const float*>(dGrad), reinterpret_cast<const __half*>(dInputHalf),
            reinterpret_cast<const float*>(dGamma), eps, reinterpret_cast<float*>(dOutput),
            reinterpret_cast<float*>(dGammaGrad), reinterpret_cast<const float*>(dResidual),
            rows, width, residualAfterNorm == JNI_TRUE ? 1 : 0);
    return jgpt_cuda_last_error() == cudaSuccess ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

#if defined(JGPT_ENABLE_RUST_KERNELS)
#undef JGPT_LAUNCH_RUST_BWD
#endif


JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_ensureStridedBatchedPackScratch0(
    JNIEnv* env,
    jclass clazz,
    jlong rows,
    jint dModel,
    jint dIntermediate) {
    (void) env;
    (void) clazz;
    if (rows <= 0 || dModel <= 0 || dIntermediate <= 0) {
        return JNI_FALSE;
    }
    if (rows > static_cast<jlong>(INT_MAX)) {
        fprintf(stderr, "ensureStridedBatchedPackScratch0: rows too large\n");
        return JNI_FALSE;
    }
    jgpt_cuda_ensure_stream();
    /* cublasCreate / привязка к потоку недопустимы внутри cudaStreamBeginCapture; разогрев до захвата графа. */
    if (get_cublas_handle() == nullptr) {
        fprintf(stderr, "ensureStridedBatchedPackScratch0: cuBLAS handle unavailable\n");
        return JNI_FALSE;
    }
    jgpt_cuda_extra_warmup_cublas();
    const long long knQkv = (long long) dModel * (long long) dModel;
    const long long mnQkv = (long long) rows * (long long) dModel;
    const long long knFfn = (long long) dModel * (long long) dIntermediate;
    const long long mnFfn = (long long) rows * (long long) dIntermediate;
    if (knQkv > INT_MAX / 4LL || mnQkv > INT_MAX / 4LL || knFfn > INT_MAX / 4LL || mnFfn > INT_MAX / 4LL) {
        fprintf(stderr, "ensureStridedBatchedPackScratch0: size overflow\n");
        return JNI_FALSE;
    }
    long long wNeed = 3LL * knQkv;
    if (2LL * knFfn > wNeed) {
        wNeed = 2LL * knFfn;
    }
    long long cNeed = 3LL * mnQkv;
    if (2LL * mnFfn > cNeed) {
        cNeed = 2LL * mnFfn;
    }
    if (!shared_x_strided_batched_packs_ensure(wNeed, cNeed)) {
        fprintf(stderr, "ensureStridedBatchedPackScratch0: allocation failed (w=%lld c=%lld)\n", wNeed, cNeed);
        return JNI_FALSE;
    }
    if (jgpt_device_fp16_gemm_enabled()) {
        const size_t xElems = (size_t) rows * (size_t) dModel;
        const size_t wElems = static_cast<size_t>(wNeed);
        jgpt_device_fp16_gemm_prewarm(wElems > xElems ? wElems : xElems, wElems > xElems ? wElems : xElems);
    }
    return JNI_TRUE;
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_setStridedBatchedPackOverride0(
    JNIEnv* env, jclass clazz, jlong wPtr, jlong cPtr, jlong capWElems, jlong capCElems) {
    (void) env;
    (void) clazz;
    if (wPtr == 0 || cPtr == 0 || capWElems <= 0 || capCElems <= 0) {
        fprintf(stderr, "setStridedBatchedPackOverride0: invalid args\n");
        return;
    }
    if (jgpt_jni_long_elems_invalid(capWElems, sizeof(float)) || jgpt_jni_long_elems_invalid(capCElems, sizeof(float))) {
        fprintf(stderr, "setStridedBatchedPackOverride0: capacity overflow\n");
        return;
    }
    tl_qkv_pack_override_w = reinterpret_cast<float*>(static_cast<uintptr_t>(wPtr));
    tl_qkv_pack_override_c = reinterpret_cast<float*>(static_cast<uintptr_t>(cPtr));
    tl_qkv_pack_override_cap_w = capWElems;
    tl_qkv_pack_override_cap_c = capCElems;
    tl_qkv_pack_override_active = true;
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_clearStridedBatchedPackOverride0(
    JNIEnv* env, jclass clazz) {
    (void) env;
    (void) clazz;
    tl_qkv_pack_override_active = false;
    tl_qkv_pack_override_w = nullptr;
    tl_qkv_pack_override_c = nullptr;
    tl_qkv_pack_override_cap_w = 0;
    tl_qkv_pack_override_cap_c = 0;
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_decoderGraphPrewarmDeviceOps0(
    JNIEnv* env,
    jclass clazz,
    jint batch,
    jint seqLen,
    jint dModel,
    jint numHeads,
    jint dIntermediate,
    jint useFlash) {
    (void) env;
    (void) clazz;
    if (batch <= 0 || seqLen <= 0 || dModel <= 0 || numHeads <= 0 || dIntermediate <= 0) {
        return;
    }
    if (dModel % numHeads != 0) {
        return;
    }
    const int dHead = dModel / numHeads;
    const int rows = batch * seqLen;
    const int bAttn = batch * numHeads;
    jgpt_cuda_ensure_stream();
    jgpt_cuda_graph_prewarm_qkv_ffn_strided_and_wo(rows, dModel, dIntermediate);
    const bool flash = useFlash != 0;
    if (flash) {
        jgpt_cuda_graph_prewarm_flash_attn(batch, numHeads, seqLen, dHead);
    } else {
        jgpt_cuda_graph_prewarm_sdpa_aux_and_cublas(bAttn, seqLen, dHead, dHead);
    }
}

static float* qkv_write_pack(jlong dXnorm, jlong dWq, jlong dWk, jlong dWv, int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0 || dXnorm == 0 || dWq == 0 || dWk == 0 || dWv == 0) {
        return nullptr;
    }
    jgpt_cuda_ensure_stream();
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(dXnorm));
    const float* wq = reinterpret_cast<const float*>(static_cast<uintptr_t>(dWq));
    const float* wk = reinterpret_cast<const float*>(static_cast<uintptr_t>(dWk));
    const float* wv = reinterpret_cast<const float*>(static_cast<uintptr_t>(dWv));
    const long long kn = (long long) K * (long long) N;
    const long long mn = (long long) M * (long long) N;
    if (kn > INT_MAX / 3 || mn > INT_MAX / 3) {
        fprintf(stderr, "matmulGpuDeviceQkvProjections0: size overflow\n");
        return nullptr;
    }
    if (!shared_x_strided_batched_packs_ensure(3LL * kn, 3LL * mn)) {
        fprintf(stderr, "matmulGpuDeviceQkvProjections0: pack scratch allocation failed\n");
        return nullptr;
    }

    float* wPack = jgpt_qkv_w_pack_ptr();
    float* cPack = jgpt_qkv_c_pack_ptr();
    CUDA_CHECK_RV(cudaMemcpyAsync(
            wPack, wq, static_cast<size_t>(kn) * sizeof(float), cudaMemcpyDeviceToDevice, kTensorCudaStream), nullptr);
    CUDA_CHECK_RV(cudaMemcpyAsync(
            wPack + kn,
            wk,
            static_cast<size_t>(kn) * sizeof(float),
            cudaMemcpyDeviceToDevice,
            kTensorCudaStream), nullptr);
    CUDA_CHECK_RV(cudaMemcpyAsync(
            wPack + 2LL * kn,
            wv,
            static_cast<size_t>(kn) * sizeof(float),
            cudaMemcpyDeviceToDevice,
            kTensorCudaStream), nullptr);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    float* xNC = const_cast<float*>(x);
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "matmulGpuDeviceQkvProjections0: cuBLAS handle unavailable\n");
        return nullptr;
    }
    cublasStatus_t st = jgpt_cublas_device_gemm_strided_colmajor(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            wPack,
            N,
            kn,
            xNC,
            K,
            0LL,
            cPack,
            N,
            mn,
            3,
            alpha,
            beta);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS SgemmStridedBatched (QKV device) error: status %d\n", (int) st);
        return nullptr;
    }
    return cPack;
}

JNIEXPORT jlong JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_qkvProjectPackGPUDevice(
        JNIEnv*, jclass, jlong dXnorm, jlong dWq, jlong dWk, jlong dWv, jint rows, jint dModel) {
    const float* pack = qkv_write_pack(dXnorm, dWq, dWk, dWv, rows, dModel, dModel);
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(pack));
}

static bool qkv_copy_pack_to_outputs(const float* pack, jlong dQ, jlong dK, jlong dV, int plane) {
    float* q = reinterpret_cast<float*>(static_cast<uintptr_t>(dQ));
    float* k = reinterpret_cast<float*>(static_cast<uintptr_t>(dK));
    float* v = reinterpret_cast<float*>(static_cast<uintptr_t>(dV));
    const size_t bytes = static_cast<size_t>(plane) * sizeof(float);
    CUDA_CHECK_RV(cudaMemcpyAsync(q, pack, bytes, cudaMemcpyDeviceToDevice, kTensorCudaStream), false);
    CUDA_CHECK_RV(cudaMemcpyAsync(k, pack + plane, bytes, cudaMemcpyDeviceToDevice, kTensorCudaStream), false);
    CUDA_CHECK_RV(cudaMemcpyAsync(v, pack + 2 * plane, bytes, cudaMemcpyDeviceToDevice, kTensorCudaStream), false);
    return true;
}

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_qkvCopyPackGPUDevice(
        JNIEnv*, jclass, jlong dPack, jlong dQ, jlong dK, jlong dV, jint plane) {
    if (dPack == 0 || dQ == 0 || dK == 0 || dV == 0 || plane <= 0 || plane > INT_MAX / 3) {
        return JNI_FALSE;
    }
    const float* pack = reinterpret_cast<const float*>(static_cast<uintptr_t>(dPack));
    return qkv_copy_pack_to_outputs(pack, dQ, dK, dV, plane) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGpuDeviceQkvProjections0(
        JNIEnv*, jclass, jlong dXnorm, jlong dWq, jlong dWk, jlong dWv,
        jlong dQ, jlong dK, jlong dV, jint M, jint K, jint N) {
    if (dQ == 0 || dK == 0 || dV == 0) {
        return;
    }
    const float* cPack = qkv_write_pack(dXnorm, dWq, dWk, dWv, M, K, N);
    if (cPack != nullptr) {
        (void) qkv_copy_pack_to_outputs(cPack, dQ, dK, dV, M * N);
    }
}

static float* ffn_w1w3_write_pack(float* xnorm, const float* w1, const float* w3, int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0 || xnorm == nullptr || w1 == nullptr || w3 == nullptr) {
        return nullptr;
    }
    jgpt_cuda_ensure_stream();

    const long long kn = (long long) K * (long long) N;
    const long long mn = (long long) M * (long long) N;
    if (kn > INT_MAX / 2 || mn > INT_MAX / 2) {
        fprintf(stderr, "ffn_w1w3_write_pack: size overflow\n");
        return nullptr;
    }
    if (!shared_x_strided_batched_packs_ensure(2LL * kn, 2LL * mn)) {
        fprintf(stderr, "ffn_w1w3_write_pack: pack scratch allocation failed\n");
        return nullptr;
    }

    auto memcpy_ok = [](cudaError_t e) {
        if (e == cudaSuccess) {
            return true;
        }
        fprintf(stderr, "ffn_w1w3_write_pack: %s\n", cudaGetErrorString(e));
        return false;
    };
    float* wPack = jgpt_qkv_w_pack_ptr();
    float* cPack = jgpt_qkv_c_pack_ptr();
    if (!memcpy_ok(cudaMemcpyAsync(
                wPack,
                w1,
                static_cast<size_t>(kn) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                kTensorCudaStream))) {
        return nullptr;
    }
    if (!memcpy_ok(cudaMemcpyAsync(
                wPack + kn,
                w3,
                static_cast<size_t>(kn) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                kTensorCudaStream))) {
        return nullptr;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = get_cublas_handle();
    if (handle == nullptr) {
        fprintf(stderr, "ffn_w1w3_write_pack: cuBLAS handle unavailable\n");
        return nullptr;
    }
    cublasStatus_t st = jgpt_cublas_device_gemm_strided_colmajor(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            wPack,
            N,
            kn,
            xnorm,
            K,
            0LL,
            cPack,
            N,
            mn,
            2,
            alpha,
            beta);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS SgemmStridedBatched (FFN W1+W3 device) error: status %d\n", (int) st);
        return nullptr;
    }
    return cPack;
}

int jgpt_cuda_ffn_w1w3_strided_batched_device(
    float* xnorm,
    const float* w1,
    const float* w3,
    float* h1,
    float* gate,
    int M,
    int K,
    int N) {
    if (h1 == nullptr || gate == nullptr) {
        return 0;
    }
    float* cPack = ffn_w1w3_write_pack(xnorm, w1, w3, M, K, N);
    if (cPack == nullptr) {
        return 0;
    }
    const long long mn = (long long) M * (long long) N;
    auto memcpy_ok = [](cudaError_t e) {
        if (e == cudaSuccess) {
            return true;
        }
        fprintf(stderr, "jgpt_cuda_ffn_w1w3_strided_batched_device: %s\n", cudaGetErrorString(e));
        return false;
    };
    if (!memcpy_ok(cudaMemcpyAsync(
                h1,
                cPack,
                static_cast<size_t>(mn) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                kTensorCudaStream))) {
        return 0;
    }
    if (!memcpy_ok(cudaMemcpyAsync(
                gate,
                cPack + mn,
                static_cast<size_t>(mn) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                kTensorCudaStream))) {
        return 0;
    }
    /*
     * cuBLAS и memcpy идут на kTensorCudaStream (см. get_cublas_handle). Без синхронизации вызывающий код мог бы
     * прочитать h1/gate на CPU до завершения D2D — гонка. При cudaStreamBeginCapture на этом stream sync запрещён.
     */
    if (!jgpt_cuda_sync_stream_unless_capturing("jgpt_cuda_ffn_w1w3_strided_batched_device")) {
        return 0;
    }
    return 1;
}

float* jgpt_cuda_ffn_w1w3_strided_batched_pack(
    float* xnorm, const float* w1, const float* w3, int M, int K, int N) {
    return ffn_w1w3_write_pack(xnorm, w1, w3, M, K, N);
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_matmulGpuDeviceFfnW1W3Projections0(
    JNIEnv* env,
    jclass clazz,
    jlong dXnorm,
    jlong dW1,
    jlong dW3,
    jlong dH1,
    jlong dGate,
    jint M,
    jint K,
    jint N) {
    (void) clazz;
    if (dXnorm == 0 || dW1 == 0 || dW3 == 0 || dH1 == 0 || dGate == 0) {
        return;
    }
    float* x = reinterpret_cast<float*>(static_cast<uintptr_t>(dXnorm));
    const float* w1 = reinterpret_cast<const float*>(static_cast<uintptr_t>(dW1));
    const float* w3 = reinterpret_cast<const float*>(static_cast<uintptr_t>(dW3));
    float* h1 = reinterpret_cast<float*>(static_cast<uintptr_t>(dH1));
    float* gate = reinterpret_cast<float*>(static_cast<uintptr_t>(dGate));
    if (jgpt_cuda_ffn_w1w3_strided_batched_device(x, w1, w3, h1, gate, M, K, N) != 1) {
        jgpt_jni_throw_illegal_state(env, "FFN W1/W3 projection failed");
    }
}

JNIEXPORT jboolean JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_registerFp16Weight(
        JNIEnv* env, jclass clazz, jlong ptr, jlong count) {
    (void) env; (void) clazz;
    if (count <= 0) return JNI_FALSE;
    return jgpt_fp16_weight_register(reinterpret_cast<const float*>(static_cast<uintptr_t>(ptr)),
            static_cast<size_t>(count)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL Java_com_veles_llm_jgpt_TensorOpsGPU_refreshFp16Weight(
        JNIEnv* env, jclass clazz, jlong ptr) {
    (void) env; (void) clazz;
    jgpt_fp16_weight_refresh(reinterpret_cast<const float*>(static_cast<uintptr_t>(ptr)));
}
