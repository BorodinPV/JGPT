#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Strided-batched GEMM для xNorm×[W1|W3] → h1, gate (общий scratch в jgpt_cuda.cu).
 * @return 1 при успехе, 0 при ошибке
 */
int jgpt_cuda_ffn_w1w3_strided_batched_device(
    float* xnorm, const float* w1, const float* w3, float* h1, float* gate, int M, int K, int N);

/**
 * Тот же GEMM, но H1 и Gate остаются в cPack: возвращает указатель на H1, Gate лежит через M*N float.
 * Указатель действителен до следующего strided GEMM на этом потоке. NULL при ошибке.
 */
float* jgpt_cuda_ffn_w1w3_strided_batched_pack(
    float* xnorm, const float* w1, const float* w3, int M, int K, int N);

#ifdef __cplusplus
}
#endif
