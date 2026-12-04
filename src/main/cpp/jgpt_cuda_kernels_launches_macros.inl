/* Kernels + launches + JNI CUDA macros
 * vec_*, relu, half convert, bias, sum_columns; uses JGPT_CUDA_* macros.
 * Included only from jgpt_cuda.cu (single translation unit).
 */

#include <cstddef>
#include <climits>
#include "jgpt_cuda_error_macros.cuh"

// ========== Kernels with error checking ==========

__device__ __forceinline__ long long jgpt_main_cuda_kernel_linear_idx_ll() {
    return (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
}

__global__ void vec_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    const long long i_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (i_ll >= (long long)n) {
        return;
    }
    const int i = (int)i_ll;
    c[i] = a[i] + b[i];
}

__global__ void vec_sub_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    const long long i_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (i_ll >= (long long)n) {
        return;
    }
    const int i = (int)i_ll;
    c[i] = a[i] - b[i];
}

__global__ void relu_kernel(const float* __restrict__ a, float* __restrict__ b, int n) {
    const long long i_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (i_ll >= (long long)n) {
        return;
    }
    const int i = (int)i_ll;
    float x = a[i];
    b[i] = x > 0.f ? x : 0.f;
}

// Адаптивный выбор blockSize + проверка запуска
static void launch_vec_add(const float* d_a, const float* d_b, float* d_c, int n) {
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (n + threads - 1) / threads;
    JGPT_LAUNCH_RUST(vec_add_kernel, blocks, threads, 0, kTensorCudaStream, d_a, d_b, d_c, n);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_vec_add error: %s\n", cudaGetErrorString(err));
}

static void launch_vec_sub(const float* d_a, const float* d_b, float* d_c, int n) {
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (n + threads - 1) / threads;
    JGPT_LAUNCH_RUST(vec_sub_kernel, blocks, threads, 0, kTensorCudaStream, d_a, d_b, d_c, n);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_vec_sub error: %s\n", cudaGetErrorString(err));
}

static void launch_relu(const float* d_a, float* d_b, int n) {
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (n + threads - 1) / threads;
    JGPT_LAUNCH_RUST(relu_kernel, blocks, threads, 0, kTensorCudaStream, d_a, d_b, n);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_relu error: %s\n", cudaGetErrorString(err));
}

__global__ void float_to_half_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const long long i_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (i_ll >= (long long)n) {
        return;
    }
    const int i = (int)i_ll;
    dst[i] = __float2half_rn(src[i]);
}

static bool launch_float_to_half(const float* d_src, __half* d_dst, int n) {
    if (n <= 0) return true;
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (n + threads - 1) / threads;
    JGPT_LAUNCH_RUST(float_to_half_kernel, blocks, threads, 0, kTensorCudaStream, d_src, d_dst, n);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) {
        fprintf(stderr, "launch_float_to_half error: %s\n", cudaGetErrorString(err));
        return false;
    }
    return true;
}

static bool launch_float_to_half_n(const float* d_src, __half* d_dst, size_t n) {
    while (n > 0U) {
        const int chunk = n > static_cast<size_t>(INT_MAX) ? INT_MAX : static_cast<int>(n);
        if (!launch_float_to_half(d_src, d_dst, chunk)) return false;
        d_src += chunk;
        d_dst += chunk;
        n -= static_cast<size_t>(chunk);
    }
    return true;
}

__global__ void half_to_float_kernel(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    const long long i_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (i_ll >= (long long)n) {
        return;
    }
    const int i = (int)i_ll;
    dst[i] = __half2float(src[i]);
}

static void launch_half_to_float(const __half* d_src, float* d_dst, int n) {
    if (n <= 0) return;
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (n + threads - 1) / threads;
    JGPT_LAUNCH_RUST(half_to_float_kernel, blocks, threads, 0, kTensorCudaStream, d_src, d_dst, n);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_half_to_float error: %s\n", cudaGetErrorString(err));
}

__global__ void bias_relu_inplace_kernel(float* __restrict__ C, const float* __restrict__ bias, int M, int N) {
    const long long total_ll = (long long)M * (long long)N;
    const long long idx_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (total_ll > (long long)INT_MAX || idx_ll >= total_ll) {
        return;
    }
    const int idx = (int)idx_ll;
    int col = idx % N;
    float x = C[idx] + bias[col];
    C[idx] = x > 0.f ? x : 0.f;
}

static void launch_bias_relu_inplace(float* d_C, const float* d_bias, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }
    if (!jgpt_pair_product_fits_int(M, N)) {
        fprintf(stderr, "launch_bias_relu_inplace: M*N exceeds INT_MAX\n");
        return;
    }
    const int total = static_cast<int>(static_cast<long long>(M) * static_cast<long long>(N));
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (total + threads - 1) / threads;
    JGPT_LAUNCH_RUST(bias_relu_inplace_kernel, blocks, threads, 0, kTensorCudaStream, d_C, d_bias, M, N);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_bias_relu_inplace error: %s\n", cudaGetErrorString(err));
}

__global__ void bias_add_inplace_kernel(float* __restrict__ C, const float* __restrict__ bias, int M, int N) {
    const long long total_ll = (long long)M * (long long)N;
    const long long idx_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (total_ll > (long long)INT_MAX || idx_ll >= total_ll) {
        return;
    }
    const int idx = (int)idx_ll;
    int col = idx % N;
    C[idx] += bias[col];
}

static void launch_bias_add_inplace(float* d_C, const float* d_bias, int M, int N) {
    if (M <= 0 || N <= 0) {
        return;
    }
    if (!jgpt_pair_product_fits_int(M, N)) {
        fprintf(stderr, "launch_bias_add_inplace: M*N exceeds INT_MAX\n");
        return;
    }
    const int total = static_cast<int>(static_cast<long long>(M) * static_cast<long long>(N));
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (total + threads - 1) / threads;
    JGPT_LAUNCH_RUST(bias_add_inplace_kernel, blocks, threads, 0, kTensorCudaStream, d_C, d_bias, M, N);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_bias_add_inplace error: %s\n", cudaGetErrorString(err));
}

__global__ void sum_columns_kernel(const float* __restrict__ src, float* __restrict__ dst, int M, int N, float beta) {
    const long long j_ll = jgpt_main_cuda_kernel_linear_idx_ll();
    if (j_ll >= (long long)N) {
        return;
    }
    const int j = (int)j_ll;
    float s = 0.f;
    for (int i = 0; i < M; ++i) {
        s += src[(ptrdiff_t)i * (ptrdiff_t)N + (ptrdiff_t)j];
    }
    dst[j] = beta * dst[j] + s;
}

static void launch_sum_columns(const float* d_src, float* d_dst, int M, int N, float beta) {
    int threads = jgpt_cuda_get_optimal_block_size();
    int blocks = (N + threads - 1) / threads;
    JGPT_LAUNCH_RUST(sum_columns_kernel, blocks, threads, 0, kTensorCudaStream, d_src, d_dst, M, N, beta);
    cudaError_t err = jgpt_cuda_last_error();
    if (err != cudaSuccess) fprintf(stderr, "launch_sum_columns error: %s\n", cudaGetErrorString(err));
}

// ========== Error macros — now in jgpt_cuda_error_macros.cuh ==========
// JGPT_CUDA_CHECK, JGPT_KERNEL_LAUNCH_CHECK, JGPT_CUDA_CHECK_RELEASE_FLOAT_ARRAY
