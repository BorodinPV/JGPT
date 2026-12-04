#include <cuda.h>
#include <cuda_fp16.h>
#include <mma.h>

#ifndef JGPT_FA_TILE_SIZE
#define JGPT_FA_TILE_SIZE 128
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "jgpt_cuda_stream.cuh"
#include "jgpt_cuda_size_check.cuh"

static cudaStream_t stream;
cudaStream_t jgpt_cuda_stream_handle() { return stream; }
void jgpt_cuda_ensure_stream() {}
int jgpt_cuda_get_optimal_block_size() { return 256; }

#include "jgpt_cuda_kernels_launches_macros.inl"
#include "jgpt_cudnn_convert.cu"
#include "windows.cu"
#include "elementwise-reference.cuh"

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(result));
        exit(1);
    }
}

static void check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        fprintf(stderr, "CUDA driver error %d: %s\n", result, message ? message : "unknown");
        exit(1);
    }
}

template<typename T>
class Buffer {
    T* pointer;
public:
    explicit Buffer(const std::vector<T>& data) {
        check(cudaMalloc(&pointer, data.size() * sizeof(T)));
        check(cudaMemcpy(pointer, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(pointer)); }
    T* get() const { return pointer; }
};

template<typename T>
static void compare(const char* name, T* baseline, T* rust, int count, float tolerance = 0.0f) {
    std::vector<T> expected(count), actual(count);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(expected.data(), baseline, count * sizeof(T), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), rust, count * sizeof(T), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        if (memcmp(&expected[i], &actual[i], sizeof(T)) != 0 &&
            !(tolerance > 0.0f && std::abs(static_cast<double>(expected[i]) -
                                            static_cast<double>(actual[i])) <= tolerance)) {
            fprintf(stderr, "%s differs at element %d\n", name, i);
            exit(1);
        }
    }
    printf("%s: %d elements match (%s)\n", name, count, tolerance > 0 ? "within tolerance" : "bit for bit");
}

template<typename... Args>
static void launch_configured(CUmodule module, const char* name, int blocks, unsigned shared, Args... args) {
    CUfunction function;
    check(cuModuleGetFunction(&function, module, name));
    void* params[] = {&args...};
    check(cuLaunchKernel(function, blocks, 1, 1, 256, 1, 1, shared, stream, params, nullptr));
}

template<typename... Args>
static void launch(CUmodule module, const char* name, int count, Args... args) {
    launch_configured(module, name, (count + 255) / 256, 0, args...);
}

static void compare_elementwise(CUmodule module) {
    constexpr int count = 515;
    constexpr int blocks = (count + 255) / 256;
    std::vector<float> a(count), b(count);
    for (int i = 0; i < count; ++i) {
        a[i] = (i % 59 - 29) * 0.047f;
        b[i] = (i % 49 - 24) * 0.13f;
    }
    a[0] = 20.0f;
    a[1] = -20.0f;
    a[2] = 100.0f;
    a[3] = -100.0f;
    a[4] = -0.0f;
    Buffer<float> input(a), other(b);
    Buffer<float> expected(b), actual(b), expected_second(b), actual_second(b);
    constexpr float rate = 0.37f, scalar = -0.41f;
    constexpr int layer = 8, site = 2;
    constexpr unsigned long long seed = 0xDCE35ADCB9E724C3ULL;
    Buffer<unsigned long long> device_seed({seed});

#define UNARY(kernel, tolerance) \
    kernel<<<blocks, 256, 0, stream>>>(input.get(), expected.get(), count); \
    launch(module, #kernel, count, input.get(), actual.get(), count); \
    compare(#kernel, expected.get(), actual.get(), count, tolerance)
    UNARY(gelu_kernel, 1e-6f);
    UNARY(sigmoid_kernel, 2e-7f);
#undef UNARY

    dropout_kernel<<<blocks, 256, 0, stream>>>(input.get(), expected.get(), count, rate, seed);
    launch(module, "dropout_kernel", count, input.get(), actual.get(), count, rate, seed);
    compare("dropout_kernel", expected.get(), actual.get(), count);

    dropout_kernel_from_step_seed<<<blocks, 256, 0, stream>>>(
        input.get(), expected.get(), count, rate, device_seed.get(), layer, site);
    launch(module, "dropout_kernel_from_step_seed", count,
        input.get(), actual.get(), count, rate, device_seed.get(), layer, site);
    compare("dropout_kernel_from_step_seed", expected.get(), actual.get(), count);

    for (int write_branch : {0, 1}) {
        residual_dropout_add_from_step_seed_kernel<<<blocks, 256, 0, stream>>>(
            expected.get(), other.get(), expected_second.get(), count, rate, device_seed.get(), layer, site, write_branch);
        launch(module, "residual_dropout_add_from_step_seed_kernel", count,
            actual.get(), other.get(), actual_second.get(), count, rate, device_seed.get(), layer, site, write_branch);
        compare("residual_dropout_add_from_step_seed_kernel", expected.get(), actual.get(), count);
        compare("residual_dropout_add_from_step_seed_kernel (branch)", expected_second.get(), actual_second.get(), count);
    }

    mul_kernel<<<blocks, 256, 0, stream>>>(input.get(), other.get(), expected.get(), count);
    launch(module, "mul_kernel", count, input.get(), other.get(), actual.get(), count);
    compare("mul_kernel", expected.get(), actual.get(), count);

    mul_scalar_kernel<<<blocks, 256, 0, stream>>>(input.get(), expected.get(), count, scalar);
    launch(module, "mul_scalar_kernel", count, input.get(), actual.get(), count, scalar);
    compare("mul_scalar_kernel", expected.get(), actual.get(), count);

#define SCALE(kernel) \
    kernel<<<blocks, 256, 0, stream>>>(expected.get(), count, scalar); \
    launch(module, #kernel, count, actual.get(), count, scalar); \
    compare(#kernel, expected.get(), actual.get(), count)
    SCALE(scale_inplace_kernel);
    SCALE(scale_inplace_kernel_extra);
#undef SCALE

    Buffer<float> expected_sum({0.f}), actual_sum({0.f});
    Buffer<float> exact(std::vector<float>(count, 0.5f));
    sum_squares_kernel<<<blocks, 256, 0, stream>>>(exact.get(), expected_sum.get(), count);
    launch(module, "sum_squares_kernel", count, exact.get(), actual_sum.get(), count);
    compare("sum_squares_kernel", expected_sum.get(), actual_sum.get(), 1);

    Buffer<double> expected_double{std::vector<double>(count)}, actual_double{std::vector<double>(count)};
    float_to_double_kernel<<<blocks, 256, 0, stream>>>(input.get(), expected_double.get(), count);
    launch(module, "float_to_double_kernel", count, input.get(), actual_double.get(), count);
    compare("float_to_double_kernel", expected_double.get(), actual_double.get(), count);

    multiply_bwd_kernel<<<blocks, 256, 0, stream>>>(
        other.get(), input.get(), other.get(), expected.get(), expected_second.get(), count);
    launch(module, "multiply_bwd_kernel", count,
        other.get(), input.get(), other.get(), actual.get(), actual_second.get(), count);
    compare("multiply_bwd_kernel (dA)", expected.get(), actual.get(), count);
    compare("multiply_bwd_kernel (dB)", expected_second.get(), actual_second.get(), count);

    accumulate_add_kernel<<<blocks, 256, 0, stream>>>(expected.get(), other.get(), count);
    launch(module, "accumulate_add_kernel", count, actual.get(), other.get(), count);
    compare("accumulate_add_kernel", expected.get(), actual.get(), count);

    accumulate_scaled_add_kernel<<<blocks, 256, 0, stream>>>(expected.get(), other.get(), scalar, count);
    launch(module, "accumulate_scaled_add_kernel", count, actual.get(), other.get(), scalar, count);
    compare("accumulate_scaled_add_kernel", expected.get(), actual.get(), count);

    swiglu_act_kernel<<<blocks, 256, 0, stream>>>(other.get(), input.get(), expected.get(), count);
    launch(module, "swiglu_act_kernel", count, other.get(), input.get(), actual.get(), count);
    compare("swiglu_act_kernel", expected.get(), actual.get(), count, 2e-7f);

    swiglu_bwd_kernel<<<blocks, 256, 0, stream>>>(
        other.get(), other.get(), input.get(), expected.get(), expected_second.get(), count);
    launch(module, "swiglu_bwd_kernel", count,
        other.get(), other.get(), input.get(), actual.get(), actual_second.get(), count);
    compare("swiglu_bwd_kernel (hidden)", expected.get(), actual.get(), count, 5e-7f);
    compare("swiglu_bwd_kernel (gate)", expected_second.get(), actual_second.get(), count, 2e-6f);

#define BACKWARD(kernel, tolerance) \
    kernel<<<blocks, 256, 0, stream>>>(other.get(), input.get(), expected.get(), count); \
    launch(module, #kernel, count, other.get(), input.get(), actual.get(), count); \
    compare(#kernel, expected.get(), actual.get(), count, tolerance)
    BACKWARD(gelu_bwd_kernel, 2e-6f);
    BACKWARD(sigmoid_bwd_kernel, 2e-6f);
    BACKWARD(relu_bwd_kernel, 2e-6f);
#undef BACKWARD

    Buffer<int> expected_ids{std::vector<int>(count)}, actual_ids{std::vector<int>(count)};
    float_token_ids_to_int32_kernel<<<blocks, 256, 0, stream>>>(input.get(), expected_ids.get(), count);
    launch(module, "float_token_ids_to_int32_kernel", count, input.get(), actual_ids.get(), count);
    compare("float_token_ids_to_int32_kernel", expected_ids.get(), actual_ids.get(), count);

    Buffer<unsigned> expected_flag({0u}), actual_flag({0u});
    for (float value : {1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        a.back() = value;
        Buffer<float> values(a);
        check(cudaMemsetAsync(expected_flag.get(), 0, sizeof(unsigned), stream));
        check(cudaMemsetAsync(actual_flag.get(), 0, sizeof(unsigned), stream));
        any_nonfinite_kernel<<<blocks, 256, 0, stream>>>(values.get(), expected_flag.get(), count);
        launch(module, "any_nonfinite_kernel", count, values.get(), actual_flag.get(), count);
        compare("any_nonfinite_kernel", expected_flag.get(), actual_flag.get(), 1);
    }
}

static void compare_layout(CUmodule module) {
    constexpr int batches = 3, seq = 11, heads = 4, head_width = 10;
    constexpr int width = heads * head_width, count = batches * seq * width;
    constexpr int blocks = (count + 255) / 256, vocab = 17, capacity = seq + 7;
    constexpr int mask_count = batches * seq * seq, mask_blocks = (mask_count + 255) / 256;
    constexpr int cache_count = heads * capacity * head_width, cache_input = heads * seq * head_width;
    constexpr int cache_blocks = (cache_input + 255) / 256, rope_blocks = (count / 2 + 255) / 256;
    std::vector<float> data(count), tokens(batches * seq), mask(seq * seq), weights(vocab * width);
    std::vector<int> positions(seq);
    for (int i = 0; i < count; ++i) data[i] = (i - count / 2) / 256.0f;
    for (int i = 0; i < vocab * width; ++i) weights[i] = i % 13 == 4 ? 70000.f : i / 256.0f;
    for (int i = 0; i < batches * seq; ++i) tokens[i] = (i % 7) - 1;
    tokens[1] = vocab;
    tokens[2] = 2.75f;
    for (int i = 0; i < seq * seq; ++i) mask[i] = i % seq > i / seq ? -INFINITY : i / 32.0f;
    for (int i = 0; i < seq; ++i) positions[i] = 2 * i + 7;
    Buffer<float> input(data), expected(data), actual(data), transposed(data), actual_transposed(data);
    Buffer<float> token_data(tokens), mask_data(mask), weight_data(weights);
    Buffer<int> position_data(positions);

#define TEST_TRANSPOSE(kernel) \
    kernel<<<blocks, 256, 0, stream>>>(input.get(), expected.get(), batches, seq, width); \
    launch(module, #kernel, count, input.get(), actual.get(), batches, seq, width); \
    compare(#kernel, expected.get(), actual.get(), count)
    TEST_TRANSPOSE(transpose_2d_last_kernel);
    TEST_TRANSPOSE(transpose_last2_3d_kernel);
#undef TEST_TRANSPOSE

    apply_causal_mask_3d_kernel<<<mask_blocks, 256, 0, stream>>>(
        input.get(), mask_data.get(), expected.get(), batches, seq);
    launch(module, "apply_causal_mask_3d_kernel", mask_count,
        input.get(), mask_data.get(), actual.get(), batches, seq);
    compare("apply_causal_mask_3d_kernel", expected.get(), actual.get(), count);

    Buffer<float> expected_mask(data), actual_mask(data);
    add_mask_inplace_kernel<<<mask_blocks, 256, 0, stream>>>(expected_mask.get(), mask_data.get(), batches, seq);
    launch(module, "add_mask_inplace_kernel", mask_count, actual_mask.get(), mask_data.get(), batches, seq);
    compare("add_mask_inplace_kernel", expected_mask.get(), actual_mask.get(), count);

    split_heads_kernel<<<blocks, 256, 0, stream>>>(input.get(), transposed.get(), batches, seq, width, heads);
    launch(module, "split_heads_kernel", count, input.get(), actual_transposed.get(), batches, seq, width, heads);
    compare("split_heads_kernel", transposed.get(), actual_transposed.get(), count);

    concat_heads_kernel<<<blocks, 256, 0, stream>>>(transposed.get(), expected.get(), batches, heads, seq, head_width);
    launch(module, "concat_heads_kernel", count, transposed.get(), actual.get(), batches, heads, seq, head_width);
    compare("concat_heads_kernel", expected.get(), actual.get(), count);

    Buffer<float> expected_cache(std::vector<float>(cache_count, -42.f)), actual_cache(std::vector<float>(cache_count, -42.f));
    kv_heads4d_to_cache_kernel<<<cache_blocks, 256, 0, stream>>>(
        transposed.get(), expected_cache.get(), heads, seq, capacity, head_width);
    launch(module, "kv_heads4d_to_cache_kernel", cache_input,
        transposed.get(), actual_cache.get(), heads, seq, capacity, head_width);
    compare("kv_heads4d_to_cache_kernel", expected_cache.get(), actual_cache.get(), cache_count);

    add_position_embedding_broadcast_kernel<<<blocks, 256, 0, stream>>>(
        expected.get(), weight_data.get(), 3, batches, seq, width);
    launch(module, "add_position_embedding_broadcast_kernel", count,
        actual.get(), weight_data.get(), 3, batches, seq, width);
    compare("add_position_embedding_broadcast_kernel", expected.get(), actual.get(), count);

#define TEST_EMBEDDING(kernel) \
    kernel<<<blocks, 256, 0, stream>>>(token_data.get(), weight_data.get(), expected.get(), batches, seq, width, vocab); \
    launch(module, #kernel, count, token_data.get(), weight_data.get(), actual.get(), batches, seq, width, vocab); \
    compare(#kernel, expected.get(), actual.get(), count)
    TEST_EMBEDDING(embedding_token_fwd_kernel);
    TEST_EMBEDDING(embedding_token_fwd_kernel_fp16);
#undef TEST_EMBEDDING

    Buffer<float> expected_gradient{std::vector<float>(vocab * width)}, actual_gradient{std::vector<float>(vocab * width)};
    embedding_token_bwd_kernel<<<blocks, 256, 0, stream>>>(
        token_data.get(), input.get(), expected_gradient.get(), batches, seq, width, vocab);
    launch(module, "embedding_token_bwd_kernel", count,
        token_data.get(), input.get(), actual_gradient.get(), batches, seq, width, vocab);
    compare("embedding_token_bwd_kernel", expected_gradient.get(), actual_gradient.get(), vocab * width);

    embedding_position_bwd_kernel<<<blocks, 256, 0, stream>>>(
        input.get(), expected_gradient.get(), batches, seq, width);
    launch(module, "embedding_position_bwd_kernel", count, input.get(), actual_gradient.get(), batches, seq, width);
    compare("embedding_position_bwd_kernel", expected_gradient.get(), actual_gradient.get(), vocab * width);

    for (const int* p : {static_cast<const int*>(nullptr), static_cast<const int*>(position_data.get())}) {
        rope_4d_kernel<<<rope_blocks, 256, 0, stream>>>(
            transposed.get(), expected.get(), batches, heads, seq, head_width, p, seq - 2, 64);
        launch(module, "rope_4d_kernel", count / 2,
            transposed.get(), actual.get(), batches, heads, seq, head_width, p, seq - 2, 64);
        compare("rope_4d_kernel", expected.get(), actual.get(), count, 3e-5f);

        rope_4d_bwd_kernel<<<rope_blocks, 256, 0, stream>>>(
            transposed.get(), expected.get(), batches, heads, seq, head_width, p, seq - 2, 64);
        launch(module, "rope_4d_bwd_kernel", count / 2,
            transposed.get(), actual.get(), batches, heads, seq, head_width, p, seq - 2, 64);
        compare("rope_4d_bwd_kernel", expected.get(), actual.get(), count, 6e-5f);
    }
}

static void compare_rope_width_64(CUmodule module) {
    constexpr int batches = 2, heads = 3, seq = 1024, width = 64;
    constexpr int count = batches * heads * seq * width, pairs = count / 2;
    constexpr int blocks = (pairs + 255) / 256;
    std::vector<float> values(count);
    std::vector<int> positions(seq);
    for (int i = 0; i < count; ++i) values[i] = (i % 41 - 20) / 20.f;
    for (int i = 0; i < seq; ++i) positions[i] = i - 511;
    positions[0] = 2048;
    positions[1] = -2048;
    positions[2] = 1024;
    positions[3] = -1024;
    Buffer<float> input(values), expected(values), actual(values);
    Buffer<int> pos(positions);
    for (const int* p : {static_cast<const int*>(nullptr), static_cast<const int*>(pos.get())}) {
        rope_4d_kernel<<<blocks, 256, 0, stream>>>(
            input.get(), expected.get(), batches, heads, seq, width, p, seq - 2, 0);
        launch(module, "rope_4d_kernel", pairs,
            input.get(), actual.get(), batches, heads, seq, width, p, seq - 2, 0);
        compare("RoPE head width 64 forward", expected.get(), actual.get(), count, 3e-5f);

        rope_4d_bwd_kernel<<<blocks, 256, 0, stream>>>(
            input.get(), expected.get(), batches, heads, seq, width, p, seq - 2, 0);
        launch(module, "rope_4d_bwd_kernel", pairs,
            input.get(), actual.get(), batches, heads, seq, width, p, seq - 2, 0);
        compare("RoPE head width 64 backward", expected.get(), actual.get(), count, 6e-5f);
    }
}

static void compare_softmax(CUmodule module) {
    constexpr long long rows = 9, offset = 2;
    constexpr int inner = 517, count = rows * inner;
    constexpr unsigned reduction_bytes = 16 * sizeof(float);
    constexpr unsigned mask_bytes = (32 + inner) * sizeof(float);
    std::vector<float> logits(count), initial(count, -0.02f), mask(inner * inner), upstream(count);
    for (int i = 0; i < count; ++i) {
        logits[i] = (i % 71 - 35) * 0.41f + 50.f * (i / inner);
        upstream[i] = (i % 29 - 14) * 0.06f;
    }
    for (int i = 0; i < inner * inner; ++i) {
        mask[i] = i % inner > i / inner && i % 3 == 0 ? -INFINITY : 0.004f * (i % 31);
    }
    Buffer<float> src(logits), expected(initial), actual(initial), masks(mask), up(upstream);
    constexpr float scale = 0.135f;

#define SOFTMAX_ROWS(kernel, blocks, shared) \
    kernel<<<blocks, 256, shared, stream>>>(src.get(), expected.get(), rows, offset, inner); \
    launch_configured(module, #kernel, blocks, shared, src.get(), actual.get(), rows, offset, inner); \
    compare(#kernel, expected.get(), actual.get(), count, 3e-7f)
    SOFTMAX_ROWS(softmax_last_dim_kernel, 1, 0);
    SOFTMAX_ROWS(softmax_last_dim_kernel_fp16, 1, 0);
    SOFTMAX_ROWS(softmax_last_dim_block_kernel, rows - offset, reduction_bytes);
#undef SOFTMAX_ROWS

    for (const float* mask_ptr : {static_cast<const float*>(nullptr), static_cast<const float*>(masks.get())}) {
        softmax_scaled_masked_block_kernel<<<rows - offset, 256, mask_bytes, stream>>>(
            src.get(), expected.get(), mask_ptr, scale, rows, offset, inner);
        launch_configured(module, "softmax_scaled_masked_block_kernel", rows - offset, mask_bytes,
            src.get(), actual.get(), mask_ptr, scale, rows, offset, inner);
        compare("softmax_scaled_masked_block_kernel", expected.get(), actual.get(), count, 3e-7f);

        Buffer<float> expected_inplace(logits), actual_inplace(logits);
        softmax_scaled_masked_inplace_block_kernel<<<rows - offset, 256, mask_bytes, stream>>>(
            expected_inplace.get(), mask_ptr, scale, rows, offset, inner);
        launch_configured(module, "softmax_scaled_masked_inplace_block_kernel", rows - offset, mask_bytes,
            actual_inplace.get(), mask_ptr, scale, rows, offset, inner);
        compare("softmax_scaled_masked_inplace_block_kernel", expected_inplace.get(), actual_inplace.get(), count, 3e-7f);
    }

    Buffer<float> expected_dx(initial), actual_dx(initial);
#define SOFTMAX_BACKWARD(kernel, blocks, shared) \
    kernel<<<blocks, 256, shared, stream>>>(up.get(), expected.get(), expected_dx.get(), rows, offset, inner); \
    launch_configured(module, #kernel, blocks, shared, up.get(), expected.get(), actual_dx.get(), rows, offset, inner); \
    compare(#kernel, expected_dx.get(), actual_dx.get(), count, 3e-7f)
    SOFTMAX_BACKWARD(softmax_last_dim_bwd_kernel, 1, 0);
    SOFTMAX_BACKWARD(softmax_last_dim_bwd_block_kernel, rows - offset, reduction_bytes);
#undef SOFTMAX_BACKWARD

    Buffer<int> targets_i({0, 100, -1, inner - 1, inner, 300, 11, -7, 63});
    Buffer<float> targets_f({0.f, 100.f, -1.f, inner - 1.f, static_cast<float>(inner), 300.f, 11.9f, -7.f, 63.f});
#define TEST_CE(kernel, targets, blocks, shared, grad_expected, grad_actual) \
    { \
        Buffer<float> expected_loss({0.f}), actual_loss({0.f}); \
        Buffer<unsigned> expected_count({0u}), actual_count({0u}); \
        kernel<<<blocks, 256, shared, stream>>>(src.get(), targets.get(), grad_expected, scale, \
            expected_loss.get(), expected_count.get(), static_cast<int>(rows), inner); \
        launch_configured(module, #kernel, blocks, shared, src.get(), targets.get(), grad_actual, scale, \
            actual_loss.get(), actual_count.get(), static_cast<int>(rows), inner); \
        compare(#kernel " (loss)", expected_loss.get(), actual_loss.get(), 1, 5e-5f); \
        compare(#kernel " (valid)", expected_count.get(), actual_count.get(), 1); \
        if (grad_actual) compare(#kernel " (grad)", expected_dx.get(), actual_dx.get(), count, 3e-7f); \
    }
    TEST_CE(cross_entropy_softmax_grad_loss_kernel, targets_f, 1, 0, expected_dx.get(), actual_dx.get());
    TEST_CE(cross_entropy_softmax_grad_loss_kernel_fp16, targets_f, 1, 0, expected_dx.get(), actual_dx.get());
    TEST_CE(cross_entropy_softmax_grad_loss_kernel_i32, targets_i, 1, 0, expected_dx.get(), actual_dx.get());
    TEST_CE(cross_entropy_softmax_grad_loss_kernel_fp16_i32, targets_i, 1, 0, expected_dx.get(), actual_dx.get());
    TEST_CE(cross_entropy_softmax_grad_loss_block_kernel, targets_i, rows, reduction_bytes, expected_dx.get(), actual_dx.get());
    TEST_CE(cross_entropy_softmax_grad_loss_block_kernel_fp16, targets_i, rows, reduction_bytes, expected_dx.get(), actual_dx.get());
    float* no_gradient = nullptr;
    TEST_CE(cross_entropy_softmax_grad_loss_kernel, targets_f, 1, 0, no_gradient, no_gradient);
    TEST_CE(cross_entropy_softmax_grad_loss_kernel_fp16_i32, targets_i, 1, 0, no_gradient, no_gradient);
#undef TEST_CE
}

static void compare_norm(CUmodule module) {
    constexpr int rows = 5, width = 531, vocab = 17, count = rows * width;
    constexpr float eps = 1e-5f;
    constexpr unsigned reduction_bytes = 16 * sizeof(float);
    constexpr unsigned backward_bytes = (16 + width) * sizeof(float);
    std::vector<float> input(count), dy(count), gamma(width), beta(width), matrix(width * vocab);
    for (int i = 0; i < count; ++i) {
        input[i] = i / width == 3 ? 0.f : (i % 79 - 39) * 0.051f;
        dy[i] = (i % 23 - 11) * 0.011f;
    }
    for (int i = 0; i < width; ++i) {
        gamma[i] = 0.75f + i % 11 * 0.051f;
        beta[i] = (i % 17 - 8) * 0.008f;
    }
    for (int i = 0; i < width * vocab; ++i) matrix[i] = (i % 19 - 9) * 0.028f;
    Buffer<float> x(input), upstream(dy), weights(gamma), shift(beta), head(matrix);
    Buffer<float> expected(input), actual(input);

    layer_norm_fwd_kernel<<<1, 256, 0, stream>>>(
        x.get(), weights.get(), shift.get(), expected.get(), rows, width, eps);
    launch_configured(module, "layer_norm_fwd_kernel", 1, 0,
        x.get(), weights.get(), shift.get(), actual.get(), rows, width, eps);
    compare("layer_norm_fwd_kernel", expected.get(), actual.get(), count, 3e-6f);

#define RMS_FORWARD(kernel, blocks, shared) \
    kernel<<<blocks, 256, shared, stream>>>(x.get(), weights.get(), expected.get(), rows, width, eps); \
    launch_configured(module, #kernel, blocks, shared, x.get(), weights.get(), actual.get(), rows, width, eps); \
    compare(#kernel, expected.get(), actual.get(), count, 3e-6f)
    RMS_FORWARD(rms_norm_fwd_kernel, 1, 0);
    RMS_FORWARD(rms_norm_fwd_block_kernel, rows, reduction_bytes);
#undef RMS_FORWARD

    fused_rms_norm_matmul_kernel<<<1, 256, 0, stream>>>(
        x.get(), weights.get(), head.get(), expected.get(), rows, width, vocab, eps);
    launch_configured(module, "fused_rms_norm_matmul_kernel", 1, 0,
        x.get(), weights.get(), head.get(), actual.get(), rows, width, vocab, eps);
    compare("fused_rms_norm_matmul_kernel", expected.get(), actual.get(), rows * vocab, 1e-5f);

    Buffer<float> expected_dx(dy), actual_dx(dy), expected_dg(beta), actual_dg(beta);
    Buffer<float> expected_db(beta), actual_db(beta);
    layer_norm_bwd_kernel<<<1, 256, 0, stream>>>(
        upstream.get(), x.get(), weights.get(), eps, expected_dx.get(), expected_dg.get(), expected_db.get(), rows, width);
    launch_configured(module, "layer_norm_bwd_kernel", 1, 0,
        upstream.get(), x.get(), weights.get(), eps, actual_dx.get(), actual_dg.get(), actual_db.get(), rows, width);
    compare("layer_norm_bwd_kernel (dx)", expected_dx.get(), actual_dx.get(), count, 1e-5f);
    compare("layer_norm_bwd_kernel (dgamma)", expected_dg.get(), actual_dg.get(), width, 3e-6f);
    compare("layer_norm_bwd_kernel (dbeta)", expected_db.get(), actual_db.get(), width, 3e-6f);

    for (const float* residual : {static_cast<const float*>(nullptr), static_cast<const float*>(upstream.get())}) {
        // Start each kernel with identical nonzero input gradients.
        Buffer<float> dx1(dy), dx2(dy), dg1(beta), dg2(beta);
#define RMS_BACKWARD(kernel, blocks, shared) \
        kernel<<<blocks, 256, shared, stream>>>(upstream.get(), x.get(), weights.get(), eps, \
            dx1.get(), dg1.get(), residual, rows, width); \
        launch_configured(module, #kernel, blocks, shared, upstream.get(), x.get(), weights.get(), eps, \
            dx2.get(), dg2.get(), residual, rows, width); \
        compare(#kernel " (dx)", dx1.get(), dx2.get(), count, 1e-5f); \
        compare(#kernel " (dgamma)", dg1.get(), dg2.get(), width, 3e-6f)
        RMS_BACKWARD(rms_norm_bwd_kernel, 1, 0);
        RMS_BACKWARD(rms_norm_bwd_block_kernel, rows, backward_bytes);
#undef RMS_BACKWARD
    }
}

static void compare_adamw(CUmodule module) {
    constexpr int n = 519;
    constexpr float rate = 0.003f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-7f, decay = 0.02f;
    constexpr float inv_bias1 = 2.71f, inv_bias2 = 251.f;
    std::vector<float> weights(n), grad(n), moment(n), variance(n);
    for (int i = 0; i < n; ++i) {
        weights[i] = (i % 29 - 14) * 0.1f;
        grad[i] = (i % 17 - 8) * 0.003f;
        moment[i] = (i % 23 - 11) * 0.014f;
        variance[i] = (i % 13 + 1) * 0.003f;
    }
    Buffer<float> g(grad), ep(weights), ap(weights), em(moment), am(moment), ev(variance), av(variance);
    for (int step = 0; step < 3; ++step) {
        adamw_step_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            ep.get(), g.get(), em.get(), ev.get(), rate, beta1, beta2, eps, decay, inv_bias1, inv_bias2, n);
        launch(module, "adamw_step_kernel", n,
            ap.get(), g.get(), am.get(), av.get(), rate, beta1, beta2, eps, decay, inv_bias1, inv_bias2, n);
    }
    compare("adamw_step_kernel (weights)", ep.get(), ap.get(), n, 2e-7f);
    compare("adamw_step_kernel (first moment)", em.get(), am.get(), n, 2e-7f);
    compare("adamw_step_kernel (second moment)", ev.get(), av.get(), n, 3e-8f);

    Buffer<int> lengths({277, n - 277, 0});
    auto address = [](float* ptr) { return reinterpret_cast<uintptr_t>(ptr); };
    Buffer<uintptr_t> eptr({address(ep.get()), address(ep.get() + 277), 0});
    Buffer<uintptr_t> aptr({address(ap.get()), address(ap.get() + 277), 0});
    Buffer<uintptr_t> gptr({address(g.get()), address(g.get() + 277), 0});
    Buffer<uintptr_t> emptr({address(em.get()), address(em.get() + 277), 0});
    Buffer<uintptr_t> amptr({address(am.get()), address(am.get() + 277), 0});
    Buffer<uintptr_t> evptr({address(ev.get()), address(ev.get() + 277), 0});
    Buffer<uintptr_t> avptr({address(av.get()), address(av.get() + 277), 0});
    adamw_step_kernel_segments<<<3, 256, 0, stream>>>(eptr.get(), gptr.get(), emptr.get(), evptr.get(),
        lengths.get(), 3, rate, beta1, beta2, eps, decay, inv_bias1, inv_bias2);
    launch_configured(module, "adamw_step_kernel_segments", 3, 0, aptr.get(), gptr.get(), amptr.get(), avptr.get(),
        lengths.get(), 3, rate, beta1, beta2, eps, decay, inv_bias1, inv_bias2);
    compare("adamw_step_kernel_segments (weights)", ep.get(), ap.get(), n, 2e-7f);
    compare("adamw_step_kernel_segments (first moment)", em.get(), am.get(), n, 2e-7f);
    compare("adamw_step_kernel_segments (second moment)", ev.get(), av.get(), n, 3e-8f);
}

static void compare_sampled_head(CUmodule module) {
    constexpr int rows = 13, width = 23, vocab = 19, candidates = 21;
    constexpr int count = rows * candidates, hidden_count = rows * width, weights_count = width * vocab;
    constexpr int blocks = (count + 255) / 256, hidden_blocks = (hidden_count + 255) / 256;
    constexpr float scale = 0.13f;
    std::vector<float> hidden(hidden_count), weights(weights_count), logits(rows * vocab);
    std::vector<int> ids(count);
    for (int i = 0; i < hidden_count; ++i) hidden[i] = (i % 41 - 20) * 0.031f;
    for (int i = 0; i < weights_count; ++i) weights[i] = (i % 31 - 15) * 0.016f;
    for (int i = 0; i < rows * vocab; ++i) logits[i] = (i % 33 - 16) * 0.27f;
    for (int i = 0; i < count; ++i) ids[i] = i % 9;
    for (int row = 0; row < rows; ++row) {
        ids[row * candidates + 1] = -1;
        ids[row * candidates + 2] = vocab;
    }
    ids[candidates] = -1; // Ignore an entire row.
    Buffer<float> x(hidden), w(weights), full_logits(logits);
    Buffer<int> candidate_ids(ids);
    Buffer<float> expected{std::vector<float>(count)}, actual{std::vector<float>(count)};

    lm_head_candidate_logits_kernel<<<blocks, 256, 0, stream>>>(
        x.get(), w.get(), candidate_ids.get(), expected.get(), rows, width, vocab, candidates);
    launch(module, "lm_head_candidate_logits_kernel", count,
        x.get(), w.get(), candidate_ids.get(), actual.get(), rows, width, vocab, candidates);
    compare("lm_head_candidate_logits_kernel", expected.get(), actual.get(), count, 3e-7f);

    gather_logits_by_ids_kernel<<<blocks, 256, 0, stream>>>(
        full_logits.get(), candidate_ids.get(), expected.get(), rows, vocab, candidates);
    launch(module, "gather_logits_by_ids_kernel", count,
        full_logits.get(), candidate_ids.get(), actual.get(), rows, vocab, candidates);
    compare("gather_logits_by_ids_kernel", expected.get(), actual.get(), count);

    Buffer<float> expected_grad{std::vector<float>(count, -42.f)}, actual_grad{std::vector<float>(count, -42.f)};
    Buffer<float> expected_loss({0.f}), actual_loss({0.f});
    Buffer<unsigned> expected_valid({0u}), actual_valid({0u});
    sampled_ce_first_slot_kernel<<<1, 256, 0, stream>>>(
        expected.get(), candidate_ids.get(), expected_grad.get(), expected_loss.get(), expected_valid.get(), rows, candidates, scale);
    launch(module, "sampled_ce_first_slot_kernel", rows,
        expected.get(), candidate_ids.get(), actual_grad.get(), actual_loss.get(), actual_valid.get(), rows, candidates, scale);
    compare("sampled_ce_first_slot_kernel (loss)", expected_loss.get(), actual_loss.get(), 1, 1e-5f);
    compare("sampled_ce_first_slot_kernel (valid)", expected_valid.get(), actual_valid.get(), 1);
    compare("sampled_ce_first_slot_kernel (grad)", expected_grad.get(), actual_grad.get(), count, 3e-7f);

    Buffer<float> expected_dx(hidden), actual_dx(hidden), expected_dw(weights), actual_dw(weights);
    sampled_lm_head_dhidden_kernel<<<hidden_blocks, 256, 0, stream>>>(
        candidate_ids.get(), expected_grad.get(), w.get(), expected_dx.get(), rows, width, vocab, candidates);
    launch(module, "sampled_lm_head_dhidden_kernel", hidden_count,
        candidate_ids.get(), expected_grad.get(), w.get(), actual_dx.get(), rows, width, vocab, candidates);
    compare("sampled_lm_head_dhidden_kernel", expected_dx.get(), actual_dx.get(), hidden_count, 3e-7f);

    sampled_lm_head_dw_kernel<<<blocks, 256, 0, stream>>>(
        candidate_ids.get(), expected_grad.get(), x.get(), expected_dw.get(), rows, width, vocab, candidates);
    launch(module, "sampled_lm_head_dw_kernel", count,
        candidate_ids.get(), expected_grad.get(), x.get(), actual_dw.get(), rows, width, vocab, candidates);
    compare("sampled_lm_head_dw_kernel", expected_dw.get(), actual_dw.get(), weights_count, 3e-7f);

    Buffer<float> nonfinite_logits{std::vector<float>(candidates, -INFINITY)};
    sampled_ce_first_slot_kernel<<<1, 256, 0, stream>>>(
        nonfinite_logits.get(), candidate_ids.get(), expected_grad.get(), expected_loss.get(), expected_valid.get(), 1, candidates, scale);
    launch(module, "sampled_ce_first_slot_kernel", 1,
        nonfinite_logits.get(), candidate_ids.get(), actual_grad.get(), actual_loss.get(), actual_valid.get(), 1, candidates, scale);
    compare("sampled_ce_first_slot_kernel (nonfinite valid)", expected_valid.get(), actual_valid.get(), 1);

    for (float* output : {expected_loss.get(), actual_loss.get(), expected_grad.get(), actual_grad.get()}) {
        int length = output == expected_loss.get() || output == actual_loss.get() ? 1 : candidates;
        std::vector<float> result(length);
        check(cudaMemcpy(result.data(), output, length * sizeof(float), cudaMemcpyDeviceToHost));
        for (auto v : result) {
            if (!std::isnan(v)) {
                fprintf(stderr, "sampled_ce_first_slot_kernel: expected NaN with all logits masked\n");
                exit(1);
            }
        }
    }
    printf("sampled_ce_first_slot_kernel (nonfinite): both implementations returned NaN\n");
}

template<typename... Args>
static void flash_launch(CUmodule module, const char* name, int grid, int threads, unsigned shared, Args... args) {
    CUfunction function;
    check(cuModuleGetFunction(&function, module, name));
    if (shared > 48 * 1024) check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared));
    void* params[] = {&args...};
    check(cuLaunchKernel(function, grid, 1, 1, threads, 1, 1, shared, stream, params, nullptr));
}

static void compare_flash(CUmodule module, int seq, bool half) {
    constexpr int heads = 2, width = 16;
    constexpr float scale = 0.25f;
    const int count = heads * seq * width, rows = heads * seq;
    const int tile = half ? kFaTcBr : kFaBr;
    const int grid = heads * ((seq + tile - 1) / tile);
    const int shared_forward = half ? (3 * tile * width * 2 + tile * tile * 4)
                                    : (3 * tile * width + tile * tile) * 4;
    const int shared_backward = tile * width * (half ? 3 * 2 + 4 : 4 * 4);
    std::vector<float> q(count), k(count), v(count), upstream(count);
    for (int i = 0; i < count; ++i) {
        q[i] = (i % 41 - 20) * 0.074f;
        k[i] = (i % 43 - 21) * 0.035f;
        v[i] = (i % 47 - 23) * 0.042f;
        upstream[i] = (i % 23 - 11) * 0.027f;
        // Match both backward precision contracts in this legacy parity test.
        if (half) upstream[i] = __half2float(__float2half_rn(upstream[i]));
    }
    Buffer<float> query(q), key(k), value(v), grad(upstream);
    Buffer<float> expected_output(q), actual_output(q), expected_lse{std::vector<float>(rows)}, actual_lse{std::vector<float>(rows)};
    Buffer<float> expected_d{std::vector<float>(rows)}, actual_d{std::vector<float>(rows)};
    Buffer<float> expected_dq(q), actual_dq(q), expected_dk(k), actual_dk(k), expected_dv(v), actual_dv(v);

    printf("FlashAttention %s: sequence %d, tile %d\n", half ? "Tensor Core" : "FP32", seq, tile);
#define FLASH_FWD(kernel, threads) \
    kernel<<<grid, threads, shared_forward, stream>>>(query.get(), key.get(), value.get(), expected_output.get(), \
        expected_lse.get(), heads, seq, scale); \
    flash_launch(module, #kernel, grid, threads, shared_forward, query.get(), key.get(), value.get(), \
        actual_output.get(), actual_lse.get(), heads, seq, scale); \
    compare(#kernel " (O)", expected_output.get(), actual_output.get(), count, 3e-6f); \
    compare(#kernel " (LSE)", expected_lse.get(), actual_lse.get(), rows, 3e-6f)
    if (half) {
        FLASH_FWD(flash_attn_fwd_kernel_tc, kFaTcThreads);
    } else {
        if (shared_forward > 48 * 1024) {
            check(cudaFuncSetAttribute(flash_attn_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_forward));
        }
        FLASH_FWD(flash_attn_fwd_kernel, tile);
    }
#undef FLASH_FWD

    flash_attn_compute_D_kernel<<<(rows + 63) / 64, 64, 0, stream>>>(
        grad.get(), expected_output.get(), expected_d.get(), heads, seq);
    flash_launch(module, "flash_attn_compute_D_kernel", (rows + 63) / 64, 64, 0,
        grad.get(), expected_output.get(), actual_d.get(), heads, seq);
    compare("flash_attn_compute_D_kernel", expected_d.get(), actual_d.get(), rows);

#define FLASH_DKDV(kernel) \
    kernel<<<grid, tile, shared_backward, stream>>>(query.get(), key.get(), value.get(), grad.get(), expected_lse.get(), \
        expected_d.get(), expected_dk.get(), expected_dv.get(), heads, seq, scale); \
    flash_launch(module, #kernel, grid, tile, shared_backward, query.get(), key.get(), value.get(), grad.get(), actual_lse.get(), \
        actual_d.get(), actual_dk.get(), actual_dv.get(), heads, seq, scale); \
    compare(#kernel " (dK)", expected_dk.get(), actual_dk.get(), count, 5e-6f); \
    compare(#kernel " (dV)", expected_dv.get(), actual_dv.get(), count, 5e-6f)
#define FLASH_DQ(kernel) \
    kernel<<<grid, tile, shared_backward, stream>>>(query.get(), key.get(), value.get(), grad.get(), expected_lse.get(), \
        expected_d.get(), expected_dq.get(), heads, seq, scale); \
    flash_launch(module, #kernel, grid, tile, shared_backward, query.get(), key.get(), value.get(), grad.get(), actual_lse.get(), \
        actual_d.get(), actual_dq.get(), heads, seq, scale); \
    compare(#kernel, expected_dq.get(), actual_dq.get(), count, 5e-6f)
    if (half) {
        FLASH_DKDV(flash_attn_bwd_dkdv_kernel_fp16);
        FLASH_DQ(flash_attn_bwd_dq_kernel_fp16);
    } else {
        FLASH_DKDV(flash_attn_bwd_dkdv_kernel);
        FLASH_DQ(flash_attn_bwd_dq_kernel);
    }
#undef FLASH_DKDV
#undef FLASH_DQ
}

static void verify_half_flash_gradients(CUmodule module, int seq) {
    constexpr int width = 16, half_tile = 64, heads = 1;
    constexpr int fwd_shared = 22528, bwd_shared = 10240;
    constexpr float scale = 0.25f;
    const int count = seq * width, grid = (seq + half_tile - 1) / half_tile;
    std::vector<float> q(count), k(count), v(count), upstream(count);
    for (int i = 0; i < count; ++i) {
        q[i] = (i % 13 + 1) / 16.f;
        k[i] = (i % 17 + 1) / 32.f;
        v[i] = (i % 19 + 1) / 32.f;
        upstream[i] = i % width == 0 ? 1.0001f : (i % 7 - 3) * 0.029f;
    }
    std::vector<float> dq(count), dk(count), dv(count);
    for (int i = 0; i < seq; ++i) {
        std::vector<double> p(i + 1), dp(i + 1);
        double total = 0.0, d = 0.0;
        for (int j = 0; j <= i; ++j) {
            double score = 0.0;
            for (int c = 0; c < width; ++c) {
                score += double(q[i * width + c]) * k[j * width + c];
                dp[j] += double(upstream[i * width + c]) * v[j * width + c];
            }
            p[j] = std::exp(score * scale);
            total += p[j];
            d += p[j] * dp[j];
        }
        d /= total;
        for (int j = 0; j <= i; ++j) {
            double probability = p[j] / total;
            double ds = probability * (dp[j] - d) * scale;
            for (int c = 0; c < width; ++c) {
                dq[i * width + c] += ds * k[j * width + c];
                dk[j * width + c] += ds * q[i * width + c];
                dv[j * width + c] += probability * upstream[i * width + c];
            }
        }
    }

    Buffer<float> query(q), key(k), value(v), grad(upstream);
    Buffer<float> output(q), lse{std::vector<float>(seq)}, d{std::vector<float>(seq)};
    Buffer<float> expected_dq(dq), expected_dk(dk), expected_dv(dv);
    Buffer<float> actual_dq(q), actual_dk(k), actual_dv(v);
    flash_launch(module, "flash_attn_fwd_kernel_tc", grid, 128, fwd_shared,
        query.get(), key.get(), value.get(), output.get(), lse.get(), heads, seq, scale);
    flash_launch(module, "flash_attn_compute_D_kernel", grid, half_tile, 0,
        grad.get(), output.get(), d.get(), heads, seq);
    flash_launch(module, "flash_attn_bwd_dq_kernel_fp16", grid, half_tile, bwd_shared,
        query.get(), key.get(), value.get(), grad.get(), lse.get(), d.get(), actual_dq.get(), heads, seq, scale);
    flash_launch(module, "flash_attn_bwd_dkdv_kernel_fp16", grid, half_tile, bwd_shared,
        query.get(), key.get(), value.get(), grad.get(), lse.get(), d.get(), actual_dk.get(), actual_dv.get(), heads, seq, scale);
    printf("FP16 FlashAttention vs FP32 upstream reference at sequence %d\n", seq);
    compare("flash_fp16 (dQ)", expected_dq.get(), actual_dq.get(), count, seq == 1 ? 1e-12f : 5e-6f);
    compare("flash_fp16 (dK)", expected_dk.get(), actual_dk.get(), count, seq == 1 ? 1e-12f : 5e-6f);
    compare("flash_fp16 (dV)", expected_dv.get(), actual_dv.get(), count, 5e-6f);
}

static void verify_attention_masks(CUmodule module) {
    constexpr int width = 16, seq = 2, heads = 1, half_tile = 64;
    std::vector<float> v(2 * width, 70000.f);
    std::fill_n(v.begin(), width, 0.5f);
    Buffer<float> input{std::vector<float>(2 * width, 1.f)}, value(v), output(v), lse({0.f, 0.f});
    Buffer<float> expected_first{std::vector<float>(width, 0.5f)}, zero_row{std::vector<float>(width)};
    flash_launch(module, "flash_attn_fwd_kernel_tc", 1, 128, 22528,
        input.get(), input.get(), value.get(), output.get(), lse.get(), heads, seq, 0.25f);
    compare("FP16 flash excludes future V", expected_first.get(), output.get(), width);

    Buffer<float> d({8.f, 0.f}), dq(v);
    flash_launch(module, "flash_attn_bwd_dq_kernel_fp16", 1, half_tile, 10240,
        input.get(), input.get(), value.get(), input.get(), lse.get(), d.get(), dq.get(), heads, seq, 0.25f);
    compare("FP16 flash excludes future V from dQ", zero_row.get(), dq.get(), width, 1e-12f);

    constexpr long long rows = 2, offset = 0;
    constexpr unsigned shared = (32 + seq) * sizeof(float);
    const float inf = std::numeric_limits<float>::infinity();
    Buffer<float> scores({inf, 1.f, 2.f, inf}), inplace({inf, 1.f, 2.f, inf});
    Buffer<float> mask({-inf, -inf, 0.f, -inf}), expected({0.f, 0.f, 1.f, 0.f});
    launch_configured(module, "softmax_scaled_masked_block_kernel", rows, shared,
        scores.get(), output.get(), mask.get(), 0.5f, rows, offset, seq);
    launch_configured(module, "softmax_scaled_masked_inplace_block_kernel", rows, shared,
        inplace.get(), mask.get(), 0.5f, rows, offset, seq);
    compare("masked softmax zeroes fully masked rows", expected.get(), output.get(), 4);
    compare("in-place masked softmax zeroes fully masked rows", expected.get(), inplace.get(), 4);
}

static void verify_edge_cases(CUmodule module) {
    Buffer<float> logits({-110.f, 0.f}), grad({0.f, 0.f}), loss({0.f}), expected_loss({110.f});
    Buffer<int> ids({0, 1});
    Buffer<unsigned> valid({0u}), expected_valid({1u});
    Buffer<float> expected_grad({-1.f, 1.f});
    launch(module, "sampled_ce_first_slot_kernel", 1,
        logits.get(), ids.get(), grad.get(), loss.get(), valid.get(), 1, 2, 1.f);
    compare("sampled CE keeps loss finite on a tiny target probability", expected_loss.get(), loss.get(), 1);
    compare("sampled CE gradient agrees with stable loss", expected_grad.get(), grad.get(), 2);
    compare("sampled CE counts valid row", expected_valid.get(), valid.get(), 1);

    Buffer<float> matrix({1.f, 2.f, 3.f, 4.f}), total{std::vector<float>(2, NAN)}, expected_sum({4.f, 6.f});
    launch(module, "sum_columns_kernel", 2, matrix.get(), total.get(), 2, 2, 0.f);
    compare("sum columns with beta zero overwrites NaN", expected_sum.get(), total.get(), 2);

    Buffer<float> invalid_shape{std::vector<float>(20, 1.f)};
    Buffer<float> destination{std::vector<float>(22, -42.f)}, canary{std::vector<float>(22, -42.f)};
    launch(module, "split_heads_kernel", 20, invalid_shape.get(), destination.get(), 1, 2, 10, 3);
    compare("split heads rejects indivisible width", canary.get(), destination.get(), 22);
}

static void compare_tts(CUmodule module) {
    constexpr int frames = 39, width = 17, dilation = 4;
    constexpr int count = frames * width, packed_count = 5 * count;
    std::vector<unsigned char> mask(frames, 1);
    std::vector<float> data(count), weights(width);
    for (int i = 0; i < frames; ++i) mask[i] = i % 9 != 4;
    for (int i = 0; i < count; ++i) data[i] = (i % 41 - 20) * 0.21f;
    for (int i = 0; i < width; ++i) weights[i] = i * 0.048f;
    Buffer<unsigned char> active(mask);
    Buffer<float> input(data), bias(weights), expected(data), actual(data);
    Buffer<float> expected_pre(data), actual_pre(data), expected_bias(weights), actual_bias(weights);
    Buffer<float> expected_windows{std::vector<float>(packed_count)};
    Buffer<float> actual_windows{std::vector<float>(packed_count)};

    // Legacy TTS wrappers use the default stream.
    check(cudaStreamDestroy(stream));
    stream = nullptr;
    check(static_cast<cudaError_t>(jgpt_pack_windows(input.get(), active.get(), expected_windows.get(), frames, width, dilation)));
    launch(module, "pack_windows", packed_count, input.get(), active.get(), actual_windows.get(), frames, width, dilation);
    compare("pack_windows", expected_windows.get(), actual_windows.get(), packed_count);

    check(static_cast<cudaError_t>(jgpt_sum_input_gradient(expected_windows.get(), active.get(), expected.get(), frames, width, dilation)));
    launch(module, "sum_input_gradient", count, expected_windows.get(), active.get(), actual.get(), frames, width, dilation);
    compare("sum_input_gradient", expected.get(), actual.get(), count);

    check(static_cast<cudaError_t>(jgpt_add_residual_gradient(expected.get(), input.get(), active.get(), frames, width)));
    launch(module, "add_residual_gradient", count, actual.get(), input.get(), active.get(), count, width);
    compare("add_residual_gradient", expected.get(), actual.get(), count);

    check(static_cast<cudaError_t>(jgpt_finish_layer(expected.get(), expected_pre.get(), input.get(), bias.get(), active.get(), frames, width)));
    launch(module, "finish_layer", count, actual.get(), actual_pre.get(), input.get(), bias.get(), active.get(), count, width);
    compare("finish_layer (output)", expected.get(), actual.get(), count);
    compare("finish_layer (preactivation)", expected_pre.get(), actual_pre.get(), count);

    check(static_cast<cudaError_t>(jgpt_gelu_gradient(expected.get(), expected_bias.get(), input.get(), expected_pre.get(), active.get(), frames, width)));
    launch(module, "gelu_gradient", count, actual.get(), input.get(), expected_pre.get(), active.get(), count, width);
    compare("gelu_gradient", expected.get(), actual.get(), count);

    launch(module, "sum_bias", width, actual_bias.get(), expected.get(), frames, width);
    compare("sum_bias", expected_bias.get(), actual_bias.get(), width);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: basic-parity RUST_CUBIN\n");
        return 2;
    }
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUmodule module;
    check(cuModuleLoad(&module, argv[1]));

    constexpr int rows = 5, columns = 259, count = rows * columns;
    std::vector<float> a(count), b(count);
    for (int i = 0; i < count; ++i) {
        a[i] = (i % 29 - 14) * 0.13f;
        b[i] = (i % 47 - 23) * 0.071f;
    }
    a[0] = -0.0f;
    a[1] = std::numeric_limits<float>::infinity();
    a[2] = std::numeric_limits<float>::quiet_NaN();
    a[3] = 0x1.000p-24f;
    a[4] = 0x1.002p0f;
    a[5] = 65520.0f;
    Buffer<float> input(a), other(b), expected(b), actual(b);
    Buffer<__half> expected_half{std::vector<__half>(count)};
    Buffer<__half> actual_half{std::vector<__half>(count)};

    launch_vec_add(input.get(), other.get(), expected.get(), count);
    launch(module, "vec_add_kernel", count, input.get(), other.get(), actual.get(), count);
    compare("vec_add_kernel", expected.get(), actual.get(), count);

    launch_vec_sub(input.get(), other.get(), expected.get(), count);
    launch(module, "vec_sub_kernel", count, input.get(), other.get(), actual.get(), count);
    compare("vec_sub_kernel", expected.get(), actual.get(), count);

    launch_relu(input.get(), expected.get(), count);
    launch(module, "relu_kernel", count, input.get(), actual.get(), count);
    compare("relu_kernel", expected.get(), actual.get(), count);

    launch_bias_add_inplace(expected.get(), other.get(), rows, columns);
    launch(module, "bias_add_inplace_kernel", count, actual.get(), other.get(), rows, columns);
    compare("bias_add_inplace_kernel", expected.get(), actual.get(), count);

    launch_bias_relu_inplace(expected.get(), other.get(), rows, columns);
    launch(module, "bias_relu_inplace_kernel", count, actual.get(), other.get(), rows, columns);
    compare("bias_relu_inplace_kernel", expected.get(), actual.get(), count);

    constexpr float beta = 0.371f;
    launch_sum_columns(other.get(), expected.get(), rows, columns, beta);
    launch(module, "sum_columns_kernel", columns, other.get(), actual.get(), rows, columns, beta);
    compare("sum_columns_kernel", expected.get(), actual.get(), count);

    launch_float_to_half(input.get(), expected_half.get(), count);
    launch(module, "float_to_half_kernel", count, input.get(), actual_half.get(), count);
    compare("float_to_half_kernel", expected_half.get(), actual_half.get(), count);

    launch_half_to_float(expected_half.get(), expected.get(), count);
    launch(module, "half_to_float_kernel", count, expected_half.get(), actual.get(), count);
    compare("half_to_float_kernel", expected.get(), actual.get(), count);

    jgpt_extra_f32_to_f16(input.get(), expected_half.get(), count);
    launch(module, "jgpt_f32_to_f16_kernel", count, input.get(), actual_half.get(), count);
    compare("jgpt_f32_to_f16_kernel", expected_half.get(), actual_half.get(), count);

    jgpt_extra_f16_to_f32(expected_half.get(), expected.get(), count);
    launch(module, "jgpt_f16_to_f32_kernel", count, expected_half.get(), actual.get(), count);
    compare("jgpt_f16_to_f32_kernel", expected.get(), actual.get(), count);

    for (int seq : {1, 64, 65}) verify_half_flash_gradients(module, seq);
    verify_attention_masks(module);
    verify_edge_cases(module);
    compare_elementwise(module);
    compare_layout(module);
    compare_rope_width_64(module);
    compare_softmax(module);
    compare_norm(module);
    compare_adamw(module);
    compare_sampled_head(module);
    for (int seq : {1, 63, 64, 65, 127, 128, 129, 259, 512, 1025}) {
        compare_flash(module, seq, false);
        compare_flash(module, seq, true);
    }
    compare_tts(module);
    check(cuModuleUnload(module));
}
