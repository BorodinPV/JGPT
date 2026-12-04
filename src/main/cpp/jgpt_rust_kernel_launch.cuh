#pragma once

#include <cuda_runtime.h>

#if defined(JGPT_ENABLE_RUST_KERNELS)
#include <cuda.h>
#include <cstdio>
#include <tuple>
#include <utility>

bool jgpt_rust_kernels_enabled();
CUresult jgpt_rust_kernel_lookup(const char* name, CUkernel* kernel);
CUresult jgpt_rust_kernels_prewarm();

inline thread_local cudaError_t jgpt_rust_launch_error = cudaSuccess;

inline cudaError_t jgpt_cuda_last_error() {
    const auto runtime_error = cudaGetLastError();
    const auto rust_error = jgpt_rust_launch_error;
    jgpt_rust_launch_error = cudaSuccess;
    return rust_error == cudaSuccess ? runtime_error : rust_error;
}

template <typename... Params, typename... Args>
void jgpt_launch_rust_kernel(void (*)(Params...), CUresult lookup, CUkernel kernel, const char* name,
                             dim3 grid, dim3 block, unsigned shared, cudaStream_t stream, Args&&... args) {
    auto status = lookup;
    if (status == CUDA_SUCCESS) {
        std::tuple<Params...> values(std::forward<Args>(args)...);
        const CUlaunchConfig config = {
            grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, stream, nullptr, 0,
        };
        status = std::apply([&](auto&... values) {
            void* parameters[] = {&values...};
            return cuLaunchKernelEx(&config, reinterpret_cast<CUfunction>(kernel), parameters, nullptr);
        }, values);
    }
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        fprintf(stderr, "Rust CUDA kernel %s: %s (%d)\n", name, message ? message : "driver error", status);
        jgpt_rust_launch_error = cudaErrorLaunchFailure;
    }
}

#define JGPT_LAUNCH_RUST(kernel, grid, block, shared, stream, ...)                      \
    do {                                                                              \
        if (jgpt_rust_kernels_enabled()) {                                            \
            static CUkernel rust_kernel;                                              \
            static const auto lookup = jgpt_rust_kernel_lookup(#kernel, &rust_kernel); \
            jgpt_launch_rust_kernel(&kernel, lookup, rust_kernel, #kernel, grid, block,          \
                                    shared, stream, __VA_ARGS__);                     \
        } else {                                                                      \
            kernel<<<grid, block, shared, stream>>>(__VA_ARGS__);                       \
        }                                                                             \
    } while (0)
#else
inline cudaError_t jgpt_cuda_last_error() {
    return cudaGetLastError();
}

#define JGPT_LAUNCH_RUST(kernel, grid, block, shared, stream, ...) \
    kernel<<<grid, block, shared, stream>>>(__VA_ARGS__)
#endif
