#include <cuda_runtime.h>

namespace {
constexpr int TAPS = 5;
constexpr int THREADS = 256;

__global__ void pack_windows(const float *input, const unsigned char *active,
                             float *packed, int frames, int width, int dilation) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int columns = TAPS * width;
    if (i >= frames * columns) return;
    const int time = i / columns;
    const int tap = (i / width) % TAPS;
    const int source = time + (tap - TAPS / 2) * dilation;
    packed[i] = active[time] && source >= 0 && source < frames && active[source]
        ? input[source * width + i % width] : 0.0f;
}

__global__ void sum_input_gradient(const float *packed, const unsigned char *active,
                                  float *gradient, int frames, int width, int dilation) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * width) return;
    const int source = i / width;
    float sum = 0.0f;
    if (active[source]) {
        // Visit contributing output frames in ascending order.
        for (int tap = TAPS - 1; tap >= 0; --tap) {
            const int time = source - (tap - TAPS / 2) * dilation;
            if (time >= 0 && time < frames && active[time]) {
                sum += packed[(time * TAPS + tap) * width + i % width];
            }
        }
    }
    gradient[i] = sum;
}
}

extern "C" int jgpt_pack_windows(const void *input, const void *active, void *packed,
                                  int frames, int width, int dilation) {
    const int count = frames * TAPS * width;
    pack_windows<<<(count + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<const float *>(input), static_cast<const unsigned char *>(active),
        static_cast<float *>(packed), frames, width, dilation);
    return cudaGetLastError();
}

extern "C" int jgpt_sum_input_gradient(const void *packed, const void *active, void *gradient,
                                        int frames, int width, int dilation) {
    const int count = frames * width;
    sum_input_gradient<<<(count + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<const float *>(packed), static_cast<const unsigned char *>(active),
        static_cast<float *>(gradient), frames, width, dilation);
    return cudaGetLastError();
}

namespace {
__device__ double approx_erf(float value, double decay) {
    const double x = fabs(static_cast<double>(value)) * 0.7071067811865475;
    const double t = 1.0 / (1.0 + 0.3275911 * x);
    const double polynomial = (((((1.061405429 * t - 1.453152027) * t)
        + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return copysign(1.0 - polynomial * decay, static_cast<double>(value));
}

__global__ void finish_layer(float *output, float *preactivation, const float *input,
                             const float *bias, const unsigned char *active, int count, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (!active[i / width]) {
        output[i] = preactivation[i] = 0.0f;
        return;
    }
    const float value = output[i] + bias[i % width];
    const double x = fabs(static_cast<double>(value)) * 0.7071067811865475;
    const float gelu = static_cast<float>(0.5 * value * (1.0 + approx_erf(value, exp(-x * x))));
    preactivation[i] = value;
    output[i] = input[i] + 0.5f * gelu;
}

__global__ void gelu_gradient(float *upstream, const float *pass, const float *preactivation,
                              const unsigned char *active, int count, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (!active[i / width]) {
        upstream[i] = 0.0f;
        return;
    }
    const float value = preactivation[i];
    const double x = fabs(static_cast<double>(value)) * 0.7071067811865475;
    const double decay = exp(-x * x);
    const float derivative = static_cast<float>(0.5 * (1.0 + approx_erf(value, decay))
        + value * decay * 0.3989422804014327);
    upstream[i] = 0.5f * pass[i] * derivative;
}

__global__ void sum_bias(float *bias, const float *upstream, int frames, int width) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) return;
    float sum = 0.0f;
    for (int time = 0; time < frames; ++time) sum += upstream[time * width + channel];
    bias[channel] = sum;
}

__global__ void add_residual_gradient(float *dx, const float *pass,
                                      const unsigned char *active, int count, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && active[i / width]) dx[i] += pass[i];
}
}

extern "C" int jgpt_finish_layer(void *output, void *preactivation, const void *input,
                                  const void *bias, const void *active, int frames, int width) {
    const int count = frames * width;
    finish_layer<<<(count + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<float *>(output), static_cast<float *>(preactivation),
        static_cast<const float *>(input), static_cast<const float *>(bias),
        static_cast<const unsigned char *>(active), count, width);
    return cudaGetLastError();
}

extern "C" int jgpt_gelu_gradient(void *upstream, void *bias, const void *pass,
                                  const void *preactivation, const void *active,
                                  int frames, int width) {
    const int count = frames * width;
    gelu_gradient<<<(count + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<float *>(upstream), static_cast<const float *>(pass),
        static_cast<const float *>(preactivation), static_cast<const unsigned char *>(active),
        count, width);
    int status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    sum_bias<<<(width + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<float *>(bias), static_cast<const float *>(upstream), frames, width);
    return cudaGetLastError();
}

extern "C" int jgpt_add_residual_gradient(void *dx, const void *pass, const void *active,
                                          int frames, int width) {
    const int count = frames * width;
    add_residual_gradient<<<(count + THREADS - 1) / THREADS, THREADS>>>(
        static_cast<float *>(dx), static_cast<const float *>(pass),
        static_cast<const unsigned char *>(active), count, width);
    return cudaGetLastError();
}
