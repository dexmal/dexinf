// Fixed-shape PI0.5 PaliGemma prefix layer-0 RMSNorm stage.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "prefix_geometry.h"

namespace {
constexpr int kRows = pi05::kPrefixTokens;
constexpr int kWidth = 2048;
constexpr int kThreads = 256;

void Error(char* error, std::size_t capacity, const char* text) {
    if (error && capacity)
        std::snprintf(error, capacity, "%s", text);
}
bool Check(cudaError_t status, char* error, std::size_t capacity) {
    if (status == cudaSuccess)
        return true;
    Error(error, capacity, cudaGetErrorString(status));
    return false;
}

__global__ void Normalize(const __nv_bfloat16* input, const float* weight, float epsilon,
                          __nv_bfloat16* output) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ float partial[kThreads];
    float sum = 0.0f;
    for (int col = lane; col < kWidth; col += kThreads) {
        const float value = __bfloat162float(input[row * kWidth + col]);
        sum = __fadd_rn(sum, __fmul_rn(value, value));
    }
    partial[lane] = sum;
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step >>= 1) {
        if (lane < step)
            partial[lane] = __fadd_rn(partial[lane], partial[lane + step]);
        __syncthreads();
    }
    const float variance = __fmul_rn(partial[0], 1.0f / kWidth);
    const float inverse = rsqrtf(__fadd_rn(variance, epsilon));
    for (int col = lane; col < kWidth; col += kThreads) {
        const float value = __bfloat162float(input[row * kWidth + col]);
        const float normalized = __fmul_rn(value, inverse);
        const float scale = __fadd_rn(1.0f, weight[col]);
        output[row * kWidth + col] = __float2bfloat16_rn(__fmul_rn(normalized, scale));
    }
}

struct State {
    int device = 0;
    float epsilon = 1e-6f;
    cudaStream_t stream = nullptr;
    __nv_bfloat16 *input = nullptr, *output = nullptr;
    float* weight = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(input);
        cudaFree(output);
        cudaFree(weight);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pi05_prefix_norm_create(int device, const float* weight, float epsilon,
                                       void** result, char* error, std::size_t capacity) {
    if (!weight || !result || epsilon <= 0.0f) {
        Error(error, capacity, "Invalid PI0.5 prefix norm arguments");
        return 1;
    }
    *result = nullptr;
    if (!Check(cudaSetDevice(device), error, capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    state->epsilon = epsilon;
    if (!Check(cudaStreamCreate(&state->stream), error, capacity) ||
        !Check(cudaMalloc(&state->input, kRows * kWidth * sizeof(__nv_bfloat16)), error,
               capacity) ||
        !Check(cudaMalloc(&state->output, kRows * kWidth * sizeof(__nv_bfloat16)), error,
               capacity) ||
        !Check(cudaMalloc(&state->weight, kWidth * sizeof(float)), error, capacity) ||
        !Check(cudaMemcpy(state->weight, weight, kWidth * sizeof(float), cudaMemcpyHostToDevice),
               error, capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_norm_run(void* handle, const std::uint16_t* input, std::uint16_t* output,
                                    char* error, std::size_t capacity) {
    if (!handle || !input || !output) {
        Error(error, capacity, "Null PI0.5 prefix norm input/output");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    constexpr std::size_t kBytes = kRows * kWidth * sizeof(std::uint16_t);
    if (!Check(cudaSetDevice(state->device), error, capacity) ||
        !Check(cudaMemcpyAsync(state->input, input, kBytes, cudaMemcpyHostToDevice, state->stream),
               error, capacity))
        return 2;
    Normalize<<<kRows, kThreads, 0, state->stream>>>(state->input, state->weight, state->epsilon,
                                                     state->output);
    if (!Check(cudaGetLastError(), error, capacity) ||
        !Check(
            cudaMemcpyAsync(output, state->output, kBytes, cudaMemcpyDeviceToHost, state->stream),
            error, capacity) ||
        !Check(cudaStreamSynchronize(state->stream), error, capacity))
        return 3;
    return 0;
}

// Device-resident ABI for composing prefix stages on a caller-owned stream.
// The caller owns both buffers and must synchronize the stream before reading.
extern "C" int pi05_prefix_norm_run_device(void* handle, const void* input, void* output,
                                           void* stream, char* error, std::size_t capacity) {
    if (!handle || !input || !output) {
        Error(error, capacity, "Null PI0.5 device prefix norm input/output");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Check(cudaSetDevice(state->device), error, capacity))
        return 2;
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    Normalize<<<kRows, kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(input),
                                                   state->weight, state->epsilon,
                                                   static_cast<__nv_bfloat16*>(output));
    return Check(cudaGetLastError(), error, capacity) ? 0 : 3;
}

extern "C" void pi05_prefix_norm_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_norm_prefix_tokens() {
    return pi05::kPrefixTokens;
}
