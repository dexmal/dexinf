// PI0.5 PaliGemma prefix layer-0 attention output and plain residual.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "prefix_geometry.h"

namespace {
constexpr int kTokens = pi05::kPrefixTokens;
constexpr int kContext = 2048;
constexpr int kWidth = 2048;

void Error(char* target, size_t capacity, const char* message) {
    if (target && capacity)
        std::snprintf(target, capacity, "%s", message);
}
bool Cuda(cudaError_t status, char* error, size_t capacity) {
    if (status == cudaSuccess)
        return true;
    Error(error, capacity, cudaGetErrorString(status));
    return false;
}
bool Blas(cublasStatus_t status, char* error, size_t capacity) {
    if (status == CUBLAS_STATUS_SUCCESS)
        return true;
    Error(error, capacity, cublasGetStatusString(status));
    return false;
}
template <typename T> bool Alloc(T** target, std::size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(target, count * sizeof(T)), error, capacity);
}

__global__ void Residual(const __nv_bfloat16* residual, const __nv_bfloat16* projection,
                         __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kWidth)
        return;
    output[index] = __float2bfloat16_rn(
        __fadd_rn(__bfloat162float(residual[index]), __bfloat162float(projection[index])));
}

struct State {
    pi05::LinearSet linears;
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    __nv_bfloat16 *weight = nullptr, *context = nullptr, *residual = nullptr;
    __nv_bfloat16 *projection = nullptr, *output = nullptr;
    __nv_bfloat16* projection_compute = nullptr; // Borrowed; never freed here.
    ~State() {
        cudaSetDevice(device);
        cudaFree(weight);
        cudaFree(context);
        cudaFree(residual);
        cudaFree(projection);
        cudaFree(output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pi05_prefix_attention_output_create(int device, const std::uint16_t* weight,
                                                   void** result, char* error,
                                                   std::size_t error_capacity) {
    if (!result || !weight) {
        Error(error, error_capacity, "Invalid PI0.5 attention output weight");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Blas(cublasCreate(&state->blas), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity) ||
        !Alloc(&state->weight, kWidth * kContext, error, error_capacity) ||
        !Cuda(cudaMemcpy(state->weight, weight, kWidth * kContext * sizeof(std::uint16_t),
                         cudaMemcpyHostToDevice),
              error, error_capacity) ||
        !Alloc(&state->context, kTokens * kContext, error, error_capacity) ||
        !Alloc(&state->residual, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->projection, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kWidth, error, error_capacity))
        return 3;
    if (!state->linears.Add(state->weight, kTokens, kWidth, kContext, state->stream, error,
                            error_capacity))
        return 3;
    state->projection_compute = state->linears.InternalOutput(state->weight, state->projection);
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_attention_output_run(void* handle, const std::uint16_t* context,
                                                const std::uint16_t* residual,
                                                std::uint16_t* projection, std::uint16_t* output,
                                                char* error, std::size_t error_capacity) {
    if (!handle || !context || !residual || !output) {
        Error(error, error_capacity, "Invalid PI0.5 attention output input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->context, context, kTokens * kContext * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->residual, residual, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 2;
    // Physical row-major W[2048,2048], X[968,2048], Y[968,2048].
    if (!state->linears.Run(state->blas, state->context, state->weight, state->projection_compute,
                            kTokens, kWidth, kContext, error, error_capacity))
        return 3;
    Residual<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->residual, state->projection_compute, state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    if (projection && !Cuda(cudaMemcpyAsync(projection, state->projection_compute,
                                            kTokens * kWidth * sizeof(std::uint16_t),
                                            cudaMemcpyDeviceToHost, state->stream),
                            error, error_capacity))
        return 4;
    if (!Cuda(cudaMemcpyAsync(output, state->output, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Caller-owned device tensors and stream; projection may be null when unused.
extern "C" int pi05_prefix_attention_output_run_device(void* handle, const void* context,
                                                       const void* residual, void* projection,
                                                       void* output, void* stream, char* error,
                                                       std::size_t error_capacity) {
    if (!handle || !context || !residual || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device attention output input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, static_cast<cudaStream_t>(stream)), error,
              error_capacity))
        return 2;
    auto* projected =
        projection ? static_cast<__nv_bfloat16*>(projection) : state->projection_compute;
    if (!state->linears.Run(state->blas, context, state->weight, projected, kTokens, kWidth,
                            kContext, error, error_capacity))
        return 3;
    Residual<<<(kTokens * kWidth + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(residual), projected,
        static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

extern "C" void pi05_prefix_attention_output_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_attention_output_supports_optional_projection() {
    return 1;
}

extern "C" int pi05_prefix_attention_output_prefix_tokens() {
    return pi05::kPrefixTokens;
}

extern "C" int pi05_prefix_attention_output_no_copy_enabled(void* handle) {
    return handle && static_cast<State*>(handle)->linears.NoCopyEnabled();
}
