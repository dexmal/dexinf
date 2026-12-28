// PI0.5 expert layer-0 attention output projection and gated residual.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
constexpr int kTokens = 10;
constexpr int kContext = 2048;
constexpr int kWidth = 1024;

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

__global__ void GatedResidual(const __nv_bfloat16* residual, const __nv_bfloat16* projection,
                              const __nv_bfloat16* gate, __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kWidth)
        return;
    const int channel = index % kWidth;
    const __nv_bfloat16 product = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(projection[index]), __bfloat162float(gate[channel])));
    output[index] = __float2bfloat16_rn(
        __fadd_rn(__bfloat162float(residual[index]), __bfloat162float(product)));
}

struct State {
    pi05::LinearSet linears;
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    __nv_bfloat16 *weight = nullptr, *context = nullptr, *residual = nullptr;
    __nv_bfloat16 *gate = nullptr, *projection = nullptr, *output = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(weight);
        cudaFree(context);
        cudaFree(residual);
        cudaFree(gate);
        cudaFree(projection);
        cudaFree(output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pi05_expert_attention_output_create(int device, const std::uint16_t* weight,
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
        !Alloc(&state->gate, kWidth, error, error_capacity) ||
        !Alloc(&state->projection, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kWidth, error, error_capacity))
        return 3;
    if (!state->linears.Add(state->weight, kTokens, kWidth, kContext, state->stream, error,
                            error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_expert_attention_output_run(void* handle, const std::uint16_t* context,
                                                const std::uint16_t* residual,
                                                const std::uint16_t* gate,
                                                std::uint16_t* projection, std::uint16_t* output,
                                                char* error, std::size_t error_capacity) {
    if (!handle || !context || !residual || !gate || !projection || !output) {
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
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->gate, gate, kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 2;
    // Physical row-major W[1024,2048], X[10,2048], Y[10,1024].
    if (!state->linears.Run(state->blas, state->context, state->weight, state->projection, kTokens,
                            kWidth, kContext, error, error_capacity))
        return 3;
    GatedResidual<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->residual, state->projection, state->gate, state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(projection, state->projection,
                              kTokens * kWidth * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Enqueue the established projection and two BF16 residual roundings on the
// caller stream. projection may be omitted when only the residual is used.
extern "C" int pi05_expert_attention_output_run_device(void* handle, const void* context,
                                                       const void* residual, const void* gate,
                                                       void* projection, void* output, void* stream,
                                                       char* error, std::size_t error_capacity) {
    if (!handle || !context || !residual || !gate || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device attention output input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity))
        return 2;
    auto* projected = projection ? static_cast<__nv_bfloat16*>(projection) : state->projection;
    if (!state->linears.Run(state->blas, context, state->weight, projected, kTokens, kWidth,
                            kContext, error, error_capacity))
        return 3;
    GatedResidual<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(residual), projected,
        static_cast<const __nv_bfloat16*>(gate), static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

extern "C" void pi05_expert_attention_output_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

#ifdef PI05_THOR_INT8
// With scales, consume the AV kernel's packed output directly. The residual
// is applied by the following MLP norm kernel, preserving both BF16 roundings.
extern "C" int pi05_expert_attention_output_run_projection_device(void* handle, const void* context,
                                                                  const void* scales,
                                                                  void* projection, void* stream,
                                                                  char* error, size_t capacity) {
    if (!handle || !context || !projection)
        return 1;
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, capacity))
        return 2;
    const bool ok = scales ? state->linears.RunPacked(context, scales, state->weight, projection,
                                                      caller, error, capacity)
                           : state->linears.Run(state->blas, context, state->weight, projection,
                                                kTokens, kWidth, kContext, error, capacity);
    return ok ? 0 : 3;
}
#endif
