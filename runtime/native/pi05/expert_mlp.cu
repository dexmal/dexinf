// PI0.5 action-expert layer-0 Gemma MLP and gated residual stage.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
constexpr int kTokens = 10;
constexpr int kWidth = 1024;
constexpr int kHidden = 4096;

void Error(char* target, size_t capacity, const char* message) {
    if (target && capacity)
        std::snprintf(target, capacity, "%s", message);
}
bool Cuda(cudaError_t result, char* error, size_t capacity) {
    if (result == cudaSuccess)
        return true;
    Error(error, capacity, cudaGetErrorString(result));
    return false;
}
bool Blas(cublasStatus_t result, char* error, size_t capacity) {
    if (result == CUBLAS_STATUS_SUCCESS)
        return true;
    Error(error, capacity, cublasGetStatusString(result));
    return false;
}
template <typename T> bool Alloc(T** target, std::size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(target, count * sizeof(T)), error, capacity);
}
bool Upload(__nv_bfloat16** target, const std::uint16_t* source, std::size_t count, char* error,
            size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                error, capacity);
}

__global__ void GeluTanhMultiply(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                 __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kHidden)
        return;
    const float x = __bfloat162float(gate[index]);
    const float cube = x * x * x;
    const float argument = 0.7978845608028654f * (x + 0.044715f * cube);
    const float activated = 0.5f * x * (1.0f + tanhf(argument));
    const __nv_bfloat16 gelu = __float2bfloat16_rn(activated);
    output[index] =
        __float2bfloat16_rn(__fmul_rn(__bfloat162float(gelu), __bfloat162float(up[index])));
}

__global__ void GatedResidual(const __nv_bfloat16* residual, const __nv_bfloat16* mlp,
                              const __nv_bfloat16* gate, __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kWidth)
        return;
    const int channel = index % kWidth;
    const __nv_bfloat16 product = __float2bfloat16_rn(
        __fmul_rn(__bfloat162float(mlp[index]), __bfloat162float(gate[channel])));
    output[index] = __float2bfloat16_rn(
        __fadd_rn(__bfloat162float(residual[index]), __bfloat162float(product)));
}

struct State {
    pi05::LinearSet linears;
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    __nv_bfloat16 *gate_weight = nullptr, *up_weight = nullptr;
    __nv_bfloat16 *down_weight = nullptr, *input = nullptr;
    __nv_bfloat16 *residual = nullptr, *residual_gate = nullptr;
    __nv_bfloat16 *gate_projection = nullptr, *up_projection = nullptr;
    __nv_bfloat16 *mixed = nullptr, *mlp = nullptr, *output = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(gate_weight);
        cudaFree(up_weight);
        cudaFree(down_weight);
        cudaFree(input);
        cudaFree(residual);
        cudaFree(residual_gate);
        cudaFree(gate_projection);
        cudaFree(up_projection);
        cudaFree(mixed);
        cudaFree(mlp);
        cudaFree(output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

#ifndef PI05_THOR_INT8
bool Linear(State* state, const __nv_bfloat16* input, const __nv_bfloat16* weight, int input_width,
            int output_width, __nv_bfloat16* output, char* error, size_t capacity,
            bool quantize = true) {
    return state->linears.Run(state->blas, input, weight, output, kTokens, output_width,
                              input_width, error, capacity, quantize);
}
#endif
bool ComputeMlp(State* state, const __nv_bfloat16* input, __nv_bfloat16* output,
                cudaStream_t stream, char* error, size_t capacity) {
#ifdef PI05_THOR_INT8
    return state->linears.Mlp(input, state->gate_weight, state->down_weight, output, stream, error,
                              capacity);
#else
    if (!Linear(state, input, state->gate_weight, kWidth, kHidden, state->gate_projection, error,
                capacity) ||
        !Linear(state, input, state->up_weight, kWidth, kHidden, state->up_projection, error,
                capacity, false))
        return false;
#ifdef PI05_THOR_FP8
    if (!state->linears.Gelu(state->gate_projection, state->up_projection, state->mixed,
                             state->down_weight, stream, error, capacity))
        return false;
#else
    GeluTanhMultiply<<<(kTokens * kHidden + 255) / 256, 256, 0, stream>>>(
        state->gate_projection, state->up_projection, state->mixed);
#endif
    return Cuda(cudaGetLastError(), error, capacity) &&
           Linear(state, state->mixed, state->down_weight, kHidden, kWidth, output, error, capacity,
                  false);
#endif
}
} // namespace

extern "C" int pi05_expert_mlp_create(int device, const std::uint16_t* gate_weight,
                                      const std::uint16_t* up_weight,
                                      const std::uint16_t* down_weight, void** result, char* error,
                                      std::size_t error_capacity) {
    if (!result || !gate_weight || !up_weight || !down_weight) {
        Error(error, error_capacity, "Invalid PI0.5 expert MLP weights");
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
        !Upload(&state->gate_weight, gate_weight, kHidden * kWidth, error, error_capacity) ||
        !Upload(&state->up_weight, up_weight, kHidden * kWidth, error, error_capacity) ||
        !Upload(&state->down_weight, down_weight, kWidth * kHidden, error, error_capacity) ||
        !Alloc(&state->input, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->residual, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->residual_gate, kWidth, error, error_capacity) ||
#ifndef PI05_THOR_INT8
        !Alloc(&state->gate_projection, kTokens * kHidden, error, error_capacity) ||
        !Alloc(&state->up_projection, kTokens * kHidden, error, error_capacity) ||
        !Alloc(&state->mixed, kTokens * kHidden, error, error_capacity) ||
#endif
        !Alloc(&state->mlp, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kWidth, error, error_capacity))
        return 3;
    if (!state->linears.Add(state->gate_weight, kTokens, kHidden, kWidth, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->up_weight, kTokens, kHidden, kWidth, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->down_weight, kTokens, kWidth, kHidden, state->stream, error,
                            error_capacity))
        return 3;
#ifdef PI05_THOR_INT8
    if (!state->linears.PrepareMlp(state->gate_weight, state->up_weight, state->stream, error,
                                   error_capacity))
        return 3;
#endif
    *result = state.release();
    return 0;
}

extern "C" int pi05_expert_mlp_run(void* handle, const std::uint16_t* input,
                                   const std::uint16_t* residual,
                                   const std::uint16_t* residual_gate, std::uint16_t* mlp,
                                   std::uint16_t* output, char* error, std::size_t error_capacity) {
    if (!handle || !input || !residual || !residual_gate || !mlp || !output) {
        Error(error, error_capacity, "Invalid PI0.5 expert MLP input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->input, input, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->residual, residual, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->residual_gate, residual_gate, kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !ComputeMlp(state, state->input, state->mlp, state->stream, error, error_capacity))
        return 3;
    GatedResidual<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->residual, state->mlp, state->residual_gate, state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(mlp, state->mlp, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Keep the original GEMMs, GELU rounding and gated residual, enqueueing all
// work on the caller stream without downloading intermediate tensors.
extern "C" int pi05_expert_mlp_run_device(void* handle, const void* input, const void* residual,
                                          const void* residual_gate, void* mlp, void* output,
                                          void* stream, char* error, std::size_t error_capacity) {
    if (!handle || !input || !residual || !residual_gate || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device expert MLP input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity))
        return 2;
    auto* mlp_output = mlp ? static_cast<__nv_bfloat16*>(mlp) : state->mlp;
    if (!ComputeMlp(state, static_cast<const __nv_bfloat16*>(input), mlp_output, caller, error,
                    error_capacity))
        return 3;
    GatedResidual<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(residual), mlp_output,
        static_cast<const __nv_bfloat16*>(residual_gate), static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 6;
    return 0;
}

extern "C" void pi05_expert_mlp_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

#ifdef PI05_THOR_INT8
// Fold the attention residual into the MLP's AdaRMS/INT8 packing. Expose the
// MLP projection so the following QKV can fold its residual in the same way.
extern "C" int pi05_expert_mlp_run_residual_adarms_device(
    void* handle, const void* residual, const void* projection, const void* residual_gate,
    const void* modulation, void* hidden, void* mlp, void* gate, void* final_output, void* stream,
    char* error, size_t capacity) {
    if (!handle || !residual || !projection || !residual_gate || !modulation || !hidden || !mlp ||
        !gate)
        return 1;
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !state->linears.NormalizeResidualPack(residual, projection, residual_gate, modulation,
                                              hidden, gate, state->gate_weight, caller, error,
                                              capacity) ||
        !state->linears.Mlp(hidden, state->gate_weight, state->down_weight, mlp, caller, error,
                            capacity, false))
        return 2;
    if (final_output)
        GatedResidual<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
            static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(mlp),
            static_cast<const __nv_bfloat16*>(gate), static_cast<__nv_bfloat16*>(final_output));
    return Cuda(cudaGetLastError(), error, capacity) ? 0 : 3;
}
#endif
