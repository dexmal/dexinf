// PI0.5 PaliGemma prefix layer-0 MLP and plain residual stage.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "prefix_geometry.h"

#ifndef PI05_PREFIX_MLP_LT
#define PI05_PREFIX_MLP_LT 0
#endif
static_assert(PI05_PREFIX_MLP_LT == 0 || PI05_PREFIX_MLP_LT == 1,
              "PI05_PREFIX_MLP_LT must be zero or one");
static_assert(!PI05_PREFIX_MLP_LT || pi05::kPrefixTokens == 712,
              "The selected cuBLASLt recipe is specific to 712 rows");

namespace {
constexpr int kTokens = pi05::kPrefixTokens;
constexpr int kWidth = 2048;
constexpr int kHidden = 16384;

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

__global__ void Residual(const __nv_bfloat16* residual, const __nv_bfloat16* mlp,
                         __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kWidth)
        return;
    output[index] = __float2bfloat16_rn(
        __fadd_rn(__bfloat162float(residual[index]), __bfloat162float(mlp[index])));
}

struct LtOperation {
    cublasLtMatmulDesc_t descriptor = nullptr;
    cublasLtMatrixLayout_t weight = nullptr, input = nullptr, output = nullptr;
    cublasLtMatmulAlgo_t algorithm{};
    size_t workspace_bytes = 0;
    ~LtOperation() {
        if (output)
            cublasLtMatrixLayoutDestroy(output);
        if (input)
            cublasLtMatrixLayoutDestroy(input);
        if (weight)
            cublasLtMatrixLayoutDestroy(weight);
        if (descriptor)
            cublasLtMatmulDescDestroy(descriptor);
    }
};

struct State {
    pi05::LinearSet linears;
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    LtOperation first, down;
    void* workspace = nullptr;
    __nv_bfloat16 *gate_weight = nullptr, *up_weight = nullptr;
    __nv_bfloat16 *down_weight = nullptr, *input = nullptr;
    __nv_bfloat16* residual = nullptr;
    __nv_bfloat16 *gate_projection = nullptr, *up_projection = nullptr;
    __nv_bfloat16 *mixed = nullptr, *mlp = nullptr, *output = nullptr;
    // Borrowed compute pointers; allocation owners above remain unchanged.
    __nv_bfloat16 *gate_compute = nullptr, *up_compute = nullptr, *mlp_compute = nullptr;
    float* norm_weight = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(gate_weight);
        cudaFree(up_weight);
        cudaFree(down_weight);
        cudaFree(input);
        cudaFree(residual);
        cudaFree(gate_projection);
        cudaFree(up_projection);
        cudaFree(mixed);
        cudaFree(mlp);
        cudaFree(output);
        cudaFree(workspace);
        if (lt)
            cublasLtDestroy(lt);
        cudaFree(norm_weight);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

bool PrepareLt(State* state, LtOperation* op, int input_width, int output_width, bool down,
               char* error, size_t capacity) {
    cublasOperation_t transpose = CUBLAS_OP_T;
    if (!Blas(cublasLtMatmulDescCreate(&op->descriptor, CUBLAS_COMPUTE_32F, CUDA_R_32F), error,
              capacity) ||
        !Blas(cublasLtMatmulDescSetAttribute(op->descriptor, CUBLASLT_MATMUL_DESC_TRANSA,
                                             &transpose, sizeof(transpose)),
              error, capacity) ||
        !Blas(cublasLtMatrixLayoutCreate(&op->weight, CUDA_R_16BF, input_width, output_width,
                                         input_width),
              error, capacity) ||
        !Blas(
            cublasLtMatrixLayoutCreate(&op->input, CUDA_R_16BF, input_width, kTokens, input_width),
            error, capacity) ||
        !Blas(cublasLtMatrixLayoutCreate(&op->output, CUDA_R_16BF, output_width, kTokens,
                                         output_width),
              error, capacity) ||
        !Blas(cublasLtMatmulAlgoInit(state->lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF,
                                     CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, down ? 30 : 5,
                                     &op->algorithm),
              error, capacity))
        return false;
    // Selected by the real-input SM89 sweep; validate against the loaded cuBLASLt
    // instead of silently falling back if a future library rejects this recipe.
    const cublasLtMatmulAlgoConfigAttributes_t attributes[] = {
        CUBLASLT_ALGO_CONFIG_TILE_ID,          CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
        CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,    CUBLASLT_ALGO_CONFIG_STAGES_ID};
    int values[] = {down ? 17 : 20, down ? 10 : 1, down ? 1 : 0, 1, 0, down ? 0 : 7};
    for (int i = 0; i < 6; ++i)
        if (!Blas(cublasLtMatmulAlgoConfigSetAttribute(&op->algorithm, attributes[i], &values[i],
                                                       sizeof(int)),
                  error, capacity))
            return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (!Blas(cublasLtMatmulAlgoCheck(state->lt, op->descriptor, op->weight, op->input, op->output,
                                      op->output, &op->algorithm, &result),
              error, capacity) ||
        !Blas(result.state, error, capacity))
        return false;
    if (result.workspaceSize > 1u << 20) {
        Error(error, capacity, "Selected prefix cuBLASLt workspace exceeds limit");
        return false;
    }
    op->workspace_bytes = result.workspaceSize;
    return true;
}

bool Linear(State* state, const __nv_bfloat16* input, const __nv_bfloat16* weight, int input_width,
            int output_width, __nv_bfloat16* output, char* error, size_t capacity,
            bool quantize = true) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    if constexpr (PI05_PREFIX_MLP_LT) {
        auto& op = input_width == kWidth ? state->first : state->down;
        cudaStream_t stream = nullptr;
        if (!Blas(cublasGetStream(state->blas, &stream), error, capacity))
            return false;
        return Blas(cublasLtMatmul(state->lt, op.descriptor, &alpha, weight, op.weight, input,
                                   op.input, &beta, output, op.output, output, op.output,
                                   &op.algorithm, state->workspace, op.workspace_bytes, stream),
                    error, capacity);
    }
    return state->linears.Run(state->blas, input, weight, output, kTokens, output_width,
                              input_width, error, capacity, quantize);
}
} // namespace

extern "C" int pi05_prefix_mlp_create(int device, const std::uint16_t* gate_weight,
                                      const std::uint16_t* up_weight,
                                      const std::uint16_t* down_weight, void** result, char* error,
                                      std::size_t error_capacity) {
    if (!result || !gate_weight || !up_weight || !down_weight) {
        Error(error, error_capacity, "Invalid PI0.5 prefix MLP weights");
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
        !Alloc(&state->gate_projection, kTokens * kHidden, error, error_capacity) ||
        !Alloc(&state->up_projection, kTokens * kHidden, error, error_capacity) ||
        !Alloc(&state->mixed, kTokens * kHidden, error, error_capacity) ||
        !Alloc(&state->mlp, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kWidth, error, error_capacity))
        return 3;
    if constexpr (PI05_PREFIX_MLP_LT) {
        if (!Blas(cublasLtCreate(&state->lt), error, error_capacity) ||
            !PrepareLt(state.get(), &state->first, kWidth, kHidden, false, error, error_capacity) ||
            !PrepareLt(state.get(), &state->down, kHidden, kWidth, true, error, error_capacity) ||
            !Cuda(cudaMalloc(&state->workspace, 1u << 20), error, error_capacity))
            return 3;
    }
    if (!state->linears.Add(state->gate_weight, kTokens, kHidden, kWidth, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->up_weight, kTokens, kHidden, kWidth, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->down_weight, kTokens, kWidth, kHidden, state->stream, error,
                            error_capacity))
        return 3;
    state->gate_compute = state->linears.InternalOutput(state->gate_weight, state->gate_projection);
    state->up_compute = state->linears.InternalOutput(state->up_weight, state->up_projection);
    state->mlp_compute = state->linears.InternalOutput(state->down_weight, state->mlp);
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_mlp_run(void* handle, const std::uint16_t* input,
                                   const std::uint16_t* residual, std::uint16_t* mlp,
                                   std::uint16_t* output, char* error, std::size_t error_capacity) {
    if (!handle || !input || !residual || !output) {
        Error(error, error_capacity, "Invalid PI0.5 prefix MLP input");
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
        !Linear(state, state->input, state->gate_weight, kWidth, kHidden, state->gate_compute,
                error, error_capacity) ||
        !Linear(state, state->input, state->up_weight, kWidth, kHidden, state->up_compute, error,
                error_capacity, false))
        return 2;
#ifdef PI05_THOR_FP8
    if (!state->linears.Gelu(state->gate_compute, state->up_compute, state->mixed,
                             state->down_weight, state->stream, error, error_capacity))
        return 3;
#else
    GeluTanhMultiply<<<(kTokens * kHidden + 255) / 256, 256, 0, state->stream>>>(
        state->gate_compute, state->up_compute, state->mixed);
#endif
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Linear(state, state->mixed, state->down_weight, kHidden, kWidth, state->mlp_compute, error,
                error_capacity, false))
        return 3;
    Residual<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->residual, state->mlp_compute, state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    if (mlp &&
        !Cuda(cudaMemcpyAsync(mlp, state->mlp_compute, kTokens * kWidth * sizeof(std::uint16_t),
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

// Caller-owned device tensors and stream. The optional MLP output may be null.
extern "C" int pi05_prefix_mlp_run_device(void* handle, const void* input, const void* residual,
                                          void* mlp, void* output, void* stream, char* error,
                                          std::size_t error_capacity) {
    if (!handle || !input || !residual || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device prefix MLP input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, cuda_stream), error, error_capacity) ||
        !Linear(state, static_cast<const __nv_bfloat16*>(input), state->gate_weight, kWidth,
                kHidden, state->gate_compute, error, error_capacity) ||
        !Linear(state, static_cast<const __nv_bfloat16*>(input), state->up_weight, kWidth, kHidden,
                state->up_compute, error, error_capacity, false))
        return 2;
#ifdef PI05_THOR_FP8
    if (!state->linears.Gelu(state->gate_compute, state->up_compute, state->mixed,
                             state->down_weight, cuda_stream, error, error_capacity))
        return 3;
#else
    GeluTanhMultiply<<<(kTokens * kHidden + 255) / 256, 256, 0, cuda_stream>>>(
        state->gate_compute, state->up_compute, state->mixed);
#endif
    auto* mlp_output = mlp ? static_cast<__nv_bfloat16*>(mlp) : state->mlp_compute;
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Linear(state, state->mixed, state->down_weight, kHidden, kWidth, mlp_output, error,
                error_capacity, false))
        return 3;
    Residual<<<(kTokens * kWidth + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(residual), mlp_output,
        static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

// Test-only readback after the owning model has synchronized its caller stream.
// These buffers contain the most recent pure MLP execution, before residual add.
extern "C" int pi05_prefix_mlp_diagnostic_copy(void* handle, std::uint16_t* down_input,
                                               std::size_t down_elements, std::uint16_t* mlp_output,
                                               std::size_t mlp_elements, char* error,
                                               std::size_t error_capacity) {
    if (!handle || !down_input || !mlp_output ||
        down_elements != static_cast<std::size_t>(kTokens) * kHidden ||
        mlp_elements != static_cast<std::size_t>(kTokens) * kWidth) {
        Error(error, error_capacity, "Invalid PI0.5 prefix MLP diagnostic request");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpy(down_input, state->mixed, down_elements * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              error, error_capacity) ||
        !Cuda(cudaMemcpy(mlp_output, state->mlp_compute, mlp_elements * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              error, error_capacity))
        return 2;
    return 0;
}

extern "C" void pi05_prefix_mlp_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_mlp_supports_optional_output() {
    return 1;
}

extern "C" int pi05_prefix_mlp_prefix_tokens() {
    return pi05::kPrefixTokens;
}

extern "C" int pi05_prefix_mlp_no_copy_enabled(void* handle) {
    return handle && static_cast<State*>(handle)->linears.NoCopyEnabled();
}

#ifdef PI05_THOR_NVFP4
extern "C" int pi05_prefix_mlp_set_norm(void* handle, const float* weight, char* error,
                                        size_t capacity) {
    if (!handle || !weight)
        return 1;
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, capacity))
        return 2;
    if (!state->norm_weight && !Alloc(&state->norm_weight, kWidth, error, capacity))
        return 2;
    return Cuda(cudaMemcpy(state->norm_weight, weight, kWidth * sizeof(float),
                           cudaMemcpyHostToDevice),
                error, capacity)
               ? 0
               : 3;
}

extern "C" int pi05_prefix_mlp_run_norm_device(void* handle, const void* input, void* output,
                                               void* stream, char* error, size_t capacity) {
    if (!handle || !input || !output)
        return 1;
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    const auto* residual = static_cast<const __nv_bfloat16*>(input);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, capacity) ||
        !state->linears.NormalizePack(residual, state->norm_weight, state->gate_weight, caller,
                                      error, capacity) ||
        !Linear(state, residual, state->gate_weight, kWidth, kHidden, state->gate_compute, error,
                capacity, false) ||
        !Linear(state, residual, state->up_weight, kWidth, kHidden, state->up_compute, error,
                capacity, false) ||
        !state->linears.Gelu(state->gate_compute, state->up_compute, state->mixed,
                             state->down_weight, caller, error, capacity) ||
        !Linear(state, state->mixed, state->down_weight, kHidden, kWidth, state->mlp_compute, error,
                capacity, false))
        return 2;
    Residual<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
        residual, state->mlp_compute, static_cast<__nv_bfloat16*>(output));
    return Cuda(cudaGetLastError(), error, capacity) ? 0 : 3;
}

extern "C" int pi05_prefix_mlp_quantization_scales(void* handle, float* scales, int set,
                                                   char* error, size_t capacity) {
    if (!handle || !scales || (set != 0 && set != 1))
        return 1;
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, capacity))
        return 2;
    return state->linears.Scales(state->gate_weight, state->down_weight, scales, set, error,
                                 capacity)
               ? 0
               : 3;
}
#endif
