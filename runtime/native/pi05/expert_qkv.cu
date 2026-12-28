// PI0.5 action-expert layer-0 Q/K/V projection stage. This is not a model runtime.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#ifndef PI05_EXPERT_PACKED_QKV
#define PI05_EXPERT_PACKED_QKV 0
#endif
static_assert(PI05_EXPERT_PACKED_QKV == 0 || PI05_EXPERT_PACKED_QKV == 1,
              "PI05_EXPERT_PACKED_QKV must be 0 or 1");

namespace {
constexpr int kRows = 10;
constexpr int kInput = 1024;
constexpr int kQuery = 2048;
constexpr int kKeyValue = 256;
constexpr int kPacked = kQuery + 2 * kKeyValue;

#if PI05_EXPERT_PACKED_QKV
__global__ void UnpackQkv(const __nv_bfloat16* packed, __nv_bfloat16* query, __nv_bfloat16* key,
                          __nv_bfloat16* value) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kRows * kPacked)
        return;
    int row = index / kPacked;
    int column = index - row * kPacked;
    if (column < kQuery) {
        query[row * kQuery + column] = packed[index];
    } else if (column < kQuery + kKeyValue) {
        key[row * kKeyValue + column - kQuery] = packed[index];
    } else {
        value[row * kKeyValue + column - kQuery - kKeyValue] = packed[index];
    }
}
#endif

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
bool Upload(__nv_bfloat16** target, const std::uint16_t* source, std::size_t count, char* error,
            size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                error, capacity);
}

struct State {
    pi05::LinearSet linears;
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    __nv_bfloat16 *input = nullptr, *q_weight = nullptr, *k_weight = nullptr;
    __nv_bfloat16 *v_weight = nullptr, *query = nullptr, *key = nullptr;
    __nv_bfloat16 *value = nullptr, *packed_weight = nullptr;
    __nv_bfloat16* packed_output = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(input);
        cudaFree(q_weight);
        cudaFree(k_weight);
        cudaFree(v_weight);
        cudaFree(query);
        cudaFree(key);
        cudaFree(value);
        cudaFree(packed_weight);
        cudaFree(packed_output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

#ifndef PI05_THOR_INT8
bool Linear(State* state, const __nv_bfloat16* input, const __nv_bfloat16* weight, int width,
            __nv_bfloat16* output, char* error, size_t capacity, bool quantize = true) {
    return state->linears.Run(state->blas, input, weight, output, kRows, width, kInput, error,
                              capacity, quantize);
}
#endif
bool Project(State* state, const __nv_bfloat16* input, __nv_bfloat16* query, __nv_bfloat16* key,
             __nv_bfloat16* value, cudaStream_t stream, char* error, size_t capacity) {
#ifdef PI05_THOR_INT8
    return state->linears.Qkv(input, state->q_weight, query, key, value, stream, error, capacity);
#elif PI05_EXPERT_PACKED_QKV
    if (!Linear(state, input, state->packed_weight, kPacked, state->packed_output, error, capacity))
        return false;
    UnpackQkv<<<(kRows * kPacked + 255) / 256, 256, 0, stream>>>(state->packed_output, query, key,
                                                                 value);
    return Cuda(cudaGetLastError(), error, capacity);
#else
    return Linear(state, input, state->q_weight, kQuery, query, error, capacity) &&
           Linear(state, input, state->k_weight, kKeyValue, key, error, capacity, false) &&
           Linear(state, input, state->v_weight, kKeyValue, value, error, capacity, false);
#endif
}
} // namespace

extern "C" int pi05_expert_qkv_create(int device, const std::uint16_t* q_weight,
                                      const std::uint16_t* k_weight, const std::uint16_t* v_weight,
                                      void** result, char* error, std::size_t error_capacity) {
    if (!result || !q_weight || !k_weight || !v_weight) {
        Error(error, error_capacity, "Invalid PI0.5 expert QKV configuration");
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
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity))
        return 3;
#if PI05_EXPERT_PACKED_QKV
    std::vector<std::uint16_t> packed(std::size_t(kPacked) * kInput);
    std::copy(q_weight, q_weight + std::size_t(kQuery) * kInput, packed.begin());
    std::copy(k_weight, k_weight + std::size_t(kKeyValue) * kInput,
              packed.begin() + std::size_t(kQuery) * kInput);
    std::copy(v_weight, v_weight + std::size_t(kKeyValue) * kInput,
              packed.begin() + std::size_t(kQuery + kKeyValue) * kInput);
    if (!Upload(&state->packed_weight, packed.data(), std::size_t(kPacked) * kInput, error,
                error_capacity) ||
        !Alloc(&state->packed_output, kRows * kPacked, error, error_capacity) ||
#else
    if (!Upload(&state->q_weight, q_weight, kQuery * kInput, error, error_capacity) ||
        !Upload(&state->k_weight, k_weight, kKeyValue * kInput, error, error_capacity) ||
        !Upload(&state->v_weight, v_weight, kKeyValue * kInput, error, error_capacity) ||
#endif
        !Alloc(&state->input, kRows * kInput, error, error_capacity) ||
        !Alloc(&state->query, kRows * kQuery, error, error_capacity) ||
        !Alloc(&state->key, kRows * kKeyValue, error, error_capacity) ||
        !Alloc(&state->value, kRows * kKeyValue, error, error_capacity))
        return 3;
    if (!state->linears.Add(state->q_weight, kRows, kQuery, kInput, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->k_weight, kRows, kKeyValue, kInput, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->v_weight, kRows, kKeyValue, kInput, state->stream, error,
                            error_capacity))
        return 3;
#ifdef PI05_THOR_INT8
    if (!state->linears.PrepareQkv(state->q_weight, state->k_weight, state->v_weight, state->stream,
                                   error, error_capacity))
        return 3;
#endif
    *result = state.release();
    return 0;
}

extern "C" int pi05_expert_qkv_run(void* handle, const std::uint16_t* input, std::uint16_t* query,
                                   std::uint16_t* key, std::uint16_t* value, char* error,
                                   std::size_t error_capacity) {
    if (!handle || !input || !query || !key || !value) {
        Error(error, error_capacity, "Invalid PI0.5 expert QKV input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->input, input, kRows * kInput * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Project(state, state->input, state->query, state->key, state->value, state->stream, error,
                 error_capacity) ||
        !Cuda(cudaMemcpyAsync(query, state->query, kRows * kQuery * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(key, state->key, kRows * kKeyValue * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(value, state->value, kRows * kKeyValue * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 2;
    return 0;
}

// Enqueue projections on the caller stream. The caller keeps all device
// tensors alive until stream completion and does not overlap calls on a handle.
extern "C" int pi05_expert_qkv_run_device(void* handle, const void* input, void* query, void* key,
                                          void* value, void* stream, char* error,
                                          std::size_t error_capacity) {
    if (!handle || !input || !query || !key || !value) {
        Error(error, error_capacity, "Invalid PI0.5 device expert QKV input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, static_cast<cudaStream_t>(stream)), error,
              error_capacity))
        return 2;
    const auto* source = static_cast<const __nv_bfloat16*>(input);
    if (!Project(state, source, static_cast<__nv_bfloat16*>(query),
                 static_cast<__nv_bfloat16*>(key), static_cast<__nv_bfloat16*>(value),
                 static_cast<cudaStream_t>(stream), error, error_capacity))
        return 3;
    return 0;
}

extern "C" void pi05_expert_qkv_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

#ifdef PI05_THOR_INT8
extern "C" int pi05_expert_qkv_run_adarms_device(void* handle, const void* input,
                                                 const void* modulation, void* query, void* key,
                                                 void* value, void* gate, void* stream, char* error,
                                                 size_t capacity) {
    if (!handle || !input || !modulation || !query || !key || !value || !gate)
        return 1;
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !state->linears.NormalizePack(input, modulation, gate, state->q_weight, caller, error,
                                      capacity) ||
        !state->linears.Qkv(input, state->q_weight, query, key, value, caller, error, capacity,
                            false))
        return 2;
    return 0;
}

extern "C" int pi05_expert_qkv_run_residual_adarms_device(
    void* handle, const void* residual, const void* projection, const void* residual_gate,
    const void* modulation, void* hidden, void* query, void* key, void* value, void* gate,
    void* stream, char* error, size_t capacity) {
    if (!handle || !residual || !projection || !residual_gate || !modulation || !hidden || !query ||
        !key || !value || !gate)
        return 1;
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !state->linears.NormalizeResidualPack(residual, projection, residual_gate, modulation,
                                              hidden, gate, state->q_weight, caller, error,
                                              capacity) ||
        !state->linears.Qkv(hidden, state->q_weight, query, key, value, caller, error, capacity,
                            false))
        return 2;
    return 0;
}
#endif
