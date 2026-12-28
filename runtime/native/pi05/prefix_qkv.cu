// PI0.5 PaliGemma prefix layer-0 Q/K/V projection stage. This is not a model runtime.
#include "linear.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "prefix_geometry.h"

#include "prefix_geometry.h"

namespace {
constexpr int kRows = pi05::kPrefixTokens;
constexpr int kInput = 2048;
constexpr int kQuery = 2048;
constexpr int kKeyValue = 256;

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
    __nv_bfloat16* value = nullptr;
    __nv_bfloat16 *qkv_weight = nullptr, *qkv_output = nullptr;
    __nv_bfloat16* qkv_compute = nullptr; // Borrowed; owned by linears or qkv_output.
    ~State() {
        cudaSetDevice(device);
        cudaFree(input);
        cudaFree(q_weight);
        cudaFree(k_weight);
        cudaFree(v_weight);
        cudaFree(query);
        cudaFree(key);
        cudaFree(value);
        cudaFree(qkv_weight);
        cudaFree(qkv_output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

bool Linear(State* state, const __nv_bfloat16* input, const __nv_bfloat16* weight, int width,
            __nv_bfloat16* output, char* error, size_t capacity, bool quantize = true) {
    return state->linears.Run(state->blas, input, weight, output, kRows, width, kInput, error,
                              capacity, quantize);
}
__global__ void SplitQkv(const __nv_bfloat16* packed, __nv_bfloat16* query, __nv_bfloat16* key,
                         __nv_bfloat16* value) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int width = kQuery + 2 * kKeyValue;
    if (index >= kRows * width)
        return;
    const int row = index / width, col = index % width;
    if (col < kQuery)
        query[row * kQuery + col] = packed[index];
    else if (col < kQuery + kKeyValue)
        key[row * kKeyValue + col - kQuery] = packed[index];
    else
        value[row * kKeyValue + col - kQuery - kKeyValue] = packed[index];
}
#ifdef PI05_THOR_FUSED_QKV
// Match prefix_rope.cu: each product rounds to BF16 before the rounded sum.
// Keeping these boundaries also preserves the behavior for BF16 cosine/sine.
__device__ __forceinline__ __nv_bfloat16 RotatePacked(const __nv_bfloat16* packed, int base,
                                                      int dim, const __nv_bfloat16* cosine,
                                                      const __nv_bfloat16* sine) {
    constexpr int head = kKeyValue;
    const int pair = dim < head / 2 ? dim + head / 2 : dim - head / 2;
    const float value = __bfloat162float(packed[base + dim]);
    float rotated = __bfloat162float(packed[base + pair]);
    if (dim < head / 2)
        rotated = -rotated;
    const __nv_bfloat16 first =
        __float2bfloat16_rn(__fmul_rn(value, __bfloat162float(cosine[dim])));
    const __nv_bfloat16 second =
        __float2bfloat16_rn(__fmul_rn(rotated, __bfloat162float(sine[dim])));
    return __float2bfloat16_rn(__fadd_rn(__bfloat162float(first), __bfloat162float(second)));
}

__global__ void SplitRotateQkv(const __nv_bfloat16* packed, const __nv_bfloat16* cosine,
                               const __nv_bfloat16* sine, __nv_bfloat16* rotated_query,
                               __nv_bfloat16* cache_key, __nv_bfloat16* cache_value) {
    constexpr int width = kQuery + 2 * kKeyValue;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kRows * width)
        return;
    const int row = index / width, col = index % width;
    if (col < kQuery + kKeyValue) {
        const int dim = col % kKeyValue;
        const auto rotated = RotatePacked(packed, index - dim, dim, cosine + row * kKeyValue,
                                          sine + row * kKeyValue);
        if (col < kQuery)
            rotated_query[row * kQuery + col] = rotated;
        else
            cache_key[row * kKeyValue + col - kQuery] = rotated;
    } else {
        cache_value[row * kKeyValue + col - kQuery - kKeyValue] = packed[index];
    }
}
#endif

bool Project(State* state, const __nv_bfloat16* input, __nv_bfloat16* query, __nv_bfloat16* key,
             __nv_bfloat16* value, cudaStream_t stream, char* error, size_t capacity) {
#ifdef PI05_THOR_FUSED_QKV
    constexpr int width = kQuery + 2 * kKeyValue;
    if (!Linear(state, input, state->qkv_weight, width, state->qkv_compute, error, capacity))
        return false;
    SplitQkv<<<(kRows * width + 255) / 256, 256, 0, stream>>>(state->qkv_compute, query, key,
                                                              value);
    return Cuda(cudaGetLastError(), error, capacity);
#else
    return Linear(state, input, state->q_weight, kQuery, query, error, capacity) &&
           Linear(state, input, state->k_weight, kKeyValue, key, error, capacity, false) &&
           Linear(state, input, state->v_weight, kKeyValue, value, error, capacity, false);
#endif
}
} // namespace

extern "C" int pi05_prefix_qkv_create(int device, const std::uint16_t* q_weight,
                                      const std::uint16_t* k_weight, const std::uint16_t* v_weight,
                                      void** result, char* error, std::size_t error_capacity) {
    if (!result || !q_weight || !k_weight || !v_weight) {
        Error(error, error_capacity, "Invalid PI0.5 prefix QKV configuration");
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
        !Upload(&state->q_weight, q_weight, kQuery * kInput, error, error_capacity) ||
        !Upload(&state->k_weight, k_weight, kKeyValue * kInput, error, error_capacity) ||
        !Upload(&state->v_weight, v_weight, kKeyValue * kInput, error, error_capacity) ||
        !Alloc(&state->input, kRows * kInput, error, error_capacity) ||
        !Alloc(&state->query, kRows * kQuery, error, error_capacity) ||
        !Alloc(&state->key, kRows * kKeyValue, error, error_capacity) ||
        !Alloc(&state->value, kRows * kKeyValue, error, error_capacity))
        return 3;
#ifdef PI05_THOR_FUSED_QKV
    std::vector<std::uint16_t> combined;
    combined.insert(combined.end(), q_weight, q_weight + kQuery * kInput);
    combined.insert(combined.end(), k_weight, k_weight + kKeyValue * kInput);
    combined.insert(combined.end(), v_weight, v_weight + kKeyValue * kInput);
    if (!Upload(&state->qkv_weight, combined.data(), combined.size(), error, error_capacity) ||
        !Alloc(&state->qkv_output, kRows * (kQuery + 2 * kKeyValue), error, error_capacity) ||
        !state->linears.Add(state->qkv_weight, kRows, kQuery + 2 * kKeyValue, kInput, state->stream,
                            error, error_capacity))
        return 3;
    state->qkv_compute = state->linears.InternalOutput(state->qkv_weight, state->qkv_output);
#else
    if (!state->linears.Add(state->q_weight, kRows, kQuery, kInput, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->k_weight, kRows, kKeyValue, kInput, state->stream, error,
                            error_capacity) ||
        !state->linears.Add(state->v_weight, kRows, kKeyValue, kInput, state->stream, error,
                            error_capacity))
        return 3;
#endif
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_qkv_run(void* handle, const std::uint16_t* input, std::uint16_t* query,
                                   std::uint16_t* key, std::uint16_t* value, char* error,
                                   std::size_t error_capacity) {
    if (!handle || !input || !query || !key || !value) {
        Error(error, error_capacity, "Invalid PI0.5 prefix QKV input");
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

// Device-resident ABI: enqueue all three GEMMs on the caller-owned stream.
// The caller must keep the input and outputs alive until stream completion.
extern "C" int pi05_prefix_qkv_run_device(void* handle, const void* input, void* query, void* key,
                                          void* value, void* stream, char* error,
                                          std::size_t error_capacity) {
    if (!handle || !input || !query || !key || !value) {
        Error(error, error_capacity, "Invalid PI0.5 device prefix QKV input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, static_cast<cudaStream_t>(stream)), error,
              error_capacity))
        return 2;
    if (!Project(state, static_cast<const __nv_bfloat16*>(input),
                 static_cast<__nv_bfloat16*>(query), static_cast<__nv_bfloat16*>(key),
                 static_cast<__nv_bfloat16*>(value), static_cast<cudaStream_t>(stream), error,
                 error_capacity))
        return 3;
    return 0;
}

#ifdef PI05_THOR_FUSED_QKV
// Opt-in caller dispatch replaces QKV's split plus the separate RoPE stage.
// The existing API remains unchanged. Output capacities are logical rows;
// only the internal packed GEMM buffer may contain padded rows. NO_COPY is
// independent: when disabled, Linear still performs its original trim copy.
extern "C" int pi05_prefix_qkv_run_rope_device(void* handle, const void* input, const void* cosine,
                                               const void* sine, void* rotated_query,
                                               void* cache_key, void* cache_value, void* stream,
                                               char* error, std::size_t error_capacity) {
    if (!handle || !input || !cosine || !sine || !rotated_query || !cache_key || !cache_value) {
        Error(error, error_capacity, "Invalid PI0.5 fused prefix QKV/RoPE input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity))
        return 2;
    constexpr int width = kQuery + 2 * kKeyValue;
    if (!Linear(state, static_cast<const __nv_bfloat16*>(input), state->qkv_weight, width,
                state->qkv_compute, error, error_capacity))
        return 3;
    SplitRotateQkv<<<(kRows * width + 255) / 256, 256, 0, caller>>>(
        state->qkv_compute, static_cast<const __nv_bfloat16*>(cosine),
        static_cast<const __nv_bfloat16*>(sine), static_cast<__nv_bfloat16*>(rotated_query),
        static_cast<__nv_bfloat16*>(cache_key), static_cast<__nv_bfloat16*>(cache_value));
    return Cuda(cudaGetLastError(), error, error_capacity) ? 0 : 3;
}
#endif

extern "C" void pi05_prefix_qkv_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_qkv_prefix_tokens() {
    return pi05::kPrefixTokens;
}

extern "C" int pi05_prefix_qkv_no_copy_enabled(void* handle) {
    return handle && static_cast<State*>(handle)->linears.NoCopyEnabled();
}
