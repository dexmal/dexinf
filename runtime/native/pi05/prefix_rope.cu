// Fixed-shape PI0.5 PaliGemma prefix RoPE and first-layer KV packing.
// Cos/sin must come from the same pinned reference forward as Q/K/V.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "prefix_geometry.h"

namespace {
constexpr int kTokens = pi05::kPrefixTokens;
constexpr int kHead = 256;
constexpr int kHeads = 8;
constexpr int kQuery = kTokens * kHeads * kHead;
constexpr int kKey = kTokens * kHead;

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
template <class T> bool Allocate(T** ptr, std::size_t size, char* error, std::size_t capacity) {
    return Check(cudaMalloc(ptr, size * sizeof(T)), error, capacity);
}

__device__ __forceinline__ __nv_bfloat16 Rotate(const __nv_bfloat16* input, int base, int dim,
                                                const __nv_bfloat16* cosine,
                                                const __nv_bfloat16* sine) {
    const int pair = dim < kHead / 2 ? dim + kHead / 2 : dim - kHead / 2;
    const float value = __bfloat162float(input[base + dim]);
    float rotated = __bfloat162float(input[base + pair]);
    if (dim < kHead / 2)
        rotated = -rotated;
    const __nv_bfloat16 first =
        __float2bfloat16_rn(__fmul_rn(value, __bfloat162float(cosine[dim])));
    const __nv_bfloat16 second =
        __float2bfloat16_rn(__fmul_rn(rotated, __bfloat162float(sine[dim])));
    return __float2bfloat16_rn(__fadd_rn(__bfloat162float(first), __bfloat162float(second)));
}

__global__ void RotateQuery(const __nv_bfloat16* input, const __nv_bfloat16* cosine,
                            const __nv_bfloat16* sine, __nv_bfloat16* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kQuery)
        return;
    const int token = i / (kHeads * kHead);
    const int dim = i % kHead;
    output[i] = Rotate(input, i - dim, dim, cosine + token * kHead, sine + token * kHead);
}

__global__ void RotateKey(const __nv_bfloat16* input, const __nv_bfloat16* cosine,
                          const __nv_bfloat16* sine, __nv_bfloat16* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kKey)
        return;
    const int token = i / kHead;
    const int dim = i % kHead;
    output[i] = Rotate(input, token * kHead, dim, cosine + token * kHead, sine + token * kHead);
}

struct State {
    int device = 0;
    cudaStream_t stream = nullptr;
    __nv_bfloat16 *query = nullptr, *key = nullptr, *value = nullptr;
    __nv_bfloat16 *cosine = nullptr, *sine = nullptr;
    __nv_bfloat16 *output_query = nullptr, *output_key = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(query);
        cudaFree(key);
        cudaFree(value);
        cudaFree(cosine);
        cudaFree(sine);
        cudaFree(output_query);
        cudaFree(output_key);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pi05_prefix_rope_create(int device, void** result, char* error,
                                       std::size_t capacity) {
    if (!result) {
        Error(error, capacity, "Null PI0.5 prefix RoPE result");
        return 1;
    }
    *result = nullptr;
    if (!Check(cudaSetDevice(device), error, capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    if (!Check(cudaStreamCreate(&state->stream), error, capacity) ||
        !Allocate(&state->query, kQuery, error, capacity) ||
        !Allocate(&state->key, kKey, error, capacity) ||
        !Allocate(&state->value, kKey, error, capacity) ||
        !Allocate(&state->cosine, kKey, error, capacity) ||
        !Allocate(&state->sine, kKey, error, capacity) ||
        !Allocate(&state->output_query, kQuery, error, capacity) ||
        !Allocate(&state->output_key, kKey, error, capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_rope_run(void* handle, const std::uint16_t* query,
                                    const std::uint16_t* key, const std::uint16_t* value,
                                    const std::uint16_t* cosine, const std::uint16_t* sine,
                                    std::uint16_t* rotated_query, std::uint16_t* cache_key,
                                    std::uint16_t* cache_value, char* error, std::size_t capacity) {
    if (!handle || !query || !key || !value || !cosine || !sine || !rotated_query || !cache_key ||
        !cache_value) {
        Error(error, capacity, "Null PI0.5 prefix RoPE argument");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Check(cudaSetDevice(state->device), error, capacity))
        return 2;
    auto upload = [&](void* target, const void* source, std::size_t bytes) {
        return Check(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice, state->stream),
                     error, capacity);
    };
    if (!upload(state->query, query, kQuery * sizeof(std::uint16_t)) ||
        !upload(state->key, key, kKey * sizeof(std::uint16_t)) ||
        !upload(state->value, value, kKey * sizeof(std::uint16_t)) ||
        !upload(state->cosine, cosine, kKey * sizeof(std::uint16_t)) ||
        !upload(state->sine, sine, kKey * sizeof(std::uint16_t)))
        return 3;
    RotateQuery<<<(kQuery + 255) / 256, 256, 0, state->stream>>>(state->query, state->cosine,
                                                                 state->sine, state->output_query);
    RotateKey<<<(kKey + 255) / 256, 256, 0, state->stream>>>(state->key, state->cosine, state->sine,
                                                             state->output_key);
    if (!Check(cudaGetLastError(), error, capacity) ||
        !Check(cudaMemcpyAsync(rotated_query, state->output_query, kQuery * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, state->stream),
               error, capacity) ||
        !Check(cudaMemcpyAsync(cache_key, state->output_key, kKey * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, state->stream),
               error, capacity) ||
        !Check(cudaMemcpyAsync(cache_value, state->value, kKey * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, state->stream),
               error, capacity) ||
        !Check(cudaStreamSynchronize(state->stream), error, capacity))
        return 4;
    return 0;
}

// Caller-owned device buffers and stream. Distinct per-layer cache buffers
// keep earlier K/V alive when this shared RoPE handle advances to the next layer.
extern "C" int pi05_prefix_rope_run_device(void* handle, const void* query, const void* key,
                                           const void* value, const void* cosine, const void* sine,
                                           void* rotated_query, void* cache_key, void* cache_value,
                                           void* stream, char* error, std::size_t capacity) {
    if (!handle || !query || !key || !value || !cosine || !sine || !rotated_query || !cache_key ||
        !cache_value) {
        Error(error, capacity, "Null PI0.5 device prefix RoPE argument");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Check(cudaSetDevice(state->device), error, capacity))
        return 2;
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    RotateQuery<<<(kQuery + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(query), static_cast<const __nv_bfloat16*>(cosine),
        static_cast<const __nv_bfloat16*>(sine), static_cast<__nv_bfloat16*>(rotated_query));
    RotateKey<<<(kKey + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(key), static_cast<const __nv_bfloat16*>(cosine),
        static_cast<const __nv_bfloat16*>(sine), static_cast<__nv_bfloat16*>(cache_key));
    if (!Check(cudaGetLastError(), error, capacity))
        return 3;
    if (cache_value != value &&
        !Check(cudaMemcpyAsync(cache_value, value, kKey * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToDevice, cuda_stream),
               error, capacity))
        return 4;
    return 0;
}

extern "C" void pi05_prefix_rope_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_rope_prefix_tokens() {
    return pi05::kPrefixTokens;
}
