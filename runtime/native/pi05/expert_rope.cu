// PI0.5 action-expert Q/K RoPE stage. The official BF16 model rounds its
// inverse-frequency buffer to BF16 before computing FP32 angles.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace {
constexpr int kTokens = 10;
constexpr int kHeadDim = 256;
constexpr int kHeads = 8;
constexpr int kQuery = kHeads * kHeadDim;
constexpr int kKey = kHeadDim;

std::uint16_t Bf16Round(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float Bf16Value(std::uint16_t bits) {
    std::uint32_t full = static_cast<std::uint32_t>(bits) << 16;
    float result;
    std::memcpy(&result, &full, sizeof(result));
    return result;
}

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
template <typename T> bool Alloc(T** target, std::size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(target, count * sizeof(T)), error, capacity);
}
bool Upload(__nv_bfloat16** target, const std::uint16_t* source, std::size_t count, char* error,
            size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                error, capacity);
}

__device__ __forceinline__ __nv_bfloat16 Rotate(const __nv_bfloat16* input, int row_offset,
                                                int dimension, const __nv_bfloat16* cosine,
                                                const __nv_bfloat16* sine) {
    const int other =
        dimension < kHeadDim / 2 ? dimension + kHeadDim / 2 : dimension - kHeadDim / 2;
    const float value = __bfloat162float(input[row_offset + dimension]);
    float rotated = __bfloat162float(input[row_offset + other]);
    if (dimension < kHeadDim / 2)
        rotated = -rotated;
    // PyTorch materializes both BF16 multiplications before its BF16 addition.
    const __nv_bfloat16 first =
        __float2bfloat16_rn(__fmul_rn(value, __bfloat162float(cosine[dimension])));
    const __nv_bfloat16 second =
        __float2bfloat16_rn(__fmul_rn(rotated, __bfloat162float(sine[dimension])));
    return __float2bfloat16_rn(__fadd_rn(__bfloat162float(first), __bfloat162float(second)));
}

__global__ void RotateQuery(const __nv_bfloat16* input, const std::int32_t* positions,
                            const __nv_bfloat16* cos_table, const __nv_bfloat16* sin_table,
                            __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kQuery)
        return;
    const int token = index / kQuery;
    const int dim = index % kHeadDim;
    const int offset = index - dim;
    const int table = positions[token] * kHeadDim;
    output[index] = Rotate(input, offset, dim, cos_table + table, sin_table + table);
}

__global__ void RotateKey(const __nv_bfloat16* input, const std::int32_t* positions,
                          const __nv_bfloat16* cos_table, const __nv_bfloat16* sin_table,
                          __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kKey)
        return;
    const int token = index / kKey;
    const int dim = index % kHeadDim;
    const int table = positions[token] * kHeadDim;
    output[index] = Rotate(input, token * kKey, dim, cos_table + table, sin_table + table);
}

struct State {
    int device = 0;
    int table_rows = 0;
    cudaStream_t stream = nullptr;
    __nv_bfloat16 *cos_table = nullptr, *sin_table = nullptr;
    __nv_bfloat16 *query = nullptr, *key = nullptr;
    __nv_bfloat16 *rotated_query = nullptr, *rotated_key = nullptr;
    std::int32_t* positions = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(cos_table);
        cudaFree(sin_table);
        cudaFree(query);
        cudaFree(key);
        cudaFree(rotated_query);
        cudaFree(rotated_key);
        cudaFree(positions);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

// Callers provide two buffers of at least table_rows * kHeadDim uint16_t values.
extern "C" int pi05_expert_rope_generate_table(int table_rows, std::uint16_t* cosine,
                                               std::uint16_t* sine, char* error,
                                               std::size_t error_capacity) {
    if (!cosine || !sine || table_rows < kTokens || table_rows > 8192) {
        Error(error, error_capacity, "Invalid PI0.5 generated RoPE table");
        return 1;
    }
    float inverse_frequency[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) {
        const float frequency = std::pow(10000.0f, -static_cast<float>(i) / (kHeadDim / 2));
        inverse_frequency[i] = Bf16Value(Bf16Round(frequency));
    }
    for (int position = 0; position < table_rows; ++position) {
        for (int i = 0; i < kHeadDim / 2; ++i) {
            const float angle = static_cast<float>(position) * inverse_frequency[i];
            const std::uint16_t c = Bf16Round(std::cos(angle));
            const std::uint16_t s = Bf16Round(std::sin(angle));
            cosine[position * kHeadDim + i] = c;
            cosine[position * kHeadDim + i + kHeadDim / 2] = c;
            sine[position * kHeadDim + i] = s;
            sine[position * kHeadDim + i + kHeadDim / 2] = s;
        }
    }
    return 0;
}

extern "C" int pi05_expert_rope_create(int device, int table_rows, const std::uint16_t* cos_table,
                                       const std::uint16_t* sin_table, void** result, char* error,
                                       std::size_t error_capacity) {
    if (!result || !cos_table || !sin_table || table_rows < kTokens || table_rows > 8192) {
        Error(error, error_capacity, "Invalid PI0.5 expert RoPE table");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    state->table_rows = table_rows;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Upload(&state->cos_table, cos_table, table_rows * kHeadDim, error, error_capacity) ||
        !Upload(&state->sin_table, sin_table, table_rows * kHeadDim, error, error_capacity) ||
        !Alloc(&state->query, kTokens * kQuery, error, error_capacity) ||
        !Alloc(&state->key, kTokens * kKey, error, error_capacity) ||
        !Alloc(&state->rotated_query, kTokens * kQuery, error, error_capacity) ||
        !Alloc(&state->rotated_key, kTokens * kKey, error, error_capacity) ||
        !Alloc(&state->positions, kTokens, error, error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_expert_rope_create_generated(int device, int table_rows, void** result,
                                                 char* error, std::size_t error_capacity) {
    if (!result || table_rows < kTokens || table_rows > 8192) {
        Error(error, error_capacity, "Invalid PI0.5 generated RoPE table size");
        return 1;
    }
    *result = nullptr;
    try {
        std::vector<std::uint16_t> cosine(table_rows * kHeadDim);
        std::vector<std::uint16_t> sine(table_rows * kHeadDim);
        const int status = pi05_expert_rope_generate_table(table_rows, cosine.data(), sine.data(),
                                                           error, error_capacity);
        if (status)
            return status;
        return pi05_expert_rope_create(device, table_rows, cosine.data(), sine.data(), result,
                                       error, error_capacity);
    } catch (const std::bad_alloc&) {
        Error(error, error_capacity, "Cannot allocate PI0.5 generated RoPE table");
        return 2;
    }
}

extern "C" int pi05_expert_rope_run(void* handle, const std::uint16_t* query,
                                    const std::uint16_t* key, const std::int32_t* positions,
                                    std::uint16_t* rotated_query, std::uint16_t* rotated_key,
                                    char* error, std::size_t error_capacity) {
    if (!handle || !query || !key || !positions || !rotated_query || !rotated_key) {
        Error(error, error_capacity, "Invalid PI0.5 expert RoPE input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    for (int token = 0; token < kTokens; ++token) {
        if (positions[token] < 0 || positions[token] >= state->table_rows) {
            Error(error, error_capacity, "PI0.5 expert RoPE position out of table");
            return 2;
        }
    }
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->query, query, kTokens * kQuery * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key, key, kTokens * kKey * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->positions, positions, kTokens * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 3;
    RotateQuery<<<(kTokens * kQuery + 255) / 256, 256, 0, state->stream>>>(
        state->query, state->positions, state->cos_table, state->sin_table, state->rotated_query);
    RotateKey<<<(kTokens * kKey + 255) / 256, 256, 0, state->stream>>>(
        state->key, state->positions, state->cos_table, state->sin_table, state->rotated_key);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(rotated_query, state->rotated_query,
                              kTokens * kQuery * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(rotated_key, state->rotated_key,
                              kTokens * kKey * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// The caller validates positions against table_rows before uploading int32[10].
// All inputs and outputs are device BF16 buffers, and work is only enqueued on
// the caller stream; the caller owns their lifetimes through synchronization.
extern "C" int pi05_expert_rope_run_device(void* handle, const void* query, const void* key,
                                           const void* positions, void* rotated_query,
                                           void* rotated_key, void* stream, char* error,
                                           std::size_t error_capacity) {
    if (!handle || !query || !key || !positions || !rotated_query || !rotated_key) {
        Error(error, error_capacity, "Invalid PI0.5 device expert RoPE input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    RotateQuery<<<(kTokens * kQuery + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(query), static_cast<const std::int32_t*>(positions),
        state->cos_table, state->sin_table, static_cast<__nv_bfloat16*>(rotated_query));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 3;
    RotateKey<<<(kTokens * kKey + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(key), static_cast<const std::int32_t*>(positions),
        state->cos_table, state->sin_table, static_cast<__nv_bfloat16*>(rotated_key));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

extern "C" void pi05_expert_rope_destroy(void* handle) {
    delete static_cast<State*>(handle);
}
