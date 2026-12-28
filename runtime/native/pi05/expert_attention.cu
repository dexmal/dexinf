// PI0.5 action-expert layer-0 full-prefix GQA attention stage.
// Compile-time prefix geometry, 10 suffix tokens, 8 Q heads,
// one KV head, 256 channels. This is a parity stage, not a model runtime.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "prefix_geometry.h"
#ifdef PI05_THOR_EXPERT_ATTN
#include "expert_attention_tensorcore.cuh"
#endif

namespace {
constexpr int kTokens = 10;
constexpr int kPrefix = pi05::kPrefixTokens;
constexpr int kLength = pi05::kExpertKvTokens;
constexpr int kHeads = 8;
constexpr int kWidth = 256;
constexpr int kQueryWidth = kHeads * kWidth;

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
template <typename T>
bool Upload(T** target, const T* source, std::size_t count, char* error, size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(T), cudaMemcpyHostToDevice), error,
                capacity);
}

__global__ void ToHeadMajor(const __nv_bfloat16* token_major, __nv_bfloat16* head_major) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kQueryWidth)
        return;
    const int token = index / kQueryWidth;
    const int head = (index % kQueryWidth) / kWidth;
    const int channel = index % kWidth;
    head_major[(head * kTokens + token) * kWidth + channel] = token_major[index];
}

__global__ void ToTokenMajor(const __nv_bfloat16* head_major, __nv_bfloat16* token_major) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kQueryWidth)
        return;
    const int token = index / kQueryWidth;
    const int head = (index % kQueryWidth) / kWidth;
    const int channel = index % kWidth;
    token_major[index] = head_major[(head * kTokens + token) * kWidth + channel];
}

__global__ void ScaleMaskSoftmax(const __nv_bfloat16* logits, const float* mask,
                                 __nv_bfloat16* weights) {
    const int row = blockIdx.x;
    const int token = row % kTokens;
    const int lane = threadIdx.x;
    __shared__ float partial[256];
    __shared__ float maximum;
    __shared__ float denominator;
    float local_max = -INFINITY;
    for (int key = lane; key < kLength; key += blockDim.x) {
        const int index = row * kLength + key;
        const __nv_bfloat16 scaled =
            __float2bfloat16_rn(__fmul_rn(__bfloat162float(logits[index]), 0.0625f));
        const float score = __fadd_rn(__bfloat162float(scaled), mask[token * kLength + key]);
        local_max = fmaxf(local_max, score);
    }
    partial[lane] = local_max;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset)
            partial[lane] = fmaxf(partial[lane], partial[lane + offset]);
        __syncthreads();
    }
    if (lane == 0)
        maximum = partial[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int key = lane; key < kLength; key += blockDim.x) {
        const int index = row * kLength + key;
        const __nv_bfloat16 scaled =
            __float2bfloat16_rn(__fmul_rn(__bfloat162float(logits[index]), 0.0625f));
        const float score = __fadd_rn(__bfloat162float(scaled), mask[token * kLength + key]);
        local_sum += expf(score - maximum);
    }
    partial[lane] = local_sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset)
            partial[lane] += partial[lane + offset];
        __syncthreads();
    }
    if (lane == 0)
        denominator = partial[0];
    __syncthreads();
    for (int key = lane; key < kLength; key += blockDim.x) {
        const int index = row * kLength + key;
        const __nv_bfloat16 scaled =
            __float2bfloat16_rn(__fmul_rn(__bfloat162float(logits[index]), 0.0625f));
        const float score = __fadd_rn(__bfloat162float(scaled), mask[token * kLength + key]);
        weights[index] = __float2bfloat16_rn(expf(score - maximum) / denominator);
    }
}

#ifdef PI05_THOR_EXPERT_ATTN
// Preserve the reference reduction tree (128, 64, 32, 16, ...), while the
// final warp reduces in registers. Cache scores/exponentials instead of
// loading the same logits and mask three times and evaluating expf twice.
__global__ void ScaleMaskSoftmaxCached(const __nv_bfloat16* logits, const float* mask,
                                       __nv_bfloat16* weights) {
    // The AOT GQA path stores scores as token/head rows, whereas the cuBLAS
    // diagnostic path retains its original head/token layout.
    const int row = blockIdx.x, token = row / kHeads, lane = threadIdx.x;
    constexpr int kItems = (kLength + 255) / 256;
    __shared__ float partial[256], maximum, denominator;
    float values[kItems], local_max = -INFINITY;
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int key = lane + item * 256;
        float score = -INFINITY;
        if (key < kLength) {
            const auto scaled = __float2bfloat16_rn(
                __fmul_rn(__bfloat162float(logits[row * kLength + key]), 0.0625f));
            score = __fadd_rn(__bfloat162float(scaled), mask[token * kLength + key]);
        }
        values[item] = score;
        local_max = fmaxf(local_max, score);
    }
    partial[lane] = local_max;
    __syncthreads();
    if (lane < 128)
        partial[lane] = fmaxf(partial[lane], partial[lane + 128]);
    __syncthreads();
    if (lane < 64)
        partial[lane] = fmaxf(partial[lane], partial[lane + 64]);
    __syncthreads();
    if (lane < 32) {
        float value = fmaxf(partial[lane], partial[lane + 32]);
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
        if (lane == 0)
            maximum = value;
    }
    __syncthreads();
    float local_sum = 0.f;
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        values[item] = expf(values[item] - maximum);
        local_sum += values[item];
    }
    partial[lane] = local_sum;
    __syncthreads();
    if (lane < 128)
        partial[lane] += partial[lane + 128];
    __syncthreads();
    if (lane < 64)
        partial[lane] += partial[lane + 64];
    __syncthreads();
    if (lane < 32) {
        float value = partial[lane] + partial[lane + 32];
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            value += __shfl_down_sync(0xffffffff, value, offset);
        if (lane == 0)
            denominator = value;
    }
    __syncthreads();
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int key = lane + item * 256;
        if (key < kLength)
            weights[row * kLength + key] = __float2bfloat16_rn(values[item] / denominator);
    }
}
#endif

struct State {
#ifdef PI05_THOR_EXPERT_ATTN
    std::unique_ptr<pi05_expert_attention::Programs> programs;
    const void *bound_key = nullptr, *bound_value = nullptr, *bound_mask = nullptr;
#endif
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float* mask = nullptr;
    __nv_bfloat16 *key = nullptr, *value = nullptr, *query_input = nullptr;
    __nv_bfloat16 *query_head = nullptr, *logits = nullptr, *weights = nullptr;
    __nv_bfloat16 *output_head = nullptr, *output = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(mask);
        cudaFree(key);
        cudaFree(value);
        cudaFree(query_input);
        cudaFree(query_head);
        cudaFree(logits);
        cudaFree(weights);
        cudaFree(output_head);
        cudaFree(output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

bool QK(State* state, char* error, size_t capacity) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    // K row-major [prefix+10,256] => column-major [256,prefix+10].
    // Q head-major row-major [8,10,256] => column-major [256,10] per head.
    // C physical row-major [8,10,prefix+10] per head.
    return Blas(cublasGemmStridedBatchedEx(
                    state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kLength, kTokens, kWidth, &alpha,
                    state->key, CUDA_R_16BF, kWidth, 0, state->query_head, CUDA_R_16BF, kWidth,
                    kTokens * kWidth, &beta, state->logits, CUDA_R_16BF, kLength, kTokens * kLength,
                    kHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                error, capacity);
}

bool AV(State* state, char* error, size_t capacity) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    // V row-major [prefix+10,256] => column-major [256,prefix+10].
    // Weights row-major [8,10,prefix+10] per head.
    // C physical row-major [8,10,256] => column-major [256,10] per head.
    return Blas(cublasGemmStridedBatchedEx(
                    state->blas, CUBLAS_OP_N, CUBLAS_OP_N, kWidth, kTokens, kLength, &alpha,
                    state->value, CUDA_R_16BF, kWidth, 0, state->weights, CUDA_R_16BF, kLength,
                    kTokens * kLength, &beta, state->output_head, CUDA_R_16BF, kWidth,
                    kTokens * kWidth, kHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                error, capacity);
}
} // namespace

#ifdef PI05_THOR_EXPERT_ATTN
// Explicit ABI lets diagnostics compare the optimized and original paths in
// one process, using the same cache, mask and BF16 rounding contract.
extern "C" int pi05_expert_attention_run_tensorcore_device(void* handle, const void* query,
                                                           const void* suffix_key,
                                                           const void* suffix_value, void* output,
                                                           void* scales, void* stream, char* error,
                                                           size_t capacity) {
    if (!handle || !query || !suffix_key || !suffix_value || !output)
        return 1;
    const auto addresses =
        reinterpret_cast<std::uintptr_t>(query) | reinterpret_cast<std::uintptr_t>(suffix_key) |
        reinterpret_cast<std::uintptr_t>(suffix_value) | reinterpret_cast<std::uintptr_t>(output) |
        reinterpret_cast<std::uintptr_t>(scales);
    if (addresses & (pi05_attention_aot::pointer_alignment - 1)) {
        Error(error, capacity, "Pi05 tensorcore attention requires aligned device buffers");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    auto caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, capacity))
        return 2;
    try {
        state->programs->QK(query, state->bound_key ? state->bound_key : state->key, suffix_key,
                            state->logits, caller);
        ScaleMaskSoftmaxCached<<<kHeads * kTokens, 256, 0, caller>>>(
            state->logits,
            state->bound_mask ? static_cast<const float*>(state->bound_mask) : state->mask,
            state->weights);
        state->programs->AV(state->weights, state->bound_value ? state->bound_value : state->value,
                            suffix_value, output, scales, caller);
    } catch (const std::exception& e) {
        Error(error, capacity, e.what());
        return 3;
    }
    return Cuda(cudaGetLastError(), error, capacity) ? 0 : 3;
}

// Borrow stable Prefix Graph outputs. A caller changing these addresses must
// rebuild its expert graph; null pointers restore the owned diagnostic cache.
extern "C" int pi05_expert_attention_bind_prefix_device(void* handle, const void* key,
                                                        const void* value, const void* mask) {
    if (!handle || ((key || value || mask) && !(key && value && mask)))
        return 1;
    const auto addresses =
        reinterpret_cast<std::uintptr_t>(key) | reinterpret_cast<std::uintptr_t>(value);
    if (addresses & (pi05_attention_aot::pointer_alignment - 1))
        return 1;
    auto* state = static_cast<State*>(handle);
    state->bound_key = key;
    state->bound_value = value;
    state->bound_mask = mask;
    return 0;
}

#endif

extern "C" int pi05_expert_attention_create(int device, const std::uint16_t* prefix_key,
                                            const std::uint16_t* prefix_value, const float* mask,
                                            void** result, char* error,
                                            std::size_t error_capacity) {
    if (!result || !prefix_key || !prefix_value || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 expert attention configuration");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
#ifdef PI05_THOR_EXPERT_ATTN
    try {
        state->programs = std::make_unique<pi05_expert_attention::Programs>();
    } catch (const std::exception& e) {
        Error(error, error_capacity, e.what());
        return 3;
    }
#endif
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Blas(cublasCreate(&state->blas), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity) ||
        !Upload(&state->mask, mask, kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->key, kLength * kWidth, error, error_capacity) ||
        !Alloc(&state->value, kLength * kWidth, error, error_capacity) ||
        !Cuda(cudaMemcpy(state->key, prefix_key, kPrefix * kWidth * sizeof(std::uint16_t),
                         cudaMemcpyHostToDevice),
              error, error_capacity) ||
        !Cuda(cudaMemcpy(state->value, prefix_value, kPrefix * kWidth * sizeof(std::uint16_t),
                         cudaMemcpyHostToDevice),
              error, error_capacity) ||
        !Alloc(&state->query_input, kTokens * kQueryWidth, error, error_capacity) ||
        !Alloc(&state->query_head, kTokens * kQueryWidth, error, error_capacity) ||
        !Alloc(&state->logits, kHeads * kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->weights, kHeads * kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->output_head, kTokens * kQueryWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kQueryWidth, error, error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_expert_attention_run(void* handle, const std::uint16_t* query,
                                         const std::uint16_t* suffix_key,
                                         const std::uint16_t* suffix_value, std::uint16_t* output,
                                         char* error, std::size_t error_capacity) {
    if (!handle || !query || !suffix_key || !suffix_value || !output) {
        Error(error, error_capacity, "Invalid PI0.5 expert attention input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->query_input, query,
                              kTokens * kQueryWidth * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key + kPrefix * kWidth, suffix_key,
                              kTokens * kWidth * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->value + kPrefix * kWidth, suffix_value,
                              kTokens * kWidth * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                              state->stream),
              error, error_capacity))
        return 2;
    ToHeadMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, state->stream>>>(state->query_input,
                                                                                state->query_head);
    if (!Cuda(cudaGetLastError(), error, error_capacity) || !QK(state, error, error_capacity))
        return 3;
    ScaleMaskSoftmax<<<kHeads * kTokens, 256, 0, state->stream>>>(state->logits, state->mask,
                                                                  state->weights);
    if (!Cuda(cudaGetLastError(), error, error_capacity) || !AV(state, error, error_capacity))
        return 4;
    ToTokenMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, state->stream>>>(state->output_head,
                                                                                 state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kTokens * kQueryWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 5;
    return 0;
}

// Append suffix K/V to the expert-owned prefix+10 cache and enqueue attention
// on the caller stream. Prefix K/V and the finite mask must already be ready.
// Buffers must remain alive until the caller synchronizes; a handle is serial.
extern "C" int pi05_expert_attention_run_device(void* handle, const void* query,
                                                const void* suffix_key, const void* suffix_value,
                                                void* output, void* stream, char* error,
                                                std::size_t error_capacity) {
    if (!handle || !query || !suffix_key || !suffix_value || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device expert attention input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key + kPrefix * kWidth, suffix_key,
                              kTokens * kWidth * sizeof(std::uint16_t), cudaMemcpyDeviceToDevice,
                              caller),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->value + kPrefix * kWidth, suffix_value,
                              kTokens * kWidth * sizeof(std::uint16_t), cudaMemcpyDeviceToDevice,
                              caller),
              error, error_capacity))
        return 2;
    ToHeadMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(query), state->query_head);
    if (!Cuda(cudaGetLastError(), error, error_capacity) || !QK(state, error, error_capacity))
        return 3;
    ScaleMaskSoftmax<<<kHeads * kTokens, 256, 0, caller>>>(state->logits, state->mask,
                                                           state->weights);
    if (!Cuda(cudaGetLastError(), error, error_capacity) || !AV(state, error, error_capacity))
        return 4;
    ToTokenMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, caller>>>(
        state->output_head, static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 5;
    return 0;
}

extern "C" int pi05_expert_attention_update_prefix(void* handle, const std::uint16_t* prefix_key,
                                                   const std::uint16_t* prefix_value,
                                                   const float* mask, char* error,
                                                   std::size_t error_capacity) {
    if (!handle || !prefix_key || !prefix_value || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 prefix update input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key, prefix_key, kPrefix * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->value, prefix_value, kPrefix * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->mask, mask, kTokens * kLength * sizeof(float),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 2;
    return 0;
}

// Copy into the expert-owned prefix+10 buffers. The caller owns and
// synchronizes stream before invoking the expert's private-stream run ABI.
extern "C" int pi05_expert_attention_update_prefix_device(void* handle, const void* prefix_key,
                                                          const void* prefix_value,
                                                          const void* mask, void* stream,
                                                          char* error, std::size_t error_capacity) {
    if (!handle || !prefix_key || !prefix_value || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 device prefix update input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key, prefix_key, kPrefix * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToDevice, caller),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->value, prefix_value, kPrefix * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToDevice, caller),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->mask, mask, kTokens * kLength * sizeof(float),
                              cudaMemcpyDeviceToDevice, caller),
              error, error_capacity))
        return 2;
    return 0;
}

// Diagnostic readback after the caller has synchronized its update stream.
extern "C" int pi05_expert_attention_copy_prefix_host(void* handle, void* prefix_key,
                                                      void* prefix_value, void* mask, char* error,
                                                      std::size_t error_capacity) {
    if (!handle || !prefix_key || !prefix_value || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 prefix readback input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpy(prefix_key, state->key, kPrefix * kWidth * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              error, error_capacity) ||
        !Cuda(cudaMemcpy(prefix_value, state->value, kPrefix * kWidth * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              error, error_capacity) ||
        !Cuda(cudaMemcpy(mask, state->mask, kTokens * kLength * sizeof(float),
                         cudaMemcpyDeviceToHost),
              error, error_capacity))
        return 2;
    return 0;
}

extern "C" void pi05_expert_attention_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_expert_attention_prefix_tokens() {
    return pi05::kPrefixTokens;
}
