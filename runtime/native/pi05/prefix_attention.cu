// PI0.5 PaliGemma prefix layer-0 full-mask GQA attention stage.
// Compile-time prefix geometry with 8 Q heads,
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

#ifdef PI05_THOR_FA2
int pi05_prepare_prefix_attention_metadata(const void*, void*, int, cudaStream_t);
int pi05_prefix_attention_fa2(const void*, const void*, const void*, const void*, void*, void*, int,
                              float, cudaStream_t);
#endif

namespace {
constexpr int kTokens = pi05::kPrefixTokens;
constexpr int kLength = kTokens;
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
#ifndef PI05_THOR_FA2
bool Blas(cublasStatus_t result, char* error, size_t capacity) {
    if (result == CUBLAS_STATUS_SUCCESS)
        return true;
    Error(error, capacity, cublasGetStatusString(result));
    return false;
}
#endif
template <typename T> bool Alloc(T** target, std::size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(target, count * sizeof(T)), error, capacity);
}
template <typename T>
bool Upload(T** target, const T* source, std::size_t count, char* error, size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(T), cudaMemcpyHostToDevice), error,
                capacity);
}

#ifndef PI05_THOR_FA2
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

#endif

struct State {
    int device = 0;
    cudaStream_t stream = nullptr;
    float* mask = nullptr;
#ifdef PI05_THOR_FA2
    float *metadata = nullptr, *lse = nullptr;
#else
    cublasHandle_t blas = nullptr;
    __nv_bfloat16 *query_head = nullptr, *logits = nullptr, *weights = nullptr;
    __nv_bfloat16* output_head = nullptr;
#endif
    __nv_bfloat16 *key = nullptr, *value = nullptr, *query_input = nullptr;
    __nv_bfloat16* output = nullptr;
    ~State() {
        cudaSetDevice(device);
#ifdef PI05_THOR_FA2
        cudaFree(metadata);
        cudaFree(lse);
#else
        cudaFree(query_head);
        cudaFree(logits);
        cudaFree(weights);
        cudaFree(output_head);
        if (blas)
            cublasDestroy(blas);
#endif
        cudaFree(mask);
        cudaFree(key);
        cudaFree(value);
        cudaFree(query_input);
        cudaFree(output);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

#ifndef PI05_THOR_FA2
bool QK(State* state, const __nv_bfloat16* key, const __nv_bfloat16* query_head, char* error,
        size_t capacity) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    // K row-major [prefix,256] => column-major [256,prefix].
    // Q head-major row-major [8,prefix,256] per head.
    // C physical row-major [8,prefix,prefix] per head.
    return Blas(cublasGemmStridedBatchedEx(
                    state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kLength, kTokens, kWidth, &alpha, key,
                    CUDA_R_16BF, kWidth, 0, query_head, CUDA_R_16BF, kWidth, kTokens * kWidth,
                    &beta, state->logits, CUDA_R_16BF, kLength, kTokens * kLength, kHeads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                error, capacity);
}

bool AV(State* state, const __nv_bfloat16* value, char* error, size_t capacity) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    // V row-major [prefix,256] => column-major [256,prefix].
    // Weights row-major [8,prefix,prefix] per head.
    // C physical row-major [8,10,256] => column-major [256,10] per head.
    return Blas(cublasGemmStridedBatchedEx(
                    state->blas, CUBLAS_OP_N, CUBLAS_OP_N, kWidth, kTokens, kLength, &alpha, value,
                    CUDA_R_16BF, kWidth, 0, state->weights, CUDA_R_16BF, kLength, kTokens * kLength,
                    &beta, state->output_head, CUDA_R_16BF, kWidth, kTokens * kWidth, kHeads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                error, capacity);
}
#endif
} // namespace

extern "C" int pi05_prefix_attention_create(int device, const float* mask, void** result,
                                            char* error, std::size_t error_capacity) {
    if (!result || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 prefix attention configuration");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity))
        return 3;
#ifndef PI05_THOR_FA2
    if (!Blas(cublasCreate(&state->blas), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity) ||
        !Alloc(&state->query_head, kTokens * kQueryWidth, error, error_capacity) ||
        !Alloc(&state->logits, kHeads * kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->weights, kHeads * kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->output_head, kTokens * kQueryWidth, error, error_capacity))
        return 3;
#endif
    if (!Upload(&state->mask, mask, kTokens * kLength, error, error_capacity) ||
        !Alloc(&state->key, kLength * kWidth, error, error_capacity) ||
        !Alloc(&state->value, kLength * kWidth, error, error_capacity) ||
        !Alloc(&state->query_input, kTokens * kQueryWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kQueryWidth, error, error_capacity))
        return 3;
#ifdef PI05_THOR_FA2
    if (!Alloc(&state->metadata, kHeads, error, error_capacity) ||
        !Alloc(&state->lse, kHeads * kTokens, error, error_capacity))
        return 3;
#endif
    *result = state.release();
    return 0;
}

extern "C" int pi05_prefix_attention_run(void* handle, const std::uint16_t* query,
                                         const std::uint16_t* key, const std::uint16_t* value,
                                         std::uint16_t* output, char* error,
                                         std::size_t error_capacity) {
    if (!handle || !query || !key || !value || !output) {
        Error(error, error_capacity, "Invalid PI0.5 prefix attention input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->query_input, query,
                              kTokens * kQueryWidth * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->key, key, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->value, value, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 2;
#ifdef PI05_THOR_FA2
    if (!Cuda(static_cast<cudaError_t>(pi05_prepare_prefix_attention_metadata(
                  state->mask, state->metadata, kTokens, state->stream)),
              error, error_capacity) ||
        !Cuda(static_cast<cudaError_t>(pi05_prefix_attention_fa2(
                  state->query_input, state->key, state->value, state->metadata, state->output,
                  state->lse, kTokens, 0.0625f, state->stream)),
              error, error_capacity))
        return 3;
#else
    if (!Blas(cublasSetStream(state->blas, state->stream), error, error_capacity))
        return 2;
    ToHeadMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, state->stream>>>(state->query_input,
                                                                                state->query_head);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !QK(state, state->key, state->query_head, error, error_capacity))
        return 3;
    ScaleMaskSoftmax<<<kHeads * kTokens, 256, 0, state->stream>>>(state->logits, state->mask,
                                                                  state->weights);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !AV(state, state->value, error, error_capacity))
        return 4;
    ToTokenMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, state->stream>>>(state->output_head,
                                                                                 state->output);
#endif
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kTokens * kQueryWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 5;
    return 0;
}

// The caller owns Q/K/V, mask, output and the stream. No implicit host copies
// or synchronization occur; inputs must stay alive until the caller syncs.
extern "C" int pi05_prefix_attention_run_device(void* handle, const void* query, const void* key,
                                                const void* value, const void* mask, void* output,
                                                void* stream, char* error,
                                                std::size_t error_capacity) {
    if (!handle || !query || !key || !value || !mask || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device prefix attention input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    auto cuda_stream = static_cast<cudaStream_t>(stream);
#ifdef PI05_THOR_FA2
    if (!Cuda(static_cast<cudaError_t>(pi05_prepare_prefix_attention_metadata(
                  mask, state->metadata, kTokens, cuda_stream)),
              error, error_capacity) ||
        !Cuda(static_cast<cudaError_t>(pi05_prefix_attention_fa2(query, key, value, state->metadata,
                                                                 output, state->lse, kTokens,
                                                                 0.0625f, cuda_stream)),
              error, error_capacity))
        return 3;
#else
    if (!Blas(cublasSetStream(state->blas, cuda_stream), error, error_capacity))
        return 3;
    ToHeadMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(query), state->query_head);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !QK(state, static_cast<const __nv_bfloat16*>(key), state->query_head, error,
            error_capacity))
        return 4;
    ScaleMaskSoftmax<<<kHeads * kTokens, 256, 0, cuda_stream>>>(
        state->logits, static_cast<const float*>(mask), state->weights);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !AV(state, static_cast<const __nv_bfloat16*>(value), error, error_capacity))
        return 5;
    ToTokenMajor<<<(kTokens * kQueryWidth + 255) / 256, 256, 0, cuda_stream>>>(
        state->output_head, static_cast<__nv_bfloat16*>(output));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 6;
#endif
    return 0;
}

extern "C" int pi05_prefix_attention_update_mask(void* handle, const float* mask, char* error,
                                                 std::size_t error_capacity) {
    if (!handle || !mask) {
        Error(error, error_capacity, "Invalid PI0.5 prefix attention mask update");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->mask, mask, kTokens * kLength * sizeof(float),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 2;
    return 0;
}

extern "C" void pi05_prefix_attention_destroy(void* handle) {
    delete static_cast<State*>(handle);
}

extern "C" int pi05_prefix_attention_prefix_tokens() {
    return pi05::kPrefixTokens;
}

#ifdef PI05_THOR_FA2
extern "C" int pi05_prefix_attention_is_fa2() {
    return 1;
}
#endif
