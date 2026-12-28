// PI0.5 LIBERO PaliGemma text embedding: 200 token IDs -> BF16 200x2048.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
constexpr int kVocabulary = 257152;
constexpr int kTokens = 200;
constexpr int kWidth = 2048;
constexpr float kScale = 45.254833995939045f; // sqrt(2048), rounded to FP32

void Error(char* target, std::size_t capacity, const char* message) {
    if (target && capacity)
        std::snprintf(target, capacity, "%s", message);
}
bool Cuda(cudaError_t status, char* error, std::size_t capacity) {
    if (status == cudaSuccess)
        return true;
    Error(error, capacity, cudaGetErrorString(status));
    return false;
}

__global__ void GatherScaled(const __nv_bfloat16* table, const std::int32_t* token_ids,
                             __nv_bfloat16* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kTokens * kWidth)
        return;
    const int token = index / kWidth;
    const int channel = index % kWidth;
    const float weight =
        __bfloat162float(table[static_cast<std::size_t>(token_ids[token]) * kWidth + channel]);
    output[index] = __float2bfloat16_rn(__fmul_rn(weight, kScale));
}

struct State {
    int device = 0;
    cudaStream_t stream = nullptr;
    __nv_bfloat16* table = nullptr;
    std::int32_t* ids = nullptr;
    __nv_bfloat16* output = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(table);
        cudaFree(ids);
        cudaFree(output);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pi05_text_embedding_create(int device, const std::uint16_t* weights, void** result,
                                          char* error, std::size_t error_capacity) {
    if (!weights || !result) {
        Error(error, error_capacity, "Invalid PI0.5 text embedding table");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Cuda(cudaMalloc(&state->table,
                         static_cast<std::size_t>(kVocabulary) * kWidth * sizeof(std::uint16_t)),
              error, error_capacity) ||
        !Cuda(cudaMalloc(&state->ids, kTokens * sizeof(std::int32_t)), error, error_capacity) ||
        !Cuda(cudaMalloc(&state->output, kTokens * kWidth * sizeof(std::uint16_t)), error,
              error_capacity) ||
        !Cuda(
            cudaMemcpyAsync(state->table, weights,
                            static_cast<std::size_t>(kVocabulary) * kWidth * sizeof(std::uint16_t),
                            cudaMemcpyHostToDevice, state->stream),
            error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_text_embedding_run(void* handle, const std::int32_t* token_ids,
                                       std::uint16_t* embeddings, char* error,
                                       std::size_t error_capacity) {
    if (!handle || !token_ids || !embeddings) {
        Error(error, error_capacity, "Invalid PI0.5 text embedding input");
        return 1;
    }
    for (int i = 0; i < kTokens; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= kVocabulary) {
            Error(error, error_capacity, "PI0.5 text token ID out of range");
            return 2;
        }
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->ids, token_ids, kTokens * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 3;
    GatherScaled<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->table, state->ids, state->output);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(embeddings, state->output, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Caller-stream device-pointer ABI. Token validation remains the caller's
// responsibility; the model boundary validates every ID before enqueueing it.
// The weight table is immutable and the caller owns input/output lifetimes.
extern "C" int pi05_text_embedding_run_device(void* handle, const void* token_ids, void* embeddings,
                                              void* stream, char* error,
                                              std::size_t error_capacity) {
    if (!handle || !token_ids || !embeddings) {
        Error(error, error_capacity, "Invalid PI0.5 device text embedding input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    GatherScaled<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
        state->table, static_cast<const std::int32_t*>(token_ids),
        static_cast<__nv_bfloat16*>(embeddings));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 3;
    return 0;
}

extern "C" void pi05_text_embedding_destroy(void* handle) {
    delete static_cast<State*>(handle);
}
