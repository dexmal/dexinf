// PI0.5 action-expert BF16 final hidden -> FP32 32D velocity projection.
// The final adaptive RMSNorm is a separate native AdaRMS stage.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
constexpr int kTokens = 10;
constexpr int kWidth = 1024;
constexpr int kActions = 32;
#ifdef PI05_THOR_RUNTIME
// cuBLAS' recommended pool size on Hopper and later architectures. An owned
// workspace prevents stream capture from inserting allocation/free nodes,
// allowing this graph to be cloned as a child of the full policy graph.
constexpr std::size_t kWorkspaceBytes = 32ULL << 20U;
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

__global__ void Convert(const __nv_bfloat16* input, float* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < kTokens * kWidth)
        output[index] = __bfloat162float(input[index]);
}

__global__ void AddBias(float* output, const float* bias) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < kTokens * kActions)
        output[index] += bias[index % kActions];
}

struct State {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float *weight = nullptr, *bias = nullptr, *input = nullptr, *output = nullptr;
    __nv_bfloat16* input_bf16 = nullptr;
#ifdef PI05_THOR_RUNTIME
    void* workspace = nullptr;
#endif
    ~State() {
        cudaSetDevice(device);
        cudaFree(weight);
        cudaFree(bias);
        cudaFree(input);
        cudaFree(output);
        cudaFree(input_bf16);
#ifdef PI05_THOR_RUNTIME
        cudaFree(workspace);
#endif
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
} // namespace

#ifdef PI05_THOR_RUNTIME
extern "C" int pi05_action_projection_has_persistent_workspace() {
    return 1;
}
#endif

extern "C" int pi05_action_projection_create(int device, const float* weight, const float* bias,
                                             void** result, char* error,
                                             std::size_t error_capacity) {
    if (!result || !weight || !bias) {
        Error(error, error_capacity, "Invalid PI0.5 action projection weights");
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
#ifdef PI05_THOR_RUNTIME
        !Cuda(cudaMalloc(&state->workspace, kWorkspaceBytes), error, error_capacity) ||
#endif
        !Alloc(&state->weight, kActions * kWidth, error, error_capacity) ||
        !Alloc(&state->bias, kActions, error, error_capacity) ||
        !Alloc(&state->input_bf16, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->input, kTokens * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kTokens * kActions, error, error_capacity) ||
        !Cuda(cudaMemcpy(state->weight, weight, kActions * kWidth * sizeof(float),
                         cudaMemcpyHostToDevice),
              error, error_capacity) ||
        !Cuda(cudaMemcpy(state->bias, bias, kActions * sizeof(float), cudaMemcpyHostToDevice),
              error, error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_action_projection_run(void* handle, const std::uint16_t* input, float* output,
                                          char* error, std::size_t error_capacity) {
    if (!handle || !input || !output) {
        Error(error, error_capacity, "Invalid PI0.5 action projection input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
#ifdef PI05_THOR_RUNTIME
        !Blas(cublasSetWorkspace(state->blas, state->workspace, kWorkspaceBytes), error,
              error_capacity) ||
#endif
        !Cuda(cudaMemcpyAsync(state->input_bf16, input, kTokens * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 2;
    Convert<<<(kTokens * kWidth + 255) / 256, 256, 0, state->stream>>>(state->input_bf16,
                                                                       state->input);
    constexpr float alpha = 1.0f, beta = 0.0f;
    // Physical row-major W[32,1024], X[10,1024], Y[10,32].
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Blas(cublasSgemm(state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kActions, kTokens, kWidth, &alpha,
                          state->weight, kWidth, state->input, kWidth, &beta, state->output,
                          kActions),
              error, error_capacity))
        return 3;
    AddBias<<<(kTokens * kActions + 255) / 256, 256, 0, state->stream>>>(state->output,
                                                                         state->bias);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kTokens * kActions * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Caller-stream device ABI. The normalized BF16 hidden and FP32 velocity
// stay on the GPU; synchronization is owned by the caller. Reuse of one
// handle must be serialized because the FP32 conversion scratch is shared.
extern "C" int pi05_action_projection_run_device(void* handle, const void* input, void* output,
                                                 void* stream, char* error,
                                                 std::size_t error_capacity) {
    if (!handle || !input || !output) {
        Error(error, error_capacity, "Invalid PI0.5 device projection input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity))
        return 2;
#ifdef PI05_THOR_RUNTIME
    if (!Blas(cublasSetWorkspace(state->blas, state->workspace, kWorkspaceBytes), error,
              error_capacity))
        return 2;
#endif
    Convert<<<(kTokens * kWidth + 255) / 256, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(input), state->input);
    constexpr float alpha = 1.0f, beta = 0.0f;
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Blas(cublasSgemm(state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kActions, kTokens, kWidth, &alpha,
                          state->weight, kWidth, state->input, kWidth, &beta,
                          static_cast<float*>(output), kActions),
              error, error_capacity))
        return 3;
    AddBias<<<(kTokens * kActions + 255) / 256, 256, 0, caller>>>(static_cast<float*>(output),
                                                                  state->bias);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

extern "C" void pi05_action_projection_destroy(void* handle) {
    delete static_cast<State*>(handle);
}
