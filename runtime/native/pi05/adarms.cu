// PI0.5 action-expert adaptive RMSNorm stage, independent of DM05's
// shape-triggered SnapFlow cuBLASLt algorithm choice.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
constexpr int kWidth = 1024;
constexpr int kModulation = 3 * kWidth;
constexpr int kHorizon = 10;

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

__global__ void AddBias(float* modulation, const float* bias) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < kModulation)
        modulation[index] += bias[index];
}

__global__ void Normalize(const __nv_bfloat16* x, const float* modulation, float epsilon,
                          __nv_bfloat16* output, __nv_bfloat16* gate) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ float partial[256];
    float sum = 0.0f;
    for (int index = lane; index < kWidth; index += blockDim.x) {
        const float value = __bfloat162float(x[row * kWidth + index]);
        sum += value * value;
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (lane < offset)
            partial[lane] += partial[lane + offset];
        __syncthreads();
    }
    const float inverse = rsqrtf(partial[0] / static_cast<float>(kWidth) + epsilon);
    for (int index = lane; index < kWidth; index += blockDim.x) {
        const float value = __bfloat162float(x[row * kWidth + index]);
        // The official PyTorch path materializes each FP32 operation before the
        // BF16 cast. Prevent nvcc from folding the affine multiply/add into FMA.
        const float normalized = __fmul_rn(value, inverse);
        const float scale = __fadd_rn(1.0f, modulation[index]);
        const float affine = __fmul_rn(normalized, scale);
        const float scaled = __fadd_rn(affine, modulation[kWidth + index]);
        output[row * kWidth + index] = __float2bfloat16_rn(scaled);
        if (row == 0)
            gate[index] = __float2bfloat16_rn(modulation[2 * kWidth + index]);
    }
}

struct State {
    int device = 0;
    float epsilon = 0.0f;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float *weight = nullptr, *bias = nullptr, *condition = nullptr;
    float* modulation = nullptr;
    __nv_bfloat16 *input = nullptr, *output = nullptr, *gate = nullptr;
    ~State() {
        cudaSetDevice(device);
        cudaFree(weight);
        cudaFree(bias);
        cudaFree(condition);
        cudaFree(modulation);
        cudaFree(input);
        cudaFree(output);
        cudaFree(gate);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

template <typename T> bool Alloc(T** output, size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(output, count * sizeof(T)), error, capacity);
}

bool Upload(float** output, const float* input, size_t count, char* error, size_t capacity) {
    return Alloc(output, count, error, capacity) &&
           Cuda(cudaMemcpy(*output, input, count * sizeof(float), cudaMemcpyHostToDevice), error,
                capacity);
}
} // namespace

extern "C" int pi05_adarms_create(int device, const float* weight, const float* bias, float epsilon,
                                  void** result, char* error, size_t error_capacity) {
    if (!result || !weight || !bias || !std::isfinite(epsilon) || epsilon <= 0.0f) {
        Error(error, error_capacity, "Invalid PI0.5 AdaRMS configuration");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<State>();
    state->device = device;
    state->epsilon = epsilon;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Blas(cublasCreate(&state->blas), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity) ||
        !Upload(&state->weight, weight, kModulation * kWidth, error, error_capacity) ||
        !Upload(&state->bias, bias, kModulation, error, error_capacity) ||
        !Alloc(&state->condition, kWidth, error, error_capacity) ||
        !Alloc(&state->modulation, kModulation, error, error_capacity) ||
        !Alloc(&state->input, kHorizon * kWidth, error, error_capacity) ||
        !Alloc(&state->output, kHorizon * kWidth, error, error_capacity) ||
        !Alloc(&state->gate, kWidth, error, error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_adarms_run(void* handle, const std::uint16_t* input, const float* condition,
                               float* modulation, std::uint16_t* output, std::uint16_t* gate,
                               char* error, size_t error_capacity) {
    if (!handle || !input || !condition || !modulation || !output || !gate) {
        Error(error, error_capacity, "Invalid PI0.5 AdaRMS input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->input, input, kHorizon * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->condition, condition, kWidth * sizeof(float),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity))
        return 2;
    constexpr float kAlpha = 1.0f, kBeta = 0.0f;
    // W[3072,1024] row-major becomes [1024,3072] column-major. C is [3072,1].
    if (!Blas(cublasSgemm(state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kModulation, 1, kWidth, &kAlpha,
                          state->weight, kWidth, state->condition, kWidth, &kBeta,
                          state->modulation, kModulation),
              error, error_capacity))
        return 3;
    AddBias<<<(kModulation + 255) / 256, 256, 0, state->stream>>>(state->modulation, state->bias);
    Normalize<<<kHorizon, 256, 0, state->stream>>>(state->input, state->modulation, state->epsilon,
                                                   state->output, state->gate);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(modulation, state->modulation, kModulation * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(output, state->output, kHorizon * kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(gate, state->gate, kWidth * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 4;
    return 0;
}

// Materialize the condition-dependent FP32 affine and gate vector once. The
// uncached device path uses this same preparation.
extern "C" int pi05_adarms_prepare_device(void* handle, const void* condition, void* modulation,
                                          void* stream, char* error, size_t error_capacity) {
    if (!handle || !condition || !modulation) {
        Error(error, error_capacity, "Invalid PI0.5 device AdaRMS preparation input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity))
        return 2;
    constexpr float kAlpha = 1.0f, kBeta = 0.0f;
    if (!Blas(cublasSgemm(state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kModulation, 1, kWidth, &kAlpha,
                          state->weight, kWidth, static_cast<const float*>(condition), kWidth,
                          &kBeta, static_cast<float*>(modulation), kModulation),
              error, error_capacity))
        return 3;
    AddBias<<<(kModulation + 255) / 256, 256, 0, caller>>>(static_cast<float*>(modulation),
                                                           state->bias);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

// Apply RMS normalization and the cached affine/gate vector. Modulation is
// read-only and can therefore be shared by warmup, capture, and graph replay.
extern "C" int pi05_adarms_apply_device(void* handle, const void* input, const void* modulation,
                                        void* output, void* gate, void* stream, char* error,
                                        size_t error_capacity) {
    if (!handle || !input || !modulation || !output || !gate) {
        Error(error, error_capacity, "Invalid PI0.5 device AdaRMS application input");
        return 1;
    }
    auto* state = static_cast<State*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    Normalize<<<kHorizon, 256, 0, caller>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<const float*>(modulation),
        state->epsilon, static_cast<__nv_bfloat16*>(output), static_cast<__nv_bfloat16*>(gate));
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 3;
    return 0;
}

// Compose the same preparation/application used by the cached Graph path.
extern "C" int pi05_adarms_run_device(void* handle, const void* input, const void* condition,
                                      void* modulation, void* output, void* gate, void* stream,
                                      char* error, size_t error_capacity) {
    if (!handle || !input || !condition || !modulation || !output || !gate) {
        Error(error, error_capacity, "Invalid PI0.5 device AdaRMS input");
        return 1;
    }
    int status =
        pi05_adarms_prepare_device(handle, condition, modulation, stream, error, error_capacity);
    if (status)
        return status;
    status = pi05_adarms_apply_device(handle, input, modulation, output, gate, stream, error,
                                      error_capacity);
    return status == 3 ? 5 : status;
}

extern "C" void pi05_adarms_destroy(void* handle) {
    delete static_cast<State*>(handle);
}
