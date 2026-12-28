// PI0.5's first native suffix stage. This is deliberately independent of the
// DM05 inference graph and is not a complete PI0.5 model implementation.
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int kActionDim = 32;
constexpr int kHorizon = 10;
constexpr int kWidth = 1024;
constexpr double kPi = 3.141592653589793238462643383279502884;

void Error(char* error, size_t capacity, const char* message) {
    if (error && capacity)
        std::snprintf(error, capacity, "%s", message);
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

__global__ void BiasKernel(float* output, const float* bias, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    output[index] += bias[index % kWidth];
}

__global__ void SiluKernel(float* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const float x = output[index];
    output[index] = x / (1.0f + expf(-x));
}

__global__ void AddConditionKernel(float* output, const float* target) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < kWidth)
        output[index] += target[index];
}

// SnapFlow updates every internal action dimension before the LIBERO crop.
// Preserve nonfinite velocities so the policy's finite-output check sees them.
__global__ void SnapflowUpdateKernel(const float* noise, const float* velocity, float* output) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kHorizon * kActionDim)
        return;
    const float v = velocity[index];
    const float clipped = isfinite(v) ? fminf(20.0f, fmaxf(-20.0f, v)) : v;
    output[index] = __fsub_rn(noise[index], clipped);
}

struct Buffers {
    struct LtPlan {
        cublasLtMatmulDesc_t operation = nullptr;
        cublasLtMatrixLayout_t weight = nullptr;
        cublasLtMatrixLayout_t input = nullptr;
        cublasLtMatrixLayout_t output = nullptr;
        cublasLtMatmulAlgo_t algorithm{};
        void Reset() {
            if (operation)
                cublasLtMatmulDescDestroy(operation);
            if (weight)
                cublasLtMatrixLayoutDestroy(weight);
            if (input)
                cublasLtMatrixLayoutDestroy(input);
            if (output)
                cublasLtMatrixLayoutDestroy(output);
            operation = nullptr;
            weight = nullptr;
            input = nullptr;
            output = nullptr;
        }
        ~LtPlan() {
            Reset();
        }
    };
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_workspace = nullptr;
    LtPlan time_in_plan, time_out_plan, target_in_plan, target_out_plan;
    float *action_weight = nullptr, *action_bias = nullptr;
    float *time_in_weight = nullptr, *time_in_bias = nullptr;
    float *time_out_weight = nullptr, *time_out_bias = nullptr;
    float *target_in_weight = nullptr, *target_in_bias = nullptr;
    float *target_out_weight = nullptr, *target_out_bias = nullptr;
    float *noise = nullptr, *time_embedding = nullptr;
    float *action_embedding = nullptr, *time_hidden = nullptr, *condition = nullptr;
    float* target_hidden = nullptr;
    bool has_target = false;
    int device = 0;

    ~Buffers() {
        cudaSetDevice(device);
        time_in_plan.Reset();
        time_out_plan.Reset();
        target_in_plan.Reset();
        target_out_plan.Reset();
        cudaFree(action_weight);
        cudaFree(action_bias);
        cudaFree(time_in_weight);
        cudaFree(time_in_bias);
        cudaFree(time_out_weight);
        cudaFree(time_out_bias);
        cudaFree(target_in_weight);
        cudaFree(target_in_bias);
        cudaFree(target_out_weight);
        cudaFree(target_out_bias);
        cudaFree(noise);
        cudaFree(time_embedding);
        cudaFree(action_embedding);
        cudaFree(time_hidden);
        cudaFree(condition);
        cudaFree(target_hidden);
        cudaFree(lt_workspace);
        if (lt)
            cublasLtDestroy(lt);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

bool Alloc(float** target, size_t count, char* error, size_t capacity) {
    return Cuda(cudaMalloc(target, count * sizeof(float)), error, capacity);
}

bool Upload(float** target, const float* source, size_t count, char* error, size_t capacity) {
    return Alloc(target, count, error, capacity) &&
           Cuda(cudaMemcpy(*target, source, count * sizeof(float), cudaMemcpyHostToDevice), error,
                capacity);
}

bool CreateLtPlan(Buffers* state, const float* bias, Buffers::LtPlan* plan, char* error,
                  size_t capacity) {
    constexpr std::size_t kWorkspaceBytes = 1ULL << 20U;
    if (!Blas(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F),
              error, capacity) ||
        !Blas(cublasLtMatrixLayoutCreate(&plan->weight, CUDA_R_32F, kWidth, kWidth, kWidth), error,
              capacity) ||
        !Blas(cublasLtMatrixLayoutCreate(&plan->input, CUDA_R_32F, kWidth, 1, kWidth), error,
              capacity) ||
        !Blas(cublasLtMatrixLayoutCreate(&plan->output, CUDA_R_32F, kWidth, 1, kWidth), error,
              capacity))
        return false;
    const cublasOperation_t transpose = CUBLAS_OP_T;
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bias_type = CUDA_R_32F;
    if (!Blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                             &transpose, sizeof(transpose)),
              error, capacity) ||
        !Blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                             &epilogue, sizeof(epilogue)),
              error, capacity) ||
        !Blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                             &bias_type, sizeof(bias_type)),
              error, capacity) ||
        !Blas(cublasLtMatmulDescSetAttribute(plan->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                             &bias, sizeof(bias)),
              error, capacity))
        return false;
    cublasLtMatmulPreference_t preference = nullptr;
    if (!Blas(cublasLtMatmulPreferenceCreate(&preference), error, capacity))
        return false;
    bool okay = Blas(
        cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &kWorkspaceBytes, sizeof(kWorkspaceBytes)),
        error, capacity);
    cublasLtMatmulHeuristicResult_t selected{};
    int returned = 0;
    if (okay)
        okay = Blas(cublasLtMatmulAlgoGetHeuristic(state->lt, plan->operation, plan->weight,
                                                   plan->input, plan->output, plan->output,
                                                   preference, 1, &selected, &returned),
                    error, capacity);
    cublasLtMatmulPreferenceDestroy(preference);
    if (!okay)
        return false;
    if (returned != 1 || selected.state != CUBLAS_STATUS_SUCCESS ||
        selected.workspaceSize > kWorkspaceBytes) {
        Error(error, capacity, "No PI0.5 FP32 fused-bias cuBLASLt algorithm");
        return false;
    }
    plan->algorithm = selected.algo;
    return true;
}

bool LinearLt(Buffers* state, const Buffers::LtPlan& plan, const float* x, const float* weight,
              float* output, cudaStream_t stream, char* error, size_t capacity) {
    constexpr float kAlpha = 1.0f, kBeta = 0.0f;
    constexpr std::size_t kWorkspaceBytes = 1ULL << 20U;
    return Blas(cublasLtMatmul(state->lt, plan.operation, &kAlpha, weight, plan.weight, x,
                               plan.input, &kBeta, output, plan.output, output, plan.output,
                               &plan.algorithm, state->lt_workspace, kWorkspaceBytes, stream),
                error, capacity);
}

// Row-major X[m,k] @ W[n,k]^T -> Y[m,n]. cuBLAS sees Y as column-major[n,m].
bool Linear(Buffers* state, const float* x, const float* w, float* output, int rows, int input_dim,
            char* error, size_t capacity) {
    constexpr float kAlpha = 1.0f, kBeta = 0.0f;
    return Blas(cublasSgemm(state->blas, CUBLAS_OP_T, CUBLAS_OP_N, kWidth, rows, input_dim, &kAlpha,
                            w, input_dim, x, input_dim, &kBeta, output, kWidth),
                error, capacity);
}

// The pinned openpi PyTorch reference builds its period/frequency vector in
// float64, evaluates sin/cos in float64, then casts the embedding to float32.
std::vector<float> TimeEmbedding(float time) {
    std::vector<float> output(kWidth);
    for (int index = 0; index < kWidth / 2; ++index) {
        const double fraction = static_cast<double>(index) / static_cast<double>(kWidth / 2 - 1);
        const double period = 0.004 * std::pow(1000.0, fraction);
        const double phase = (2.0 * kPi / period) * static_cast<double>(time);
        output[index] = static_cast<float>(std::sin(phase));
        output[index + kWidth / 2] = static_cast<float>(std::cos(phase));
    }
    return output;
}
} // namespace

extern "C" int pi05_conditioning_create(int device, const float* action_weight,
                                        const float* action_bias, const float* time_in_weight,
                                        const float* time_in_bias, const float* time_out_weight,
                                        const float* time_out_bias, void** result, char* error,
                                        size_t error_capacity) {
    if (!result || !action_weight || !action_bias || !time_in_weight || !time_in_bias ||
        !time_out_weight || !time_out_bias) {
        Error(error, error_capacity, "PI0.5 conditioning requires six weights");
        return 1;
    }
    *result = nullptr;
    if (!Cuda(cudaSetDevice(device), error, error_capacity))
        return 2;
    auto state = std::make_unique<Buffers>();
    state->device = device;
    if (!Cuda(cudaStreamCreate(&state->stream), error, error_capacity) ||
        !Blas(cublasCreate(&state->blas), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity) ||
        !Blas(cublasSetMathMode(state->blas, CUBLAS_DEFAULT_MATH), error, error_capacity) ||
        !Blas(cublasLtCreate(&state->lt), error, error_capacity) ||
        !Cuda(cudaMalloc(&state->lt_workspace, 1ULL << 20U), error, error_capacity) ||
        !Upload(&state->action_weight, action_weight, kWidth * kActionDim, error, error_capacity) ||
        !Upload(&state->action_bias, action_bias, kWidth, error, error_capacity) ||
        !Upload(&state->time_in_weight, time_in_weight, kWidth * kWidth, error, error_capacity) ||
        !Upload(&state->time_in_bias, time_in_bias, kWidth, error, error_capacity) ||
        !Upload(&state->time_out_weight, time_out_weight, kWidth * kWidth, error, error_capacity) ||
        !Upload(&state->time_out_bias, time_out_bias, kWidth, error, error_capacity) ||
        !Alloc(&state->noise, kHorizon * kActionDim, error, error_capacity) ||
        !Alloc(&state->time_embedding, kWidth, error, error_capacity) ||
        !Alloc(&state->action_embedding, kHorizon * kWidth, error, error_capacity) ||
        !Alloc(&state->time_hidden, kWidth, error, error_capacity) ||
        !Alloc(&state->condition, kWidth, error, error_capacity) ||
        !CreateLtPlan(state.get(), state->time_in_bias, &state->time_in_plan, error,
                      error_capacity) ||
        !CreateLtPlan(state.get(), state->time_out_bias, &state->time_out_plan, error,
                      error_capacity))
        return 3;
    *result = state.release();
    return 0;
}

extern "C" int pi05_conditioning_create_with_target(
    int device, const float* action_weight, const float* action_bias, const float* time_in_weight,
    const float* time_in_bias, const float* time_out_weight, const float* time_out_bias,
    const float* target_in_weight, const float* target_in_bias, const float* target_out_weight,
    const float* target_out_bias, void** result, char* error, size_t error_capacity) {
    if (!result) {
        Error(error, error_capacity, "Invalid PI0.5 target conditioning output");
        return 1;
    }
    *result = nullptr;
    if (!target_in_weight || !target_in_bias || !target_out_weight || !target_out_bias) {
        Error(error, error_capacity, "PI0.5 target conditioning requires four weights");
        return 1;
    }
    void* raw = nullptr;
    const int status =
        pi05_conditioning_create(device, action_weight, action_bias, time_in_weight, time_in_bias,
                                 time_out_weight, time_out_bias, &raw, error, error_capacity);
    if (status)
        return status;
    auto state = std::unique_ptr<Buffers>(static_cast<Buffers*>(raw));
    if (!Upload(&state->target_in_weight, target_in_weight, kWidth * kWidth, error,
                error_capacity) ||
        !Upload(&state->target_in_bias, target_in_bias, kWidth, error, error_capacity) ||
        !Upload(&state->target_out_weight, target_out_weight, kWidth * kWidth, error,
                error_capacity) ||
        !Upload(&state->target_out_bias, target_out_bias, kWidth, error, error_capacity) ||
        !Alloc(&state->target_hidden, kWidth, error, error_capacity) ||
        !CreateLtPlan(state.get(), state->target_in_bias, &state->target_in_plan, error,
                      error_capacity) ||
        !CreateLtPlan(state.get(), state->target_out_bias, &state->target_out_plan, error,
                      error_capacity))
        return 3;
    state->has_target = true;
    *result = state.release();
    return 0;
}

extern "C" int pi05_conditioning_run(void* handle, const float* noise, float time,
                                     float* time_embedding, float* action_embedding,
                                     float* time_in_preact, float* time_hidden,
                                     float* time_out_preact, float* condition, char* error,
                                     size_t error_capacity) {
    if (!handle || !noise || !time_embedding || !action_embedding || !time_in_preact ||
        !time_hidden || !time_out_preact || !condition || !std::isfinite(time)) {
        Error(error, error_capacity, "Invalid PI0.5 conditioning input");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, state->stream), error, error_capacity))
        return 2;
    const std::vector<float> time_input = TimeEmbedding(time);
    std::memcpy(time_embedding, time_input.data(), kWidth * sizeof(float));
    if (!Cuda(cudaMemcpyAsync(state->noise, noise, kHorizon * kActionDim * sizeof(float),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(state->time_embedding, time_input.data(), kWidth * sizeof(float),
                              cudaMemcpyHostToDevice, state->stream),
              error, error_capacity) ||
        !Linear(state, state->noise, state->action_weight, state->action_embedding, kHorizon,
                kActionDim, error, error_capacity) ||
        !LinearLt(state, state->time_in_plan, state->time_embedding, state->time_in_weight,
                  state->time_hidden, state->stream, error, error_capacity))
        return 3;
    BiasKernel<<<(kHorizon * kWidth + 255) / 256, 256, 0, state->stream>>>(
        state->action_embedding, state->action_bias, kHorizon * kWidth);
    if (!Cuda(cudaMemcpyAsync(time_in_preact, state->time_hidden, kWidth * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity))
        return 4;
    SiluKernel<<<4, 256, 0, state->stream>>>(state->time_hidden, kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !LinearLt(state, state->time_out_plan, state->time_hidden, state->time_out_weight,
                  state->condition, state->stream, error, error_capacity))
        return 4;
    if (!Cuda(cudaMemcpyAsync(time_out_preact, state->condition, kWidth * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity))
        return 5;
    SiluKernel<<<4, 256, 0, state->stream>>>(state->condition, kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(action_embedding, state->action_embedding,
                              kHorizon * kWidth * sizeof(float), cudaMemcpyDeviceToHost,
                              state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(time_hidden, state->time_hidden, kWidth * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaMemcpyAsync(condition, state->condition, kWidth * sizeof(float),
                              cudaMemcpyDeviceToHost, state->stream),
              error, error_capacity) ||
        !Cuda(cudaStreamSynchronize(state->stream), error, error_capacity))
        return 5;
    return 0;
}

// Generate exactly the same FP32 table as the host path. A caller can upload
// ten fixed time embeddings before graph capture without changing the time
// arithmetic used by the validated conditioning stage.
extern "C" int pi05_conditioning_time_embedding(float time, float* output, char* error,
                                                size_t error_capacity) {
    if (!output || !std::isfinite(time)) {
        Error(error, error_capacity, "Invalid PI0.5 time embedding input");
        return 1;
    }
    const std::vector<float> values = TimeEmbedding(time);
    std::memcpy(output, values.data(), kWidth * sizeof(float));
    return 0;
}

// Compute the fixed-timestep half of conditioning. The caller owns the output
// and may retain it read-only across graph captures and replays.
extern "C" int pi05_conditioning_prepare_device(void* handle, const void* time_embedding,
                                                void* condition, void* stream, char* error,
                                                size_t error_capacity) {
    if (!handle || !time_embedding || !condition) {
        Error(error, error_capacity, "Invalid PI0.5 device conditioning preparation input");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !LinearLt(state, state->time_in_plan, static_cast<const float*>(time_embedding),
                  state->time_in_weight, state->time_hidden, caller, error, error_capacity))
        return 2;
    SiluKernel<<<4, 256, 0, caller>>>(state->time_hidden, kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !LinearLt(state, state->time_out_plan, state->time_hidden, state->time_out_weight,
                  static_cast<float*>(condition), caller, error, error_capacity))
        return 3;
    SiluKernel<<<4, 256, 0, caller>>>(static_cast<float*>(condition), kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 4;
    return 0;
}

// TargetTimeMLP is out_proj(silu(in_proj(x))) with no final SiLU. Keeping this
// separate from current-time conditioning preserves the Python operation and
// FP32 addition boundary.
extern "C" int pi05_conditioning_prepare_target_device(void* handle, const void* time_embedding,
                                                       void* condition, void* stream, char* error,
                                                       size_t error_capacity) {
    if (!handle || !time_embedding || !condition) {
        Error(error, error_capacity, "Invalid PI0.5 target conditioning input");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    if (!state->has_target) {
        Error(error, error_capacity, "PI0.5 target conditioning is not configured");
        return 1;
    }
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !LinearLt(state, state->target_in_plan, static_cast<const float*>(time_embedding),
                  state->target_in_weight, state->target_hidden, caller, error, error_capacity))
        return 2;
    SiluKernel<<<4, 256, 0, caller>>>(state->target_hidden, kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity) ||
        !LinearLt(state, state->target_out_plan, state->target_hidden, state->target_out_weight,
                  static_cast<float*>(condition), caller, error, error_capacity))
        return 3;
    return 0;
}

extern "C" int pi05_conditioning_add_target_device(void* handle, void* condition,
                                                   const void* target, void* stream, char* error,
                                                   size_t error_capacity) {
    if (!handle || !condition || !target) {
        Error(error, error_capacity, "Invalid PI0.5 target conditioning addition");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    AddConditionKernel<<<4, 256, 0, caller>>>(static_cast<float*>(condition),
                                              static_cast<const float*>(target));
    return Cuda(cudaGetLastError(), error, error_capacity) ? 0 : 3;
}

// Project the changing action input. This is the dynamic half of conditioning;
// it intentionally retains the original FP32 SGEMM and separate bias kernel.
extern "C" int pi05_conditioning_apply_device(void* handle, const void* noise,
                                              void* action_embedding, void* stream, char* error,
                                              size_t error_capacity) {
    if (!handle || !noise || !action_embedding) {
        Error(error, error_capacity, "Invalid PI0.5 device conditioning application input");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    cudaStream_t caller = static_cast<cudaStream_t>(stream);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity) ||
        !Blas(cublasSetStream(state->blas, caller), error, error_capacity) ||
        !Linear(state, static_cast<const float*>(noise), state->action_weight,
                static_cast<float*>(action_embedding), kHorizon, kActionDim, error, error_capacity))
        return 2;
    BiasKernel<<<(kHorizon * kWidth + 255) / 256, 256, 0, caller>>>(
        static_cast<float*>(action_embedding), state->action_bias, kHorizon * kWidth);
    if (!Cuda(cudaGetLastError(), error, error_capacity))
        return 3;
    return 0;
}

// The uncached path composes the same action and time projections used by
// Graph execution. Both projections retain their FP32 arithmetic boundaries.
extern "C" int pi05_conditioning_run_device(void* handle, const void* noise,
                                            const void* time_embedding, void* action_embedding,
                                            void* condition, void* stream, char* error,
                                            size_t error_capacity) {
    if (!handle || !noise || !time_embedding || !action_embedding || !condition) {
        Error(error, error_capacity, "Invalid PI0.5 device conditioning input");
        return 1;
    }
    const int status = pi05_conditioning_apply_device(handle, noise, action_embedding, stream,
                                                      error, error_capacity);
    if (status)
        return status;
    return pi05_conditioning_prepare_device(handle, time_embedding, condition, stream, error,
                                            error_capacity);
}

extern "C" void pi05_conditioning_destroy(void* handle) {
    delete static_cast<Buffers*>(handle);
}

extern "C" int pi05_snapflow_update_device(void* handle, const void* noise, const void* velocity,
                                           void* output, void* stream, char* error,
                                           size_t error_capacity) {
    if (!handle || !noise || !velocity || !output) {
        Error(error, error_capacity, "Invalid PI0.5 SnapFlow update input");
        return 1;
    }
    auto* state = static_cast<Buffers*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, error_capacity))
        return 2;
    SnapflowUpdateKernel<<<2, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(noise), static_cast<const float*>(velocity),
        static_cast<float*>(output));
    return Cuda(cudaGetLastError(), error, error_capacity) ? 0 : 3;
}

#ifdef PI05_THOR_RUNTIME
namespace {
struct PolicyGraph {
    int device;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~PolicyGraph() {
        cudaSetDevice(device);
        if (executable)
            cudaGraphExecDestroy(executable);
        if (graph)
            cudaGraphDestroy(graph);
    }
};

void GraphDescription(cudaGraph_t graph, char* description, size_t capacity) {
    size_t count = 0;
    auto status = cudaGraphGetNodes(graph, nullptr, &count);
    if (status != cudaSuccess) {
        std::snprintf(description, capacity, "nodes unavailable: %s", cudaGetErrorString(status));
        return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    status = cudaGraphGetNodes(graph, nodes.data(), &count);
    if (status != cudaSuccess) {
        std::snprintf(description, capacity, "nodes unavailable: %s", cudaGetErrorString(status));
        return;
    }
    size_t allocations = 0, frees = 0, children = 0, kernels = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess)
            continue;
        allocations += type == cudaGraphNodeTypeMemAlloc;
        frees += type == cudaGraphNodeTypeMemFree;
        children += type == cudaGraphNodeTypeGraph;
        kernels += type == cudaGraphNodeTypeKernel;
    }
    std::snprintf(description, capacity,
                  "nodes=%zu kernels=%zu allocations=%zu frees=%zu children=%zu", count, kernels,
                  allocations, frees, children);
}

bool GraphStatus(cudaError_t status, const char* stage, cudaGraph_t graph, char* error,
                 size_t capacity) {
    if (status == cudaSuccess)
        return true;
    char description[256] = "";
    if (graph)
        GraphDescription(graph, description, sizeof(description));
    if (error && capacity)
        std::snprintf(error, capacity, "%s: %s (%s)", stage, cudaGetErrorString(status),
                      description);
    return false;
}
} // namespace

extern "C" int pi05_policy_graph_create(void* conditioning, void* prefix, void* transfer,
                                        void* expert, void** result, char* error, size_t capacity) {
    if (!conditioning || !prefix || !expert || !result)
        return 1;
    *result = nullptr;
    auto state = std::make_unique<PolicyGraph>();
    state->device = static_cast<Buffers*>(conditioning)->device;
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !Cuda(cudaGraphCreate(&state->graph, 0), error, capacity))
        return 2;
    cudaGraphNode_t nodes[3];
    if (!GraphStatus(cudaGraphAddChildGraphNode(&nodes[0], state->graph, nullptr, 0,
                                                static_cast<cudaGraph_t>(prefix)),
                     "add Prefix child", static_cast<cudaGraph_t>(prefix), error, capacity))
        return 3;
    auto* dependency = &nodes[0];
    if (transfer) {
        if (!GraphStatus(cudaGraphAddChildGraphNode(&nodes[1], state->graph, dependency, 1,
                                                    static_cast<cudaGraph_t>(transfer)),
                         "add KV transfer child", static_cast<cudaGraph_t>(transfer), error,
                         capacity))
            return 4;
        dependency = &nodes[1];
    }
    if (!GraphStatus(cudaGraphAddChildGraphNode(&nodes[2], state->graph, dependency, 1,
                                                static_cast<cudaGraph_t>(expert)),
                     "add Expert child", static_cast<cudaGraph_t>(expert), error, capacity))
        return 5;
    if (!GraphStatus(cudaGraphInstantiate(&state->executable, state->graph, 0),
                     "instantiate policy", state->graph, error, capacity))
        return 6;
    *result = state.release();
    return 0;
}

extern "C" int pi05_policy_graph_run(void* handle, void* stream, char* error, size_t capacity) {
    if (!handle)
        return 1;
    auto* state = static_cast<PolicyGraph*>(handle);
    if (!Cuda(cudaSetDevice(state->device), error, capacity) ||
        !Cuda(cudaGraphLaunch(state->executable, static_cast<cudaStream_t>(stream)), error,
              capacity))
        return 2;
    return 0;
}

extern "C" void pi05_policy_graph_destroy(void* handle) {
    delete static_cast<PolicyGraph*>(handle);
}
#endif
