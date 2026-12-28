#include "dexinf/cuda/scaled_gemm.h"

#include <cublas_v2.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

namespace dexinf::cuda {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

[[maybe_unused]] bool Check(cublasStatus_t status, const char* operation, std::string* error) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    SetError(error, std::string("scaled GEMM cuBLASLt ") + operation + ": " +
                        cublasGetStatusString(status));
    return false;
}

template <typename T>
bool Attr(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t key, T value,
          const char* operation, std::string* error) {
    return Check(cublasLtMatmulDescSetAttribute(desc, key, &value, sizeof(value)), operation,
                 error);
}

class Preference {
  public:
    Preference() = default;
    ~Preference() {
        if (value_ != nullptr) {
            cublasLtMatmulPreferenceDestroy(value_);
        }
    }
    Preference(const Preference&) = delete;
    Preference& operator=(const Preference&) = delete;
    cublasLtMatmulPreference_t* out() {
        return &value_;
    }
    cublasLtMatmulPreference_t get() const {
        return value_;
    }

  private:
    cublasLtMatmulPreference_t value_ = nullptr;
};

} // namespace

bool ResolveScaledGemm(const ScaledGemmShape& shape, const ScaledGemmOptions& options,
                       ScaledGemmDescriptor* descriptor, std::string* error) {
#if DEXINF_CUDA_SCALED_GEMM_AVAILABLE
    if (descriptor == nullptr) {
        SetError(error, "scaled GEMM descriptor output is null");
        return false;
    }
    if (shape.rows <= 0 || shape.columns <= 0 || shape.inner <= 0) {
        SetError(error, "scaled GEMM dimensions must be positive");
        return false;
    }
    if (options.heuristic_index < 0 ||
        options.heuristic_index > ScaledGemmOptions::kMaxHeuristicIndex) {
        SetError(error, "scaled GEMM heuristic index must be in [0, 32)");
        return false;
    }
    ScaledGemmDescriptor resolved;
    switch (options.format) {
    case ScaledGemmFormat::kFp8E4M3TensorScale:
        resolved.operand_type = CUDA_R_8F_E4M3;
        resolved.scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        break;
    case ScaledGemmFormat::kNvfp4E2M1Block16Scale:
        resolved.operand_type = CUDA_R_4F_E2M1;
        resolved.scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        break;
    default:
        SetError(error, "unknown scaled GEMM operand format");
        return false;
    }
    switch (options.output) {
    case ScaledGemmOutput::kBf16:
        resolved.output_type = CUDA_R_16BF;
        break;
    case ScaledGemmOutput::kFp16:
        resolved.output_type = CUDA_R_16F;
        break;
    default:
        SetError(error, "unknown scaled GEMM output type");
        return false;
    }
    switch (options.scalars) {
    case ScaledGemmScalars::kHostAlphaZeroBeta:
        if (!std::isfinite(options.host_alpha)) {
            SetError(error, "scaled GEMM host alpha must be finite");
            return false;
        }
        resolved.device_pointer_mode = false;
        break;
    case ScaledGemmScalars::kDeviceAlphaBeta:
        if (options.host_alpha != 1.0F) {
            SetError(error, "scaled GEMM host alpha is unused with device alpha/beta");
            return false;
        }
        resolved.device_pointer_mode = true;
        break;
    default:
        SetError(error, "unknown scaled GEMM alpha/beta mode");
        return false;
    }
    resolved.requested_algorithms = options.heuristic_index + 1;
    resolved.selected_algorithm = options.heuristic_index;
    *descriptor = resolved;
    return true;
#else
    static_cast<void>(shape);
    static_cast<void>(options);
    static_cast<void>(descriptor);
    SetError(error, "scaled GEMM requires cuBLASLt 12.8 or newer");
    return false;
#endif
}

std::unique_ptr<ScaledGemmPlan> ScaledGemmPlan::Create(CublasLtHandle& handle,
                                                       const ScaledGemmShape& shape,
                                                       const ScaledGemmBindings& bindings,
                                                       const ScaledGemmOptions& options,
                                                       std::string* error) {
    ScaledGemmDescriptor resolved;
    if (!ResolveScaledGemm(shape, options, &resolved, error)) {
        return nullptr;
    }
#if DEXINF_CUDA_SCALED_GEMM_AVAILABLE
    if (bindings.input_scale == nullptr || bindings.weight_scale == nullptr) {
        SetError(error, "scaled GEMM requires input and weight scale pointers");
        return nullptr;
    }
    if (resolved.device_pointer_mode != (bindings.device_alpha_beta != nullptr)) {
        SetError(error, resolved.device_pointer_mode
                            ? "device alpha/beta mode requires device_alpha_beta"
                            : "device_alpha_beta requires device alpha/beta mode");
        return nullptr;
    }
    if (!handle.CheckCurrentDevice(error)) {
        return nullptr;
    }
    auto plan = std::unique_ptr<ScaledGemmPlan>(new ScaledGemmPlan(handle));
    plan->descriptor_ = resolved;
    plan->alpha_ = options.host_alpha;
    plan->device_alpha_beta_ = bindings.device_alpha_beta;
    if (!Check(cublasLtMatmulDescCreate(&plan->operation_, CUBLAS_COMPUTE_32F, CUDA_R_32F),
               "create matmul descriptor", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T, "set TRANSA", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N, "set TRANSB", error)) {
        return nullptr;
    }
    if (resolved.device_pointer_mode &&
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE,
              "set device alpha/beta", error)) {
        return nullptr;
    }
    if (!Attr(plan->operation_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, bindings.weight_scale,
              "set weight scale pointer", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, bindings.input_scale,
              "set input scale pointer", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_FAST_ACCUM, static_cast<std::int8_t>(0),
              "disable fast accumulation", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, resolved.scale_mode,
              "set weight scale mode", error) ||
        !Attr(plan->operation_, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, resolved.scale_mode,
              "set input scale mode", error) ||
        !Check(cublasLtMatrixLayoutCreate(&plan->weight_, resolved.operand_type, shape.inner,
                                          shape.columns, shape.inner),
               "create weight layout", error) ||
        !Check(cublasLtMatrixLayoutCreate(&plan->input_, resolved.operand_type, shape.inner,
                                          shape.rows, shape.inner),
               "create input layout", error) ||
        !Check(cublasLtMatrixLayoutCreate(&plan->output_, resolved.output_type, shape.columns,
                                          shape.rows, shape.columns),
               "create output layout", error)) {
        return nullptr;
    }
    Preference preference;
    const std::size_t workspace = handle.workspace_bytes();
    if (!Check(cublasLtMatmulPreferenceCreate(preference.out()), "create matmul preference",
               error) ||
        !Check(cublasLtMatmulPreferenceSetAttribute(preference.get(),
                                                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspace, sizeof(workspace)),
               "set maximum workspace size", error)) {
        return nullptr;
    }
    std::array<cublasLtMatmulHeuristicResult_t, ScaledGemmOptions::kMaxHeuristicIndex + 1>
        results{};
    int count = 0;
    if (!Check(cublasLtMatmulAlgoGetHeuristic(handle.handle(), plan->operation_, plan->weight_,
                                              plan->input_, plan->output_, plan->output_,
                                              preference.get(), resolved.requested_algorithms,
                                              results.data(), &count),
               "query matmul algorithm", error)) {
        return nullptr;
    }
    if (count <= resolved.selected_algorithm) {
        SetError(error, "scaled GEMM requested heuristic is unavailable");
        return nullptr;
    }
    const auto& result = results[resolved.selected_algorithm];
    if (!Check(result.state, "validate matmul algorithm", error)) {
        return nullptr;
    }
    plan->algorithm_ = result.algo;
    return plan;
#else
    static_cast<void>(handle);
    static_cast<void>(bindings);
    return nullptr;
#endif
}

ScaledGemmPlan::~ScaledGemmPlan() {
    if (operation_ != nullptr)
        cublasLtMatmulDescDestroy(operation_);
    if (weight_ != nullptr)
        cublasLtMatrixLayoutDestroy(weight_);
    if (input_ != nullptr)
        cublasLtMatrixLayoutDestroy(input_);
    if (output_ != nullptr)
        cublasLtMatrixLayoutDestroy(output_);
}

bool ScaledGemmPlan::Run(const void* input, const void* weight, void* output, cudaStream_t stream,
                         std::string* error) const {
    if (input == nullptr || weight == nullptr || output == nullptr) {
        SetError(error, "scaled GEMM requires input, weight and output buffers");
        return false;
    }
    // Descriptors, algorithm and workspace belong to the handle's context.
    if (!handle_.CheckCurrentDevice(error)) {
        return false;
    }
    constexpr float kZeroBeta = 0.0F;
    const float* alpha = descriptor_.device_pointer_mode ? device_alpha_beta_ : &alpha_;
    const float* beta = descriptor_.device_pointer_mode ? device_alpha_beta_ + 1 : &kZeroBeta;
    return Check(cublasLtMatmul(handle_.handle(), operation_, alpha, weight, weight_, input, input_,
                                beta, output, output_, output, output_, &algorithm_,
                                handle_.workspace(), handle_.workspace_bytes(), stream),
                 "launch scaled GEMM", error);
}

} // namespace dexinf::cuda
