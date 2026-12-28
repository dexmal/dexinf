#ifndef DEXINF_CUDA_SCALED_GEMM_H_
#define DEXINF_CUDA_SCALED_GEMM_H_

#include "dexinf/cuda/cublaslt_handle.h"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>

// Block-scaled operands (NVFP4, per-matrix scale modes) need cuBLASLt 12.8.
// Older toolkits still compile this primitive, but Create fails closed.
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
#define DEXINF_CUDA_SCALED_GEMM_AVAILABLE 1
#else
#define DEXINF_CUDA_SCALED_GEMM_AVAILABLE 0
#endif

namespace dexinf::cuda {

// Encoding of both operands; weight and input use the same format.
enum class ScaledGemmFormat {
    // FP8 E4M3 operands, one FP32 scale per tensor.
    kFp8E4M3TensorScale,
    // NVFP4 E2M1 operands, one UE4M3 scale per 16-element block.
    kNvfp4E2M1Block16Scale,
};

enum class ScaledGemmOutput { kBf16, kFp16 };

// Where alpha and beta are read when the matmul executes.
enum class ScaledGemmScalars {
    // alpha = options.host_alpha (copied at Create), beta = 0: output = alpha*AB.
    kHostAlphaZeroBeta,
    // bindings.device_alpha_beta = device float[2] {alpha, beta}, read on every
    // launch/graph replay: output = alpha*AB + beta*output (in place).
    kDeviceAlphaBeta,
};

// Row-major problem: output[rows, columns] = input[rows, inner] *
// weight[columns, inner]^T (cuBLASLt column-major: D = W^T X).
struct ScaledGemmShape {
    int rows = 0;
    int columns = 0;
    int inner = 0;
};

// Model-neutral execution policy. Calibration, scale values, quantized weight
// layout, shapes and heuristic ranks are chosen by the model recipe.
struct ScaledGemmOptions {
    static constexpr int kMaxHeuristicIndex = 31;

    ScaledGemmFormat format = ScaledGemmFormat::kFp8E4M3TensorScale;
    ScaledGemmOutput output = ScaledGemmOutput::kBf16;
    ScaledGemmScalars scalars = ScaledGemmScalars::kHostAlphaZeroBeta;
    // Only for kHostAlphaZeroBeta; must stay 1.0F for kDeviceAlphaBeta.
    float host_alpha = 1.0F;
    // Rank in cuBLASLt's heuristic list: requests heuristic_index + 1 results
    // and uses result[heuristic_index]. 0 is cuBLASLt's first choice.
    int heuristic_index = 0;
};

// Device addresses fixed into the plan at Create. The model owns them; they
// must stay valid at the same address for the plan and any graph capturing it.
struct ScaledGemmBindings {
    const void* input_scale = nullptr;
    const void* weight_scale = nullptr;
    const float* device_alpha_beta = nullptr; // kDeviceAlphaBeta only
};

// The complete cuBLASLt configuration implied by options; CPU-only.
struct ScaledGemmDescriptor {
    cudaDataType_t operand_type{};
    cudaDataType_t output_type{};
    std::int32_t scale_mode = 0; // cublasLtMatmulMatrixScale_t, A and B
    bool device_pointer_mode = false;
    int requested_algorithms = 0;
    int selected_algorithm = 0;
};

bool ResolveScaledGemm(const ScaledGemmShape& shape, const ScaledGemmOptions& options,
                       ScaledGemmDescriptor* descriptor, std::string* error);

// FP32-compute, fast-accumulation-off, TN scaled GEMM with C aliased to D.
// Descriptors, scales, alpha/beta source and workspace are fixed at Create, so
// Run may be captured into a CUDA graph. Run must be issued with the handle's
// device current, serialized on one stream per handle workspace.
class ScaledGemmPlan {
  public:
    static std::unique_ptr<ScaledGemmPlan>
    Create(CublasLtHandle& handle, const ScaledGemmShape& shape, const ScaledGemmBindings& bindings,
           const ScaledGemmOptions& options, std::string* error);
    ~ScaledGemmPlan();
    ScaledGemmPlan(const ScaledGemmPlan&) = delete;
    ScaledGemmPlan& operator=(const ScaledGemmPlan&) = delete;

    bool Run(const void* input, const void* weight, void* output, cudaStream_t stream,
             std::string* error) const;
    const ScaledGemmDescriptor& descriptor() const {
        return descriptor_;
    }

  private:
    explicit ScaledGemmPlan(CublasLtHandle& handle) : handle_(handle) {}
    CublasLtHandle& handle_;
    ScaledGemmDescriptor descriptor_{};
    cublasLtMatmulDesc_t operation_ = nullptr;
    cublasLtMatrixLayout_t weight_ = nullptr;
    cublasLtMatrixLayout_t input_ = nullptr;
    cublasLtMatrixLayout_t output_ = nullptr;
    cublasLtMatmulAlgo_t algorithm_{};
    float alpha_ = 1.0F;
    const float* device_alpha_beta_ = nullptr;
};

} // namespace dexinf::cuda

#endif // DEXINF_CUDA_SCALED_GEMM_H_
