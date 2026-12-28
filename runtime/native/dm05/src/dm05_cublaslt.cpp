#include "dm05_cublaslt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <utility>

namespace dm05 {
namespace {

void SetError(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

bool CublasOk(cublasStatus_t status, std::string_view operation, std::string* error) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    SetError(error, std::string(operation) + ": " + cublasGetStatusString(status));
    return false;
}

bool SetRowMajor(cublasLtMatrixLayout_t layout, std::string* error) {
    const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    return CublasOk(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order,
                                                     sizeof(order)),
                    "cannot set cuBLASLt row-major layout", error);
}

bool EnvironmentEnabled(const char* name, bool default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return default_value;
    }
    const std::string_view text(value);
    return text != "0" && text != "false" && text != "False" && text != "FALSE";
}

bool ValidateBf16Reduction(const cublasLtMatmulAlgo_t& algorithm, std::string* error) {
    std::uint32_t scheme = CUBLASLT_REDUCTION_SCHEME_MASK;
    std::size_t written = 0;
    if (!CublasOk(cublasLtMatmulAlgoConfigGetAttribute(&algorithm,
                                                       CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                       &scheme, sizeof(scheme), &written),
                  "cannot inspect BF16 GEMM reduction scheme", error)) {
        return false;
    }
    if (written != sizeof(scheme) || (scheme != CUBLASLT_REDUCTION_SCHEME_NONE &&
                                      scheme != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
        SetError(error, "BF16 GEMM requires FP32 partial reduction; rejected scheme " +
                            std::to_string(scheme));
        return false;
    }
    return true;
}

bool MatrixBytes(std::int64_t rows, std::int64_t columns, std::size_t* bytes) {
    constexpr std::size_t kElementBytes = sizeof(std::uint16_t);
    if (rows <= 0 || columns <= 0 ||
        static_cast<std::uint64_t>(rows) > std::numeric_limits<std::size_t>::max() / kElementBytes /
                                               static_cast<std::uint64_t>(columns)) {
        return false;
    }
    *bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns) * kElementBytes;
    return true;
}

bool IsSnapflowModulationGemm(const void* bias, std::int64_t m, std::int64_t n, std::int64_t k) {
    int device = 0;
    cudaDeviceProp properties{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&properties, device) != cudaSuccess)
        return false;
    return properties.major == 8 && properties.minor == 9 && bias != nullptr && m == 1 &&
           n == 3072 && k == 1024;
}

bool ConfigureSnapflowModulationAlgorithm(CublasLtContext& context, cublasLtMatmulDesc_t operation,
                                          cublasLtMatrixLayout_t a_layout,
                                          cublasLtMatrixLayout_t b_layout,
                                          cublasLtMatrixLayout_t output_layout,
                                          std::size_t workspace_bytes,
                                          cublasLtMatmulAlgo_t* algorithm, std::string* error) {
    constexpr std::int32_t kExpectedAlgorithmId = 13;
    constexpr std::int32_t kPyTorchCustomOption = 73;
    std::int32_t algorithm_id = -1;
    std::size_t written = 0;
    if (!CublasOk(cublasLtMatmulAlgoConfigGetAttribute(algorithm, CUBLASLT_ALGO_CONFIG_ID,
                                                       &algorithm_id, sizeof(algorithm_id),
                                                       &written),
                  "cannot inspect SnapFlow modulation algorithm", error)) {
        return false;
    }
    if (written != sizeof(algorithm_id) || algorithm_id != kExpectedAlgorithmId) {
        SetError(error, "SnapFlow modulation requires cuBLASLt algorithm 13, found " +
                            std::to_string(algorithm_id));
        return false;
    }
    if (!CublasOk(cublasLtMatmulAlgoConfigSetAttribute(
                      algorithm, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &kPyTorchCustomOption,
                      sizeof(kPyTorchCustomOption)),
                  "cannot configure SnapFlow modulation custom option", error)) {
        return false;
    }
    cublasLtMatmulHeuristicResult_t checked{};
    if (!CublasOk(cublasLtMatmulAlgoCheck(context.handle(), operation, a_layout, b_layout,
                                          output_layout, output_layout, algorithm, &checked),
                  "SnapFlow modulation algorithm check failed", error)) {
        return false;
    }
    if (checked.state != CUBLAS_STATUS_SUCCESS) {
        SetError(error, std::string("SnapFlow modulation algorithm is unsupported: ") +
                            cublasGetStatusString(checked.state));
        return false;
    }
    if (checked.workspaceSize > workspace_bytes) {
        SetError(error, "SnapFlow modulation algorithm exceeds workspace limit");
        return false;
    }
    return true;
}

class TuningBuffer {
  public:
    TuningBuffer() = default;
    ~TuningBuffer() {
        cudaFree(data_);
    }
    TuningBuffer(const TuningBuffer&) = delete;
    TuningBuffer& operator=(const TuningBuffer&) = delete;

    bool Allocate(std::size_t bytes) {
        return cudaMalloc(&data_, bytes) == cudaSuccess;
    }
    void* get() const {
        return data_;
    }

  private:
    void* data_ = nullptr;
};

class TuningEvent {
  public:
    TuningEvent() = default;
    ~TuningEvent() {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
        }
    }
    TuningEvent(const TuningEvent&) = delete;
    TuningEvent& operator=(const TuningEvent&) = delete;

    bool Create() {
        return cudaEventCreate(&event_) == cudaSuccess;
    }
    cudaEvent_t get() const {
        return event_;
    }

  private:
    cudaEvent_t event_ = nullptr;
};

} // namespace

std::unique_ptr<Bf16GemmPlan> Bf16GemmPlan::Create(CublasLtContext& context, std::int64_t m,
                                                   std::int64_t n, std::int64_t k,
                                                   std::string* error, bool autotune) {
    return CreateImpl(context, m, n, k, nullptr, context.workspace_bytes(), error, autotune);
}

std::unique_ptr<Bf16GemmPlan> Bf16GemmPlan::CreateWithBias(CublasLtContext& context, std::int64_t m,
                                                           std::int64_t n, std::int64_t k,
                                                           const void* bias, std::string* error) {
    if (bias == nullptr) {
        SetError(error, "cuBLASLt fused-bias GEMM received a null bias address");
        return nullptr;
    }
    constexpr std::size_t kPyTorchLtWorkspaceBytes = 1ULL << 20U;
    return CreateImpl(context, m, n, k, bias,
                      std::min(context.workspace_bytes(), kPyTorchLtWorkspaceBytes), error, false);
}

std::unique_ptr<Bf16GemmPlan> Bf16GemmPlan::CreateImpl(CublasLtContext& context, std::int64_t m,
                                                       std::int64_t n, std::int64_t k,
                                                       const void* bias,
                                                       std::size_t workspace_bytes,
                                                       std::string* error, bool autotune) {
    if (m <= 0 || n <= 0 || k <= 0) {
        SetError(error, "cuBLASLt GEMM dimensions must be positive");
        return nullptr;
    }
    auto plan = std::unique_ptr<Bf16GemmPlan>(new Bf16GemmPlan());
    plan->m_ = m;
    plan->n_ = n;
    plan->k_ = k;
    plan->workspace_bytes_ = workspace_bytes;
    if (!CublasOk(cublasLtMatmulDescCreate(&plan->operation_, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                  "cannot create cuBLASLt operation", error)) {
        return nullptr;
    }
    if (bias != nullptr) {
        // The weight pack stores a contiguous row-major [k, n] transpose of the
        // PyTorch [n, k] weight. The same bytes are a column-major [n, k] matrix.
        // Compute D[n, m] = W[n, k] * X^T[k, m], whose storage is exactly the
        // caller's row-major [m, n] output. This layout also makes cuBLASLt's bias
        // epilogue broadcast the n-element Python bias along output rows.
        plan->swap_operands_ = true;
        if (!CublasOk(cublasLtMatrixLayoutCreate(&plan->a_layout_, CUDA_R_16BF, n, k, n),
                      "cannot create cuBLASLt fused-bias weight layout", error) ||
            !CublasOk(cublasLtMatrixLayoutCreate(&plan->b_layout_, CUDA_R_16BF, k, m, k),
                      "cannot create cuBLASLt fused-bias input layout", error) ||
            !CublasOk(cublasLtMatrixLayoutCreate(&plan->output_layout_, CUDA_R_16BF, n, m, n),
                      "cannot create cuBLASLt fused-bias output layout", error)) {
            return nullptr;
        }
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        if (!CublasOk(cublasLtMatmulDescSetAttribute(plan->operation_,
                                                     CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                                     sizeof(epilogue)),
                      "cannot configure cuBLASLt bias epilogue", error) ||
            !CublasOk(cublasLtMatmulDescSetAttribute(
                          plan->operation_, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                      "cannot bind cuBLASLt bias pointer", error)) {
            return nullptr;
        }
    } else if (!CublasOk(cublasLtMatrixLayoutCreate(&plan->a_layout_, CUDA_R_16BF, m, k, k),
                         "cannot create cuBLASLt A layout", error) ||
               !CublasOk(cublasLtMatrixLayoutCreate(&plan->b_layout_, CUDA_R_16BF, k, n, n),
                         "cannot create cuBLASLt B layout", error) ||
               !CublasOk(cublasLtMatrixLayoutCreate(&plan->output_layout_, CUDA_R_16BF, m, n, n),
                         "cannot create cuBLASLt output layout", error) ||
               !SetRowMajor(plan->a_layout_, error) || !SetRowMajor(plan->b_layout_, error) ||
               !SetRowMajor(plan->output_layout_, error)) {
        return nullptr;
    }

    cublasLtMatmulPreference_t preference = nullptr;
    if (!CublasOk(cublasLtMatmulPreferenceCreate(&preference), "cannot create cuBLASLt preference",
                  error)) {
        return nullptr;
    }
    // CUBLAS_COMPUTE_32F still permits split-K partial sums in the BF16
    // output buffer by default. Preserve FP32 accumulation throughout:
    // NONE remains eligible; only COMPUTE_TYPE split reductions are allowed.
    constexpr std::uint32_t kReductionSchemes = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    const bool preference_ok =
        CublasOk(cublasLtMatmulPreferenceSetAttribute(
                     preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &kReductionSchemes,
                     sizeof(kReductionSchemes)),
                 "cannot restrict BF16 GEMM to FP32 partial reduction", error) &&
        CublasOk(cublasLtMatmulPreferenceSetAttribute(preference,
                                                      CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &workspace_bytes, sizeof(workspace_bytes)),
                 "cannot configure cuBLASLt workspace", error);
    constexpr int kMaximumCandidates = 32;
    std::array<cublasLtMatmulHeuristicResult_t, kMaximumCandidates> heuristics{};
    autotune = autotune && EnvironmentEnabled("DM05_CUBLASLT_AUTOTUNE", true);
    int returned = 0;
    const bool heuristic_ok =
        preference_ok &&
        CublasOk(cublasLtMatmulAlgoGetHeuristic(
                     context.handle(), plan->operation_, plan->a_layout_, plan->b_layout_,
                     plan->output_layout_, plan->output_layout_, preference,
                     autotune ? kMaximumCandidates : 1, heuristics.data(), &returned),
                 "cannot query cuBLASLt algorithm", error);
    cublasLtMatmulPreferenceDestroy(preference);
    if (!heuristic_ok || returned < 1 || heuristics.front().state != CUBLAS_STATUS_SUCCESS) {
        if (heuristic_ok) {
            SetError(error, "cuBLASLt found no supported BF16 row-major algorithm");
        }
        return nullptr;
    }
    plan->algorithm_ = heuristics.front().algo;

    const bool snapflow_modulation = IsSnapflowModulationGemm(bias, m, n, k);
    if (snapflow_modulation &&
        !ConfigureSnapflowModulationAlgorithm(context, plan->operation_, plan->a_layout_,
                                              plan->b_layout_, plan->output_layout_,
                                              plan->workspace_bytes_, &plan->algorithm_, error)) {
        return nullptr;
    }
    if (!ValidateBf16Reduction(plan->algorithm_, error)) {
        return nullptr;
    }

    if (snapflow_modulation || !autotune || returned == 1) {
        return plan;
    }

    std::size_t a_bytes = 0;
    std::size_t b_bytes = 0;
    std::size_t output_bytes = 0;
    TuningBuffer a;
    TuningBuffer b;
    TuningBuffer output;
    TuningEvent start;
    TuningEvent finish;
    if (!MatrixBytes(m, k, &a_bytes) || !MatrixBytes(k, n, &b_bytes) ||
        !MatrixBytes(m, n, &output_bytes) || !a.Allocate(a_bytes) || !b.Allocate(b_bytes) ||
        !output.Allocate(output_bytes) || !start.Create() || !finish.Create()) {
        static_cast<void>(cudaGetLastError());
        return plan;
    }

    constexpr int kWarmupIterations = 5;
    constexpr int kTimedIterations = 50;
    constexpr int kTimingRounds = 5;
    constexpr float kTieTolerance = 0.01F;
    constexpr float kAlpha = 1.0F;
    constexpr float kBeta = 0.0F;
    std::array<float, kMaximumCandidates> candidate_ms{};
    candidate_ms.fill(std::numeric_limits<float>::infinity());
    const cudaStream_t stream = nullptr;
    for (int candidate = 0; candidate < returned; ++candidate) {
        if (heuristics[candidate].state != CUBLAS_STATUS_SUCCESS ||
            heuristics[candidate].workspaceSize > plan->workspace_bytes_ ||
            !ValidateBf16Reduction(heuristics[candidate].algo, nullptr)) {
            continue;
        }
        bool candidate_ok = true;
        for (int iteration = 0; iteration < kWarmupIterations; ++iteration) {
            if (cublasLtMatmul(context.handle(), plan->operation_, &kAlpha, a.get(),
                               plan->a_layout_, b.get(), plan->b_layout_, &kBeta, output.get(),
                               plan->output_layout_, output.get(), plan->output_layout_,
                               &heuristics[candidate].algo, context.workspace(),
                               plan->workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                candidate_ok = false;
                break;
            }
        }
        if (!candidate_ok || cudaStreamSynchronize(stream) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            continue;
        }
        std::array<float, kTimingRounds> round_ms{};
        for (int round = 0; round < kTimingRounds; ++round) {
            if (cudaEventRecord(start.get(), stream) != cudaSuccess) {
                candidate_ok = false;
                break;
            }
            for (int iteration = 0; iteration < kTimedIterations; ++iteration) {
                if (cublasLtMatmul(context.handle(), plan->operation_, &kAlpha, a.get(),
                                   plan->a_layout_, b.get(), plan->b_layout_, &kBeta, output.get(),
                                   plan->output_layout_, output.get(), plan->output_layout_,
                                   &heuristics[candidate].algo, context.workspace(),
                                   plan->workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                    candidate_ok = false;
                    break;
                }
            }
            if (!candidate_ok || cudaEventRecord(finish.get(), stream) != cudaSuccess ||
                cudaEventSynchronize(finish.get()) != cudaSuccess) {
                candidate_ok = false;
                break;
            }
            float elapsed_ms = 0.0F;
            if (cudaEventElapsedTime(&elapsed_ms, start.get(), finish.get()) != cudaSuccess) {
                candidate_ok = false;
                break;
            }
            round_ms[round] = elapsed_ms / kTimedIterations;
        }
        if (!candidate_ok) {
            static_cast<void>(cudaGetLastError());
            continue;
        }
        std::sort(round_ms.begin(), round_ms.end());
        candidate_ms[candidate] = round_ms[kTimingRounds / 2];
    }

    const float fastest_ms =
        *std::min_element(candidate_ms.begin(), candidate_ms.begin() + returned);
    int best_rank = 0;
    if (std::isfinite(fastest_ms)) {
        for (int candidate = 0; candidate < returned; ++candidate) {
            if (candidate_ms[candidate] <= fastest_ms * (1.0F + kTieTolerance)) {
                best_rank = candidate;
                break;
            }
        }
    }
    plan->algorithm_ = heuristics[best_rank].algo;
    if (!ValidateBf16Reduction(plan->algorithm_, error)) {
        return nullptr;
    }
    if (EnvironmentEnabled("DM05_CUBLASLT_AUTOTUNE_LOG", false)) {
        std::fprintf(stderr,
                     "cuBLASLt autotune m=%lld n=%lld k=%lld: rank=%d/%d, "
                     "%.6f ms\n",
                     static_cast<long long>(m), static_cast<long long>(n),
                     static_cast<long long>(k), best_rank, returned, candidate_ms[best_rank]);
    }
    return plan;
}

Bf16GemmPlan::~Bf16GemmPlan() {
    if (output_layout_ != nullptr) {
        cublasLtMatrixLayoutDestroy(output_layout_);
    }
    if (b_layout_ != nullptr) {
        cublasLtMatrixLayoutDestroy(b_layout_);
    }
    if (a_layout_ != nullptr) {
        cublasLtMatrixLayoutDestroy(a_layout_);
    }
    if (operation_ != nullptr) {
        cublasLtMatmulDescDestroy(operation_);
    }
}

bool Bf16GemmPlan::Run(CublasLtContext& context, const void* a, const void* b, void* output,
                       cudaStream_t stream, std::string* error) const {
    return RunScaled(context, a, b, output, output, 1.0F, 0.0F, stream, error);
}

bool Bf16GemmPlan::RunScaled(CublasLtContext& context, const void* a, const void* b,
                             const void* addend, void* output, float alpha, float beta,
                             cudaStream_t stream, std::string* error) const {
    if (a == nullptr || b == nullptr || output == nullptr) {
        SetError(error, "cuBLASLt GEMM received a null tensor address");
        return false;
    }
    if (beta != 0.0F && addend == nullptr) {
        SetError(error, "cuBLASLt GEMM received a null addend address");
        return false;
    }
    const void* c = addend == nullptr ? output : addend;
    const void* left = swap_operands_ ? b : a;
    const void* right = swap_operands_ ? a : b;
    return CublasOk(cublasLtMatmul(context.handle(), operation_, &alpha, left, a_layout_, right,
                                   b_layout_, &beta, c, output_layout_, output, output_layout_,
                                   &algorithm_, context.workspace(), workspace_bytes_, stream),
                    "cuBLASLt BF16 GEMM failed", error);
}

std::unique_ptr<Fp32GemmPlan> Fp32GemmPlan::Create(CublasLtContext& context, std::int64_t m,
                                                   std::int64_t n, std::int64_t k, const void* bias,
                                                   std::string* error) {
    if (m <= 0 || n <= 0 || k <= 0) {
        SetError(error, "FP32 projection dimensions must be positive");
        return nullptr;
    }
    auto plan = std::unique_ptr<Fp32GemmPlan>(new Fp32GemmPlan());
    // Match the pinned Torch 2.11/cu128 Linear workspace contract. Letting
    // these small projections use the whole runtime arena changes split-K
    // selection and can cross a BF16 rounding midpoint after the input Linear.
    // Keep this local to FP32 action projections; other GEMMs retain their
    // existing workspace budgets and no algorithm ID is hard-coded.
    constexpr std::size_t kProjectionWorkspaceBytes = 1ULL << 20U;
    if (context.workspace_bytes() < kProjectionWorkspaceBytes) {
        SetError(error, "FP32 projection requires a 1 MiB reference workspace");
        return nullptr;
    }
    plan->workspace_bytes_ = kProjectionWorkspaceBytes;
    // Pedantic FP32 excludes TF32/automatic reduced-precision input conversion.
    // Torch Linear stores row-major W[n,k]; use its column-major [k,n]
    // view and TRANSPOSE to retain the same contiguous reduction dimension.
    if (!CublasOk(
            cublasLtMatmulDescCreate(&plan->operation_, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F),
            "create FP32 projection operation", error) ||
        !CublasOk(cublasLtMatrixLayoutCreate(&plan->weight_layout_, CUDA_R_32F, k, n, k),
                  "FP32 weight layout", error) ||
        !CublasOk(cublasLtMatrixLayoutCreate(&plan->input_layout_, CUDA_R_32F, k, m, k),
                  "FP32 input layout", error) ||
        !CublasOk(cublasLtMatrixLayoutCreate(&plan->output_layout_, CUDA_R_32F, n, m, n),
                  "FP32 output layout", error)) {
        return nullptr;
    }
    const cublasOperation_t transpose = CUBLAS_OP_T;
    if (!CublasOk(cublasLtMatmulDescSetAttribute(plan->operation_, CUBLASLT_MATMUL_DESC_TRANSA,
                                                 &transpose, sizeof(transpose)),
                  "FP32 projection transpose", error))
        return nullptr;
    if (bias != nullptr) {
        const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        const cudaDataType_t bias_type = CUDA_R_32F;
        if (!CublasOk(cublasLtMatmulDescSetAttribute(plan->operation_,
                                                     CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                                                     sizeof(epilogue)),
                      "FP32 projection bias epilogue", error) ||
            !CublasOk(cublasLtMatmulDescSetAttribute(plan->operation_,
                                                     CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                     &bias_type, sizeof(bias_type)),
                      "FP32 projection bias dtype", error) ||
            !CublasOk(cublasLtMatmulDescSetAttribute(
                          plan->operation_, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                      "FP32 projection bias pointer", error))
            return nullptr;
    }
    cublasLtMatmulPreference_t preference = nullptr;
    if (!CublasOk(cublasLtMatmulPreferenceCreate(&preference), "FP32 projection preference", error))
        return nullptr;
    const std::size_t workspace = plan->workspace_bytes_;
    const bool configured = CublasOk(
        cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &workspace, sizeof(workspace)),
        "FP32 projection workspace", error);
    cublasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const bool found =
        configured &&
        CublasOk(cublasLtMatmulAlgoGetHeuristic(
                     context.handle(), plan->operation_, plan->weight_layout_, plan->input_layout_,
                     plan->output_layout_, plan->output_layout_, preference, 1, &result, &returned),
                 "FP32 projection algorithm", error);
    cublasLtMatmulPreferenceDestroy(preference);
    if (!found || returned != 1 || result.state != CUBLAS_STATUS_SUCCESS ||
        result.workspaceSize > workspace) {
        if (found)
            SetError(error, "no strict FP32 projection algorithm");
        return nullptr;
    }
    plan->algorithm_ = result.algo;
    return plan;
}

Fp32GemmPlan::~Fp32GemmPlan() {
    if (operation_)
        cublasLtMatmulDescDestroy(operation_);
    if (input_layout_)
        cublasLtMatrixLayoutDestroy(input_layout_);
    if (weight_layout_)
        cublasLtMatrixLayoutDestroy(weight_layout_);
    if (output_layout_)
        cublasLtMatrixLayoutDestroy(output_layout_);
}

bool Fp32GemmPlan::Run(CublasLtContext& context, const void* input, const void* weight,
                       void* output, cudaStream_t stream, std::string* error) const {
    if (context.workspace_bytes() < workspace_bytes_) {
        SetError(error, "FP32 projection execution workspace is too small");
        return false;
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    return CublasOk(cublasLtMatmul(context.handle(), operation_, &alpha, weight, weight_layout_,
                                   input, input_layout_, &beta, output, output_layout_, output,
                                   output_layout_, &algorithm_, context.workspace(),
                                   workspace_bytes_, stream),
                    "FP32 projection GEMM", error);
}

std::unique_ptr<PublicQkvGemm> PublicQkvGemm::Create(cudaStream_t stream, std::string* error) {
    auto plan = std::unique_ptr<PublicQkvGemm>(new PublicQkvGemm());
    plan->stream_ = stream;
    constexpr std::size_t kWorkspaceBytes = 32ULL << 20U;
    if (!CublasOk(cublasCreate(&plan->handle_), "create public QKV handle", error)) {
        return nullptr;
    }
    const auto allocated = cudaMalloc(&plan->workspace_, kWorkspaceBytes);
    if (allocated != cudaSuccess) {
        SetError(error,
                 std::string("allocate public QKV workspace: ") + cudaGetErrorString(allocated));
        return nullptr;
    }
    // SetStream resets the workspace, so bind the private workspace afterward.
    if (!CublasOk(cublasSetStream(plan->handle_, stream), "bind public QKV stream", error) ||
        !CublasOk(cublasSetWorkspace(plan->handle_, plan->workspace_, kWorkspaceBytes),
                  "bind public QKV workspace", error) ||
        !CublasOk(cublasSetPointerMode(plan->handle_, CUBLAS_POINTER_MODE_HOST),
                  "set public QKV pointer mode", error) ||
        !CublasOk(cublasSetMathMode(plan->handle_, CUBLAS_DEFAULT_MATH),
                  "set public HF BF16 reduction policy", error)) {
        return nullptr;
    }
    return plan;
}

PublicQkvGemm::~PublicQkvGemm() {
    if (handle_ != nullptr) {
        cublasDestroy(handle_);
    }
    if (workspace_ != nullptr) {
        cudaFree(workspace_);
    }
}

bool PublicQkvGemm::Run(const void* input, const void* weight, void* output, std::int64_t rows,
                        std::int64_t hidden, std::string* error) const {
    if (input == nullptr || weight == nullptr || output == nullptr || rows < 1 || rows > 1024 ||
        (hidden != 1024 && hidden != 2560)) {
        SetError(error, "public QKV requires valid DM05 projection buffers/shapes");
        return false;
    }
    constexpr std::array<int, 3> kWidths{2048, 1024, 1024};
    const float alpha = 1.0F;
    const float beta = 0.0F;
    int offset = 0;
    for (const int width : kWidths) {
        // Packed row-major [hidden,4096] is column-major [4096,hidden].
        // Each projection selects its own rows, preserving the physical strides.
        const auto* projection = static_cast<const std::uint16_t*>(weight) + offset;
        auto* destination = static_cast<std::uint16_t*>(output) + offset;
        if (!CublasOk(cublasGemmEx(handle_, CUBLAS_OP_N, CUBLAS_OP_N, width, static_cast<int>(rows),
                                   static_cast<int>(hidden), &alpha, projection, CUDA_R_16BF, 4096,
                                   input, CUDA_R_16BF, static_cast<int>(hidden), &beta, destination,
                                   CUDA_R_16BF, 4096, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                      "public separate QKV GEMM", error)) {
            return false;
        }
        offset += width;
    }
    return true;
}

bool PublicQkvGemm::RunOutputProjection(const void* input, const void* original_weight,
                                        void* output, std::int64_t rows, std::int64_t padded_rows,
                                        std::string* error) const {
    if (input == nullptr || original_weight == nullptr || output == nullptr || rows < 1 ||
        rows > padded_rows || padded_rows > 1024) {
        SetError(
            error,
            "public O projection requires valid original-layout buffers and 1 <= rows <= padded_rows <= 1024");
        return false;
    }
    constexpr int kInput = 2048;
    constexpr int kOutput = 2560;
    if (rows < padded_rows) {
        const auto status = cudaMemsetAsync(static_cast<std::uint16_t*>(output) + rows * kOutput, 0,
                                            static_cast<std::size_t>(padded_rows - rows) * kOutput *
                                                sizeof(std::uint16_t),
                                            stream_);
        if (status != cudaSuccess) {
            SetError(error,
                     std::string("zero public O projection tail: ") + cudaGetErrorString(status));
            return false;
        }
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    // Original row-major [N,K] is column-major [K,N]. Match torch Linear's
    // transpose, leading dimensions and real M instead of bucket padding.
    return CublasOk(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, kOutput, static_cast<int>(rows),
                                 kInput, &alpha, original_weight, CUDA_R_16BF, kInput, input,
                                 CUDA_R_16BF, kInput, &beta, output, CUDA_R_16BF, kOutput,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                    "public original-layout O GEMM", error);
}

bool PublicQkvGemm::RunSuffixOutputProjection(const void* input, const void* original_weight,
                                              void* output, std::int64_t rows,
                                              std::string* error) const {
    constexpr int kInput = 2048;
    constexpr int kOutput = 1024;
    if (input == nullptr || original_weight == nullptr || output == nullptr || rows < 1 ||
        rows > std::numeric_limits<int>::max()) {
        SetError(error, "public suffix O requires BF16 buffers and a positive row count");
        return false;
    }
    const std::array<std::uintptr_t, 3> addresses{reinterpret_cast<std::uintptr_t>(input),
                                                  reinterpret_cast<std::uintptr_t>(original_weight),
                                                  reinterpret_cast<std::uintptr_t>(output)};
    const std::array<std::size_t, 3> sizes{
        static_cast<std::size_t>(rows) * kInput * sizeof(std::uint16_t),
        kOutput * kInput * sizeof(std::uint16_t),
        static_cast<std::size_t>(rows) * kOutput * sizeof(std::uint16_t)};
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        if (addresses[i] % alignof(std::uint16_t) != 0 ||
            addresses[i] > std::numeric_limits<std::uintptr_t>::max() - sizes[i]) {
            SetError(error, "public suffix O requires aligned BF16 buffer ranges");
            return false;
        }
    }
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        for (std::size_t j = i + 1; j < addresses.size(); ++j) {
            if (addresses[i] < addresses[j] + sizes[j] && addresses[j] < addresses[i] + sizes[i]) {
                SetError(error, "public suffix O requires pairwise nonoverlapping buffers");
                return false;
            }
        }
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    // Match public torch Linear's original [N,K] storage and real M. The
    // private handle retains CUBLAS_DEFAULT_MATH and its startup workspace.
    return CublasOk(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, kOutput, static_cast<int>(rows),
                                 kInput, &alpha, original_weight, CUDA_R_16BF, kInput, input,
                                 CUDA_R_16BF, kInput, &beta, output, CUDA_R_16BF, kOutput,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                    "public original-layout suffix O GEMM", error);
}

bool PublicQkvGemm::RunSuffixMlpProjection(const void* input, const void* original_weight,
                                           void* output, std::int64_t rows,
                                           std::int64_t input_features,
                                           std::int64_t output_features, std::string* error) const {
    const bool supported_shape = (input_features == 1024 && output_features == 4096) ||
                                 (input_features == 4096 && output_features == 1024);
    if (input == nullptr || original_weight == nullptr || output == nullptr || !supported_shape ||
        rows < 1 || rows > std::numeric_limits<int>::max()) {
        SetError(
            error,
            "public suffix MLP requires BF16 buffers, a positive row count, and 1024/4096 dimensions");
        return false;
    }
    const int kInput = static_cast<int>(input_features);
    const int kOutput = static_cast<int>(output_features);
    const std::array<std::uintptr_t, 3> addresses{reinterpret_cast<std::uintptr_t>(input),
                                                  reinterpret_cast<std::uintptr_t>(original_weight),
                                                  reinterpret_cast<std::uintptr_t>(output)};
    const std::array<std::size_t, 3> sizes{
        static_cast<std::size_t>(rows) * kInput * sizeof(std::uint16_t),
        kOutput * kInput * sizeof(std::uint16_t),
        static_cast<std::size_t>(rows) * kOutput * sizeof(std::uint16_t)};
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        if (addresses[i] % alignof(std::uint16_t) != 0 ||
            addresses[i] > std::numeric_limits<std::uintptr_t>::max() - sizes[i]) {
            SetError(error, "public suffix MLP requires aligned BF16 buffer ranges");
            return false;
        }
    }
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        for (std::size_t j = i + 1; j < addresses.size(); ++j) {
            if (addresses[i] < addresses[j] + sizes[j] && addresses[j] < addresses[i] + sizes[i]) {
                SetError(error, "public suffix MLP requires pairwise nonoverlapping buffers");
                return false;
            }
        }
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    // Match public torch Linear's original [N,K] storage and real M. The
    // private handle retains CUBLAS_DEFAULT_MATH and its startup workspace.
    return CublasOk(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, kOutput, static_cast<int>(rows),
                                 kInput, &alpha, original_weight, CUDA_R_16BF, kInput, input,
                                 CUDA_R_16BF, kInput, &beta, output, CUDA_R_16BF, kOutput,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                    "public original-layout suffix MLP GEMM", error);
}

bool PublicQkvGemm::RunPrefixMlpProjection(const void* input, const void* original_weight,
                                           void* output, std::int64_t rows,
                                           std::int64_t padded_rows, std::int64_t input_features,
                                           std::int64_t output_features, std::string* error) const {
    const bool supported_shape = (input_features == 2560 && output_features == 10240) ||
                                 (input_features == 10240 && output_features == 2560);
    const bool supported_bucket = padded_rows == 576 || padded_rows == 704 || padded_rows == 768 ||
                                  padded_rows == 896 || padded_rows == 1024;
    if (!supported_shape || !supported_bucket || input == nullptr || original_weight == nullptr ||
        output == nullptr || output == input || output == original_weight || rows < 1 ||
        rows > padded_rows) {
        SetError(
            error,
            "public prefix MLP requires distinct original-layout BF16 buffers, supported 2560/10240 dimensions and bucket, and 1 <= rows <= padded_rows");
        return false;
    }
    if (rows < padded_rows) {
        const auto status = cudaMemsetAsync(
            static_cast<std::uint16_t*>(output) + rows * output_features, 0,
            static_cast<std::size_t>(padded_rows - rows) * output_features * sizeof(std::uint16_t),
            stream_);
        if (status != cudaSuccess) {
            SetError(error,
                     std::string("zero public prefix MLP tail: ") + cudaGetErrorString(status));
            return false;
        }
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    return CublasOk(
        cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(output_features),
                     static_cast<int>(rows), static_cast<int>(input_features), &alpha,
                     original_weight, CUDA_R_16BF, static_cast<int>(input_features), input,
                     CUDA_R_16BF, static_cast<int>(input_features), &beta, output, CUDA_R_16BF,
                     static_cast<int>(output_features), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
        "public original-layout prefix MLP GEMM", error);
}

} // namespace dm05
