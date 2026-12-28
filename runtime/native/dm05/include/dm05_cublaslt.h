#ifndef DM05_FASTINFER_CUBLASLT_H_
#define DM05_FASTINFER_CUBLASLT_H_

#include "dexinf/cuda/cublaslt_handle.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace dm05 {

// Handle/workspace ownership is model-neutral; DM05 keeps its GEMM shapes,
// reduction policy and algorithm choices below.
using CublasLtContext = dexinf::cuda::CublasLtHandle;

class Bf16GemmPlan {
  public:
    static std::unique_ptr<Bf16GemmPlan> Create(CublasLtContext& context, std::int64_t m,
                                                std::int64_t n, std::int64_t k, std::string* error,
                                                bool autotune = true);
    static std::unique_ptr<Bf16GemmPlan> CreateWithBias(CublasLtContext& context, std::int64_t m,
                                                        std::int64_t n, std::int64_t k,
                                                        const void* bias, std::string* error);
    ~Bf16GemmPlan();
    Bf16GemmPlan(const Bf16GemmPlan&) = delete;
    Bf16GemmPlan& operator=(const Bf16GemmPlan&) = delete;

    bool Run(CublasLtContext& context, const void* a, const void* b, void* output,
             cudaStream_t stream, std::string* error) const;
    bool RunScaled(CublasLtContext& context, const void* a, const void* b, const void* addend,
                   void* output, float alpha, float beta, cudaStream_t stream,
                   std::string* error) const;

    std::int64_t m() const {
        return m_;
    }
    std::int64_t n() const {
        return n_;
    }
    std::int64_t k() const {
        return k_;
    }

  private:
    Bf16GemmPlan() = default;
    static std::unique_ptr<Bf16GemmPlan> CreateImpl(CublasLtContext& context, std::int64_t m,
                                                    std::int64_t n, std::int64_t k,
                                                    const void* bias, std::size_t workspace_bytes,
                                                    std::string* error, bool autotune);
    cublasLtMatmulDesc_t operation_ = nullptr;
    cublasLtMatrixLayout_t a_layout_ = nullptr;
    cublasLtMatrixLayout_t b_layout_ = nullptr;
    cublasLtMatrixLayout_t output_layout_ = nullptr;
    cublasLtMatmulAlgo_t algorithm_{};
    std::int64_t m_ = 0;
    std::int64_t n_ = 0;
    std::int64_t k_ = 0;
    std::size_t workspace_bytes_ = 0;
    bool swap_operands_ = false;
};

// Public OpenDM linear_fp32: FP32 operands and result, no TF32 or BF16
// output rounding. Weight is contiguous FP32 [n, k], as in torch Linear.
class Fp32GemmPlan {
  public:
    static std::unique_ptr<Fp32GemmPlan> Create(CublasLtContext& context, std::int64_t m,
                                                std::int64_t n, std::int64_t k, const void* bias,
                                                std::string* error);
    ~Fp32GemmPlan();
    Fp32GemmPlan(const Fp32GemmPlan&) = delete;
    Fp32GemmPlan& operator=(const Fp32GemmPlan&) = delete;
    bool Run(CublasLtContext& context, const void* input, const void* weight, void* output,
             cudaStream_t stream, std::string* error) const;

  private:
    Fp32GemmPlan() = default;
    cublasLtMatmulDesc_t operation_ = nullptr;
    cublasLtMatrixLayout_t input_layout_ = nullptr;
    cublasLtMatrixLayout_t weight_layout_ = nullptr;
    cublasLtMatrixLayout_t output_layout_ = nullptr;
    cublasLtMatmulAlgo_t algorithm_{};
    std::size_t workspace_bytes_ = 0;
};

// Public HF Q/K/V uses three distinct Linear calls. Fusing their output
// widths changes cuBLAS reduction selection and BF16 rounding. Keep the
// existing packed [k,4096] weights and interleaved output; no repacking.
// The handle and workspace are bound once at startup. Calls and captured
// graph replays must execute serially on that stream; buffers must remain
// alive until completion. Destroy graph executables before this object.
class PublicQkvGemm {
  public:
    static std::unique_ptr<PublicQkvGemm> Create(cudaStream_t stream, std::string* error);
    ~PublicQkvGemm();
    PublicQkvGemm(const PublicQkvGemm&) = delete;
    PublicQkvGemm& operator=(const PublicQkvGemm&) = delete;
    bool Run(const void* input, const void* weight, void* output, std::int64_t rows,
             std::int64_t hidden, std::string* error) const;
    // Public O projection keeps original Linear [2560,2048] weight layout and
    // the actual (unpadded) row count. Padded output rows are explicitly zeroed.
    bool RunOutputProjection(const void* input, const void* original_weight, void* output,
                             std::int64_t rows, std::int64_t padded_rows, std::string* error) const;
    // Public suffix O: input [M,2048], original Linear
    // weight [1024,2048], output [M,1024], all BF16. No bias or padding.
    // Buffers must be BF16-aligned and pairwise nonoverlapping. Invalid calls
    // fail before enqueuing work; the already bound handle/stream are retained.
    bool RunSuffixOutputProjection(const void* input, const void* original_weight, void* output,
                                   std::int64_t rows, std::string* error) const;
    // Public suffix MLP: K,N=(1024,4096) or (4096,1024).
    // BF16 inputs/output, original Linear [N,K] weight; no bias or padding.
    // Pairwise disjoint, BF16-aligned ranges; no allocation/handle rebinding.
    bool RunSuffixMlpProjection(const void* input, const void* original_weight, void* output,
                                std::int64_t rows, std::int64_t input_features,
                                std::int64_t output_features, std::string* error) const;
    // Public BF16 prefix MLP: only 2560->10240 (gate/up) and 10240->2560
    // (down). Original [N,K] weight and actual M preserve Torch Linear's
    // backend selection. Distinct output must hold padded_rows*N BF16 values.
    bool RunPrefixMlpProjection(const void* input, const void* original_weight, void* output,
                                std::int64_t rows, std::int64_t padded_rows,
                                std::int64_t input_features, std::int64_t output_features,
                                std::string* error) const;

  private:
    PublicQkvGemm() = default;
    cublasHandle_t handle_ = nullptr;
    void* workspace_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

} // namespace dm05

#endif // DM05_FASTINFER_CUBLASLT_H_
