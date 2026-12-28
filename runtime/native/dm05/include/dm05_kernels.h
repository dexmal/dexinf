#ifndef DM05_FASTINFER_KERNELS_H_
#define DM05_FASTINFER_KERNELS_H_

#include <cuda.h>

#include <cstddef>

namespace dm05 {

using Kernel2 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr);
using Kernel3 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr);
using Kernel4 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr);
using Kernel5 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                             CUdeviceptr);
using Kernel6 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                             CUdeviceptr, CUdeviceptr);
using Kernel7 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                             CUdeviceptr, CUdeviceptr, CUdeviceptr);
using Kernel8 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                             CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr);
using Kernel14 = CUresult (*)(CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                              CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                              CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr);

struct BucketKernels {
    std::size_t bucket = 0;
    Kernel3 embedding = nullptr;
    Kernel3 image_merge = nullptr;
    Kernel3 input_rmsnorm = nullptr;
    Kernel8 qkv_qknorm_rope = nullptr;
    Kernel8 attention_native = nullptr;
    Kernel14 attention_sliding = nullptr;
    Kernel14 attention_full = nullptr;
    Kernel2 attention_head_to_token = nullptr;
    Kernel6 attn_postnorm_residual_prenorm = nullptr;
    Kernel2 bf16_to_fp16 = nullptr;
    Kernel2 fp16_to_bf16 = nullptr;
    Kernel4 post_ffn_norm_residual = nullptr;
    Kernel5 suffix_qk_logits = nullptr;
    Kernel2 suffix_softmax = nullptr;
    Kernel4 suffix_attn_value = nullptr;
};

struct SuffixKernels {
    std::size_t sequence_length;
    Kernel3 action_input_bias;
    Kernel3 final_adarmsnorm;
    Kernel4 action_euler_bias_mask;
    Kernel3 input_adarmsnorm;
    Kernel8 qkv_qknorm_rope;
    Kernel7 attn_postnorm_residual_prenorm;
    Kernel4 geglu_gate_up;
    Kernel3 mlp_down;
    Kernel5 post_ffn_norm_residual;
    Kernel5 action_snapflow_update;
};

// Modules are retained until the runtime releases its last internal reference.
// Generated module/function handles are process-global and belong to the CUDA
// context current at the first Acquire. Acquire from any other context throws
// without loading or counting; the last Release unloads under the owning
// context and restores the caller's context. If the owner cannot be entered,
// nothing is unloaded and every later Acquire fails until process restart.
void AcquireDm05Kernels(std::size_t suffix_length);
void ReleaseDm05Kernels();
// Throws unless kernels are acquired and owned by the current CUDA context.
void RequireDm05KernelContext();
const SuffixKernels* FindSuffixKernels(std::size_t suffix_length);
const BucketKernels* FindBucketKernels(std::size_t bucket, std::size_t suffix_length);

} // namespace dm05

#endif // DM05_FASTINFER_KERNELS_H_
