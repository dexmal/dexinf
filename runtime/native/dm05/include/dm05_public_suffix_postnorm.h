#ifndef DM05_PUBLIC_SUFFIX_POSTNORM_H_
#define DM05_PUBLIC_SUFFIX_POSTNORM_H_

#include <cuda_runtime_api.h>
#include <cstddef>

namespace dm05 {
// Public suffix post-attention RMSNorm, gated residual, then AdaRMSNorm.
// H=1024; tensors [rows,H], gate/post_weight [H], and
// mlp_modulation [3,H] (scale/shift/gate) are BF16. EPS is exactly 1e-6.
// Preserve public BF16 rounding after norm, gate product, and residual add.
// Exact attention==residual is supported; all other output/input overlaps,
// overlapping outputs, unaligned/null pointers and invalid rows are rejected.
// No allocation or synchronization. Retain buffers for the Graph lifetime and
// use one exclusive stream owner; all parameter addresses remain unchanged.
cudaError_t PublicSuffixPostAttentionNorm(const void* attention, const void* hidden,
                                          const void* attention_gate, const void* post_weight,
                                          const void* mlp_modulation, void* residual,
                                          void* mlp_input, std::size_t rows, cudaStream_t stream);
// Public post-FFN RMSNorm -> BF16 gated product -> BF16 residual addition.
// Same H/rows/dtype/epsilon contract. Output must be disjoint from all inputs.
cudaError_t PublicSuffixPostFeedForwardNorm(const void* mlp_output, const void* residual,
                                            const void* mlp_gate, const void* post_weight,
                                            void* hidden_output, std::size_t rows,
                                            cudaStream_t stream);
// Public pre-attention/final AdaRMSNorm: FP32 square/mean, rsqrt, separate
// multiply by (1 + scale), then add shift and cast to BF16. No learned norm
// weight. H=1024; hidden/output [rows,H], modulation [3,H]
// (scale/shift/gate; gate is not used). All three ranges must be disjoint.
// Same pointer guards, Graph lifetime and allocation-free launch contract.
cudaError_t PublicSuffixAdaptiveNorm(const void* hidden, const void* modulation, void* output,
                                     std::size_t rows, cudaStream_t stream);
} // namespace dm05

#endif
