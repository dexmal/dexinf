#ifndef DEXINF_DM05_PUBLIC_PREFIX_POSTNORM_H_
#define DEXINF_DM05_PUBLIC_PREFIX_POSTNORM_H_

#include <cuda_runtime_api.h>
#include <cstddef>

namespace dm05 {
// Public Gemma3 BF16 tensors [rows,2560], with two BF16 norm weights [2560].
// RMS(attention) rounds before residual addition; that addition rounds before
// the pre-MLP RMS reduction. Rows must be a supported prefix bucket:
// 576, 704, 768, 896, or 1024. Outputs must not overlap
// either input, either weight, or each other. No allocation or synchronization.
cudaError_t PublicPrefixPostAttentionNorm(const void* attention, const void* hidden,
                                          const void* post_weight, const void* pre_weight,
                                          void* residual, void* mlp_input, std::size_t rows,
                                          cudaStream_t stream);
// Public Gemma3 post-FFN norm: the normalized MLP output rounds to BF16
// before adding the BF16 residual, then the sum rounds to BF16. The same
// supported rows/shape and disjoint-output requirements apply. Used by both
// public BF16 and FP8 prefix MLP backends; legacy AOT semantics stay separate.
cudaError_t PublicPrefixPostFeedForwardNorm(const void* mlp_output, const void* residual,
                                            const void* norm_weight, void* hidden_output,
                                            std::size_t rows, cudaStream_t stream);
} // namespace dm05
#endif
