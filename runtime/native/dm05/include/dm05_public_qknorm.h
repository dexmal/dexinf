#ifndef DEXINF_DM05_PUBLIC_QKNORM_H_
#define DEXINF_DM05_PUBLIC_QKNORM_H_

#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>

namespace dm05 {
// Public HF Gemma3 BF16 contract: [seq,4096] QKV, 8 query / 4 KV heads,
// head_dim=256. QK norm and each rotary product round independently to BF16.
// Prefix and suffix share this layout. Cosine/sine start at the caller's
// position offset; output is contiguous [heads,seq,256] for each Q/K/V.
// Only the verified public student branch calls this; legacy AOT is unchanged.
cudaError_t PublicPrefixQkNormRope(const void* qkv, const void* q_weight, const void* k_weight,
                                   const void* cosine, const void* sine, void* query, void* key,
                                   void* value, std::size_t sequence_length, cudaStream_t stream);

// Startup-only: contiguous positions [0,rows), FP32 inverse frequencies[128].
// Use CUDA FP32 trigonometry before BF16 storage, as in HF rotary embedding.
cudaError_t PublicRopeTable(const void* inverse_frequency, void* cosine, void* sine,
                            std::size_t rows, cudaStream_t stream);
std::array<float, 128> PublicRopeInverseFrequency(float theta, float factor);
} // namespace dm05
#endif
