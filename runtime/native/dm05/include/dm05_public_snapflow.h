#ifndef DEXINF_DM05_PUBLIC_SNAPFLOW_H_
#define DEXINF_DM05_PUBLIC_SNAPFLOW_H_

#include <cuda_runtime_api.h>
#include <cstddef>

namespace dm05 {
// Packed [k,n] -> contiguous FP32 [n,k], matching torch Linear weight layout.
cudaError_t PublicProjectionWeightFp32(const void* input, void* output, std::size_t k,
                                       std::size_t n, cudaStream_t stream);
cudaError_t PublicBf16ToFp32(const void* input, void* output, std::size_t elements,
                             cudaStream_t stream);
cudaError_t PublicFp32ToBf16(const void* input, void* output, std::size_t elements,
                             cudaStream_t stream);
// Keep velocity/output FP32. Initial noise and the binary action mask are
// BF16, as in the public method.sample input contract. Nonfinite velocities
// remain nonfinite so the host fails closed, including masked dimensions.
cudaError_t PublicSnapflowUpdateFp32(const void* velocity, const void* noise, const void* mask,
                                     void* output, std::size_t elements, std::size_t width,
                                     float clip, cudaStream_t stream);
} // namespace dm05
#endif
