#ifndef DM05_PUBLIC_TRANSPOSE_H_
#define DM05_PUBLIC_TRANSPOSE_H_

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace dm05 {
// Bit-preserving startup conversion from packed [2048,2560] to original
// Linear [2560,2048]. Distinct input/output allocations are required.
cudaError_t TransposePublicOutputWeight(cudaStream_t stream, const std::uint16_t* packed,
                                        std::uint16_t* original);
// Startup-only conversion of supported [K,N] public O or MLP weights
// into original [N,K]. All bits are preserved; allocations must be distinct.
// Supported (K,N): (2048,2560), (2048,1024), (2560,10240), (10240,2560),
// (1024,4096), (4096,1024).
cudaError_t TransposePublicLinearWeight(cudaStream_t stream, const std::uint16_t* packed,
                                        std::uint16_t* original, std::size_t input_features,
                                        std::size_t output_features);
} // namespace dm05

#endif
