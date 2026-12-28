#ifndef DEXINF_DM05_PREFIX_MLP_BF16_H_
#define DEXINF_DM05_PREFIX_MLP_BF16_H_

#include <cuda_runtime_api.h>
#include <cstddef>

namespace dm05 {
// PyTorch eager semantics: BF16 GEMM outputs, tanh GELU rounded to BF16,
// followed by a separate multiply rounded to BF16 before the down GEMM.
cudaError_t PrefixGeluMultiplyBf16(const void* gate, const void* up, void* output,
                                   std::size_t elements, cudaStream_t stream);
} // namespace dm05
#endif
