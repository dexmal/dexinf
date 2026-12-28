#include "dm05_prefix_mlp_bf16.h"
#include <cuda_bf16.h>
#include <cmath>

namespace dm05 {
namespace {
__global__ void GeluMultiply(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                             __nv_bfloat16* output, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float x = __bfloat162float(gate[i]);
    constexpr float beta = 0.7978845608028654F;
    constexpr float kappa = 0.044715F;
    const float cube = x * x * x;
    const float activation = 0.5F * x * (1.0F + tanhf(beta * (x + kappa * cube)));
    const auto rounded_activation = __float2bfloat16_rn(activation);
    output[i] = __float2bfloat16_rn(__bfloat162float(rounded_activation) * __bfloat162float(up[i]));
}
} // namespace

cudaError_t PrefixGeluMultiplyBf16(const void* gate, const void* up, void* output,
                                   std::size_t elements, cudaStream_t stream) {
    if (!gate || !up || !output || elements == 0)
        return cudaErrorInvalidValue;
    GeluMultiply<<<(elements + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(output), elements);
    return cudaGetLastError();
}
} // namespace dm05
