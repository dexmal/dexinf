#include "dm05_public_snapflow.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace dm05 {
namespace {
__global__ void ProjectionWeight(const __nv_bfloat16* input, float* output, std::size_t k,
                                 std::size_t n) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k * n)
        output[(i % n) * k + i / n] = __bfloat162float(input[i]);
}
__global__ void Convert(const __nv_bfloat16* input, float* output, std::size_t elements) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        output[i] = __bfloat162float(input[i]);
}
__global__ void Cast(const float* input, __nv_bfloat16* output, std::size_t elements) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        output[i] = __float2bfloat16_rn(input[i]);
}
__global__ void Update(const float* velocity, const __nv_bfloat16* noise, const __nv_bfloat16* mask,
                       float* output, std::size_t elements, std::size_t width, float clip) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) {
        const float v = velocity[i];
        if (!isfinite(v)) {
            output[i] = v;
            return;
        }
        const float m = __bfloat162float(mask[i % width]);
        const float clamped = fminf(clip, fmaxf(-clip, v));
        const float x = __bfloat162float(noise[i]); // already masked at upload
        output[i] = __fmul_rn(__fsub_rn(x, __fmul_rn(clamped, m)), m);
    }
}
} // namespace

cudaError_t PublicProjectionWeightFp32(const void* input, void* output, std::size_t k,
                                       std::size_t n, cudaStream_t stream) {
    if (!input || !output || !k || !n)
        return cudaErrorInvalidValue;
    ProjectionWeight<<<(k * n + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<float*>(output), k, n);
    return cudaGetLastError();
}
cudaError_t PublicBf16ToFp32(const void* input, void* output, std::size_t elements,
                             cudaStream_t stream) {
    if (!input || !output || !elements)
        return cudaErrorInvalidValue;
    Convert<<<(elements + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input),
                                                        static_cast<float*>(output), elements);
    return cudaGetLastError();
}
cudaError_t PublicFp32ToBf16(const void* input, void* output, std::size_t elements,
                             cudaStream_t stream) {
    if (!input || !output || !elements)
        return cudaErrorInvalidValue;
    Cast<<<(elements + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(input),
                                                     static_cast<__nv_bfloat16*>(output), elements);
    return cudaGetLastError();
}
cudaError_t PublicSnapflowUpdateFp32(const void* velocity, const void* noise, const void* mask,
                                     void* output, std::size_t elements, std::size_t width,
                                     float clip, cudaStream_t stream) {
    if (!velocity || !noise || !mask || !output || !elements || !width || elements % width ||
        !std::isfinite(clip) || clip <= 0)
        return cudaErrorInvalidValue;
    Update<<<(elements + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(velocity), static_cast<const __nv_bfloat16*>(noise),
        static_cast<const __nv_bfloat16*>(mask), static_cast<float*>(output), elements, width,
        clip);
    return cudaGetLastError();
}
} // namespace dm05
