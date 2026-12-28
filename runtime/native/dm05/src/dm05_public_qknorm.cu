#include "dm05_public_qknorm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace dm05 {
namespace {
__device__ float RoundBf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// One warp owns a head. This is the float32 mean reduction used by Torch
// Reduce.cuh for contiguous length-256 rows: four vector accumulators, then
// warp shuffles. A generic 256-element tree differs near BF16 rounding ties.
__global__ void PrefixQkNormRope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_weight,
                                 const __nv_bfloat16* k_weight, const __nv_bfloat16* cosine,
                                 const __nv_bfloat16* sine, __nv_bfloat16* query,
                                 __nv_bfloat16* key, __nv_bfloat16* value, std::size_t length) {
    const std::size_t head_row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (head_row >= length * 16)
        return;
    const std::size_t row = head_row / 16;
    const unsigned head = head_row % 16;
    float a[4], b[4], partial[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const std::size_t offset = row * 4096 + head * 256 + lane * 4 + j;
        a[j] = __bfloat162float(qkv[offset]);
        b[j] = __bfloat162float(qkv[offset + 128]);
        partial[j] = __fadd_rn(__fmul_rn(a[j], a[j]), __fmul_rn(b[j], b[j]));
    }
    if (head >= 12) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const std::size_t offset = ((head - 12) * length + row) * 256 + lane * 4 + j;
            value[offset] = __float2bfloat16_rn(a[j]);
            value[offset + 128] = __float2bfloat16_rn(b[j]);
        }
        return;
    }
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(partial[0], partial[1]), partial[2]), partial[3]);
#pragma unroll
    for (unsigned shift = 16; shift > 0; shift /= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, shift));
    }
    sum = __shfl_sync(0xffffffffU, sum, 0);
    const float rms = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0F / 256.0F), 1e-6F));
    const auto* weight = head < 8 ? q_weight : k_weight;
    auto* output = head < 8 ? query : key;
    const unsigned output_head = head < 8 ? head : head - 8;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned dimension = lane * 4 + j;
        const float wa = __fadd_rn(1.0F, __bfloat162float(weight[dimension]));
        const float wb = __fadd_rn(1.0F, __bfloat162float(weight[dimension + 128]));
        const float na = RoundBf16(__fmul_rn(__fmul_rn(a[j], rms), wa));
        const float nb = RoundBf16(__fmul_rn(__fmul_rn(b[j], rms), wb));
        const std::size_t rope = row * 256 + dimension;
        const float ca = __bfloat162float(cosine[rope]);
        const float cb = __bfloat162float(cosine[rope + 128]);
        const float sa = __bfloat162float(sine[rope]);
        const float sb = __bfloat162float(sine[rope + 128]);
        const float first = __fadd_rn(RoundBf16(__fmul_rn(na, ca)), RoundBf16(__fmul_rn(-nb, sa)));
        const float second = __fadd_rn(RoundBf16(__fmul_rn(nb, cb)), RoundBf16(__fmul_rn(na, sb)));
        const std::size_t offset = (output_head * length + row) * 256 + dimension;
        output[offset] = __float2bfloat16_rn(first);
        output[offset + 128] = __float2bfloat16_rn(second);
    }
}

__global__ void RopeTable(const float* inverse, __nv_bfloat16* cosine, __nv_bfloat16* sine,
                          std::size_t rows) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * 128)
        return;
    const std::size_t row = index / 128;
    const std::size_t dimension = index % 128;
    const float angle = __fmul_rn(static_cast<float>(row), inverse[dimension]);
    const auto c = __float2bfloat16_rn(cosf(angle));
    const auto s = __float2bfloat16_rn(sinf(angle));
    cosine[row * 256 + dimension] = c;
    cosine[row * 256 + dimension + 128] = c;
    sine[row * 256 + dimension] = s;
    sine[row * 256 + dimension + 128] = s;
}
} // namespace

cudaError_t PublicPrefixQkNormRope(const void* qkv, const void* q_weight, const void* k_weight,
                                   const void* cosine, const void* sine, void* query, void* key,
                                   void* value, std::size_t sequence_length, cudaStream_t stream) {
    if (!qkv || !q_weight || !k_weight || !cosine || !sine || !query || !key || !value ||
        !sequence_length || sequence_length > 1024) {
        return cudaErrorInvalidValue;
    }
    PrefixQkNormRope<<<(sequence_length * 16 + 7) / 8, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(q_weight),
        static_cast<const __nv_bfloat16*>(k_weight), static_cast<const __nv_bfloat16*>(cosine),
        static_cast<const __nv_bfloat16*>(sine), static_cast<__nv_bfloat16*>(query),
        static_cast<__nv_bfloat16*>(key), static_cast<__nv_bfloat16*>(value), sequence_length);
    return cudaGetLastError();
}

cudaError_t PublicRopeTable(const void* inverse_frequency, void* cosine, void* sine,
                            std::size_t rows, cudaStream_t stream) {
    if (!inverse_frequency || !cosine || !sine || !rows || rows > 1074) {
        return cudaErrorInvalidValue;
    }
    RopeTable<<<(rows * 128 + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(inverse_frequency), static_cast<__nv_bfloat16*>(cosine),
        static_cast<__nv_bfloat16*>(sine), rows);
    return cudaGetLastError();
}

std::array<float, 128> PublicRopeInverseFrequency(float theta, float factor) {
    std::array<float, 128> values{};
    for (std::size_t dimension = 0; dimension < values.size(); ++dimension) {
        const float exponent = static_cast<float>(2 * dimension) / 256.0F;
        values[dimension] = (1.0F / std::pow(theta, exponent)) / factor;
    }
    return values;
}
} // namespace dm05
