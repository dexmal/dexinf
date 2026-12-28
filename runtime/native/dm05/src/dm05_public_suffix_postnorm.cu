#include "dm05_public_suffix_postnorm.h"

#include <array>
#include <cstdint>
#include <limits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dm05 {
namespace {
constexpr int H = 1024;

// Match pinned Torch's contiguous FP32 mean (Reduce.cuh): M50 uses 32
// reduction lanes; M10 uses 64. Simulate both halves of that 64-lane tree in
// one warp, combining their four sequential accumulators before warp-down.
// This preserves the FP32 reduction rounding without cross-warp barriers.
__device__ __forceinline__ float InverseRms(float* accumulators, bool two_halves) {
    float sum = __fadd_rn(accumulators[0], accumulators[1]);
    sum = __fadd_rn(sum, accumulators[2]);
    sum = __fadd_rn(sum, accumulators[3]);
    if (two_halves) {
        float second = __fadd_rn(accumulators[4], accumulators[5]);
        second = __fadd_rn(second, accumulators[6]);
        second = __fadd_rn(second, accumulators[7]);
        sum = __fadd_rn(sum, second);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, offset));
    float inverse = 0.0f;
    if (threadIdx.x == 0)
        inverse = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / H), 1.0e-6f));
    return __shfl_sync(0xffffffffU, inverse, 0);
}

template <bool PreMlpNorm>
__global__ void PostNormKernel(const __nv_bfloat16* attention, const __nv_bfloat16* hidden,
                               const __nv_bfloat16* gate, const __nv_bfloat16* post_weight,
                               const __nv_bfloat16* modulation, __nv_bfloat16* residual,
                               __nv_bfloat16* mlp_input, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows)
        return;
    const int start = row * H;
    float squares[8] = {};
    const bool two_halves = rows == 10;
    for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float value = __bfloat162float(attention[start + vector * 4 + j]);
            const int slot = j + (two_halves ? ((vector / 32) % 2) * 4 : 0);
            squares[slot] = __fadd_rn(squares[slot], __fmul_rn(value, value));
        }
    }
    const float post_rms = InverseRms(squares, two_halves);
    // Every lane has finished reading the full row for RMS before any in-place
    // attention overwrite. The following elementwise producers are disjoint.
    float residual_squares[8] = {};
    for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int index = vector * 4 + j;
            float normalized =
                __fmul_rn(__fmul_rn(__bfloat162float(attention[start + index]), post_rms),
                          __fadd_rn(1.0f, __bfloat162float(post_weight[index])));
            normalized = __bfloat162float(__float2bfloat16_rn(normalized));
            const float product = __bfloat162float(
                __float2bfloat16_rn(__fmul_rn(normalized, __bfloat162float(gate[index]))));
            const __nv_bfloat16 rounded =
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(hidden[start + index]), product));
            residual[start + index] = rounded;
            if constexpr (PreMlpNorm) {
                const float value = __bfloat162float(rounded);
                const int slot = j + (two_halves ? ((vector / 32) % 2) * 4 : 0);
                residual_squares[slot] = __fadd_rn(residual_squares[slot], __fmul_rn(value, value));
            }
        }
    }
    if constexpr (PreMlpNorm) {
        const float pre_rms = InverseRms(residual_squares, two_halves);
        __syncwarp(); // Strided consumers differ from vectorized producer lanes.
        for (int index = lane; index < H; index += 32) {
            float value = __fmul_rn(__bfloat162float(residual[start + index]), pre_rms);
            value = __fmul_rn(value, __fadd_rn(1.0f, __bfloat162float(modulation[index])));
            value = __fadd_rn(value, __bfloat162float(modulation[H + index]));
            mlp_input[start + index] = __float2bfloat16_rn(value);
        }
    }
}

__global__ void AdaptiveNormKernel(const __nv_bfloat16* hidden, const __nv_bfloat16* modulation,
                                   __nv_bfloat16* output, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows)
        return;
    const int start = row * H;
    const bool two_halves = rows == 10;
    float squares[8] = {};
    for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float value = __bfloat162float(hidden[start + vector * 4 + j]);
            const int slot = j + (two_halves ? ((vector / 32) % 2) * 4 : 0);
            squares[slot] = __fadd_rn(squares[slot], __fmul_rn(value, value));
        }
    }
    const float inverse_rms = InverseRms(squares, two_halves);
    for (int index = lane; index < H; index += 32) {
        float value = __fmul_rn(__bfloat162float(hidden[start + index]), inverse_rms);
        value = __fmul_rn(value, __fadd_rn(1.0f, __bfloat162float(modulation[index])));
        value = __fadd_rn(value, __bfloat162float(modulation[H + index]));
        output[start + index] = __float2bfloat16_rn(value);
    }
}

struct Range {
    const void* pointer;
    std::size_t bytes;
};
bool ValidRange(Range range) {
    const auto address = reinterpret_cast<std::uintptr_t>(range.pointer);
    return range.pointer && address % alignof(__nv_bfloat16) == 0 &&
           address <= std::numeric_limits<std::uintptr_t>::max() - range.bytes;
}
bool Overlaps(Range first, Range second) {
    const auto a = reinterpret_cast<std::uintptr_t>(first.pointer);
    const auto b = reinterpret_cast<std::uintptr_t>(second.pointer);
    return a <= b ? b - a < first.bytes : a - b < second.bytes;
}
} // namespace

cudaError_t PublicSuffixPostAttentionNorm(const void* attention, const void* hidden,
                                          const void* attention_gate, const void* post_weight,
                                          const void* mlp_modulation, void* residual,
                                          void* mlp_input, std::size_t rows, cudaStream_t stream) {
    if (rows == 0 || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const std::size_t bytes = rows * H * sizeof(__nv_bfloat16);
    constexpr std::size_t weight_bytes = H * sizeof(__nv_bfloat16);
    const std::array<Range, 5> inputs{{{attention, bytes},
                                       {hidden, bytes},
                                       {attention_gate, weight_bytes},
                                       {post_weight, weight_bytes},
                                       {mlp_modulation, 3U * weight_bytes}}};
    const std::array<Range, 2> outputs{{{residual, bytes}, {mlp_input, bytes}}};
    for (const auto& input : inputs)
        if (!ValidRange(input))
            return cudaErrorInvalidValue;
    for (const auto& output : outputs)
        if (!ValidRange(output))
            return cudaErrorInvalidValue;
    if (Overlaps(outputs[0], outputs[1]))
        return cudaErrorInvalidValue;
    for (std::size_t out = 0; out < outputs.size(); ++out) {
        for (std::size_t in = 0; in < inputs.size(); ++in) {
            if (out == 0 && in == 0 && residual == attention)
                continue;
            if (Overlaps(outputs[out], inputs[in]))
                return cudaErrorInvalidValue;
        }
    }
    PostNormKernel<true><<<(rows + 3U) / 4U, dim3(32, 4), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attention), static_cast<const __nv_bfloat16*>(hidden),
        static_cast<const __nv_bfloat16*>(attention_gate),
        static_cast<const __nv_bfloat16*>(post_weight),
        static_cast<const __nv_bfloat16*>(mlp_modulation), static_cast<__nv_bfloat16*>(residual),
        static_cast<__nv_bfloat16*>(mlp_input), static_cast<int>(rows));
    return cudaGetLastError();
}

cudaError_t PublicSuffixPostFeedForwardNorm(const void* mlp_output, const void* residual,
                                            const void* mlp_gate, const void* post_weight,
                                            void* hidden_output, std::size_t rows,
                                            cudaStream_t stream) {
    if (rows == 0 || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const std::size_t bytes = rows * H * sizeof(__nv_bfloat16);
    constexpr std::size_t weight_bytes = H * sizeof(__nv_bfloat16);
    const std::array<Range, 4> inputs{{{mlp_output, bytes},
                                       {residual, bytes},
                                       {mlp_gate, weight_bytes},
                                       {post_weight, weight_bytes}}};
    const Range output{hidden_output, bytes};
    if (!ValidRange(output))
        return cudaErrorInvalidValue;
    for (const auto& input : inputs)
        if (!ValidRange(input) || Overlaps(output, input))
            return cudaErrorInvalidValue;
    PostNormKernel<false><<<(rows + 3U) / 4U, dim3(32, 4), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(mlp_output), static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(mlp_gate), static_cast<const __nv_bfloat16*>(post_weight),
        nullptr, static_cast<__nv_bfloat16*>(hidden_output), nullptr, static_cast<int>(rows));
    return cudaGetLastError();
}
cudaError_t PublicSuffixAdaptiveNorm(const void* hidden, const void* modulation, void* output,
                                     std::size_t rows, cudaStream_t stream) {
    if (rows == 0 || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const std::size_t bytes = rows * H * sizeof(__nv_bfloat16);
    const Range input{hidden, bytes};
    const Range parameters{modulation, 3U * H * sizeof(__nv_bfloat16)};
    const Range result{output, bytes};
    if (!ValidRange(input) || !ValidRange(parameters) || !ValidRange(result) ||
        Overlaps(input, parameters) || Overlaps(input, result) || Overlaps(parameters, result))
        return cudaErrorInvalidValue;
    AdaptiveNormKernel<<<(rows + 3U) / 4U, dim3(32, 4), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(modulation),
        static_cast<__nv_bfloat16*>(output), static_cast<int>(rows));
    return cudaGetLastError();
}
} // namespace dm05
