#include "dm05_public_prefix_postnorm.h"
#include <cstdint>
#include <initializer_list>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dm05 {
namespace {
constexpr int H = 2560;
__device__ __forceinline__ float Sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value = __fadd_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
    return value;
}
__device__ __forceinline__ float Finish(float* accum) {
    float sum = __fadd_rn(accum[0], accum[1]);
    sum = __fadd_rn(sum, accum[2]);
    sum = __fadd_rn(sum, accum[3]);
    sum = Sum(sum);
    float rms = 0.0f;
    if (threadIdx.x == 0)
        rms = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / H), 1.0e-6f));
    return __shfl_sync(0xffffffffU, rms, 0);
}
template <bool PreMlpNorm>
__global__ void Kernel(const __nv_bfloat16* attn, const __nv_bfloat16* hidden,
                       const __nv_bfloat16* post_weight, const __nv_bfloat16* pre_weight,
                       __nv_bfloat16* residual, __nv_bfloat16* mlp, int rows) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows)
        return;
    const long long start = static_cast<long long>(row) * H;
    float squares[4] = {0, 0, 0, 0};
    for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = __bfloat162float(attn[start + vector * 4 + j]);
            squares[j] = __fadd_rn(squares[j], __fmul_rn(x, x));
        }
    }
    const float post_rms = Finish(squares);
    float residual_squares[4] = {0, 0, 0, 0};
    for (int vector = lane; vector < H / 4; vector += 32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int h = vector * 4 + j;
            float normalized = __fmul_rn(__fmul_rn(__bfloat162float(attn[start + h]), post_rms),
                                         __fadd_rn(1.0f, __bfloat162float(post_weight[h])));
            normalized = __bfloat162float(__float2bfloat16_rn(normalized));
            float value = __fadd_rn(__bfloat162float(hidden[start + h]), normalized);
            const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
            residual[start + h] = rounded;
            if constexpr (PreMlpNorm) {
                value = __bfloat162float(rounded);
                residual_squares[j] = __fadd_rn(residual_squares[j], __fmul_rn(value, value));
            }
        }
    }
    if constexpr (PreMlpNorm) {
        const float pre_rms = Finish(residual_squares);
        __syncwarp(); // The final strided read differs from the vectorized producer lanes.
        for (int h = lane; h < H; h += 32) {
            const float value = __bfloat162float(residual[start + h]);
            mlp[start + h] = __float2bfloat16_rn(__fmul_rn(
                __fmul_rn(value, pre_rms), __fadd_rn(1.0f, __bfloat162float(pre_weight[h]))));
        }
    }
}
} // namespace
namespace {
bool Overlaps(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) {
    const auto a = reinterpret_cast<std::uintptr_t>(first);
    const auto b = reinterpret_cast<std::uintptr_t>(second);
    return a <= b ? b - a < first_bytes : a - b < second_bytes;
}
} // namespace
cudaError_t PublicPrefixPostAttentionNorm(const void* attention, const void* hidden,
                                          const void* post_weight, const void* pre_weight,
                                          void* residual, void* mlp_input, std::size_t rows,
                                          cudaStream_t stream) {
    if (!attention || !hidden || !post_weight || !pre_weight || !residual || !mlp_input ||
        (rows != 576 && rows != 704 && rows != 768 && rows != 896 && rows != 1024))
        return cudaErrorInvalidValue;
    const std::size_t bytes = rows * H * sizeof(__nv_bfloat16);
    const std::size_t weight_bytes = H * sizeof(__nv_bfloat16);
    for (void* output : {residual, mlp_input}) {
        if (Overlaps(output, bytes, attention, bytes) || Overlaps(output, bytes, hidden, bytes) ||
            Overlaps(output, bytes, post_weight, weight_bytes) ||
            Overlaps(output, bytes, pre_weight, weight_bytes))
            return cudaErrorInvalidValue;
    }
    if (Overlaps(residual, bytes, mlp_input, bytes))
        return cudaErrorInvalidValue;
    for (const void* ptr :
         {attention, hidden, post_weight, pre_weight, static_cast<const void*>(residual),
          static_cast<const void*>(mlp_input)}) {
        if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(__nv_bfloat16))
            return cudaErrorInvalidValue;
    }
    Kernel<true><<<(rows + 3) / 4, dim3(32, 4), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attention), static_cast<const __nv_bfloat16*>(hidden),
        static_cast<const __nv_bfloat16*>(post_weight),
        static_cast<const __nv_bfloat16*>(pre_weight), static_cast<__nv_bfloat16*>(residual),
        static_cast<__nv_bfloat16*>(mlp_input), static_cast<int>(rows));
    return cudaGetLastError();
}
cudaError_t PublicPrefixPostFeedForwardNorm(const void* mlp_output, const void* residual,
                                            const void* norm_weight, void* hidden_output,
                                            std::size_t rows, cudaStream_t stream) {
    if (!mlp_output || !residual || !norm_weight || !hidden_output ||
        (rows != 576 && rows != 704 && rows != 768 && rows != 896 && rows != 1024))
        return cudaErrorInvalidValue;
    const std::size_t bytes = rows * H * sizeof(__nv_bfloat16);
    if (Overlaps(hidden_output, bytes, mlp_output, bytes) ||
        Overlaps(hidden_output, bytes, residual, bytes) ||
        Overlaps(hidden_output, bytes, norm_weight, H * sizeof(__nv_bfloat16)))
        return cudaErrorInvalidValue;
    for (const void* ptr :
         {mlp_output, residual, norm_weight, static_cast<const void*>(hidden_output)}) {
        if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(__nv_bfloat16))
            return cudaErrorInvalidValue;
    }
    Kernel<false><<<(rows + 3) / 4, dim3(32, 4), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(mlp_output), static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(norm_weight), nullptr,
        static_cast<__nv_bfloat16*>(hidden_output), nullptr, static_cast<int>(rows));
    return cudaGetLastError();
}
} // namespace dm05
