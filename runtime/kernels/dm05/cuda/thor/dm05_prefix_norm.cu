// Inference-only BF16 Gemma RMSNorm. Preserve the installed Liger 8-warp tree.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

union alignas(16) EightBF16 {
    uint4 packed;
    __nv_bfloat16 values[8];
};

template <int W, int R>
__global__ void rmsnorm(const __nv_bfloat16* __restrict__ x,
                        const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out,
                        int rows, float divisor, float eps) {
    constexpr int G = 8 / W;
    const int row_in_block = threadIdx.x / (32 * W);
    const int row = blockIdx.x * R + row_in_block;
    const int t = threadIdx.x % (32 * W);
    const int lane = t % 32;
    float values[G][16];
    float partial[G];
    __shared__ float sums[R][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int virtual_thread = t + g * 32 * W;
        const int col = virtual_thread * 8;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            EightBF16 v;
            v.packed = make_uint4(0, 0, 0, 0);
            if (row < rows && col + half * 2048 < 2560)
                v.packed = *reinterpret_cast<const uint4*>(x + row * 2560 + col + half * 2048);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                values[g][half * 8 + j] = __bfloat162float(v.values[j]);
        }
        float sum = __fmul_rn(values[g][1], values[g][1]);
        sum = __fmaf_rn(values[g][0], values[g][0], sum);
#pragma unroll
        for (int j = 2; j < 16; ++j)
            sum = __fmaf_rn(values[g][j], values[g][j], sum);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, delta));
        partial[g] = sum;
        if constexpr (W != 1) {
            if (lane == 0)
                sums[row_in_block][virtual_thread / 32] = sum;
        }
    }
    float sum;
    if constexpr (W == 1) {
        // Final 8-virtual-warp XOR 4,2,1 tree, entirely in registers.
        const float a = __fadd_rn(partial[0], partial[4]);
        const float b = __fadd_rn(partial[1], partial[5]);
        const float c = __fadd_rn(partial[2], partial[6]);
        const float d = __fadd_rn(partial[3], partial[7]);
        sum = __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
    } else {
        __syncthreads();
        // All warps read the eight partials; no second CTA barrier/broadcast.
        sum = sums[row_in_block][lane & 7];
#pragma unroll
        for (int delta = 4; delta; delta >>= 1)
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, delta));
    }
    float mean, inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(sum), "f"(divisor));
    // Match Liger's implicit-rounding PTX add: ptxas may contract the division
    // expansion's final multiply with epsilon, just as in the original kernel.
    mean = mean + eps;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean));
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int col = (t + g * 32 * W) * 8;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (row < rows && col + half * 2048 < 2560) {
                EightBF16 w, result;
                w.packed = *reinterpret_cast<const uint4*>(weight + col + half * 2048);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float offset_w = __fadd_rn(1.0f, __bfloat162float(w.values[j]));
                    const float normalized = __fmul_rn(values[g][half * 8 + j], inv);
                    result.values[j] = __float2bfloat16_rn(__fmul_rn(normalized, offset_w));
                }
                *reinterpret_cast<uint4*>(out + row * 2560 + col + half * 2048) = result.packed;
            }
        }
    }
}

template <int W>
int launch_rows(const void* x, const void* w, void* out, int rows, int r, float eps,
                cudaStream_t stream) {
#define LAUNCH(R)                                                                                  \
    case R:                                                                                        \
        rmsnorm<W, R><<<(rows + R - 1) / R, 32 * W * R, 0, stream>>>(                              \
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),            \
            static_cast<__nv_bfloat16*>(out), rows, 2560.0f, eps);                                 \
        break
    switch (r) {
        LAUNCH(1);
        LAUNCH(2);
        LAUNCH(4);
    default:
        return -1;
    }
#undef LAUNCH
    return static_cast<int>(cudaGetLastError());
}

extern "C" int dexinf_norm_bf16(const void* x, const void* w, void* out, int rows, int r, int warps,
                                float eps, cudaStream_t stream) {
    if (!x || !w || !out || rows <= 0)
        return -1;
    switch (warps) {
    case 1:
        return launch_rows<1>(x, w, out, rows, r, eps, stream);
    case 2:
        return launch_rows<2>(x, w, out, rows, r, eps, stream);
    case 4:
        return launch_rows<4>(x, w, out, rows, r, eps, stream);
    case 8:
        return launch_rows<8>(x, w, out, rows, r, eps, stream);
    default:
        return -1;
    }
}
