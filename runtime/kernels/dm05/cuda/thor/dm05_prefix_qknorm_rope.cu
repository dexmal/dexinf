// Thor prefix QKV postprocessing. GEMM remains with the existing library backend.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

union alignas(16) BF16x8 {
    uint4 packed;
    __nv_bfloat16 values[8];
};

union alignas(16) Halfx8 {
    uint4 packed;
    __half values[8];
};

template <int HeadsPerCTA, bool Cache>
__global__ void
qknorm_rope_vector(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qw,
                   const __nv_bfloat16* __restrict__ kw, const __nv_bfloat16* __restrict__ cos,
                   const __nv_bfloat16* __restrict__ sin, __half* __restrict__ q,
                   __half* __restrict__ k, __half* __restrict__ v, __nv_bfloat16* __restrict__ ck,
                   __nv_bfloat16* __restrict__ cv, int rows, int seq_len, float eps) {
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * HeadsPerCTA + threadIdx.x / 32;
    // Every participating warp is complete, including the final CTA.
    if (idx >= rows * 16)
        return;
    const int row = idx / 16;
    const int head = idx % 16;
    const int batch = row / seq_len;
    const int token = row % seq_len;
    const int col = lane * 8;
    BF16x8 input;
    input.packed = *reinterpret_cast<const uint4*>(qkv + row * 4096 + head * 256 + col);
    float raw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        raw[j] = __bfloat162float(input.values[j]);

    if (head < 12) {
        // Original dimension XOR order: 16,8,4,2,1,128,64,32. For col=lane*8+j,
        // first two steps exchange lanes; next three reduce local elements;
        // final three exchange lanes. Preserve every FP32 addition boundary.
        float sums[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = __fmul_rn(raw[j], raw[j]);
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 2));
            sums[j] = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, 1));
        }
        const float a = __fadd_rn(sums[0], sums[4]);
        const float b = __fadd_rn(sums[1], sums[5]);
        const float c = __fadd_rn(sums[2], sums[6]);
        const float d = __fadd_rn(sums[3], sums[7]);
        float total = __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
#pragma unroll
        for (int delta = 16; delta >= 4; delta >>= 1)
            total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, delta));
        const float mean = __fadd_rn(__fmul_rn(total, 1.f / 256.f), eps);
        float inv;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean));

        BF16x8 weight, cosine, sine;
        weight.packed = *reinterpret_cast<const uint4*>((head < 8 ? qw : kw) + col);
        cosine.packed = *reinterpret_cast<const uint4*>(cos + row * 256 + col);
        sine.packed = *reinterpret_cast<const uint4*>(sin + row * 256 + col);
        float norm[8], rotate_source[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float scaled = __fmul_rn(raw[j], inv);
            const float w = __fadd_rn(1.f, __bfloat162float(weight.values[j]));
            norm[j] = __fmul_rn(scaled, w);
            // Upper-half lanes send the negative rotation to lower-half lanes.
            // fma(-scaled,w,+0) preserves the reference compiler's signed zero.
            rotate_source[j] = lane >= 16 ? __fmaf_rn(-scaled, w, 0.f) : norm[j];
        }
        Halfx8 result;
        BF16x8 cache_result;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float rot = __shfl_xor_sync(0xffffffff, rotate_source[j], 16);
            const float value = __fmaf_rn(norm[j], __bfloat162float(cosine.values[j]),
                                          __fmul_rn(rot, __bfloat162float(sine.values[j])));
            result.values[j] = __float2half_rn(value);
            if constexpr (Cache)
                if (head >= 8)
                    cache_result.values[j] = __float2bfloat16_rn(value);
        }
        const int out_head = head < 8 ? head : head - 8;
        const int out_heads = head < 8 ? 8 : 4;
        const int offset = ((batch * out_heads + out_head) * seq_len + token) * 256 + col;
        *reinterpret_cast<uint4*>((head < 8 ? q : k) + offset) = result.packed;
        if constexpr (Cache)
            if (head >= 8)
                *reinterpret_cast<uint4*>(ck + offset) = cache_result.packed;
    } else {
        Halfx8 result;
        BF16x8 cache_result;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            result.values[j] = __float2half_rn(raw[j]);
            if constexpr (Cache)
                cache_result.values[j] = __float2bfloat16_rn(__half2float(result.values[j]));
        }
        const int offset = ((batch * 4 + head - 12) * seq_len + token) * 256 + col;
        *reinterpret_cast<uint4*>(v + offset) = result.packed;
        if constexpr (Cache)
            *reinterpret_cast<uint4*>(cv + offset) = cache_result.packed;
    }
}

template <bool Cache>
int launch(const void* x, const void* qw, const void* kw, const void* cos, const void* sin, void* q,
           void* k, void* v, void* ck, void* cv, int rows, int seq_len, float eps, int heads,
           cudaStream_t stream) {
#define LAUNCH(H)                                                                                  \
    case H:                                                                                        \
        qknorm_rope_vector<H, Cache><<<(rows * 16 + H - 1) / H, H * 32, 0, stream>>>(              \
            static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(qw),           \
            static_cast<const __nv_bfloat16*>(kw), static_cast<const __nv_bfloat16*>(cos),         \
            static_cast<const __nv_bfloat16*>(sin), static_cast<__half*>(q),                       \
            static_cast<__half*>(k), static_cast<__half*>(v), static_cast<__nv_bfloat16*>(ck),     \
            static_cast<__nv_bfloat16*>(cv), rows, seq_len, eps);                                  \
        break
    switch (heads) {
        LAUNCH(1);
        LAUNCH(2);
        LAUNCH(4);
        LAUNCH(8);
    default:
        return -1;
    }
#undef LAUNCH
    return static_cast<int>(cudaGetLastError());
}

extern "C" int dexinf_qknorm_rope(const void* x, const void* qw, const void* kw, const void* cos,
                                  const void* sin, void* q, void* k, void* v, void* ck, void* cv,
                                  int rows, int seq_len, float eps, int heads,
                                  cudaStream_t stream) {
    if (ck)
        return launch<true>(x, qw, kw, cos, sin, q, k, v, ck, cv, rows, seq_len, eps, heads,
                            stream);
    return launch<false>(x, qw, kw, cos, sin, q, k, v, ck, cv, rows, seq_len, eps, heads, stream);
}
