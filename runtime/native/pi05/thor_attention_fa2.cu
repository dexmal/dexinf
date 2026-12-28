/******************************************************************************
 * DM05 exact Prefix mask specialization over the FlashAttention-2 CuTe
 * mainloop.  The FA2 and CUTLASS headers are external build dependencies;
 * this file owns the model-independent row-prefix
 * mask and the fixed Thor launch envelope.
 *
 * FlashAttention-2 is Copyright (c) 2023-2024 Tri Dao and is used under its
 * BSD-3-Clause license.
 ******************************************************************************/

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#define FLASH_NAMESPACE pi05_prefix_fa2
#include "flash_attn/flash_fwd_kernel.h"

namespace pi05_prefix_fa2 {

using namespace cute;

__forceinline__ __device__ uint32_t float_bits(float value) {
    union {
        float floating;
        uint32_t bits;
    } converter{value};
    return converter.bits;
}

// Pi05 prefix attention is bidirectional over every valid prefix key.
// The runtime validates a leading valid span, optionally with the 968-token
// profile's masked third camera at [512, 768) before the text tokens.
template <> struct Mask<false, true, true> {
    const int max_seqlen_k;
    const int valid_length;
    const int first_start;
    const int first_end;

    __forceinline__ __device__ Mask(const int max_seqlen_k, const int /*max_seqlen_q*/,
                                    const int /*window_size_left*/, const int /*window_size_right*/,
                                    const float packed_metadata)
        : max_seqlen_k(max_seqlen_k),
          valid_length(float_bits(packed_metadata) == 0
                           ? 0
                           : ((float_bits(packed_metadata) & 1023) == 0
                                  ? 1024
                                  : float_bits(packed_metadata) & 1023)),
          first_start((float_bits(packed_metadata) >> 10) & 1023), first_end(first_start + 256) {}

    template <bool CausalMask = false, bool IsEvenMN = true, typename Engine, typename Layout>
    __forceinline__ __device__ void apply_mask(Tensor<Engine, Layout>& tensor_,
                                               const int column_offset, const int row_offset,
                                               const int warp_row_stride) {
        static_assert(Layout::rank == 3, "Only rank-3 MMA accumulators supported");
        static_assert(decltype(size<0>(tensor_))::value == 4,
                      "First accumulator dimension must be four");
        Tensor tensor = make_tensor(tensor_.data(),
                                    pi05_prefix_fa2::convert_layout_acc_rowcol(tensor_.layout()));
        const int lane = threadIdx.x % 32;
        const int lane_column_offset = column_offset + (lane % 4) * 2;
#pragma unroll
        for (int mi = 0; mi < size<0, 1>(tensor); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
#pragma unroll
            for (int i = 0; i < size<0, 0>(tensor); ++i) {
                const int row = row_base + i * 8;
                int row_end = (row < valid_length && !(row >= first_start && row < first_end))
                                  ? valid_length
                                  : 0;
                row_end = min(row_end, min(valid_length, max_seqlen_k));
#pragma unroll
                for (int nj = 0; nj < size<1, 1>(tensor); ++nj) {
                    const int column_base = lane_column_offset + nj * 8;
#pragma unroll
                    for (int j = 0; j < size<1, 0>(tensor); ++j) {
                        const int column = column_base + j;
                        if (column >= row_end || (column >= first_start && column < first_end)) {
                            tensor(make_coord(i, mi), make_coord(j, nj)) = -INFINITY;
                        }
                    }
                }
            }
        }
    }
};

} // namespace pi05_prefix_fa2

#include "flash_attn/flash_fwd_launch_template.h"

namespace {

constexpr int kHeadDim = 256;
constexpr int kQueryHeads = 8;
constexpr int kKvHeads = 1;
constexpr int kMissingGroup = 1023;

inline int round_up_128(int value) {
    return ((value + 127) / 128) * 128;
}

} // namespace

__global__ void pi05_prepare_prefix_metadata_kernel(const float* mask, float* metadata,
                                                    int sequence) {
    __shared__ int valid_end;
    if (threadIdx.x == 0)
        valid_end = 0;
    __syncthreads();
    int local = 0;
    for (int i = threadIdx.x; i < sequence; i += blockDim.x)
        if (mask[i] == 0.f)
            local = max(local, i + 1);
    for (int offset = 16; offset; offset >>= 1)
        local = max(local, __shfl_down_sync(0xffffffff, local, offset));
    if ((threadIdx.x & 31) == 0)
        atomicMax(&valid_end, local);
    __syncthreads();
    if (threadIdx.x < kQueryHeads)
        // FA2 transports metadata through its floating-point ALiBi slot. A bare
        // length would be a subnormal float and flush to zero under fast math.
        // Keep the high sentinel so the carrier stays a normal finite float.
        // The first group encodes the optional masked 256-token image slot.
        reinterpret_cast<uint32_t*>(metadata)[threadIdx.x] =
            valid_end | ((sequence == 968 && mask[512] != 0.f ? 512 : kMissingGroup) << 10) |
            (kMissingGroup << 20);
}
int pi05_prepare_prefix_attention_metadata(const void* mask, void* metadata, int sequence,
                                           cudaStream_t stream) {
    pi05_prepare_prefix_metadata_kernel<<<1, 256, 0, stream>>>(
        static_cast<const float*>(mask), static_cast<float*>(metadata), sequence);
    return static_cast<int>(cudaGetLastError());
}

int pi05_prefix_attention_fa2(const void* query, const void* key, const void* value,
                              const void* packed_metadata, void* output, void* softmax_lse,
                              int sequence, float scale, cudaStream_t stream) {
    pi05_prefix_fa2::Flash_fwd_params params = {};
    params.q_ptr = const_cast<void*>(query);
    params.k_ptr = const_cast<void*>(key);
    params.v_ptr = const_cast<void*>(value);
    params.o_ptr = output;
    params.softmax_lse_ptr = softmax_lse;

    params.q_batch_stride = kQueryHeads * sequence * kHeadDim;
    params.k_batch_stride = kKvHeads * sequence * kHeadDim;
    params.v_batch_stride = kKvHeads * sequence * kHeadDim;
    params.o_batch_stride = sequence * kQueryHeads * kHeadDim;
    params.q_row_stride = kQueryHeads * kHeadDim;
    params.k_row_stride = kHeadDim;
    params.v_row_stride = kHeadDim;
    params.o_row_stride = kQueryHeads * kHeadDim;
    params.q_head_stride = kHeadDim;
    params.k_head_stride = sequence * kHeadDim;
    params.v_head_stride = sequence * kHeadDim;
    params.o_head_stride = kHeadDim;

    params.b = 1;
    params.h = kQueryHeads;
    params.h_k = kKvHeads;
    params.h_h_k_ratio = kQueryHeads / kKvHeads;
    params.seqlen_q = sequence;
    params.seqlen_k = sequence;
    params.total_q = sequence;
    params.seqlen_q_rounded = round_up_128(sequence);
    params.seqlen_k_rounded = round_up_128(sequence);
    params.d = kHeadDim;
    params.d_rounded = kHeadDim;

    // scale_softmax only adjusts the optional LSE output.  Keeping it at one
    // preserves the metadata float's bits when FA2 loads the ALiBi slot; the
    // actual attention scale is applied through scale_softmax_log2 below.
    params.scale_softmax = 1.0f;
    params.scale_softmax_log2 = scale * 1.4426950408889634f;
    params.scale_softmax_rp_dropout = scale;
    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    params.softcap = 0.0f;
    params.is_bf16 = true;
    params.is_causal = false;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;
    // A full local window selects FA2's all-masked-row-safe softmax path without
    // pruning any KV block; the specialized Mask supplies the real predicate.
    params.window_size_left = 2048;
    params.window_size_right = 2048;
    params.alibi_slopes_ptr = const_cast<void*>(packed_metadata);
    params.alibi_slopes_batch_stride = 0;

    using Traits = Flash_fwd_kernel_traits<kHeadDim, 64, 64, 4, false, false, cutlass::bfloat16_t>;
    auto kernel = &pi05_prefix_fa2::flash_fwd_kernel<Traits, false, false, true, true, false, true,
                                                     false, false>;
    constexpr int shared_bytes = Traits::kSmemSize;
    cudaError_t result =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (result != cudaSuccess) {
        return static_cast<int>(result);
    }
    const dim3 grid((sequence + Traits::kBlockM - 1) / Traits::kBlockM, 1, kQueryHeads);
    kernel<<<grid, Traits::kNThreads, shared_bytes, stream>>>(params);
    return static_cast<int>(cudaGetLastError());
}
