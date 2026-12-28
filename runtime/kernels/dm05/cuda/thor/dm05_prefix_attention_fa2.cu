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

#define FLASH_NAMESPACE dm05_prefix_fa2
#include "flash_attn/flash_fwd_kernel.h"

namespace dm05_prefix_fa2 {

using namespace cute;

__forceinline__ __device__ uint32_t float_bits(float value) {
    union {
        float floating;
        uint32_t bits;
    } converter{value};
    return converter.bits;
}

// The exact Gemma3 Prefix predicate is causal OR same-image-group.  Image
// groups are contiguous, so each row sees one prefix: q + 1 for ordinary
// tokens and the group end for image tokens.  This model has two contiguous
// image groups containing exactly 256 tokens each.  A preparation kernel
// packs the leading valid length and the starts of at most two groups into the
// bits of one float carried by FA2's otherwise-unused ALiBi pointer:
//   valid[9:0] | first_start[19:10] | second_start[29:20]
// Zero metadata denotes an empty prefix. Otherwise valid==0 denotes 1024.
// Keeping the high two bits clear avoids NaN/Inf in the ALiBi float carrier.
template <> struct Mask<false, true, true> {
    const int max_seqlen_k;
    const int valid_length;
    const int first_start;
    const int first_end;
    const int second_start;
    const int second_end;

    __forceinline__ __device__ Mask(const int max_seqlen_k, const int /*max_seqlen_q*/,
                                    const int /*window_size_left*/, const int /*window_size_right*/,
                                    const float packed_metadata)
        : max_seqlen_k(max_seqlen_k),
          valid_length(float_bits(packed_metadata) == 0
                           ? 0
                           : ((float_bits(packed_metadata) & 1023) == 0
                                  ? 1024
                                  : float_bits(packed_metadata) & 1023)),
          first_start((float_bits(packed_metadata) >> 10) & 1023), first_end(first_start + 256),
          second_start((float_bits(packed_metadata) >> 20) & 1023), second_end(second_start + 256) {
    }

    template <bool CausalMask = false, bool IsEvenMN = true, typename Engine, typename Layout>
    __forceinline__ __device__ void apply_mask(Tensor<Engine, Layout>& tensor_,
                                               const int column_offset, const int row_offset,
                                               const int warp_row_stride) {
        static_assert(Layout::rank == 3, "Only rank-3 MMA accumulators supported");
        static_assert(decltype(size<0>(tensor_))::value == 4,
                      "First accumulator dimension must be four");
        Tensor tensor = make_tensor(tensor_.data(),
                                    dm05_prefix_fa2::convert_layout_acc_rowcol(tensor_.layout()));
        const int lane = threadIdx.x % 32;
        const int lane_column_offset = column_offset + (lane % 4) * 2;
#pragma unroll
        for (int mi = 0; mi < size<0, 1>(tensor); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
#pragma unroll
            for (int i = 0; i < size<0, 0>(tensor); ++i) {
                const int row = row_base + i * 8;
                int row_end = row < valid_length ? row + 1 : 0;
                if (row_end > 0 && row >= first_start && row < first_end) {
                    row_end = first_end;
                } else if (row_end > 0 && row >= second_start && row < second_end) {
                    row_end = second_end;
                }
                row_end = min(row_end, min(valid_length, max_seqlen_k));
#pragma unroll
                for (int nj = 0; nj < size<1, 1>(tensor); ++nj) {
                    const int column_base = lane_column_offset + nj * 8;
#pragma unroll
                    for (int j = 0; j < size<1, 0>(tensor); ++j) {
                        const int column = column_base + j;
                        if (column >= row_end) {
                            tensor(make_coord(i, mi), make_coord(j, nj)) = -INFINITY;
                        }
                    }
                }
            }
        }
    }
};

} // namespace dm05_prefix_fa2

#include "flash_attn/flash_fwd_launch_template.h"

namespace {

constexpr int kHeadDim = 256;
constexpr int kQueryHeads = 8;
constexpr int kKvHeads = 4;
constexpr int kMissingGroup = 1023;

inline int round_up_128(int value) {
    return ((value + 127) / 128) * 128;
}

} // namespace

__global__ void dm05_prepare_prefix_metadata_kernel(const int64_t* __restrict__ valid_mask,
                                                    const int64_t* __restrict__ token_type_ids,
                                                    float* __restrict__ packed_metadata,
                                                    int sequence) {
    __shared__ uint32_t metadata;
    if (threadIdx.x == 0) {
        int valid_length = 0;
        while (valid_length < sequence && valid_mask[valid_length] != 0) {
            ++valid_length;
        }
        int first_start = kMissingGroup;
        int second_start = kMissingGroup;
        bool previous_image = false;
        for (int index = 0; index < valid_length; ++index) {
            const bool image = token_type_ids[index] == 1;
            if (image && !previous_image) {
                if (first_start == kMissingGroup) {
                    first_start = index;
                } else if (second_start == kMissingGroup) {
                    second_start = index;
                }
            }
            previous_image = image;
        }
        metadata = (static_cast<uint32_t>(valid_length) & 1023) |
                   (static_cast<uint32_t>(first_start) << 10) |
                   (static_cast<uint32_t>(second_start) << 20);
        if (valid_length == 0)
            metadata = 0;
    }
    __syncthreads();
    if (threadIdx.x < kQueryHeads) {
        reinterpret_cast<uint32_t*>(packed_metadata)[threadIdx.x] = metadata;
    }
}

int dm05_prepare_prefix_attention_metadata(const void* valid_mask, const void* token_type_ids,
                                           void* packed_metadata, int sequence,
                                           cudaStream_t stream) {
    dm05_prepare_prefix_metadata_kernel<<<1, 32, 0, stream>>>(
        static_cast<const int64_t*>(valid_mask), static_cast<const int64_t*>(token_type_ids),
        static_cast<float*>(packed_metadata), sequence);
    return static_cast<int>(cudaGetLastError());
}

int dm05_prefix_attention_fa2(const void* query, const void* key, const void* value,
                              const void* packed_second_group, void* output, void* softmax_lse,
                              int sequence, float scale, cudaStream_t stream) {
    dm05_prefix_fa2::Flash_fwd_params params = {};
    params.q_ptr = const_cast<void*>(query);
    params.k_ptr = const_cast<void*>(key);
    params.v_ptr = const_cast<void*>(value);
    params.o_ptr = output;
    params.softmax_lse_ptr = softmax_lse;

    params.q_batch_stride = kQueryHeads * sequence * kHeadDim;
    params.k_batch_stride = kKvHeads * sequence * kHeadDim;
    params.v_batch_stride = kKvHeads * sequence * kHeadDim;
    params.o_batch_stride = sequence * kQueryHeads * kHeadDim;
    params.q_row_stride = kHeadDim;
    params.k_row_stride = kHeadDim;
    params.v_row_stride = kHeadDim;
    params.o_row_stride = kQueryHeads * kHeadDim;
    params.q_head_stride = sequence * kHeadDim;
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
    params.is_bf16 = false;
    params.is_causal = false;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;
    // A full local window selects FA2's all-masked-row-safe softmax path without
    // pruning any KV block; the specialized Mask supplies the real predicate.
    params.window_size_left = 2048;
    params.window_size_right = 2048;
    params.alibi_slopes_ptr = const_cast<void*>(packed_second_group);
    params.alibi_slopes_batch_stride = 0;

    using Traits = Flash_fwd_kernel_traits<kHeadDim, 64, 64, 4, false, false, cutlass::half_t>;
    auto kernel = &dm05_prefix_fa2::flash_fwd_kernel<Traits, false, false, true, true, false, true,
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
