#ifndef DEXINF_DM05_PUBLIC_ATTENTION_H_
#define DEXINF_DM05_PUBLIC_ATTENTION_H_

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace dm05 {

// Public model-package mode only. Call configuration before CUDA Graph capture.
// Q is [8,bucket,256], K/V [4,bucket,256], output [bucket,8,256].
// The caller owns static bias [bucket,bucket] BF16 and accumulation
// [bucket,8,256] FP32 buffers for the entire stream/Graph lifetime.
cudaError_t ConfigurePublicPrefixAttention();
std::size_t PublicPrefixAttentionAccumulationBytes(std::size_t bucket);

cudaError_t LaunchPublicPrefixAttentionBias(cudaStream_t stream, std::size_t bucket,
                                            const std::int8_t* key_valid,
                                            const std::int8_t* token_types,
                                            const std::int32_t* image_groups, std::uint16_t* bias,
                                            bool full_attention);

cudaError_t LaunchPublicPrefixAttention(cudaStream_t stream, std::size_t bucket,
                                        const std::uint16_t* query, const std::uint16_t* key,
                                        const std::uint16_t* value, const std::uint16_t* bias,
                                        std::uint16_t* output, float* accumulation);

// Public suffix attention uses actual prefix length, followed immediately by
// suffix KV. Supported prefix buckets are the same five as above; suffix is
// 10 or 50. Workspace sizes are capacities for the maximum prefix bucket.
// KeyValueBytes is the size of EACH compact K/V buffer. Zero means invalid shape.
std::size_t PublicSuffixAttentionKeyValueBytes(std::size_t bucket, std::size_t suffix);
std::size_t PublicSuffixAttentionBiasBytes(std::size_t bucket, std::size_t suffix);
std::size_t PublicSuffixAttentionAccumulationBytes(std::size_t bucket, std::size_t suffix);

// ConfigurePublicPrefixAttention configures the shared kernel before capture.
// Q [8,suffix,256], prefix K/V [4,bucket,256], suffix K/V [4,suffix,256],
// output [suffix,8,256]. All tensors are BF16 except visibility (int8) and
// accumulation (FP32). Workspace/output buffers must be disjoint from every
// input and each other. Tensor/workspace bases require 16-byte alignment.
// No allocation or synchronization. One exclusive stream owner must retain
// all addresses for Graph lifetime; the workspace may be shared across serial
// layers and bucket Graphs, but never overlapping stream executions.
cudaError_t LaunchPublicSuffixAttention(
    cudaStream_t stream, std::size_t bucket, std::size_t prefix_length, std::size_t suffix,
    const std::uint16_t* query, const std::uint16_t* prefix_key, const std::uint16_t* prefix_value,
    const std::uint16_t* suffix_key, const std::uint16_t* suffix_value,
    const std::int8_t* prefix_visible, std::uint16_t* compact_key, std::uint16_t* compact_value,
    std::uint16_t* bias, std::uint16_t* output, float* accumulation);

} // namespace dm05
#endif
