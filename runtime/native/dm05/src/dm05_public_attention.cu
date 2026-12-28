#include "dm05_public_attention.h"

// Philox's pinned header relies on the including translation unit for tuple.
#include <array>
#include <tuple>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>

namespace dm05 {
namespace {

// Preserve the public Torch 2.11 memory-efficient attention specialization.
// Headers are pinned in third_party/public_attention; no libtorch calls.
using Kernel = PyTorchMemEffAttention::AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80,
                                                       true, 32, 128, 65536, true, true>;

bool ValidBucket(std::size_t bucket) {
    return bucket == 576 || bucket == 704 || bucket == 768 || bucket == 896 || bucket == 1024;
}

bool ValidSuffixShape(std::size_t bucket, std::size_t suffix) {
    return ValidBucket(bucket) && suffix > 0;
}

std::size_t BiasStride(std::size_t keys) {
    return (keys + 7U) / 8U * 8U;
}

struct Range {
    const void* pointer;
    std::size_t bytes;
};
bool Overlaps(Range a, Range b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.pointer);
    const auto y = reinterpret_cast<std::uintptr_t>(b.pointer);
    return x <= y ? y - x < a.bytes : x - y < b.bytes;
}

__global__ void CompactSuffixKeyValueBias(int bucket, int prefix, int suffix, int bias_stride,
                                          const std::uint16_t* prefix_key,
                                          const std::uint16_t* prefix_value,
                                          const std::uint16_t* suffix_key,
                                          const std::uint16_t* suffix_value,
                                          const std::int8_t* visible, std::uint16_t* key,
                                          std::uint16_t* value, std::uint16_t* bias) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int keys = prefix + suffix;
    if (index < 4 * keys * 256) {
        const int d = index % 256;
        const int token = (index / 256) % keys;
        const int head = index / (keys * 256);
        if (token < prefix) {
            const int from = (head * bucket + token) * 256 + d;
            key[index] = prefix_key[from];
            value[index] = prefix_value[from];
        } else {
            const int from = (head * suffix + token - prefix) * 256 + d;
            key[index] = suffix_key[from];
            value[index] = suffix_value[from];
        }
    }
    if (index < suffix * bias_stride) {
        const int token = index % bias_stride;
        // The suffix block is fully visible. Only prefix visibility is masked;
        // alignment tail values match Torch's zero-filled additive-bias padding.
        bias[index] = token < prefix && visible[token] == 0 ? 0xFF80U : 0x0000U;
    }
}

__global__ void __launch_bounds__(Kernel::kNumThreads, Kernel::kMinBlocksPerSm)
    PublicPrefixAttentionKernel(Kernel::Params parameters) {
    // The public Python frontend repeats each KV head twice. Apply that same
    // address mapping to the existing four-head cache without materializing it.
    // advance_to_block still owns all remaining pointer and mask arithmetic.
    const auto head = static_cast<int>(blockIdx.y);
    parameters.key_ptr += (head / 2) * parameters.k_strideH;
    parameters.value_ptr += (head / 2) * parameters.v_strideH;
    parameters.k_strideH = parameters.v_strideH = 0;
    if (!parameters.advance_to_block())
        return;
    Kernel::attention_kernel(parameters);
}

__global__ void PublicPrefixAttentionBiasKernel(int bucket, const std::int8_t* key_valid,
                                                const std::int8_t* token_types,
                                                const std::int32_t* image_groups,
                                                std::uint16_t* bias, bool full_attention) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= bucket * bucket)
        return;
    const int query = index / bucket;
    const int key = index % bucket;
    const bool causal = query >= key && (full_attention || key > query - 4096);
    const bool same_image = token_types[query] == 1 && token_types[key] == 1 &&
                            image_groups[query] == image_groups[key];
    const bool visible = key_valid[key] != 0 && (causal || same_image);
    // Exactly the BF16 additive bias produced from the public bool SDPA mask.
    bias[index] = visible ? 0x0000U : 0xFF80U;
}

} // namespace

cudaError_t ConfigurePublicPrefixAttention() {
    return cudaFuncSetAttribute(PublicPrefixAttentionKernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                sizeof(Kernel::SharedStorage));
}

std::size_t PublicPrefixAttentionAccumulationBytes(std::size_t bucket) {
    return ValidBucket(bucket) ? bucket * 8 * 256 * sizeof(float) : 0;
}

cudaError_t LaunchPublicPrefixAttentionBias(cudaStream_t stream, std::size_t bucket,
                                            const std::int8_t* key_valid,
                                            const std::int8_t* token_types,
                                            const std::int32_t* image_groups, std::uint16_t* bias,
                                            bool full_attention) {
    if (!ValidBucket(bucket) || !key_valid || !token_types || !image_groups || !bias)
        return cudaErrorInvalidValue;
    PublicPrefixAttentionBiasKernel<<<(bucket * bucket + 255) / 256, 256, 0, stream>>>(
        static_cast<int>(bucket), key_valid, token_types, image_groups, bias, full_attention);
    return cudaGetLastError();
}

cudaError_t LaunchPublicPrefixAttention(cudaStream_t stream, std::size_t bucket,
                                        const std::uint16_t* query, const std::uint16_t* key,
                                        const std::uint16_t* value, const std::uint16_t* bias,
                                        std::uint16_t* output, float* accumulation) {
    if (!ValidBucket(bucket) || !query || !key || !value || !bias || !output || !accumulation)
        return cudaErrorInvalidValue;
    Kernel::Params parameters;
    parameters.query_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(query);
    parameters.key_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(key);
    parameters.value_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(value);
    parameters.attn_bias_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(bias);
    parameters.output_ptr = reinterpret_cast<cutlass::bfloat16_t*>(output);
    parameters.output_accum_ptr = accumulation;
    parameters.num_heads = 8;
    parameters.num_batches = 1;
    parameters.num_queries = static_cast<int>(bucket);
    parameters.num_keys = static_cast<int>(bucket);
    parameters.head_dim = parameters.head_dim_value = 256;
    parameters.scale = 0.0625F;
    parameters.q_strideM = parameters.k_strideM = parameters.v_strideM = 256;
    parameters.q_strideH = parameters.k_strideH = parameters.v_strideH = bucket * 256;
    parameters.q_strideB = bucket * 256 * 8;
    parameters.k_strideB = parameters.v_strideB = bucket * 256 * 4;
    parameters.bias_strideB = parameters.bias_strideH = 0;
    parameters.bias_strideM = static_cast<int>(bucket);
    parameters.o_strideM = 8 * 256;
    parameters.custom_mask_type = Kernel::NoCustomMask;
    parameters.use_dropout = false;
    PublicPrefixAttentionKernel<<<parameters.getBlocksGrid(), parameters.getThreadsGrid(),
                                  sizeof(Kernel::SharedStorage), stream>>>(parameters);
    return cudaGetLastError();
}

std::size_t PublicSuffixAttentionKeyValueBytes(std::size_t bucket, std::size_t suffix) {
    return ValidSuffixShape(bucket, suffix) ? (bucket + suffix) * 4U * 256U * 2U : 0;
}
std::size_t PublicSuffixAttentionBiasBytes(std::size_t bucket, std::size_t suffix) {
    return ValidSuffixShape(bucket, suffix) ? suffix * BiasStride(bucket + suffix) * 2U : 0;
}
std::size_t PublicSuffixAttentionAccumulationBytes(std::size_t bucket, std::size_t suffix) {
    return ValidSuffixShape(bucket, suffix) ? suffix * 8U * 256U * sizeof(float) : 0;
}

cudaError_t LaunchPublicSuffixAttention(
    cudaStream_t stream, std::size_t bucket, std::size_t prefix_length, std::size_t suffix,
    const std::uint16_t* query, const std::uint16_t* prefix_key, const std::uint16_t* prefix_value,
    const std::uint16_t* suffix_key, const std::uint16_t* suffix_value,
    const std::int8_t* prefix_visible, std::uint16_t* compact_key, std::uint16_t* compact_value,
    std::uint16_t* bias, std::uint16_t* output, float* accumulation) {
    if (!ValidSuffixShape(bucket, suffix) || prefix_length == 0 || prefix_length > bucket)
        return cudaErrorInvalidValue;
    const std::size_t prefix_bytes = bucket * 4U * 256U * 2U;
    const std::size_t suffix_kv_bytes = suffix * 4U * 256U * 2U;
    const std::size_t output_bytes = suffix * 8U * 256U * 2U;
    const std::array<Range, 6> inputs{{{query, output_bytes},
                                       {prefix_key, prefix_bytes},
                                       {prefix_value, prefix_bytes},
                                       {suffix_key, suffix_kv_bytes},
                                       {suffix_value, suffix_kv_bytes},
                                       {prefix_visible, bucket}}};
    const std::array<Range, 5> outputs{
        {{compact_key, PublicSuffixAttentionKeyValueBytes(bucket, suffix)},
         {compact_value, PublicSuffixAttentionKeyValueBytes(bucket, suffix)},
         {bias, PublicSuffixAttentionBiasBytes(bucket, suffix)},
         {output, output_bytes},
         {accumulation, PublicSuffixAttentionAccumulationBytes(bucket, suffix)}}};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].pointer ||
            (i != 5U && reinterpret_cast<std::uintptr_t>(inputs[i].pointer) % 16U))
            return cudaErrorInvalidValue;
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i].pointer || reinterpret_cast<std::uintptr_t>(outputs[i].pointer) % 16U)
            return cudaErrorInvalidValue;
        for (const auto& input : inputs)
            if (Overlaps(outputs[i], input))
                return cudaErrorInvalidValue;
        for (std::size_t j = 0; j < i; ++j)
            if (Overlaps(outputs[i], outputs[j]))
                return cudaErrorInvalidValue;
    }
    const int keys = static_cast<int>(prefix_length + suffix);
    const int stride = static_cast<int>(BiasStride(keys));
    CompactSuffixKeyValueBias<<<(4U * keys * 256U + 255U) / 256U, 256, 0, stream>>>(
        static_cast<int>(bucket), static_cast<int>(prefix_length), static_cast<int>(suffix), stride,
        prefix_key, prefix_value, suffix_key, suffix_value, prefix_visible, compact_key,
        compact_value, bias);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    Kernel::Params parameters;
    parameters.query_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(query);
    parameters.key_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(compact_key);
    parameters.value_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(compact_value);
    parameters.attn_bias_ptr = reinterpret_cast<const cutlass::bfloat16_t*>(bias);
    parameters.output_ptr = reinterpret_cast<cutlass::bfloat16_t*>(output);
    parameters.output_accum_ptr = accumulation;
    parameters.num_heads = 8;
    parameters.num_batches = 1;
    parameters.num_queries = static_cast<int>(suffix);
    parameters.num_keys = keys;
    parameters.head_dim = parameters.head_dim_value = 256;
    parameters.scale = 0.0625F;
    parameters.q_strideM = parameters.k_strideM = parameters.v_strideM = 256;
    parameters.q_strideH = suffix * 256;
    parameters.k_strideH = parameters.v_strideH = keys * 256;
    parameters.q_strideB = suffix * 256 * 8;
    parameters.k_strideB = parameters.v_strideB = keys * 256 * 4;
    parameters.bias_strideB = parameters.bias_strideH = 0;
    parameters.bias_strideM = stride;
    parameters.o_strideM = 8 * 256;
    parameters.custom_mask_type = Kernel::NoCustomMask;
    parameters.use_dropout = false;
    PublicPrefixAttentionKernel<<<parameters.getBlocksGrid(), parameters.getThreadsGrid(),
                                  sizeof(Kernel::SharedStorage), stream>>>(parameters);
    return cudaGetLastError();
}

} // namespace dm05
