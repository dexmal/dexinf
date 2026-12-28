#ifndef DM05_FASTINFER_FLEX_BLOCK_METADATA_H_
#define DM05_FASTINFER_FLEX_BLOCK_METADATA_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace dm05::flex_attention {

// torch.nn.attention.flex_attention.create_block_mask currently classifies
// visibility in logical 128x128 blocks.  The native attention kernel consumes
// the same sparse traversal metadata while retaining its 16x32 compute tiles.
inline constexpr std::size_t kBlockSize = 128;

struct BlockMetadataLayout {
    std::size_t query_blocks = 0;
    std::size_t key_blocks = 0;
    std::size_t partial_count_offset = 0;
    std::size_t full_count_offset = 0;
    std::size_t partial_index_offset = 0;
    std::size_t full_index_offset = 0;
    std::size_t elements = 0;
};

BlockMetadataLayout MetadataLayout(std::size_t sequence_length);

// The pre-existing native 8-pointer attention launcher takes one contiguous
// metadata allocation and computes these unpadded offsets internally.  Keep
// this layout separate from MetadataLayout, whose four independently passed
// FlexAttention pointers must each be 16-byte aligned.
BlockMetadataLayout NativeMetadataLayout(std::size_t sequence_length);

std::vector<std::int32_t> BuildBlockMetadata(std::size_t sequence_length,
                                             std::span<const std::int8_t> key_valid,
                                             std::span<const std::int8_t> token_type,
                                             std::span<const std::int32_t> image_group);

std::vector<std::int32_t> BuildNativeBlockMetadata(std::size_t sequence_length,
                                                   std::span<const std::int8_t> key_valid,
                                                   std::span<const std::int8_t> token_type,
                                                   std::span<const std::int32_t> image_group);

} // namespace dm05::flex_attention

#endif // DM05_FASTINFER_FLEX_BLOCK_METADATA_H_
